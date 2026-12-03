"""RLlib ownership and ragged batch adaptation for the correction policy."""

from collections.abc import Mapping
from functools import cache
from pathlib import Path

import torch
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis import InferenceOnlyAPI, ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.utils.spaces.ragged import RaggedBatch

from loomml._core import correction as native

from .actor import (
    OPERATION_TABLE_FILENAME,
    CorrectionActor,
    CorrectionActorCore,
    _row_owners,
    disjoint_union,
)
from .distribution import CANDIDATE_SET, CorrectionActionDistribution, action_inputs
from .outcome_targets import OUTCOME_PRIORS, _OutcomePriors
from .value import OutcomeHeads, ScalarCritic, pool_nodes


# The environment and archive use different spellings for the same columns.
# The class and exclusion columns remain available to the native candidate
# builder through the original observation.
_ACTOR_INPUT = {
    "node.Kind": "node_kind",
    "node.Operation": "node_operation",
    "node.CoveredOperations": "node_covered_operations",
    "node.BitWidth": "node_bit_width",
    "node.ContextCapacity": "node_context_capacity",
    "node.ContextOccupied": "node_context_occupied",
    "node.Overuse": "node_overuse",
    "node.RoutePressure": "node_route_pressure",
    "node.RouteHeadroom": "node_route_headroom",
    "node.DomainSize": "node_domain_size",
    "node.Movable": "node_movable",
    "node.ResidentDemand": "node_resident_demand",
    "node.Bound": "node_bound",
    "node.FanIn": "node_fan_in",
    "node.FanOut": "node_fan_out",
    "node.Sinks": "node_sinks",
    "node.UnroutedSinks": "node_unrouted_sinks",
    "node.TagState": "node_tag_state",
    "arc.source": "arc_source",
    "arc.target": "arc_target",
    "arc.kind": "arc_kind",
    "arc.attribute": "arc_attribute",
    "global": "global",
}


def actor_input(observation):
    """Project a tensor observation onto the exported actor input contract."""
    return {key: observation[name] for key, name in _ACTOR_INPUT.items()}


def _observation_union(observations):
    columns = actor_input(observations)
    batch_size = observations["global"].size(0)
    return disjoint_union(
        [
            {key: column[row] for key, column in columns.items()}
            for row in range(batch_size)
        ]
    )


def encode_batch(actor, observations):
    """Encode the observation column batch once, including for value heads."""
    graphs = _observation_union(observations)
    return graphs, actor.core.encode(graphs)


_EMBEDDING_BACKWARD = torch.ops.aten.embedding_dense_backward.default

# Measured cold compile of every graph of the training forward in one learner
# process on an RTX 4090: over curriculum-mix minibatches, 86 to 98 seconds
# for its two graphs, one for single-row passes and one for larger passes.
TRAINING_COMPILE_SECONDS = 100


@cache
def _training_backend():
    """Inductor with the embedding backward left to ATen.

    Inductor decomposes the embedding backward into atomic adds, which contend
    on the node embeddings' few-row tables and dominate the compiled backward.
    ATen reduces sorted segments instead. Only this compile's decomposition
    table omits the operator, so the ATen lowering applies only here. The
    backward of each compiled graph that embeds must keep the operator, or
    the compile fails. A CPU learner's forward splits into several graphs,
    and only some of them embed.

    Dynamo keys compiled code by backend identity, so a process has one
    backend. A module built later in the same process reuses the compiled
    code instead of recompiling, which would fall back to eager after the
    recompile limit.
    """
    from torch._inductor import lowering
    from torch._inductor.compile_fx import compile_fx, compile_fx_inner
    from torch._inductor.decomposition import select_decomp_table

    if _EMBEDDING_BACKWARD not in lowering.fallbacks:
        lowering.make_fallback(_EMBEDDING_BACKWARD, warn=False, override_decomp=True)

    def backend(graph, example_inputs):
        embeds = bool(
            graph.graph.find_nodes(op="call_function", target=torch.nn.functional.embedding)
        )

        def inner(compiled, inputs, **kwargs):
            if embeds and kwargs.get("is_backward") and not compiled.graph.find_nodes(
                op="call_function", target=_EMBEDDING_BACKWARD
            ):
                raise RuntimeError(
                    "the compiled training backward decomposed the embedding backward"
                )
            return compile_fx_inner(compiled, inputs, **kwargs)

        decompositions = {
            op: decomposition for op, decomposition in select_decomp_table().items()
            if op != _EMBEDDING_BACKWARD
        }
        return compile_fx(
            graph, example_inputs, inner_compile=inner, decompositions=decompositions
        )

    return backend


def _anchor_rows(logits, graphs):
    counts = graphs.anchor_offsets.diff().tolist()
    return RaggedBatch(logits.split(counts))


def _candidate_union(candidates, anchors):
    lengths = [len(row) for row in candidates["occurrence"]]
    flat = {key: torch.cat(tuple(rows)) for key, rows in candidates.items()}
    counts = anchors.new_tensor(lengths, dtype=torch.long)
    owners = _row_owners(counts, flat["occurrence"].numel())
    return flat, owners, lengths


def _native_candidates(observations, anchors):
    sets = [
        native.candidate_set(
            {key: column[row].numpy() for key, column in observations.items()}, anchor
        )
        for row, anchor in enumerate(anchors.tolist())
    ]
    # Native outputs are read-only NumPy arrays. The returned tensors own
    # their storage with the same dtypes and no padded rows.
    return {
        key: RaggedBatch(torch.from_numpy(item[key].copy()) for item in sets)
        for key in sets[0]
    }


class CorrectionTrainingConfigError(ValueError):
    """The training module is missing manifest-derived outcome priors."""


class CorrectionRLModule(TorchRLModule, ValueFunctionAPI, InferenceOnlyAPI):
    """Own the actor and the training-only value side."""

    # The training forward's tensor computation, called with the actor core.
    # Only a learner compiles it.
    score_training = staticmethod(CorrectionActorCore.forward)

    def setup(self):
        table = Path(__file__).with_name(OPERATION_TABLE_FILENAME)
        self.actor = CorrectionActor(table)
        if self.inference_only:
            return
        config = self.model_config
        priors = config.get(OUTCOME_PRIORS) if isinstance(config, Mapping) else None
        if type(priors) is not _OutcomePriors:
            raise CorrectionTrainingConfigError(
                "correction training requires outcome_priors_from_manifest(Train manifest)"
            )
        self.critic = ScalarCritic()
        self.outcomes = OutcomeHeads(priors)

    def compile(self, compile_config):
        """Compile the training forward's tensor computation for a learner.

        Graph sizes vary with every batch, so its shapes are dynamic. The
        outcome channels' VJPs retain the training graph, which a backward
        with donated buffers refuses. AOTAutograd compiles that backward when
        it first runs, so the learner process gives up donated buffers.
        Reaching the recompile limit fails instead of training eagerly.
        Sampling, values, export, and inference stay eager.
        """
        torch._functorch.config.donated_buffer = False
        torch._dynamo.config.fail_on_recompile_limit_hit = True
        self.score_training = torch.compile(
            CorrectionActorCore.forward, dynamic=True, backend=_training_backend()
        )

    def get_non_inference_attributes(self):
        return ["critic", "outcomes"]

    def get_state(self, components=None, *, not_components=None, inference_only=False, **kwargs):
        # RLlib's default conversion narrows integer buffers and floating-point
        # parameters. Keep the tensor dtypes in both checkpoints and syncs.
        omitted = self.get_non_inference_attributes() if inference_only else ()
        return {
            name: value.detach().cpu().numpy().copy()
            for name, value in self.state_dict().items()
            if name.partition(".")[0] not in omitted
        }

    def set_state(self, state):
        missing, _ = self.load_state_dict(
            {name: torch.tensor(value) for name, value in state.items()}, strict=False,
        )
        if self.inference_only and missing:
            raise ValueError(f"missing correction inference weights: {missing}")

    def compute_values(self, batch, embeddings=None):
        if embeddings is None:
            with torch.no_grad():
                graphs, encoding = encode_batch(self.actor, batch[Columns.OBS])
                embeddings = pool_nodes(graphs, encoding.nodes)
        return self.critic(embeddings)

    def get_inference_action_dist_cls(self):
        return CorrectionActionDistribution

    get_exploration_action_dist_cls = get_inference_action_dist_cls
    get_train_action_dist_cls = get_inference_action_dist_cls

    def _forward(self, batch, **kwargs):
        observations = batch[Columns.OBS]
        if observations["global"].device.type != "cpu":
            raise ValueError("correction sampling requires CPU observations")
        graphs, encoding = encode_batch(self.actor, observations)

        def score_values(anchors):
            candidates = _native_candidates(observations, anchors)
            flat, owners, lengths = _candidate_union(candidates, anchors)
            values = self.actor.core.score_values(
                graphs, encoding, anchors.long(), flat, owners
            )
            return RaggedBatch(values.split(lengths)), candidates

        actions, logp, logits = CorrectionActionDistribution.draw(
            _anchor_rows(self.actor.core.score_anchors(graphs, encoding), graphs),
            score_values,
        )
        return {
            Columns.ACTIONS: actions,
            Columns.ACTION_LOGP: logp,
            Columns.ACTION_DIST_INPUTS: logits,
        }

    def _forward_train(self, batch, **kwargs):
        graphs = _observation_union(batch[Columns.OBS])
        candidates = batch[Columns.ACTION_DIST_INPUTS][CANDIDATE_SET]
        # One layout for every batch: a strided column would make the compiled
        # training forward recompile when the layout changes.
        anchors = batch[Columns.ACTIONS][:, 0].contiguous()
        flat, owners, lengths = _candidate_union(candidates, anchors)
        encoding, anchor_logits, value_logits = self.score_training(
            self.actor.core, graphs, anchors.long(), flat, owners
        )
        logits = action_inputs(
            _anchor_rows(anchor_logits, graphs),
            RaggedBatch(value_logits.split(lengths)),
            anchors,
            candidates,
        )
        return {
            Columns.ACTION_DIST_INPUTS: logits,
            Columns.EMBEDDINGS: pool_nodes(graphs, encoding.nodes),
        }
