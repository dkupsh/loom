"""RLlib ownership and ragged batch adaptation for the correction policy."""

from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path

import torch
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis import InferenceOnlyAPI, ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.utils.spaces.ragged import RaggedBatch

from loomml._core import correction as native
from loomml.env.correction import CLOCK, contract_observation

from .actor import (
    OPERATION_TABLE_FILENAME,
    CorrectionActor,
    CorrectionActorCore,
    _row_owners,
    disjoint_union,
)
from .distribution import CANDIDATE_SET, CorrectionActionDistribution, action_inputs
from .outcome_targets import OUTCOME_PRIORS, _OutcomePriors
from .training_compile import training_backend, training_settings
from .value import OutcomeHeads, ScalarCritic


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
    columns = contract_observation(observations)
    sets = [
        native.candidate_set(
            {key: column[row].numpy() for key, column in columns.items()}, anchor
        )
        for row, anchor in enumerate(anchors.tolist())
    ]
    # Native outputs are read-only NumPy arrays. The returned tensors own
    # their storage with the same dtypes and no padded rows.
    return {
        key: RaggedBatch(torch.from_numpy(item[key].copy()) for item in sets)
        for key in sets[0]
    }


def _to_device(observations, device):
    return {
        key: column.map(lambda row: row.to(device)) if isinstance(column, RaggedBatch)
        else column.to(device)
        for key, column in observations.items()
    }


def act(actor, critic, observations, generator=None):
    """Draw one action per host observation row with the actor's weights.

    The actor scores on the device that holds its parameters, and the critic
    there records GAE's value of each observation from the acting encoding.
    The observations, native candidate sets, logits and values returned and
    both draws stay on the host. Both draws use `generator`, or Torch's
    default generator when it is None.
    """
    device = actor.core.logit_scale_unconstrained.device
    device_observations = _to_device(observations, device)
    graphs, encoding = encode_batch(actor, device_observations)

    def score_values(anchors):
        candidates = _native_candidates(observations, anchors)
        flat, owners, lengths = _candidate_union(candidates, anchors)
        values = actor.core.score_values(
            graphs, encoding, anchors.long().to(device),
            {key: column.to(device) for key, column in flat.items()}, owners.to(device),
        )
        return RaggedBatch(values.cpu().split(lengths)), candidates

    actions, logp, logits = CorrectionActionDistribution.draw(
        _anchor_rows(actor.core.score_anchors(graphs, encoding).cpu(), graphs),
        score_values,
        generator,
    )
    return {
        Columns.ACTIONS: actions,
        Columns.ACTION_LOGP: logp,
        Columns.ACTION_DIST_INPUTS: logits,
        Columns.VF_PREDS: critic(
            encoding.context[:, :actor.core.encoder.pool_width],
            device_observations["global"], device_observations[CLOCK],
        ).cpu(),
    }


class CorrectionTrainingConfigError(ValueError):
    """The training module is missing manifest-derived outcome priors."""


class CorrectionRLModule(TorchRLModule, ValueFunctionAPI, InferenceOnlyAPI):
    """Own the actor and the value side.

    Env runners hold the actor and the scalar critic, and record the critic's
    value of each observation they act on for GAE. Only learners hold the
    outcome heads.
    """

    # The training forward's tensor computation, called with the actor core.
    # Only a learner compiles it.
    score_training = staticmethod(CorrectionActorCore.forward)

    def setup(self):
        table = Path(__file__).with_name(OPERATION_TABLE_FILENAME)
        self.actor = CorrectionActor(table)
        pool_width = self.actor.core.encoder.pool_width
        # A runner's critic weights always arrive by weight sync. Its
        # initialization leaves the runner's seeded sampling stream unchanged.
        with torch.random.fork_rng(devices=[]) if self.inference_only else nullcontext():
            self.critic = ScalarCritic(pool_width)
        if self.inference_only:
            return
        config = self.model_config
        priors = config.get(OUTCOME_PRIORS) if isinstance(config, Mapping) else None
        if type(priors) is not _OutcomePriors:
            raise CorrectionTrainingConfigError(
                "correction training requires outcome_priors_from_manifest(Train manifest)"
            )
        self.outcomes = OutcomeHeads(priors, pool_width)

    def compile(self, compile_config):
        """Compile the training forward's tensor computation for a learner.

        Graph sizes vary with every batch, so its shapes are dynamic. The
        learner compiles it under the training compile settings. Sampling,
        values, export, and inference stay eager.
        """
        with training_settings():
            score = torch.compile(
                CorrectionActorCore.forward, dynamic=True, backend=training_backend()
            )
        self.score_training = training_settings()(score)

    def get_non_inference_attributes(self):
        return ["outcomes"]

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
        observations = batch[Columns.OBS]
        if embeddings is None:
            with torch.no_grad():
                _, encoding = encode_batch(self.actor, observations)
                embeddings = encoding.context[:, :self.actor.core.encoder.pool_width]
        return self.critic(embeddings, observations["global"], observations[CLOCK])

    def get_inference_action_dist_cls(self):
        return CorrectionActionDistribution

    get_exploration_action_dist_cls = get_inference_action_dist_cls
    get_train_action_dist_cls = get_inference_action_dist_cls

    def _forward(self, batch, **kwargs):
        observations = batch[Columns.OBS]
        if observations["global"].device.type != "cpu":
            raise ValueError("correction sampling requires CPU observations")
        return act(self.actor, self.critic, observations)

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
            Columns.EMBEDDINGS: encoding.context[:, :self.actor.core.encoder.pool_width],
        }
