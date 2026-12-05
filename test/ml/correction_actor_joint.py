"""Check mixed-size actor scoring and taken-prefix PPO statistics on CPU."""

import ctypes
import io
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[1]).resolve(strict=True)))

import numpy as np
import torch
from ray.rllib.core.columns import Columns
from ray.rllib.utils.spaces.ragged import RaggedBatch

from loomml._core import correction as native
from loomml.env.correction import ACTION_SPACE, CLOCK, OBSERVATION_SPACE, contract_observation
from loomml.rllib.correction.actor import _groups, _typed_pool, disjoint_union, script_actor
from loomml.rllib.correction.cpu_scoring import (
    ActorExportError,
    ActorExportFailure,
    run_canonical_cpu_worker,
)
from loomml.rllib.correction.distribution import (
    CANDIDATE_SET,
    CorrectionActionDistribution,
    action_inputs,
)
from loomml.rllib.correction.module import (
    CorrectionRLModule,
    _candidate_union,
    act,
    actor_input,
    encode_batch,
)
from loomml.rllib.correction.outcome_targets import (
    OUTCOME_PRIORS,
    outcome_priors_from_manifest,
)
from loomml.train._corpus_codec import canonical_bytes
from loomml.train.corpus import CorrectionCorpusManifest, Split


def correction_manifest(split, starts):
    correction, annealing = native.Corpus.current_replay()
    return CorrectionCorpusManifest(split, canonical_bytes({
        "schema": "loom.ml.correction_corpus 1.1",
        "split": split.value,
        "correction_replay_descriptor": correction,
        "annealing_replay_descriptor": annealing,
        "admitted": starts,
        "rejected": [{"anchor_count": 999}],
    }))


def observation(kinds, arcs, **columns):
    source, target, kind, attribute = zip(*arcs) if arcs else ((), (), (), ())
    columns.update(
        node_kind=kinds,
        arc_source=source,
        arc_target=target,
        arc_kind=kind,
        arc_attribute=attribute,
    )
    result = {}
    for name, dtype, length in (*native.OBSERVATION_MEMBERS, native.ENVIRONMENT_CLOCK_MEMBER):
        if name in columns:
            result[name] = np.asarray(columns[name], dtype=dtype)
        elif name.startswith("node_"):
            result[name] = np.full(len(kinds), -1, dtype=dtype)
        else:
            result[name] = np.zeros(length or 0, dtype=dtype)
    return result


def actor_cases():
    # An unbound memory anchor, with neither arcs nor several node blocks.
    memory = observation(
        [3, 3, 9], [],
        node_operation=[-1, -1, 0],
        node_movable=[-1, -1, 1],
        node_bound=[-1, -1, 0],
        node_context_capacity=[2, 2, -1],
        node_context_occupied=[0, 0, -1],
        node_overuse=[0, 0, -1],
        node_hardware_class=[-1, -1, 0],
        node_domain_size=[-1, -1, 2],
        class_support=[1, 1],
    )
    # Two compute anchors, one occupying the other's exchangeable value.
    # Fabric, containment, dataflow and placement arcs all enter attention.
    compute = observation(
        [0, 0, 2, 2, 7, 8, 8, 10],
        [
            (0, 4, 0, -1), (4, 0, 1, -1), (4, 1, 0, -1), (1, 4, 1, -1),
            (0, 2, 2, -1), (2, 0, 3, -1), (1, 3, 2, -1), (3, 1, 3, -1),
            (5, 7, 4, 0), (7, 5, 5, 0), (7, 6, 4, 1), (6, 7, 5, 1),
            (5, 2, 6, 0), (2, 5, 7, 0), (6, 3, 6, 0), (3, 6, 7, 0),
            (7, 4, 8, -1),
        ],
        node_operation=[-1, -1, -1, -1, -1, 1, 2, -1],
        node_context_capacity=[2, 1, -1, -1, -1, -1, -1, -1],
        node_context_occupied=[1, 1, -1, -1, -1, -1, -1, -1],
        node_overuse=[0, 0, -1, -1, 0, -1, -1, -1],
        node_route_pressure=[-1, -1, -1, -1, 1, -1, -1, -1],
        node_route_headroom=[-1, -1, -1, -1, 0, -1, -1, -1],
        node_domain_size=[-1, -1, -1, -1, -1, 3, 3, -1],
        node_hardware_class=[-1, -1, -1, -1, -1, 0, 0, -1],
        node_movable=[-1, -1, -1, -1, -1, 1, 1, -1],
        node_bound=[-1, -1, -1, -1, -1, 1, 1, -1],
        node_tag_state=[-1, -1, -1, -1, -1, -1, -1, 0],
        class_support=[0, 0, 1, 1],
    )
    return memory, compute


def _batch(observations):
    return {
        Columns.OBS: {
            key: torch.stack([row[key] for row in observations])
            if key in ("global", CLOCK)
            else RaggedBatch(row[key] for row in observations)
            for key in observations[0]
        }
    }


def assert_exact_scores(scripted, batched):
    assert torch.equal(scripted.view(torch.int32), batched.view(torch.int32))


def assert_export_scores(scripted, batched):
    # The training spec's Bundle Export rule scales its tolerance by the
    # scripted score. Its mask comparison is exact.
    supported = ~scripted.isneginf()
    assert torch.equal(supported, ~batched.isneginf())
    tolerance = 1e-3 * (1 + scripted[supported].abs())
    assert torch.all((batched[supported] - scripted[supported]).abs() <= tolerance)


def check_actor(assert_scores):
    torch.manual_seed(27)
    train = correction_manifest(Split.TRAIN, [{
        "anchor_count": 1,
        "start_violation_counts": dict.fromkeys(native.mapping_violation_keys(), 0),
    }])
    module = CorrectionRLModule(
        observation_space=OBSERVATION_SPACE, action_space=ACTION_SPACE,
        model_config={OUTCOME_PRIORS: outcome_priors_from_manifest(train)},
    )
    actor = module.actor
    for exchange in (actor.core.encoder.exchange_after_two, actor.core.encoder.exchange_after_four):
        assert not exchange.projection.weight.count_nonzero()
        assert not exchange.projection.bias.count_nonzero()
        assert torch.all(exchange.gate == 1)
        # Nonzero updates expose cross-graph leakage in typed pooling.
        with torch.no_grad():
            exchange.projection.weight.normal_(std=0.01)
    pair_output = actor.core.hardware_compatibility.pair_residual[-1]
    assert not pair_output.weight.count_nonzero()
    assert not pair_output.bias.count_nonzero()
    with torch.no_grad():
        actor.core.hardware_compatibility.context_query.weight.normal_(std=0.01)
        pair_output.weight.normal_(std=0.01)
        assert actor.core.logit_scale_unconstrained.item() == 0
        midpoint = actor.core.score_scale().item()
        for raw_scale, expected in ((-1000, 1), (1000, 8)):
            actor.core.logit_scale_unconstrained.fill_(raw_scale)
            assert actor.core.score_scale().item() == expected
        assert midpoint == (1 + 8) / 2
        actor.core.logit_scale_unconstrained.zero_()
    scripted = torch.jit.load(io.BytesIO(script_actor(actor)))
    assert actor.training
    assert all(not module.training for module in scripted.modules())
    assert set(scripted._c._method_names()) == {"anchor_logits", "value_logits"}
    empty = actor_input(
        {key: torch.from_numpy(col) for key, col in observation([], []).items()}
    )
    assert scripted.anchor_logits(empty).numel() == 0

    # The batch crosses projection panel boundaries with both graph sizes.
    raw = actor_cases() * 6
    observations = [
        {key: torch.from_numpy(col) for key, col in row.items()} for row in raw
    ]
    batch = _batch(observations)
    observed_threads = []
    threads = torch.get_num_threads()
    hook = actor.core.encoder.register_forward_pre_hook(
        lambda _module, _inputs: observed_threads.append(torch.get_num_threads())
    )
    try:
        acting = module.forward_exploration(batch)
    finally:
        hook.remove()
    assert observed_threads == [threads]
    behavior = acting[Columns.ACTION_DIST_INPUTS]
    actions = acting[Columns.ACTIONS]
    assert actions.dtype == torch.int32
    with patch.object(native, "candidate_set") as builder:
        learner = module.forward_train({**batch, **acting})[Columns.ACTION_DIST_INPUTS]
    builder.assert_not_called()

    # Move the one-anchor graph from row zero across the panel boundary.
    shifted = _batch([*observations[1:], observations[0]])
    shifted_graphs, _ = encode_batch(actor, shifted[Columns.OBS])
    assert shifted_graphs.node_offsets[-2:].tolist() == [63, 66]
    shifted_scores = module.forward_exploration(shifted)[Columns.ACTION_DIST_INPUTS]

    for index, obs in enumerate(observations):
        anchor, value = actions[index].tolist()
        candidates = {key: rows[index] for key, rows in behavior[CANDIDATE_SET].items()}
        reference = native.candidate_set(contract_observation(raw[index]), anchor)
        for key, tensor in candidates.items():
            assert tensor.numpy().dtype == reference[key].dtype
            np.testing.assert_array_equal(tensor.numpy(), reference[key])
        assert candidates["supported"][value]
        exported_obs = actor_input(obs)
        anchor_logits = scripted.anchor_logits(exported_obs)
        value_logits = scripted.value_logits(exported_obs, anchor, candidates)
        for logits in (behavior, learner):
            assert_scores(anchor_logits, logits["anchor"][index])
            assert_scores(value_logits, logits["value"][index])
        if index == 0:
            assert_scores(anchor_logits, shifted_scores["anchor"][-1])
            assert_scores(value_logits, shifted_scores["value"][-1])
        assert torch.equal(value_logits.isneginf(), ~candidates["supported"])
    assert behavior[CANDIDATE_SET]["supported"][0].tolist() == [True, True]
    assert (~behavior[CANDIDATE_SET]["supported"][1]).sum() == 1

    # The learner's clock can change while the policy observation and draw stay fixed.
    twin_observations = batch[Columns.OBS]
    later_clock = twin_observations[CLOCK].new_tensor([2.0, 1.0, 3.0, 0.5])
    twin = {**twin_observations, CLOCK: twin_observations[CLOCK] + later_clock}
    with torch.no_grad():
        at_reset, later = [act(actor, module.critic, obs, torch.Generator().manual_seed(32))
                           for obs in (twin_observations, twin)]
    assert torch.equal(at_reset[Columns.ACTIONS], later[Columns.ACTIONS])
    at_reset = at_reset[Columns.ACTION_DIST_INPUTS]
    later = later[Columns.ACTION_DIST_INPUTS]
    for factor in ("anchor", "value"):
        for left, right in zip(at_reset[factor], later[factor], strict=True):
            assert torch.equal(left.view(torch.int32), right.view(torch.int32))
    for left, right in zip(at_reset[CANDIDATE_SET]["supported"],
                           later[CANDIDATE_SET]["supported"], strict=True):
        assert torch.equal(left, right)

    # Include a graph that owns no anchors or candidates in the scripted union.
    candidate_rows = behavior[CANDIDATE_SET]
    flat, owners, lengths = _candidate_union(candidate_rows, actions[:, 0])
    no_anchors = actor_input({
        **observations[-1], "node_movable": torch.zeros_like(observations[-1]["node_movable"]),
    })
    union = disjoint_union([*(actor_input(row) for row in observations), no_anchors])
    taken = torch.cat((actions[:, 0].long(), torch.zeros(1, dtype=torch.long)))
    _, batch_anchors, batch_values = scripted.core(union, taken, flat, owners)
    for index, (anchor_logits, value_logits) in enumerate(zip(
        batch_anchors.split(union.anchor_offsets.diff().tolist()),
        batch_values.split([*lengths, 0]),
        strict=True,
    )):
        if index == len(observations):
            assert_scores(scripted.anchor_logits(no_anchors), anchor_logits)
            assert_scores(
                scripted.value_logits(no_anchors, 0, {name: rows[:0] for name, rows in flat.items()}),
                value_logits,
            )
        else:
            singleton = actor_input(observations[index])
            candidates = {name: rows[index] for name, rows in candidate_rows.items()}
            assert_scores(scripted.anchor_logits(singleton), anchor_logits)
            assert_scores(
                scripted.value_logits(singleton, int(taken[index]), candidates), value_logits
            )

    # The offset metadata also exposes each graph's rows to training-only heads.
    graphs, encoding = encode_batch(actor, batch[Columns.OBS])
    assert graphs.node_offsets[:3].tolist() == [0, 3, 11]
    assert graphs.anchor_offsets[:3].tolist() == [0, 1, 3]
    assert encoding.nodes.shape == (sum(len(row["node_kind"]) for row in raw), 64)
    new = CorrectionActionDistribution.from_logits(learner)
    old = CorrectionActionDistribution.from_logits(behavior)
    torch.testing.assert_close(new.logp(actions), acting[Columns.ACTION_LOGP])
    torch.testing.assert_close(old.kl(new), torch.zeros(len(raw), dtype=torch.double))
    loss = -(new.logp(actions) + new.entropy()).mean()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in actor.parameters())


def _code_records(archive):
    with ZipFile(io.BytesIO(archive)) as payload:
        paths = payload.namelist()
        return paths, {
            path: payload.read(path)
            for path in paths
            if path.partition("/")[2].startswith("code/")
            and not path.endswith(".debug_pkl")
        }


def check_source_actor():
    repo = Path(__file__).resolve().parents[2]
    worker = """
import inspect
import io
import json
import sys
from pathlib import Path

import torch

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "python"))
from loomml.rllib.correction.actor import (
    OPERATION_TABLE_FILENAME, CorrectionActor, script_actor,
)

source = repo / "python/loomml/rllib/correction/actor.py"
assert Path(inspect.getfile(CorrectionActor)) == source
assert not source.with_name(OPERATION_TABLE_FILENAME).exists()
table = repo / "config/ml" / OPERATION_TABLE_FILENAME
torch.manual_seed(27)
archive = script_actor(CorrectionActor(table))
actor = torch.jit.load(io.BytesIO(archive))
assert actor.core.encoder.embedding.operation.weight.size(0) == len(
    json.loads(table.read_text(encoding="utf-8"))
) + 1
sys.stdout.buffer.write(archive)
"""
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("PYTHON")
    }

    def code_records(hash_seed):
        archive = subprocess.check_output(
            [sys.executable, "-BPs", "-c", worker, str(repo)],
            env={**environment, "PYTHONHASHSEED": hash_seed},
        )
        return _code_records(archive)[1]

    first, second = (code_records(seed) for seed in ("17", "29"))
    assert first and first.keys() == second.keys()
    for path, code in first.items():
        assert second[path] == code, path


def check_export_isolation():
    module = CorrectionRLModule(
        observation_space=OBSERVATION_SPACE, action_space=ACTION_SPACE,
        inference_only=True,
    )
    library = Path(torch.__file__).parent / "lib" / "libtorch_cpu.so"
    mkl = ctypes.CDLL(str(library), mode=os.RTLD_NOLOAD)
    mkl.MKL_Set_Dynamic.argtypes = (ctypes.c_int,)
    mkl.MKL_Set_Dynamic.restype = None
    mkl.mkl_serv_get_dynamic.argtypes = ()
    mkl.mkl_serv_get_dynamic.restype = ctypes.c_int

    def settings():
        return (
            torch.get_num_threads(),
            torch.get_num_interop_threads(),
            torch.backends.mkldnn.enabled,
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
            mkl.mkl_serv_get_dynamic(),
        )

    prior_dynamic = mkl.mkl_serv_get_dynamic()
    try:
        mkl.MKL_Set_Dynamic(1)
        before = settings()
        assert before[0] == 5 and before[-1] == 1
        first = script_actor(module.actor, loom_contract="correction worker fixture")
        assert settings() == before

        torch.jit.script(torch.nn.Linear(2, 3))
        torch.jit.script(torch.nn.Linear(5, 7))
        with patch.dict(os.environ, {"PYTORCH_JIT": "0"}):
            second = script_actor(module.actor, loom_contract="correction worker fixture")
        assert settings() == before
    finally:
        mkl.MKL_Set_Dynamic(prior_dynamic)

    first_paths, first_records = _code_records(first)
    second_paths, second_records = _code_records(second)
    assert first_records and first_paths == second_paths
    assert first_records == second_records
    assert first == second
    with ZipFile(io.BytesIO(second)) as archive:
        assert archive.read("archive/extra/loom_contract") == b"correction worker fixture"

    launch = subprocess.run

    def append_to_response(*args, pass_fds, **kwargs):
        completed = launch(*args, pass_fds=pass_fds, **kwargs)
        os.write(pass_fds[0], b"unexpected trailing bytes")
        return completed

    with patch.object(subprocess, "run", side_effect=append_to_response):
        try:
            script_actor(module.actor)
        except ActorExportError as error:
            assert error.reason is ActorExportFailure.INVALID_RESPONSE
        else:
            raise AssertionError("accepted an actor worker response with trailing bytes")


def check_distribution():
    supports = RaggedBatch([torch.tensor([True, False, True]), torch.tensor([True])])
    anchors = torch.tensor([1, 0], dtype=torch.int32)
    actions = torch.tensor([[1, 2], [0, 0]], dtype=torch.int32)
    old_anchor = RaggedBatch([torch.tensor([-0.5, 1.5]), torch.tensor([2.0])])
    new_anchor = RaggedBatch([torch.tensor([1.0, 0.5]), torch.tensor([-1.0])])
    old_value = RaggedBatch([torch.tensor([-2.0, -torch.inf, 0.5]), torch.tensor([1.0])])
    new_value = RaggedBatch([torch.tensor([1.5, -torch.inf, 2.0]), torch.tensor([0.0])])

    def inputs(anchor, value):
        return action_inputs(anchor, value, anchors, {"supported": supports})

    old = CorrectionActionDistribution.from_logits(inputs(old_anchor, old_value))
    new = CorrectionActionDistribution.from_logits(inputs(new_anchor, new_value))
    categorical = torch.distributions.Categorical
    old_a, new_a = (categorical(logits=rows[0].double()) for rows in (old_anchor, new_anchor))
    old_v, new_v = (
        categorical(logits=rows[0][supports[0]].double()) for rows in (old_value, new_value)
    )
    kl = torch.distributions.kl_divergence
    torch.testing.assert_close(old.kl(new)[0], kl(old_a, new_a) + kl(old_v, new_v))
    torch.testing.assert_close(old.entropy()[0], old_a.entropy() + old_v.entropy())
    torch.testing.assert_close(
        old.logp(actions)[0], old_a.log_prob(torch.tensor(1)) + old_v.log_prob(torch.tensor(1))
    )
    for result in (old.kl(new), old.entropy(), old.logp(actions)):
        assert result[1] == 0

    for support, bad in ((True, -torch.inf), (True, torch.inf), (True, torch.nan), (False, 0.0)):
        corrupted = old_value[0].clone()
        corrupted[0 if support else 1] = bad
        try:
            CorrectionActionDistribution.from_logits(
                inputs(old_anchor, RaggedBatch([corrupted, old_value[1]]))
            )
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid logit {bad} with support {support}")


def check_pooled_max_ties():
    # Two nodes tie for their group's maximum. A negative upstream gradient
    # still splits evenly between them, with interleaved block owners.
    # The second feature is -inf everywhere, so its ties also equal a -inf initializer.
    inf = float("inf")
    nodes = torch.tensor([[1.0, -inf], [0.0, -inf], [1.0, -inf]], requires_grad=True)
    owners = torch.tensor([0, 1, 0])
    pooled = _typed_pool(nodes, _groups(owners, 2), torch.argsort(owners, stable=True))
    (-2 * pooled[:, 2:4]).sum().backward()
    assert torch.equal(nodes.grad, torch.tensor([[-1.0, -1.0], [-2.0, -2.0], [-1.0, -1.0]]))


def check_uniform_hardware():
    torch.manual_seed(27)
    actor = CorrectionRLModule(
        observation_space=OBSERVATION_SPACE, action_space=ACTION_SPACE, inference_only=True,
    ).actor
    raw = actor_cases()[1]
    observation = actor_input({key: torch.from_numpy(column) for key, column in raw.items()})
    candidates = {
        name: torch.from_numpy(array.copy())
        for name, array in native.candidate_set(contract_observation(raw), 0).items()
    }
    supported = candidates["supported"]
    assert supported.sum() == 2 and (~supported).any()
    core = actor.core
    graphs = disjoint_union([observation])
    encoding = core.encode(graphs)
    assert encoding.nodes[graphs.anchor_nodes[0]].count_nonzero()
    assert core.context_norm(encoding.context).count_nonzero()
    rows = torch.zeros_like(supported, dtype=torch.long)
    logits = core.score_values(graphs, encoding, torch.tensor([0]), candidates, rows)
    assert (logits[supported] == 0).all() and logits[~supported].isneginf().all()

    loss = -logits[supported].log_softmax(dim=0)[0]
    (logit_grad,) = torch.autograd.grad(loss, logits, retain_graph=True)
    contributions = logit_grad[supported] * core.score_scale().detach()
    loss.backward()
    compatibility = core.hardware_compatibility
    for parameter in (
        compatibility.query.weight,
        compatibility.context_query.weight,
        compatibility.query.bias,
        core.hardware_head[-1].weight,
    ):
        assert parameter.grad.isfinite().all() and parameter.grad.count_nonzero()
    for bias in (core.hardware_head[-1].bias, compatibility.pair_residual[-1].bias):
        bound = 4 * torch.finfo(bias.dtype).eps * contributions.abs().sum()
        assert bias.grad.abs().max() <= bound


def check_canonical_parity():
    assert torch.get_num_threads() == 1
    assert torch.backends.cpu.get_cpu_capability() == "DEFAULT"
    assert not torch.backends.mkldnn.enabled
    assert torch.are_deterministic_algorithms_enabled()
    check_actor(assert_exact_scores)
    check_uniform_hardware()
    check_distribution()


if __name__ == "__main__":
    check_pooled_max_ties()
    check_source_actor()
    with patch.dict(os.environ, {"ATEN_CPU_CAPABILITY": "avx2"}):
        run_canonical_cpu_worker(
            "correction_actor_joint",
            "check_canonical_parity",
            import_path=Path(__file__).resolve().parent,
        )
    torch.set_num_threads(5)
    check_export_isolation()
    check_actor(assert_export_scores)
    assert torch.get_num_threads() == 5
