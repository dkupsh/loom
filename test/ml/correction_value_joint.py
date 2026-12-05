"""Exercise correction value heads through RLlib and the actor archive on CPU."""

import io
import sys
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(sys.argv[1]).resolve(strict=True)))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from ray import cloudpickle
from ray.rllib.connectors.common import BatchIndividualItems, NumpyToTensor
from ray.rllib.connectors.learner import (
    AddOneTsToEpisodesAndTruncate,
    GeneralAdvantageEstimation,
)
from ray.rllib.core import DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.env.single_agent_episode import SingleAgentEpisode
from ray.rllib.evaluation.postprocessing import Postprocessing

from correction_actor_joint import _batch, actor_cases, correction_manifest
from loomml._core import correction as native
from loomml.env.correction import (
    ACTION_SPACE,
    CLOCK,
    OBSERVATION_SPACE,
    QUALITY_TARGET,
    QUALITY_TARGET_PRESENT,
    VIOLATIONS,
)
from loomml.rllib.correction.actor import script_actor
from loomml.rllib.correction.module import (
    CorrectionRLModule,
    CorrectionTrainingConfigError,
    encode_batch,
)
from loomml.rllib.correction.outcome_targets import (
    COUNT_CHANNELS,
    OUTCOME_PRIORS,
    OUTCOME_TARGETS,
    AddCorrectionOutcomeTargets,
    outcome_priors_from_manifest,
)
from loomml.train.corpus import Split


def check_priors():
    kinds = (
        "UnroutedObligation", "CapacityOveruse", "TagUnassigned", "TagConflict",
        "HardProgressViolation", "ProgressProofDebt",
        "RuntimeCounterexampleViolation", "SelectedHandshakeViolation",
    )
    assert tuple(native.mapping_violation_keys()) == kinds
    starts = [
        {"anchor_count": anchors, "start_violation_counts": dict(zip(kinds, counts))}
        for anchors, counts in (
            (2, (0, 2, 0, 0, 0, 0, 0, 0)),
            (8, (0, 8, 1, 2, 3, 4, 5, 9)),
        )
    ]
    priors = outcome_priors_from_manifest(correction_manifest(Split.TRAIN, starts))
    assert priors.counts == ((0.5, 0.0), (0.375, 0.5), (0.0, 1.0))
    for wrong in (
        correction_manifest(Split.VALIDATION, starts),
        correction_manifest(Split.TRAIN, []),
    ):
        try:
            outcome_priors_from_manifest(wrong)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted an invalid Train prior source")

    # A same-sized substitution catches acceptance based only on cardinality.
    counts = starts[0]["start_violation_counts"].copy()
    del counts["TagUnassigned"]
    counts["wrong_kind"] = 3
    wrong = {**starts[0], "start_violation_counts": counts}
    try:
        outcome_priors_from_manifest(correction_manifest(Split.TRAIN, [wrong]))
    except ValueError as error:
        assert "Mapping registry" in str(error)
    else:
        raise AssertionError("accepted an unknown Mapping violation key")
    return priors


def check_setup(priors):
    spaces = {"observation_space": OBSERVATION_SPACE, "action_space": ACTION_SPACE}
    raw_priors = {
        channel.value: pair for channel, pair in zip(COUNT_CHANNELS, priors.counts)
    }
    for config in (None, {}, {OUTCOME_PRIORS: raw_priors}):
        try:
            CorrectionRLModule(**spaces, model_config=config)
        except CorrectionTrainingConfigError:
            pass
        else:
            raise AssertionError("accepted training configuration without manifest priors")
    inference = CorrectionRLModule(**spaces, model_config={}, inference_only=True)
    assert set(inference.state_dict()) == {
        *(f"actor.{name}" for name in inference.actor.state_dict()),
        *(f"critic.{name}" for name in inference.critic.state_dict()),
    }
    config = cloudpickle.loads(cloudpickle.dumps({OUTCOME_PRIORS: priors}))
    return CorrectionRLModule(**spaces, model_config=config)


def check_heads(module, batch, priors):
    obs = batch[Columns.OBS]
    globals_, clock = obs["global"], obs[CLOCK].clone()
    clock[:, 1] = clock.new_tensor([1.0, 3.0])
    obs = {**obs, CLOCK: clock}
    batch = {**batch, Columns.OBS: obs}
    encoder = module.actor.core.encoder
    acting = module.forward_exploration(batch)
    pooled = module.forward_train({**batch, **acting})[Columns.EMBEDDINGS]

    outcome_heads = module.outcomes.heads
    heads = (module.critic.network, *outcome_heads.values())
    normalizers = [head.pool_norm for head in heads]
    assert len({id(norm.weight) for norm in normalizers}) == len(normalizers)
    predictions = module.outcomes(pooled, globals_, clock).predictions
    for channel, (count, _) in zip(COUNT_CHANNELS, priors.counts):
        name = channel.value
        head = outcome_heads[name]
        assert head.readout.weight.count_nonzero() == 0
        torch.testing.assert_close(predictions[name][:, 0], torch.full((2,), count))
        probability = {"overuse": 0.001, "other": 0.5, "unrouted": 0.999}[name]
        torch.testing.assert_close(predictions[name][:, 1].sigmoid(),
                                   torch.full((2,), probability))
    assert outcome_heads["quality"].readout.weight.count_nonzero() == 0
    torch.testing.assert_close(predictions["quality"], torch.full((2,), 0.5))

    # Start the readouts away from zero so a missing detach would reach
    # the encoder. Each head can also supply its own explicit channel.
    with torch.no_grad():
        for head in outcome_heads.values():
            head.readout.weight.normal_()
        alternate = {**obs, "global": 1 - globals_, CLOCK: clock + 1}
        _, encoding = encode_batch(module.actor, alternate)
        torch.testing.assert_close(encoding.context[:, :encoder.pool_width], pooled, rtol=0, atol=0)
        assert all(head.state_projection.weight.count_nonzero() == 0 for head in heads)
        torch.testing.assert_close(
            module.compute_values({Columns.OBS: alternate}), acting[Columns.VF_PREDS],
            rtol=0, atol=0,
        )
        torch.testing.assert_close(
            module.outcomes(pooled, globals_, clock).predictions,
            module.outcomes(pooled, alternate["global"], alternate[CLOCK]).predictions,
            rtol=0, atol=0,
        )
        critic = module.critic.network
        critic.state_projection.weight[0, globals_.shape[-1] + 1] = 1.0
        critic.readout.weight[0, 0] = 1.0
        expected = module.critic(pooled, globals_, clock)
        swapped = module.critic(pooled, globals_, clock.flip(0))
        assert torch.all(expected != swapped)
    # The acting value must stay aligned with its own clock row when PPO reuses the pool.
    with patch.object(module.actor.core, "encode", wraps=module.actor.core.encode) as encode:
        values = module.compute_values(batch, embeddings=pooled)
        encode.assert_not_called()
    for actual in (module.forward_exploration(batch)[Columns.VF_PREDS],
                   module.compute_values(batch), values):
        assert torch.equal(actual, expected)
    values.sum().backward()
    assert all(p.grad is not None for p in module.critic.parameters())
    assert all(p.grad is None for p in module.actor.parameters())
    assert all(p.grad is None for p in module.outcomes.parameters())

    for name, head in outcome_heads.items():
        module.zero_grad(set_to_none=True)
        leaf, predictions = module.outcomes(pooled, globals_, clock)
        assert leaf.is_leaf and leaf.requires_grad
        predictions[name].sum().backward()
        assert leaf.grad is not None and leaf.grad.count_nonzero()
        assert all(p.grad is None for p in module.actor.parameters())
        assert all(p.grad is not None for p in head.parameters())
        for other, unrelated in outcome_heads.items():
            if other != name:
                assert all(p.grad is None for p in unrelated.parameters())
        torch.autograd.backward(pooled, leaf.grad, retain_graph=True)
        assert any(p.grad is not None and p.grad.count_nonzero()
                   for p in encoder.embedding.parameters())
        for isolated in (encoder.global_projection, module.actor.core.context_norm):
            assert all(p.grad is None or not p.grad.count_nonzero()
                       for p in isolated.parameters())


def episode(observation, steps, counts, quality, **kwargs):
    terminal = {
        VIOLATIONS: counts,
        QUALITY_TARGET: quality if quality is not None else 0.0,
        QUALITY_TARGET_PRESENT: quality is not None,
    }
    return SingleAgentEpisode(
        observations=[observation] * (steps + 1),
        actions=[np.zeros(2, dtype=np.int32)] * steps,
        rewards=[1.0] * steps,
        infos=[{}] * steps + [terminal],
        len_lookback_buffer=0,
        observation_space=OBSERVATION_SPACE,
        action_space=ACTION_SPACE,
        **kwargs,
    ).to_numpy()


def check_targets_and_gae(module, observations):
    feasible, infeasible = observations
    episodes = [
        episode(feasible, 2, (0,) * 8, 0.625, terminated=True),
        episode(infeasible, 3, (2, 4, 1, 2, 1, 2, 1, 1), None, terminated=True),
        # Unplaced realizations can make an episode infeasible with zero violations.
        episode(feasible, 1, (0,) * 8, None, terminated=True),
    ]
    connector = AddCorrectionOutcomeTargets()
    for kwargs in ({}, {"truncated": True}, {"terminated": True, "t_started": 1}):
        incomplete = episode(feasible, 1, (0,) * 8, None, **kwargs)
        try:
            connector(rl_module=module, batch={}, episodes=[incomplete])
        except ValueError as error:
            assert "complete terminated episode" in str(error)
        else:
            raise AssertionError("accepted an incomplete correction episode")

    # PPO prepends this connector before custom target construction.
    shared_data = {}
    batch = AddOneTsToEpisodesAndTruncate()(
        rl_module=module, batch={}, episodes=episodes, shared_data=shared_data
    )
    connector(rl_module=module, batch=batch, episodes=episodes, shared_data=shared_data)
    for item in (BatchIndividualItems(), NumpyToTensor(as_learner_connector=True)):
        batch = item(rl_module=module, batch=batch, episodes=episodes, shared_data=shared_data)
    targets = batch[OUTCOME_TARGETS]
    assert batch[Columns.LOSS_MASK].tolist() == [
        True, True, False, True, True, True, False, True, False,
    ]
    for name, count in (("overuse", 4), ("other", 8), ("unrouted", 2)):
        # The second episode has two anchors. Every other target is zero count.
        expected = torch.tensor([[0., 1.]] * 3 + [[count / (count + 2), 0.]] * 4
                                + [[0., 1.]] * 2)
        torch.testing.assert_close(targets[name], expected)
    assert targets[QUALITY_TARGET_PRESENT].dtype == torch.bool
    assert targets[QUALITY_TARGET_PRESENT].tolist() == [True] * 3 + [False] * 6
    torch.testing.assert_close(targets["quality"][targets[QUALITY_TARGET_PRESENT]],
                               torch.full((3,), 0.625))

    rows = [feasible] * 3 + [infeasible] * 4 + [feasible] * 2
    tensor_rows = [{key: torch.from_numpy(col) for key, col in row.items()} for row in rows]
    batch.update(_batch(tensor_rows))
    batch[Columns.REWARDS] = torch.tensor(
        [reward for sample in episodes for reward in sample.get_rewards()]
    )
    multi_module = module.as_multi_rl_module()
    gae_module = multi_module[DEFAULT_MODULE_ID]
    gae = GeneralAdvantageEstimation(gamma=1, lambda_=0.97, recorded_values=True)

    def record():
        # The acting forward records the critic's value of each observation.
        with torch.no_grad():
            return gae_module.forward_exploration(_batch(tensor_rows))[Columns.VF_PREDS]

    def estimate(values):
        with torch.no_grad():
            result = gae(rl_module=multi_module,
                         batch={DEFAULT_MODULE_ID: {**batch, Columns.VF_PREDS: values}},
                         episodes=episodes)[DEFAULT_MODULE_ID]
        mask = batch[Columns.LOSS_MASK]
        return result[Postprocessing.VALUE_TARGETS][mask], result[Postprocessing.ADVANTAGES][mask]

    recorded = record()
    baseline = estimate(recorded)
    with torch.no_grad():
        for head in gae_module.outcomes.heads.values():
            head.readout.bias.add_(50)
    assert torch.equal(record(), recorded)
    with torch.no_grad():
        gae_module.critic.network.readout.bias.add_(50)
    # GAE reads the recorded values, not the learner's critic after acting.
    torch.testing.assert_close(estimate(recorded), baseline, rtol=0, atol=0)
    assert not torch.equal(estimate(record())[0], baseline[0])
    # A terminated trajectory with nonuniform recorded values, against GAE
    # computed directly: the terminal step bootstraps from zero, and the
    # advantages are standardized over the transitions in the loss.
    values, rewards = np.array([0.5, -0.25, 1.0]), np.array([0.2, -0.6, 1.5])
    raw, following = np.zeros(3), 0.0
    for t in reversed(range(3)):
        next_value = values[t + 1] if t + 1 < 3 else 0.0
        following = rewards[t] + next_value - values[t] + 0.97 * following
        raw[t] = following
    columns = {
        Columns.VF_PREDS: torch.tensor(values, dtype=torch.float32),
        Columns.REWARDS: torch.tensor(rewards, dtype=torch.float32),
        Columns.TERMINATEDS: torch.tensor([False, False, True]),
        Columns.TRUNCATEDS: torch.zeros(3, dtype=torch.bool),
        Columns.LOSS_MASK: torch.ones(3, dtype=torch.bool),
    }
    with torch.no_grad():
        result = gae(rl_module=multi_module, batch={DEFAULT_MODULE_ID: columns},
                     episodes=[episode(feasible, 3, (0,) * 8, 0.5, terminated=True)])
    result = result[DEFAULT_MODULE_ID]
    torch.testing.assert_close(result[Postprocessing.VALUE_TARGETS].double(),
                               torch.from_numpy(raw + values), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(result[Postprocessing.ADVANTAGES].double(),
                               torch.from_numpy((raw - raw.mean()) / raw.std()),
                               rtol=1e-5, atol=1e-5)
    # A recorded chunk holds no value for the observation after its last step.
    for truncated in (False, True):
        unfinished = episode(feasible, 1, (0,) * 8, None, truncated=truncated)
        columns = {
            Columns.VF_PREDS: torch.zeros(1),
            Columns.REWARDS: torch.ones(1),
            Columns.TERMINATEDS: torch.tensor([False]),
            Columns.TRUNCATEDS: torch.tensor([truncated]),
            Columns.LOSS_MASK: torch.tensor([True]),
        }
        try:
            gae(rl_module=multi_module, batch={DEFAULT_MODULE_ID: columns}, episodes=[unfinished])
        except ValueError as error:
            assert "requires terminated episodes" in str(error)
        else:
            raise AssertionError("GAE over recorded values accepted an unfinished episode")


def check_export(module):
    actor_state = module.actor.state_dict()
    # Env runners receive the critic with the actor; the archive holds only the actor.
    assert set(module.get_state(inference_only=True)) == {
        *(f"actor.{name}" for name in actor_state),
        *(f"critic.{name}" for name in module.critic.state_dict()),
    }
    assert any(name.startswith("outcomes.") for name in module.state_dict())
    assert any(name.startswith("critic.") for name in module.state_dict())
    archive = script_actor(module.actor)
    loaded = torch.jit.load(io.BytesIO(archive))
    assert set(loaded._c._method_names()) == {"anchor_logits", "value_logits"}
    assert loaded.state_dict().keys() == actor_state.keys()
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(value, actor_state[name], rtol=0, atol=0)
    with ZipFile(io.BytesIO(archive)) as payload:
        for path in payload.namelist():
            if "/code/" in path:
                code = payload.read(path)
                assert b"ScalarCritic" not in code and b"OutcomeHeads" not in code


torch.manual_seed(29)
priors = check_priors()
module = check_setup(priors)
observations = actor_cases()
check_heads(module, _batch([{key: torch.from_numpy(col) for key, col in row.items()}
                           for row in observations]), priors)
check_targets_and_gae(module, observations)
check_export(module)
