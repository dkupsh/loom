"""Check the correction recipe, gradient projection, and a CPU PPO update."""

import sys
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[1]).resolve(strict=True)))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from ray.rllib.algorithms.ppo.ppo import (
    LEARNER_RESULTS_CURR_KL_COEFF_KEY,
    LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY,
)
from ray.rllib.core import COMPONENT_RL_MODULE, DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.training_data import TrainingData
from ray.rllib.env.single_agent_episode import SingleAgentEpisode
from ray.rllib.utils.metrics import NUM_ENV_STEPS_SAMPLED_LIFETIME, WEIGHTS_SEQ_NO
from ray.rllib.utils.numpy import convert_to_numpy
from ray.rllib.utils.spaces.ragged import RaggedArray
from ray.rllib.utils.spaces.space_utils import unbatch
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from correction_actor_joint import _batch, actor_cases
from correction_sampling_joint import prepare_corpus
from loomml._core import correction as native
from loomml.env.correction import (
    ACTION_SPACE,
    OBSERVATION_SPACE,
    QUALITY_TARGET,
    QUALITY_TARGET_PRESENT,
    VIOLATIONS,
)
from loomml.rllib.correction.gradient_channels import (
    OUTCOME_CHANNELS,
    _PROJECTION_TOLERANCE,
    project_outcome_channels,
)
from loomml.rllib.correction.connectors import WeightsSequenceError
from loomml.rllib.correction.curriculum import CurriculumBand, CurriculumCell, CurriculumStage
from loomml.rllib.correction.curriculum_callbacks import CorrectionCurriculumCallbacks
from loomml.rllib.correction.diagnostics import (
    DIAGNOSTIC_GROUP,
    CorrectionDiagnosticsCallbacks,
    diagnostic_group,
)
from loomml.rllib.correction.learner import (
    INITIAL_WEIGHTS_SEQ_NO,
    PPO_LOSS_WEIGHTING,
    PartialUpdateError,
    _encoder_channel,
    _outcome_losses,
    flatten_channels,
    minibatch_counts,
    minibatch_scale,
)
from loomml.rllib.correction.memory import LEARNER_MEMORY, LearnerMemoryError
from loomml.rllib.correction.outcome_targets import COUNT_CHANNELS, OUTCOME_TARGETS, OutcomeChannel
from loomml.rllib.correction.recipe import CorrectionTrainingRecipe


def require_refusal(call, expected):
    try:
        call()
    except ValueError as error:
        assert expected in str(error), error
    else:
        raise AssertionError(f"expected a refusal containing {expected!r}")


def check_projection():
    overuse, other, unrouted, quality = OUTCOME_CHANNELS
    main = {
        "parallel": torch.tensor([1.0, 0, 0], dtype=torch.float64),
        "collinear": torch.tensor([1.0, 1.0, 0]),
        "near_collinear": torch.tensor([1.0, 1.0, 0]),
        "skew": torch.tensor([1.0, 1.0, 1.0, 0]),
        "rounding": torch.tensor([1.0, 3.0]),
        "zero": torch.zeros(1),
    }
    raw = {
        overuse: {
            "parallel": torch.tensor([0.1, 1e-9, 0], dtype=torch.float64),
            "collinear": torch.tensor([0.125, 0.125, 0]),
            "near_collinear": torch.tensor([0.125, 0.125 + 2**-23, 0]),
            "skew": torch.tensor([0.125, 0.125 + 2**-23, 0.125, 0]),
            "rounding": torch.tensor([-1.0, -1.0]),
            "zero": torch.ones(1),
        },
        other: {
            "parallel": torch.tensor([-0.2, -1e-9, 0.01], dtype=torch.float64),
            "collinear": torch.tensor([-1.0, -1.0, 0.01]),
            "near_collinear": torch.tensor([-2.0, -(2.0 + 2**-20), 0.01]),
            "skew": torch.tensor([-2.0, -(2.0 + 2**-20), -2.0, 0.01]),
        },
        unrouted: {"parallel": torch.tensor([0.01, 0.01, -0.1], dtype=torch.float64)},
        quality: {"parallel": torch.ones(3, dtype=torch.float64)},
    }
    final, metrics = project_outcome_channels(main, raw)
    torch.testing.assert_close(final[overuse]["parallel"], raw[overuse]["parallel"],
                               atol=0, rtol=0)
    # Both near-parallel constraints bind. Keep the unconstrained component.
    torch.testing.assert_close(final[other]["parallel"],
                               torch.tensor([0.0, 0, 0.01], dtype=torch.float64),
                               atol=1e-15, rtol=0)
    for geometry in ("collinear", "near_collinear", "skew"):
        expected = torch.zeros_like(main[geometry])
        expected[-1] = 0.01
        torch.testing.assert_close(final[other][geometry], expected, atol=0, rtol=0)
    assert final[unrouted]["parallel"][2] == 0
    assert final[unrouted]["parallel"].norm() > 0
    assert final[quality]["parallel"].norm() > 0.009

    for index, (channel, budget) in enumerate(zip(OUTCOME_CHANNELS, (.15, .03, .02, .01))):
        capped = final[channel]
        assert sum(grad.double().square().sum() for grad in capped.values()) <= (
            budget**2 * sum(grad.double().square().sum() for grad in main.values())
        )
        for name, grad in capped.items():
            grad = grad.double()
            assert grad.norm() <= budget * main[name].double().norm()
            assert grad @ main[name].double() >= 0
            for higher in OUTCOME_CHANNELS[:index]:
                if name in final[higher]:
                    assert grad @ final[higher][name].double() >= 0
    assert final[overuse]["zero"].item() == 0
    # The projected tangent is nonzero, but the float32 cap rounds it
    # against [1, 3]. The cap must discard the entire tensor.
    assert final[overuse]["rounding"].count_nonzero() == 0
    assert metrics[overuse]["projected_tensors"] >= 1
    assert metrics[overuse]["projected_norm"] > metrics[overuse]["capped_norm"]


def check_projection_boundaries():
    overuse, other, unrouted, quality = OUTCOME_CHANNELS
    main = {
        "near_tangent": torch.tensor([1.0, 0.0, 0.0]),
        "zero_reference": torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
        "four_references": torch.eye(5)[0],
    }
    raw = {
        overuse: {
            "near_tangent": torch.tensor([0.0, 0.1, 0.0]),
            "zero_reference": torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float64),
            "four_references": torch.eye(5)[1] * 0.1,
        },
        other: {
            "near_tangent": torch.tensor([0.01, -1e-10, 0.01]),
            "zero_reference": torch.tensor([-0.01, 1e-18, 0.0], dtype=torch.float64),
            "four_references": torch.eye(5)[2] * 0.01,
        },
        unrouted: {"four_references": torch.eye(5)[3] * 0.01},
        quality: {"four_references": torch.tensor([-1.0, -1.0, -1.0, -1.0, 0.005])},
    }
    final, _ = project_outcome_channels(main, raw)
    expected = {
        (other, "near_tangent"): torch.tensor([0.01, 0.0, 0.01]),
        (other, "zero_reference"): torch.tensor([0.0, 1e-18, 0.0], dtype=torch.float64),
        (quality, "four_references"): torch.eye(5)[4] * 0.005,
    }
    for (channel, name), vector in expected.items():
        torch.testing.assert_close(final[channel][name], vector, atol=0, rtol=0)
    assert final[overuse]["zero_reference"].count_nonzero() == 0

    for _ in range(49):
        repeat, _ = project_outcome_channels(main, raw)
        for channel in OUTCOME_CHANNELS:
            for name, vector in final[channel].items():
                assert torch.equal(vector.view(torch.uint8), repeat[channel][name].view(torch.uint8))

    # Compare directions and caps in units of the fixture scale.
    for dtype, scales in (
        (torch.float32, (1e-37, 1.0, 1e37)),
        (torch.float64, (1e-200, 1.0, 1e200)),
    ):
        for scale in scales:
            scale = torch.tensor(scale, dtype=dtype)
            scaled_main = {"a": torch.tensor([1.0, 0.0], dtype=dtype) * scale}
            scaled_raw = {channel: {} for channel in OUTCOME_CHANNELS}
            scaled_raw[overuse]["a"] = torch.tensor([-1.0, 1.0], dtype=dtype) * scale
            scaled_raw[other]["a"] = torch.tensor([1.0, -1.0], dtype=dtype) * scale
            projected, metrics = project_outcome_channels(scaled_main, scaled_raw)
            for channel, expected in ((overuse, [0.0, 0.15]), (other, [0.03, 0.0])):
                vector = projected[channel]["a"] / scale
                torch.testing.assert_close(vector, torch.tensor(expected, dtype=dtype))
                assert vector.double().norm() <= torch.tensor(expected, dtype=torch.float64).norm()
                for name in ("raw_norm", "projected_norm", "capped_norm", "raw_main_cosine"):
                    assert metrics[channel][name].isfinite()

    # The cap is representable even when the raw-to-main ratio is not.
    main = {"a": torch.tensor([1e-200, 0.0], dtype=torch.float64)}
    raw = {channel: {} for channel in OUTCOME_CHANNELS}
    raw[overuse]["a"] = torch.tensor([-1e200, 1e200], dtype=torch.float64)
    final, _ = project_outcome_channels(main, raw)
    torch.testing.assert_close(
        final[overuse]["a"] / 1e-200, torch.tensor([0.0, 0.15], dtype=torch.float64)
    )


def check_projection_certification():
    overuse, other, _, _ = OUTCOME_CHANNELS
    main = {
        "main": torch.tensor([1e100, 1e-70, 0.0], dtype=torch.float64),
        "higher": torch.tensor([1e100, 0.0, 0.0, 0.0], dtype=torch.float64),
        "cancellation": torch.tensor([2.0**330, 2.0**330, 1e-70], dtype=torch.float64),
        "mixed_sign": torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64),
        "near_optimal": torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
    }
    raw = {channel: {} for channel in OUTCOME_CHANNELS}
    raw[overuse] = {
        "main": torch.tensor([0.0, -1e-70, 1e100], dtype=torch.float64),
        "higher": torch.tensor([0.0, 1e-70, 1e99, 0.0], dtype=torch.float64),
        "cancellation": torch.tensor([2.0**327, -2.0**327, -1e-70], dtype=torch.float64),
        "mixed_sign": torch.tensor([0.03, -0.02, 0.0], dtype=torch.float64),
        "near_optimal": torch.tensor([0.0, 0.1, 0.0], dtype=torch.float64),
    }
    raw[other] = {
        "higher": torch.tensor([0.0, -1e-70, 0.0, 1e99], dtype=torch.float64),
        "near_optimal": torch.tensor([-1.0, 1e-16, 1e-16], dtype=torch.float64),
    }
    final, _ = project_outcome_channels(main, raw)
    # Scaling by each vector's largest component used to hide the only
    # negative product, even though the unscaled product was representable.
    assert final[overuse]["main"].count_nonzero() == 0
    assert final[other]["higher"].count_nonzero() == 0
    assert final[overuse]["cancellation"].count_nonzero() == 0
    torch.testing.assert_close(final[overuse]["higher"], raw[overuse]["higher"], rtol=0, atol=0)
    torch.testing.assert_close(final[overuse]["mixed_sign"], raw[overuse]["mixed_sign"], rtol=0, atol=0)

    result = final[other]["near_optimal"]
    exact = torch.tensor([0.0, 1e-16, 1e-16], dtype=torch.float64)
    assert result @ main["near_optimal"] >= 0
    assert result @ final[overuse]["near_optimal"] >= 0
    assert (result - exact).norm() <= _PROJECTION_TOLERANCE * raw[other]["near_optimal"].norm()


def check_loss_values():
    present = torch.tensor([True, False, True])
    loss_mask = torch.tensor([True, True, False])
    predictions = {
        channel.value: torch.tensor([[0.5, 0.0], [1.0, -2.0], [float("nan"), 0.0]])
        for channel in COUNT_CHANNELS
    }
    targets = {
        channel.value: torch.tensor([[0.0, 1.0], [0.25, 0.0], [0.0, 0.0]])
        for channel in COUNT_CHANNELS
    }
    predictions["quality"] = torch.tensor([0.5, float("nan"), float("nan")])
    targets["quality"] = torch.tensor([0.75, float("nan"), 0.0])
    targets[QUALITY_TARGET_PRESENT] = present
    counts = minibatch_counts({Columns.LOSS_MASK: loss_mask, OUTCOME_TARGETS: targets}, None)
    scale = minibatch_scale(int(loss_mask.sum()), counts, 1)
    assert scale.active == set(OUTCOME_CHANNELS)
    losses = _outcome_losses(predictions, targets, loss_mask, scale)
    expected = 0.5**2 + 0.75**2 + torch.log(torch.tensor(2.0)) + torch.log1p(torch.exp(
        torch.tensor(-2.0)
    ))
    for channel in COUNT_CHANNELS:
        torch.testing.assert_close(losses[channel], expected / 2)
    torch.testing.assert_close(losses[OutcomeChannel.QUALITY], torch.tensor(0.25**2))


class _OutcomeFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(4, 3)
        self.heads = nn.ModuleDict({
            **{channel.value: nn.Linear(3, 2) for channel in COUNT_CHANNELS},
            OutcomeChannel.QUALITY.value: nn.Linear(3, 1),
        })

    def forward(self, rows):
        pooled = self.encoder(rows)
        leaf = pooled.detach().requires_grad_()
        predictions = {name: head(leaf) for name, head in self.heads.items()}
        predictions["quality"] = predictions["quality"].squeeze(-1)
        return pooled, leaf, predictions


def check_outcome_rank(rank, rendezvous):
    world_size = 2
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(31)
        fixture = _OutcomeFixture().double()
        reference = deepcopy(fixture)
        distributed = DistributedDataParallel(fixture)
        rows = torch.arange(28, dtype=torch.float64).reshape(7, 4) / 10
        counts = torch.arange(7, dtype=torch.float64) / 7
        pairs = torch.column_stack((counts, (counts == 0).double()))
        targets = {
            channel.value: pairs.roll(index, dims=0)
            for index, channel in enumerate(COUNT_CHANNELS)
        }
        targets["quality"] = counts
        targets[QUALITY_TARGET_PRESENT] = torch.tensor(
            [True, False, True, False, False, True, True]
        )
        # The ranks have three and two transitions. Only rank zero has
        # quality targets. Padded rows deliberately carry quality values.
        indices = torch.tensor(([0, 1, 2, 5], [3, 4, 5, 6])[rank])
        mask = torch.tensor(([True, True, True, False], [True, True, False, False])[rank])
        pooled, leaf, predictions = distributed(rows[indices])
        rank_targets = {name: target[indices] for name, target in targets.items()}
        # The learner's minibatch and accumulated sums, reduced as RLlib does.
        counts = minibatch_counts({Columns.LOSS_MASK: mask, OUTCOME_TARGETS: rank_targets}, None)
        torch.distributed.all_reduce(counts)
        scale = minibatch_scale(int(mask.sum()), counts, world_size)
        assert scale.active == set(OUTCOME_CHANNELS)
        losses = _outcome_losses(predictions, rank_targets, mask, scale)
        encoder = tuple(fixture.encoder.parameters())
        raw = {
            channel: _encoder_channel(pooled, leaf, loss, encoder)
            for channel, loss in losses.items()
        }
        for flat in flatten_channels(raw, scale.active, encoder):
            torch.distributed.all_reduce(flat)
            flat.div_(world_size)
        (sum(losses.values()) + pooled.sum() * 0).backward()

        oracle_pooled, oracle_leaf, oracle_predictions = reference(rows[:5])
        for channel in OUTCOME_CHANNELS:
            name = channel.value
            prediction = oracle_predictions[name]
            if channel is OutcomeChannel.QUALITY:
                expected = F.mse_loss(prediction[[0, 2]], targets[name][[0, 2]])
            else:
                expected = F.mse_loss(prediction[:, 0], targets[name][:5, 0])
                expected = expected + F.binary_cross_entropy_with_logits(
                    prediction[:, 1], targets[name][:5, 1]
                )
            seed, *head_grads = torch.autograd.grad(
                expected, (oracle_leaf, *reference.heads[name].parameters())
            )
            encoder_grads = torch.autograd.grad(
                oracle_pooled, tuple(reference.encoder.parameters()), seed, retain_graph=True
            )
            for parameter, gradient in zip(encoder, encoder_grads, strict=True):
                torch.testing.assert_close(raw[channel][parameter], gradient)
            for parameter, gradient in zip(fixture.heads[name].parameters(), head_grads, strict=True):
                torch.testing.assert_close(parameter.grad, gradient)
    finally:
        torch.distributed.destroy_process_group()


def recipe(fixture, directory):
    environment, _, binding, _ = prepare_corpus(directory, fixture)
    return CorrectionTrainingRecipe().seal_sampling(
        corpus_directory=directory, environment_config=environment, curriculum=binding
    )


def sample_episode(module, observation, rewards, quality, *, episode_index=None,
                   weights_seq_no=INITIAL_WEIGHTS_SEQ_NO):
    size = len(rewards)
    observations = []
    for t in range(size + 1):
        row = {key: column if key == "global" else column.view(RaggedArray)
               for key, column in observation.items()}
        if episode_index is not None:
            row["global"] = row["global"].copy()
            row["global"][:2] = episode_index, t
        observations.append(row)
    tensors = [
        {key: torch.from_numpy(column) for key, column in row.items()}
        for row in observations[:-1]
    ]
    with torch.no_grad():
        outputs = unbatch(convert_to_numpy(
            module.forward_exploration(_batch(tensors)), reduce_type=False
        ))
    actions = [row.pop(Columns.ACTIONS) for row in outputs]
    terminal = {
        VIOLATIONS: (0,) * 8 if quality is not None else (1, 2, 1, 0, 0, 0, 0, 0),
        QUALITY_TARGET: quality if quality is not None else 0.0,
        QUALITY_TARGET_PRESENT: quality is not None,
    }
    episode = SingleAgentEpisode(
        observations=observations,
        actions=actions,
        rewards=rewards,
        infos=[{}] * size + [terminal],
        extra_model_outputs={
            **{key: [row[key] for row in outputs] for key in outputs[0]},
            WEIGHTS_SEQ_NO: [weights_seq_no] * size,
        },
        len_lookback_buffer=0,
        observation_space=OBSERVATION_SPACE,
        action_space=ACTION_SPACE,
        terminated=True,
    ).to_numpy()
    band = CurriculumBand.LOW
    episode.custom_data[DIAGNOSTIC_GROUP] = diagnostic_group(
        CurriculumStage.FOUNDATION, CurriculumCell(2, native.RecipeKind.EMPTY, band, band),
        native.Handoff.FEASIBLE if quality is not None else native.Handoff.COMPLETE,
        quality is not None,
    )
    return episode


def check_recipe_and_update(config):
    legacy = CorrectionTrainingRecipe.from_state({
        **config.get_state(), "callbacks_class": [CorrectionCurriculumCallbacks],
    })
    assert CorrectionDiagnosticsCallbacks in legacy.callbacks_class
    legacy.validate()
    assert config.gamma == 1 and config.lambda_ == 0.97
    assert (config.clip_param, config.num_epochs, config.use_kl_loss) == (0.1, 6, True)
    assert (config.kl_coeff, config.kl_target, config.entropy_coeff) == (0.2, 0.005, 0)
    assert (config.vf_loss_coeff, config.vf_clip_param) == (3, 16)
    assert config.lr == [[0, 1e-7], [100_000, 3e-5]]
    assert config.grad_clip == 40 and config.grad_clip_by == "global_norm"
    assert (config.batch_mode, config.rollout_fragment_length) == ("complete_episodes", 64)
    assert (config.train_batch_size_per_learner, config.minibatch_size) == (8192, 4096)
    config.validate()
    CorrectionTrainingRecipe().update_from_dict(config.to_dict()).validate()
    require_refusal(config.copy().training(gamma=0.99).build_algo, "gamma = 1")
    require_refusal(config.copy().offline_data(input_=["offline"]).validate, "online sampler")
    for field in ("offline_objective", "demonstrations", "witness"):
        require_refusal(lambda: config.copy().update_from_dict({field: True}), field)
    override = config.copy().experimental(
        _torch_lr_scheduler_classes=[torch.optim.lr_scheduler.OneCycleLR]
    )
    require_refusal(override.build_algo, "RLlib learning-rate schedule")
    config.training(grad_clip=0.05, minibatch_size=5)

    mid = DEFAULT_MODULE_ID
    spaces = {mid: (OBSERVATION_SPACE, ACTION_SPACE)}
    require_refusal(lambda: override.build_learner(spaces=spaces), "RLlib learning-rate schedule")
    learner = config.build_learner(spaces=spaces)
    module = learner.module[mid].unwrapped()
    require_refusal(lambda: learner.update(batch={}), "sampled episodes")
    base, outcomes, compatibility = learner.get_optimizer(mid).param_groups
    assert set(outcomes["params"]) == set(module.outcomes.parameters())
    assert set(compatibility["params"]) == set(module.actor.core.hardware_compatibility.parameters())
    assert set(base["params"]) == set(module.parameters()) - set(outcomes["params"]) - set(
        compatibility["params"]
    )

    def check_rates(rate, groups):
        np.testing.assert_allclose([group["lr"] for group in groups],
                                   [rate, 10 * rate, 10 * rate], rtol=1e-7, atol=0)

    check_rates(1e-7, (base, outcomes, compatibility))
    memory, compute = actor_cases()
    episode = sample_episode(module, memory, [1.0, -0.5], 0.9)
    episode2 = sample_episode(module, compute, [0.0, 0.3, -0.2], None)
    weights = {name: param.detach().clone() for name, param in module.named_parameters()}
    learner.update(
        training_data=TrainingData(episodes=[episode, episode2]),
        timesteps={NUM_ENV_STEPS_SAMPLED_LIFETIME: 50_000},
    )
    check_rates(1.505e-5, (base, outcomes, compatibility))
    for prefix in ("actor.", "critic.", "outcomes.heads.overuse.", "outcomes.heads.other.",
                   "outcomes.heads.unrouted.", "outcomes.heads.quality."):
        assert any(name.startswith(prefix) and not torch.equal(param, weights[name])
                   for name, param in module.named_parameters()), prefix
    assert not learner._outcome_gradients

    quality = module.outcomes.heads["quality"]
    before = [param.detach().clone() for param in quality.parameters()]
    episode = sample_episode(module, compute, [0.0, 0.75], None)
    weighting = learner.config.learner_config_dict
    weight_ppo_loss = Mock(wraps=weighting[PPO_LOSS_WEIGHTING])
    with (
        patch.dict(weighting, {PPO_LOSS_WEIGHTING: weight_ppo_loss}),
        patch("loomml.rllib.correction.learner.project_outcome_channels",
              wraps=project_outcome_channels) as project,
    ):
        learner.update(episodes=[episode], timesteps={NUM_ENV_STEPS_SAMPLED_LIFETIME: 100_000})
    weight_ppo_loss.assert_called_once()
    project.assert_called_once()
    main, channels = project.call_args.args
    assert sum(grad.double().square().sum() for grad in main.values()).sqrt() <= config.grad_clip
    for channel in COUNT_CHANNELS:
        assert any(grad.count_nonzero() for grad in channels[channel].values())
    assert not channels[OutcomeChannel.QUALITY]
    check_rates(3e-5, (base, outcomes, compatibility))
    assert all(torch.equal(param, initial)
               for param, initial in zip(quality.parameters(), before, strict=True))

    # RLlib's low-KL halving runs first. A large coefficient still adapts normally.
    coeff = learner.curr_kl_coeffs_per_module[mid]
    np.testing.assert_allclose(coeff.item(), 0.2)
    coeff.fill_(0.8)
    learner._update_module_kl_coeff(module_id=mid, config=config, kl_loss=0.0)
    np.testing.assert_allclose(coeff.item(), 0.4)
    learner._update_module_kl_coeff(module_id=mid, config=config, kl_loss=0.02)
    np.testing.assert_allclose(coeff.item(), 0.6)
    np.testing.assert_allclose(
        learner.metrics.peek((mid, LEARNER_RESULTS_CURR_KL_COEFF_KEY)), 0.6
    )

    restored = config.build_learner(spaces=spaces)
    restored.set_state(learner.get_state())
    np.testing.assert_allclose(restored.curr_kl_coeffs_per_module[mid].item(), 0.6)
    check_rates(3e-5, restored.get_optimizer(mid).param_groups)


def _updated(learner, episodes, capacity):
    """Run one update and record what the learner computed and applied."""
    module = learner.module[DEFAULT_MODULE_ID].unwrapped()
    with (
        patch("loomml.rllib.correction.memory._device_capacity", return_value=capacity),
        patch.object(module, "forward_train", wraps=module.forward_train) as forward,
        patch.object(learner, "apply_gradients", wraps=learner.apply_gradients) as apply,
        patch("loomml.rllib.correction.learner.project_outcome_channels",
              wraps=project_outcome_channels) as project,
        patch.object(learner, "_update_module_kl_coeff",
                     wraps=learner._update_module_kl_coeff) as adapt_kl,
        patch.object(learner.metrics, "log_value", wraps=learner.metrics.log_value) as log,
    ):
        learner.update(episodes=deepcopy(episodes),
                       timesteps={NUM_ENV_STEPS_SAMPLED_LIFETIME: 50_000})
    names = {param: name for name, param in module.named_parameters()}
    project.assert_called_once()
    main, channels = project.call_args.args
    applied, = apply.call_args.args
    encoder = set(module.actor.core.encoder.parameters())
    return {
        "micro_batches": forward.call_count,
        "rows": [len(call.args[0][Columns.LOSS_MASK]) for call in forward.call_args_list],
        "main": {names[param]: grad for param, grad in main.items()},
        "channels": {
            channel: {names[param]: grad for param, grad in grads.items()}
            for channel, grads in channels.items()
        },
        # The projection certifies signs of dot products that can be exactly
        # zero, so a tangent channel's rounding decides its contribution.
        # Compare the projected encoder only through the projection inputs.
        "applied": {
            names[learner._params[ref]]: grad for ref, grad in applied.items()
            if learner._params[ref] not in encoder
        },
        # The minibatch KL that RLlib's coefficient adaptation reads.
        "kl": adapt_kl.call_args.kwargs["kl_loss"],
        "explained_variance": [
            arguments["value"] for arguments in (
                {**dict(zip(("key", "value"), call.args)), **call.kwargs}
                for call in log.call_args_list
            )
            if arguments["key"] == (DEFAULT_MODULE_ID, LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY)
        ],
    }


def check_accumulation_equivalence(config):
    """Size-aware micro-batches accumulate to the undivided minibatch update."""
    mid = DEFAULT_MODULE_ID
    spaces = {mid: (OBSERVATION_SPACE, ACTION_SPACE)}
    memory, compute = actor_cases()
    reference = config.build_learner(spaces=spaces)
    module = reference.module[mid].unwrapped()
    with torch.no_grad():
        # Zero readouts would make every outcome channel's encoder gradient zero.
        for head in module.outcomes.heads.values():
            weight = head[-1].weight
            weight.copy_(torch.linspace(-0.1, 0.1, weight.numel()).reshape_as(weight))
    episodes = [
        sample_episode(module, compute, [0.2, -0.6, 1.5], None, episode_index=0),
        sample_episode(module, memory, [0.8, -0.2], 0.75, episode_index=1),
        sample_episode(module, compute, [0.1, 0.4], 0.5, episode_index=2),
    ]
    rows = sum(len(episode) for episode in episodes)
    with torch.no_grad():
        # Move the policy off the behavior logits so the KL term is nonzero.
        for param in module.actor.parameters():
            param.add_(torch.randn_like(param) * 0.05)
    # One minibatch holds every row, so both runs take the same single step.
    config = config.copy(copy_frozen=False).training(minibatch_size=rows)
    reference = config.build_learner(spaces=spaces)
    reference.module[mid].unwrapped().load_state_dict(module.state_dict())
    accumulated = config.build_learner(spaces=spaces)
    # Fresh learners share a weights sequence number, at which RLlib keeps the
    # module, so recorded episodes still name the weights that acted them.
    initial = deepcopy(accumulated.module[mid].unwrapped().state_dict())
    assert any(not torch.equal(weight, initial[name]) for name, weight in module.state_dict().items())
    accumulated.set_state(reference.get_state())
    # RLlib forces a module without a sequence number, as `set_weights` sends
    # it, and adopts a lower number. Either would let episodes recorded with
    # one set of weights train another, so the learner refuses both.
    weights = reference.get_state()[COMPONENT_RL_MODULE]
    for state in (
        {COMPONENT_RL_MODULE: weights},
        {COMPONENT_RL_MODULE: weights, WEIGHTS_SEQ_NO: INITIAL_WEIGHTS_SEQ_NO + 1},
    ):
        if WEIGHTS_SEQ_NO in state:
            accumulated._weights_seq_no = INITIAL_WEIGHTS_SEQ_NO + 2
        try:
            accumulated.set_state(state)
        except WeightsSequenceError:
            pass
        else:
            raise AssertionError(f"the learner accepted a module at {state.get(WEIGHTS_SEQ_NO)}")
    accumulated._weights_seq_no = INITIAL_WEIGHTS_SEQ_NO
    for name, weight in accumulated.module[mid].unwrapped().state_dict().items():
        assert torch.equal(weight, initial[name]), name
    accumulated.module[mid].unwrapped().load_state_dict(module.state_dict())

    whole = _updated(reference, episodes, None)
    # A device that plans for about one and a half of the larger rows beside
    # the update's gradients and moments. The small rows share micro-batches
    # and each large row runs alone.
    large = LEARNER_MEMORY.row.row_bytes(len(compute["node_kind"]), len(compute["arc_source"]))
    capacity = 1.5 * large + persistent_update_bytes(accumulated)
    split = _updated(accumulated, episodes, (capacity / LEARNER_MEMORY.planned_fraction, 0))
    assert whole["micro_batches"] == 1 and whole["rows"] == [rows]
    assert split["micro_batches"] > 2 and sum(split["rows"]) == rows
    assert max(split["rows"]) > 1

    def close(actual, expected):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)

    close(split["main"], whole["main"])
    assert split["channels"].keys() == whole["channels"].keys() == set(OUTCOME_CHANNELS)
    for channel in OUTCOME_CHANNELS:
        assert any(grad.count_nonzero() for grad in whole["channels"][channel].values()), channel
        close(split["channels"][channel], whole["channels"][channel])
    close(split["applied"], whole["applied"])
    assert any(name.startswith("outcomes.") for name in whole["applied"])
    assert whole["kl"] > 0
    close(torch.as_tensor(split["kl"]), torch.as_tensor(whole["kl"]))
    # Explained variance is not a row mean. Rows that run alone still give the
    # minibatch's value, which matches RLlib's direct computation.
    assert 1 in split["rows"]
    (whole_variance,), (split_variance,) = whole["explained_variance"], split["explained_variance"]
    assert torch.isfinite(whole_variance)
    close(split_variance, whole_variance)



def _update_parameters(learner):
    return [
        param for optimizer in learner._named_optimizers.values()
        for group in optimizer.param_groups for param in group["params"] if param.requires_grad
    ]


def persistent_update_bytes(learner):
    """Each trainable parameter's gradient and two Adam moments."""
    return 3 * sum(param.numel() * param.element_size() for param in _update_parameters(learner))


def allocated_update_bytes(learner):
    """The gradients and Adam moments that the learner holds now."""
    held = sum(
        param.grad.numel() * param.grad.element_size()
        for param in _update_parameters(learner) if param.grad is not None
    )
    for optimizer in learner._named_optimizers.values():
        for state in optimizer.state.values():
            held += sum(
                state[moment].numel() * state[moment].element_size()
                for moment in ("exp_avg", "exp_avg_sq") if moment in state
            )
    return held


def check_refusal_before_any_step(config):
    """A row that fits a training pass only beside the update's gradients and
    optimizer state as they stand before its first step refuses the whole
    batch before that step."""
    mid = DEFAULT_MODULE_ID
    memory, compute = actor_cases()
    learner = config.build_learner(spaces={mid: (OBSERVATION_SPACE, ACTION_SPACE)})
    module = learner.module[mid].unwrapped()
    # The first minibatch holds the small rows, the second the large ones.
    episodes = [
        sample_episode(module, memory, [0.8, -0.2], 0.75, episode_index=0),
        sample_episode(module, compute, [0.1, 0.4], 0.5, episode_index=1),
    ]
    large = LEARNER_MEMORY.row.row_bytes(len(compute["node_kind"]), len(compute["arc_source"]))
    persistent = persistent_update_bytes(learner)
    assert allocated_update_bytes(learner) == 0
    # The large row fits beside what a fresh learner holds, but not beside
    # the gradients and moments its update allocates.
    total = (large + persistent / 2) / LEARNER_MEMORY.device_fraction
    before = deepcopy(module.state_dict())
    assert learner._weights_seq_no == INITIAL_WEIGHTS_SEQ_NO
    with patch("loomml.rllib.correction.memory._device_capacity",
               side_effect=lambda device: (total, allocated_update_bytes(learner))):
        try:
            learner.update(episodes=deepcopy(episodes), minibatch_size=2, num_epochs=2,
                           timesteps={NUM_ENV_STEPS_SAMPLED_LIFETIME: 50_000})
        except LearnerMemoryError as error:
            assert "a training pass over a row" in str(error), error
        else:
            raise AssertionError("the learner memory budget did not refuse the batch")
    for name, value in module.state_dict().items():
        assert torch.equal(value, before[name]), name
    assert allocated_update_bytes(learner) == 0
    assert learner._weights_seq_no == INITIAL_WEIGHTS_SEQ_NO


def check_partial_update_is_terminal(config):
    """An update that fails after an optimizer step leaves the learner unusable."""
    mid = DEFAULT_MODULE_ID
    memory, compute = actor_cases()
    learner = config.build_learner(spaces={mid: (OBSERVATION_SPACE, ACTION_SPACE)})
    module = learner.module[mid].unwrapped()
    episodes = [
        sample_episode(module, memory, [0.8, -0.2], 0.75, episode_index=0),
        sample_episode(module, compute, [0.1, 0.4], 0.5, episode_index=1),
    ]
    timesteps = {NUM_ENV_STEPS_SAMPLED_LIFETIME: 50_000}
    learner.update(episodes=deepcopy(episodes), minibatch_size=2, num_epochs=1,
                   timesteps=timesteps)
    # Each step's gradients are released before the next forward pass.
    assert all(param.grad is None for param in module.parameters())
    upstream = learner.compute_loss_for_module
    calls = []

    def fail_second(**kwargs):
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError("injected after the first step")
        return upstream(**kwargs)

    with patch.object(learner, "compute_loss_for_module", side_effect=fail_second):
        try:
            learner.update(episodes=deepcopy(episodes), minibatch_size=2, num_epochs=1,
                           timesteps=timesteps)
        except RuntimeError as error:
            assert "injected after the first step" in str(error), error
        else:
            raise AssertionError("the injected failure did not end the update")
    # Neither a later update nor a checkpoint can start from the partial update.
    for attempt in (
        lambda: learner.update(episodes=deepcopy(episodes), minibatch_size=2, num_epochs=1,
                               timesteps=timesteps),
        lambda: learner.update(episodes=deepcopy(episodes), minibatch_size=2, num_epochs=1,
                               timesteps=timesteps),
        learner.get_state,
    ):
        try:
            attempt()
        except PartialUpdateError as error:
            assert "injected after the first step" in str(error), error
        else:
            raise AssertionError("the learner used its state after a partial update")

if __name__ == "__main__":
    fixture, scratch = map(Path, sys.argv[2:])
    torch.manual_seed(30)
    check_projection()
    check_projection_boundaries()
    check_projection_certification()
    check_loss_values()
    config = recipe(fixture, scratch / "unit-corpus")
    check_recipe_and_update(config)
    check_accumulation_equivalence(config)
    check_refusal_before_any_step(config)
    check_partial_update_is_terminal(config)
    torch.multiprocessing.spawn(
        check_outcome_rank, args=((scratch / "gloo").absolute().as_uri(),), nprocs=2
    )
