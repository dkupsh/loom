"""Check the correction recipe, gradient projection, and a CPU PPO update."""

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(sys.argv[1]).resolve(strict=True)))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from ray.rllib.algorithms.ppo.ppo import LEARNER_RESULTS_CURR_KL_COEFF_KEY
from ray.rllib.core import DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.training_data import TrainingData
from ray.rllib.env.single_agent_episode import SingleAgentEpisode
from ray.rllib.utils.metrics import NUM_ENV_STEPS_SAMPLED_LIFETIME
from ray.rllib.utils.numpy import convert_to_numpy
from ray.rllib.utils.spaces.ragged import RaggedArray
from ray.rllib.utils.spaces.space_utils import unbatch

from correction_actor_joint import _batch, actor_cases, correction_manifest
from loomml._core import correction as native
from loomml.env.correction import (
    ACTION_SPACE,
    OBSERVATION_SPACE,
    QUALITY_TARGET,
    QUALITY_TARGET_PRESENT,
    VIOLATIONS,
)
from loomml.rllib.correction.gradient_channels import OUTCOME_CHANNELS, project_outcome_channels
from loomml.rllib.correction.learner import _outcome_loss_sums
from loomml.rllib.correction.outcome_targets import COUNT_CHANNELS, OutcomeChannel
from loomml.rllib.correction.recipe import CorrectionTrainingRecipe
from loomml.train.corpus import Split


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
        "rounding": torch.tensor([1.0, 3.0]),
        "zero": torch.zeros(1),
    }
    raw = {
        overuse: {
            "parallel": torch.tensor([0.1, 1e-9, 0], dtype=torch.float64),
            "rounding": torch.tensor([-1.0, -1.0]),
            "zero": torch.ones(1),
        },
        other: {"parallel": torch.tensor([-0.2, -1e-9, 0.01], dtype=torch.float64)},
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
    losses = _outcome_loss_sums(predictions, targets, loss_mask, loss_mask & present)
    expected = 0.5**2 + 0.75**2 + torch.log(torch.tensor(2.0)) + torch.log1p(torch.exp(
        torch.tensor(-2.0)
    ))
    for channel in COUNT_CHANNELS:
        torch.testing.assert_close(losses[channel], expected)
    torch.testing.assert_close(losses[OutcomeChannel.QUALITY], torch.tensor(0.25**2))


def recipe():
    keys = native.mapping_violation_keys()
    manifest = correction_manifest(Split.TRAIN, [{
        "anchor_count": 1,
        "start_violation_counts": {key: int(key == "CapacityOveruse") for key in keys},
    }])
    return CorrectionTrainingRecipe().with_train_manifest(manifest)


def sample_episode(module, observation, rewards, quality):
    tensors = {key: torch.from_numpy(column) for key, column in observation.items()}
    with torch.no_grad():
        outputs, = unbatch(convert_to_numpy(
            module.forward_exploration(_batch([tensors])), reduce_type=False
        ))
    action = outputs.pop(Columns.ACTIONS)
    terminal = {
        VIOLATIONS: (0,) * 8 if quality is not None else (1, 2, 1, 0, 0, 0, 0, 0),
        QUALITY_TARGET: quality if quality is not None else 0.0,
        QUALITY_TARGET_PRESENT: quality is not None,
    }
    size = len(rewards)
    observation = {
        key: column if key == "global" else column.view(RaggedArray)
        for key, column in observation.items()
    }
    return SingleAgentEpisode(
        observations=[observation] * (size + 1),
        actions=[action] * size,
        rewards=rewards,
        infos=[{}] * size + [terminal],
        extra_model_outputs={key: [value] * size for key, value in outputs.items()},
        len_lookback_buffer=0,
        observation_space=OBSERVATION_SPACE,
        action_space=ACTION_SPACE,
        terminated=True,
    ).to_numpy()


def check_recipe_and_update():
    config = recipe()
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
    config.training(grad_clip=0.05)

    mid = DEFAULT_MODULE_ID
    spaces = {mid: (OBSERVATION_SPACE, ACTION_SPACE)}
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
    with patch("loomml.rllib.correction.learner.project_outcome_channels",
               wraps=project_outcome_channels) as project:
        learner.update(episodes=[episode], timesteps={NUM_ENV_STEPS_SAMPLED_LIFETIME: 100_000})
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


if __name__ == "__main__":
    torch.manual_seed(30)
    check_projection()
    check_loss_values()
    check_recipe_and_update()
