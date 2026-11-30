"""Online PPO settings for the correction training contract."""

from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.tune.result import TRIAL_INFO

from .learner import (
    _KL_COEFFICIENT_FLOOR,
    CorrectionPPOTorchLearner,
    validate_training_inputs,
)
from .module import CorrectionRLModule
from .outcome_targets import (
    OUTCOME_PRIORS,
    AddCorrectionOutcomeTargets,
    outcome_priors_from_manifest,
)


class CorrectionTrainingRecipe(PPOConfig):
    """RLlib config for online correction PPO."""

    def __init__(self, algo_class=None):
        super().__init__(algo_class=algo_class)
        self.training(
            gamma=1,
            lambda_=0.97,
            clip_param=0.1,
            num_epochs=6,
            use_kl_loss=True,
            kl_coeff=_KL_COEFFICIENT_FLOOR,
            kl_target=0.005,
            entropy_coeff=0,
            vf_loss_coeff=3,
            vf_clip_param=16,
            lr=[[0, 1e-7], [100_000, 3e-5]],
            grad_clip=40,
            grad_clip_by="global_norm",
            train_batch_size_per_learner=8192,
            minibatch_size=4096,
        )
        self.env_runners(batch_mode="complete_episodes", rollout_fragment_length=64)
        self.learners(learner_connector=AddCorrectionOutcomeTargets)
        self.rl_module(rl_module_spec=RLModuleSpec(module_class=CorrectionRLModule))

    def with_train_manifest(self, manifest):
        """Install the outcome priors for the admitted Train roots."""
        return self.rl_module(model_config={OUTCOME_PRIORS: outcome_priors_from_manifest(manifest)})

    def get_default_learner_class(self):
        return CorrectionPPOTorchLearner

    def update_from_dict(self, config_dict):
        # PPOConfig accepts arbitrary new attributes from a dict by default.
        # Keep this recipe restricted to the declared RLlib configuration.
        for key in config_dict.keys() - {TRIAL_INFO, "multiagent"}:
            if not hasattr(self, self._translate_special_keys(key, warn_deprecated=False)):
                raise ValueError(f"unknown correction training setting {key!r}")
        return super().update_from_dict(config_dict)

    def validate(self):
        validate_training_inputs(self)
        if not issubclass(self.learner_class, CorrectionPPOTorchLearner):
            raise ValueError("correction training requires the correction PPO learner")
        super().validate()
