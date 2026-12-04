"""Public recipe for sealed online correction PPO."""

from .learner import _KL_COEFFICIENT_FLOOR
from .runner import CorrectionPPOConfig as CorrectionTrainingRecipe


_RECIPE_FIELDS = (
    "gamma", "lambda_", "clip_param", "num_epochs", "use_gae", "use_critic",
    "use_kl_loss", "kl_coeff", "kl_target",
    "entropy_coeff", "vf_loss_coeff", "vf_clip_param", "lr", "grad_clip", "grad_clip_by",
    "batch_mode", "rollout_fragment_length", "sample_timeout_s",
    "continuous_sampling",
    "train_batch_size_per_learner", "minibatch_size",
    "shuffle_batch_per_epoch",
)


def training_recipe_values(config):
    return {
        "schema": "loom.ml.correction_training 1.0",
        **{key: getattr(config, key) for key in _RECIPE_FIELDS},
        "sampling_forward": config.sampling_forward.value,
        "kl_coefficient_floor": _KL_COEFFICIENT_FLOOR,
    }
