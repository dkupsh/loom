"""RLlib PPO with separate correction outcome gradients."""

import numpy as np
import torch
import tree
from ray.rllib.algorithms.ppo.ppo import LEARNER_RESULTS_CURR_KL_COEFF_KEY
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.core import DEFAULT_AGENT_ID, DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.policy.sample_batch import MultiAgentBatch, SampleBatch
from ray.rllib.utils.metrics import NUM_AGENT_STEPS_TRAINED, NUM_AGENT_STEPS_TRAINED_LIFETIME
from torch.nn import functional as F

from loomml.env.correction import QUALITY_TARGET_PRESENT

from .diagnostics import GRADIENT_ROWS, log_memory
from .gradient_channels import OUTCOME_CHANNELS, project_outcome_channels
from .learner_diagnostics import log_learner_rows
from .outcome_targets import COUNT_CHANNELS, OUTCOME_TARGETS, OutcomeChannel
from .sampling import require_sampling_source


_FAST_LEARNING_RATE_MULTIPLIER = 10
_KL_COEFFICIENT_FLOOR = 0.2
_QUALITY = OutcomeChannel.QUALITY
PPO_LOSS_WEIGHTING = "correction_ppo_loss_weighting"


def validate_training_inputs(config):
    if config.gamma != 1:
        raise ValueError("correction training requires gamma = 1")
    if config._torch_lr_scheduler_classes is not None:
        raise ValueError("correction training requires the RLlib learning-rate schedule")
    if (
        config.input_ != "sampler"
        or config.input_config
        or config.off_policy_estimation_methods
    ):
        raise ValueError("correction training requires online sampler input")


def _outcome_losses(predictions, targets, loss_mask, world_size):
    eligible = dict.fromkeys(COUNT_CHANNELS, loss_mask)
    eligible[_QUALITY] = loss_mask & targets[QUALITY_TARGET_PRESENT]
    counts = torch.stack([eligible[channel].sum() for channel in OUTCOME_CHANNELS])
    if world_size > 1:
        torch.distributed.all_reduce(counts)

    loss_sums = {}
    for channel in COUNT_CHANNELS:
        mask = eligible[channel]
        count, zero_logit = predictions[channel.value][mask].unbind(-1)
        count_target, zero_target = targets[channel.value][mask].unbind(-1)
        loss_sums[channel] = F.mse_loss(count, count_target, reduction="sum")
        loss_sums[channel] += F.binary_cross_entropy_with_logits(
            zero_logit, zero_target, reduction="sum"
        )
    quality_mask = eligible[_QUALITY]
    loss_sums[_QUALITY] = F.mse_loss(
        predictions[_QUALITY.value][quality_mask],
        targets[_QUALITY.value][quality_mask],
        reduction="sum",
    )
    # DDP averages parameter gradients with equal rank weight. Undo that
    # division and take the mean over the eligible rows for each head.
    losses = {
        channel: loss_sums[channel] * world_size / count
        for channel, count in zip(OUTCOME_CHANNELS, counts.clamp_min(1).unbind(), strict=True)
    }
    active = {
        channel
        for channel, count in zip(OUTCOME_CHANNELS, counts.tolist(), strict=True)
        if count
    }
    return losses, active


def _encoder_channel(pooled, leaf, loss, parameters, world_size):
    seed, = torch.autograd.grad(loss, leaf, retain_graph=True)
    gradients = torch.autograd.grad(
        pooled, parameters, grad_outputs=seed, retain_graph=True, allow_unused=True
    )
    if world_size > 1:
        # autograd.grad does not run the DDP reducer. Every rank must project
        # the same raw channels against the DDP-reduced PPO gradient.
        sizes = [parameter.numel() for parameter in parameters]
        flat = torch.cat([
            gradient.reshape(-1) if gradient is not None else parameter.new_zeros(size)
            for parameter, gradient, size in zip(parameters, gradients, sizes, strict=True)
        ])
        torch.distributed.all_reduce(flat)
        flat.div_(world_size)
        gradients = [
            values.view_as(parameter)
            for parameter, values in zip(parameters, flat.split(sizes), strict=True)
        ]
    return {
        parameter: gradient
        for parameter, gradient in zip(parameters, gradients, strict=True)
        if gradient is not None
    }


class CorrectionPPOTorchLearner(PPOTorchLearner):
    """Use PPO for the main channel and project outcome encoder VJPs after clipping."""

    def __init__(self, *, config, **kwargs):
        require_sampling_source(config)
        super().__init__(config=config, **kwargs)
        self._outcome_gradients = {}

    def build(self):
        validate_training_inputs(self.config)
        super().build()
        # A checkpoint before the first update still carries the controls
        # that the first PPO loss will read.
        for module_id in self.module.keys():
            self.curr_kl_coeffs_per_module[module_id]
            self.entropy_coeff_schedulers_per_module[module_id]

    def _get_optimizer_state(self):
        # Keep the dtype and shape of every buffer, including Adam's scalar step tensor.
        def copy_buffer(value):
            return value.detach().cpu().numpy().copy() if isinstance(value, torch.Tensor) else value

        return {
            name: {
                "module_id": self._optimizer_name_to_module[name],
                "state": tree.map_structure(copy_buffer, optimizer.state_dict()),
            }
            for name, optimizer in self._named_optimizers.items()
        }

    def update(
        self,
        batch=None,
        *,
        episodes=None,
        episodes_refs=None,
        training_data=None,
        timesteps=None,
        num_total_minibatches=0,
        num_epochs=1,
        minibatch_size=None,
        shuffle_batch_per_epoch=False,
        return_state=False,
        _no_metrics_reduce=False,
    ):
        if training_data is None:
            has_episodes = episodes is not None or episodes_refs is not None
        else:
            has_episodes = (
                training_data.episodes is not None or training_data.episodes_refs is not None
            )
        if batch is not None or not has_episodes:
            raise ValueError("correction learner updates require sampled episodes")
        device = self._device
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        result = super().update(
            episodes=episodes,
            episodes_refs=episodes_refs,
            training_data=training_data,
            timesteps=timesteps,
            num_total_minibatches=num_total_minibatches,
            num_epochs=num_epochs,
            minibatch_size=minibatch_size,
            shuffle_batch_per_epoch=shuffle_batch_per_epoch,
            return_state=return_state,
            _no_metrics_reduce=True,
        )
        log_memory(
            self.metrics, key=DEFAULT_MODULE_ID,
            gpu_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        )
        return result if _no_metrics_reduce else self.metrics.reduce()

    def configure_optimizers_for_module(self, module_id, config=None):
        validate_training_inputs(config)
        module = self.module[module_id].unwrapped()
        outcome_params = list(module.outcomes.parameters())
        compatibility_params = list(module.actor.core.hardware_compatibility.parameters())
        fast_params = set(outcome_params + compatibility_params)
        base_params = [param for param in self.get_parameters(module) if param not in fast_params]
        optimizer = torch.optim.Adam([
            {"params": base_params, "lr_multiplier": 1},
            {"params": outcome_params, "lr_multiplier": _FAST_LEARNING_RATE_MULTIPLIER},
            {"params": compatibility_params, "lr_multiplier": _FAST_LEARNING_RATE_MULTIPLIER},
        ])
        self.register_optimizer(
            module_id=module_id,
            optimizer=optimizer,
            params=base_params + outcome_params + compatibility_params,
            lr_or_lr_schedule=config.lr,
        )

    @staticmethod
    def _set_optimizer_lr(optimizer, lr):
        # RLlib calls this both on registration and after each schedule update.
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_multiplier"]

    def _update_module_kl_coeff(self, *, module_id, config, kl_loss):
        super()._update_module_kl_coeff(module_id=module_id, config=config, kl_loss=kl_loss)
        coefficient = self.curr_kl_coeffs_per_module[module_id]
        coefficient.clamp_(min=_KL_COEFFICIENT_FLOOR)
        self.metrics.log_value(
            (module_id, LEARNER_RESULTS_CURR_KL_COEFF_KEY), coefficient.item(), window=1
        )

    def compute_loss_for_module(self, *, module_id, config, batch, fwd_out):
        weight_ppo_loss = config.learner_config_dict[PPO_LOSS_WEIGHTING]
        # The PPO weighting can supply a temporary mask to RLlib. Outcome
        # losses always use the original transition mask.
        main_loss = weight_ppo_loss(
            self, super().compute_loss_for_module,
            module_id=module_id, config=config, batch=batch, fwd_out=fwd_out,
        )
        module = self.module[module_id].unwrapped()
        pooled = fwd_out[Columns.EMBEDDINGS]
        leaf, predictions = module.outcomes(pooled)
        log_learner_rows(self.metrics, module_id, module, config, batch, fwd_out, predictions)
        world_size = torch.distributed.get_world_size() if self.distributed else 1
        losses, active = _outcome_losses(
            predictions, batch[OUTCOME_TARGETS], batch[Columns.LOSS_MASK], world_size
        )
        encoder = tuple(
            param for param in module.actor.core.encoder.parameters() if param.requires_grad
        )
        encoder_channels = {
            channel: _encoder_channel(pooled, leaf, losses[channel], encoder, world_size)
            if encoder and channel in active else {}
            for channel in OUTCOME_CHANNELS
        }
        self._outcome_gradients[module_id] = (encoder_channels, active)
        # The detached leaf keeps this backward confined to PPO and to each
        # head's own loss. DDP reduces those parameter gradients normally.
        return main_loss + sum(losses.values())

    def postprocess_gradients_for_module(self, *, module_id, config, module_gradients_dict):
        module = self.module[module_id].unwrapped()
        raw, active = self._outcome_gradients.pop(module_id, (None, OUTCOME_CHANNELS))
        head_params = set(module.outcomes.parameters())
        head_grads = {
            param: grad for param, grad in module_gradients_dict.items() if param in head_params
        }
        for channel in OUTCOME_CHANNELS:
            if channel in active:
                continue
            for param in module.outcomes.heads[channel.value].parameters():
                head_grads.pop(param, None)
                param.grad = None

        clipped = super().postprocess_gradients_for_module(
            module_id=module_id,
            config=config,
            module_gradients_dict={
                param: grad for param, grad in module_gradients_dict.items()
                if param not in head_params
            },
        )
        if raw is not None:
            main = {
                param: clipped[param] for param in module.actor.core.encoder.parameters()
                if param in clipped and clipped[param] is not None
            }
            contributions, diagnostics = project_outcome_channels(main, raw)
            for channel, final in contributions.items():
                for param, gradient in final.items():
                    clipped[param] = clipped[param] + gradient
                if not self.distributed or torch.distributed.get_rank() == 0:
                    self.metrics.log_value(
                        (module_id, GRADIENT_ROWS),
                        (channel.value, {
                            name: float(value)
                            for name, value in diagnostics[channel].items()
                        }),
                        reduce="item_series",
                    )
        return {**clipped, **head_grads}

    @staticmethod
    def _trained_metric_batch(batch):
        # RLlib reads the batch sizes here. Count real rows without copying
        # or slicing the ragged graph data.
        sizes = {
            mid: data[Columns.LOSS_MASK].count_nonzero().item()
            for mid, data in batch.policy_batches.items()
        }
        return MultiAgentBatch(
            {
                mid: SampleBatch({Columns.LOSS_MASK: np.ones(size, dtype=bool)})
                for mid, size in sizes.items()
            },
            env_steps=sum(sizes.values()),
        )

    def _log_metrics(self, batch):
        trained = self._trained_metric_batch(batch)
        if trained.env_steps():
            super()._log_metrics(trained)

    def _log_steps_trained_metrics(self, batch):
        trained = self._trained_metric_batch(batch)
        super()._log_steps_trained_metrics(trained)
        for key, reduce in (
            (NUM_AGENT_STEPS_TRAINED, "sum"),
            (NUM_AGENT_STEPS_TRAINED_LIFETIME, "lifetime_sum"),
        ):
            self.metrics.log_value((key, DEFAULT_AGENT_ID), trained.env_steps(), reduce=reduce)
