"""RLlib PPO with separate correction outcome gradients."""

from typing import NamedTuple

import numpy as np
import ray
import torch
import tree
from ray.rllib.algorithms.algorithm_config import TorchCompileWhatToCompile
from ray.rllib.algorithms.ppo.ppo import (
    LEARNER_RESULTS_CURR_KL_COEFF_KEY,
    LEARNER_RESULTS_KL_KEY,
)
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.core import COMPONENT_OPTIMIZER, DEFAULT_AGENT_ID, DEFAULT_MODULE_ID
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.training_data import TrainingData
from ray.rllib.policy.sample_batch import MultiAgentBatch, SampleBatch
from ray.rllib.utils.metrics import NUM_AGENT_STEPS_TRAINED, NUM_AGENT_STEPS_TRAINED_LIFETIME
from torch.nn import functional as F

from loomml.env.correction import CLOCK, QUALITY_TARGET_PRESENT

from .acting import (
    ACTING_GROUP,
    LearnerStateExclusion,
    SamplingForward,
    observation_tensors,
    runners_per_learner,
)
from .connectors import (
    CorrectionTrainingInputError,
    PadPPOEpoch,
    configured_minibatch_size,
    refuse_module_change,
    require_no_policies_to_train,
    without_policies_to_train,
)
from .diagnostics import GRADIENT_ROWS, log_memory
from .gradient_channels import OUTCOME_CHANNELS, project_outcome_channels
from .learner_diagnostics import log_learner_rows
from .memory import (
    LEARNER_MEMORY,
    LearnerMemoryError,
    NODE_COLUMN,
    configure_learner_allocator,
    graph_size,
    select_rows,
)
from .module import act
from .outcome_targets import COUNT_CHANNELS, OUTCOME_TARGETS, OutcomeChannel
from .sampling import require_sampling_source
from .training_compile import learner_compiles, training_settings
from .training_state import (
    CorrectionCheckpointError,
    learner_weights_digest,
    optimizer_state_digest,
)


_FAST_LEARNING_RATE_MULTIPLIER = 10
_KL_COEFFICIENT_FLOOR = 0.2
_QUALITY = OutcomeChannel.QUALITY
PPO_LOSS_WEIGHTING = "correction_ppo_loss_weighting"
# The learner state field in which RLlib saves policies_to_train.
_POLICIES_TO_TRAIN_STATE = "should_module_be_updated"


class PartialUpdateError(RuntimeError):
    """An earlier update failed after an optimizer step, so the learner holds a partial update."""


def validate_training_inputs(config):
    require_no_policies_to_train(config.policies_to_train)
    # The single module's config is the top-level config.
    if config.algorithm_config_overrides_per_module:
        raise CorrectionTrainingInputError(
            "correction training configures its single module by the top-level config "
            "and does not support algorithm_config_overrides_per_module"
        )
    if config.gamma != 1:
        raise CorrectionTrainingInputError("correction training requires gamma = 1")
    if config._torch_lr_scheduler_classes is not None:
        raise CorrectionTrainingInputError(
            "correction training requires the RLlib learning-rate schedule"
        )
    if (
        config.input_ != "sampler"
        or config.input_config
        or config.off_policy_estimation_methods
    ):
        raise CorrectionTrainingInputError("correction training requires online sampler input")
    compiles = learner_compiles(config)
    if config.torch_compile_worker or (
        compiles
        and config.torch_compile_learner_what_to_compile != TorchCompileWhatToCompile.FORWARD_TRAIN
    ):
        raise ValueError("correction training compiles only the learner's training forward")
    if compiles and config.torch_compile_learner_dynamo_backend != "inductor":
        raise ValueError("correction training compiles its training forward with Inductor")
    if compiles and config.torch_compile_learner_dynamo_mode is not None:
        raise ValueError(
            "correction training compiles its training forward in Inductor's default mode"
        )
    if type(config.minibatch_size) is not int or config.minibatch_size < 1:
        raise CorrectionTrainingInputError(
            "correction training requires a positive minibatch size: its passes, "
            "padding, and host memory are planned per minibatch"
        )


class MinibatchScale(NamedTuple):
    """Loss normalization of one rank's minibatch, shared by its micro-batches."""

    world_size: int
    rows: int
    global_rows: int
    eligible: dict

    @property
    def active(self):
        return frozenset(channel for channel, count in self.eligible.items() if count)

    @property
    def ppo(self):
        """Weight RLlib's mean PPO loss by this rank's share of real transitions."""
        return self.world_size * self.rows / max(self.global_rows, 1)


def minibatch_counts(batch, device):
    """This rank's real and quality-target rows, to be summed across ranks."""
    mask = batch[Columns.LOSS_MASK]
    quality = mask & batch[OUTCOME_TARGETS][QUALITY_TARGET_PRESENT]
    return torch.tensor([int(mask.sum()), int(quality.sum())], dtype=torch.int64, device=device)


def minibatch_scale(rows, counts, world_size):
    """The normalization of a minibatch from its counts summed across ranks."""
    global_rows, quality_rows = counts.tolist()
    eligible = dict.fromkeys(COUNT_CHANNELS, global_rows)
    eligible[_QUALITY] = quality_rows
    return MinibatchScale(world_size, rows, global_rows, eligible)


def _outcome_losses(predictions, targets, loss_mask, scale):
    """Return each head's loss share for these rows of the minibatch."""
    eligible = dict.fromkeys(COUNT_CHANNELS, loss_mask)
    eligible[_QUALITY] = loss_mask & targets[QUALITY_TARGET_PRESENT]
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
    # division and take the mean over the minibatch's eligible rows of all
    # ranks for each head. The shares of a minibatch's rows sum to its loss.
    return {
        channel: loss_sums[channel] * scale.world_size / max(scale.eligible[channel], 1)
        for channel in OUTCOME_CHANNELS
    }


def _encoder_channel(pooled, leaf, loss, parameters):
    seed, = torch.autograd.grad(loss, leaf, retain_graph=True)
    gradients = torch.autograd.grad(
        pooled, parameters, grad_outputs=seed, retain_graph=True, allow_unused=True
    )
    return {
        parameter: gradient
        for parameter, gradient in zip(parameters, gradients, strict=True)
        if gradient is not None
    }


def _accumulate_channel(total, gradients):
    for parameter, gradient in gradients.items():
        total[parameter] = total[parameter] + gradient if parameter in total else gradient


def flatten_channels(channels, active, parameters):
    """Replace each active channel's gradients by views into one flat tensor.

    autograd.grad does not run the DDP reducer. RLlib sums the flat tensors
    across ranks in place, so every rank projects the same raw channels
    against the reduced PPO gradient.
    """
    if not parameters:
        return []
    sizes = [parameter.numel() for parameter in parameters]
    flats = []
    for channel in OUTCOME_CHANNELS:
        if channel not in active:
            continue
        gradients = channels[channel]
        flat = torch.cat([
            gradients[parameter].reshape(-1) if parameter in gradients
            else parameter.new_zeros(size)
            for parameter, size in zip(parameters, sizes, strict=True)
        ])
        channels[channel] = {
            parameter: values.view_as(parameter)
            for parameter, values in zip(parameters, flat.split(sizes), strict=True)
        }
        flats.append(flat)
    return flats


class CorrectionPPOTorchLearner(PPOTorchLearner):
    """Use PPO for the main channel and project outcome encoder VJPs after clipping."""

    def __init__(self, *, config, **kwargs):
        require_sampling_source(config)
        configure_learner_allocator()
        if config.torch_compile_learner is None:
            # RLlib reads the setting while it constructs the learner.
            config = config.copy(copy_frozen=False).framework(
                torch_compile_learner=learner_compiles(config)
            )
        super().__init__(config=config, **kwargs)
        self._state_exclusion = LearnerStateExclusion()
        self._outcome_gradients = {}
        self._minibatch_rows = 0
        self._minibatch_counts = None
        self._minibatch_scale = None
        self._summed = {}
        self._stepped = False
        self._partial_update = None

    def build(self):
        validate_training_inputs(self.config)
        super().build()
        LEARNER_MEMORY.reserve(self._device)
        # A checkpoint before the first update still carries the controls
        # that the first PPO loss will read.
        for module_id in self.module.keys():
            self.curr_kl_coeffs_per_module[module_id]
            self.entropy_coeff_schedulers_per_module[module_id]

    # Correction trains its single module. The learner never consults
    # policies_to_train, so no filter reads the delta-stored batch, and its
    # state and constructor arguments never carry one.
    def should_module_be_updated(self, module_id, multi_agent_batch=None):
        return module_id == DEFAULT_MODULE_ID

    def get_ctor_args_and_kwargs(self):
        args, kwargs = super().get_ctor_args_and_kwargs()
        return args, {**kwargs, "config": without_policies_to_train(kwargs["config"])}

    def add_module(self, **kwargs):
        refuse_module_change()

    def remove_module(self, module_id, **kwargs):
        refuse_module_change()

    def _require_complete_update(self):
        if self._partial_update is not None:
            raise PartialUpdateError(
                f"the learner holds a partial update after {self._partial_update}; "
                "restore the run from its last checkpoint"
            )

    def get_state(self, *args, **kwargs):
        # A checkpoint of a partial update would resume from it.
        self._require_complete_update()
        state = super().get_state(*args, **kwargs)
        state.pop(_POLICIES_TO_TRAIN_STATE, None)
        return state

    def install_checkpoint(self, state, weights, weights_digest):
        """Install verified checkpoint weights, with the learner state of a full restore.

        A full restore adopts the checkpoint's weights sequence number and a
        warm start keeps the learner's; the algorithm then installs the weights
        with that number on every runner, so RLlib's later syncs reach them. A
        warm start keeps the optimizer state of a partial update, so it refuses
        one before changing anything. A full restore replaces a partial update
        once every check has passed.
        """
        if state is None:
            self._require_complete_update()
        else:
            saved = state[COMPONENT_OPTIMIZER]
            if saved.keys() != self._named_optimizers.keys():
                raise CorrectionCheckpointError("checkpoint optimizer names differ from the live learner")
            for name, entry in saved.items():
                if entry["module_id"] != self._optimizer_name_to_module.get(name):
                    raise CorrectionCheckpointError(f"checkpoint optimizer {name!r} has a different module")
            expected = {name: optimizer_state_digest(entry["state"]) for name, entry in saved.items()}
            registrations = {
                module_id: tuple(names) for module_id, names in self._module_optimizers.items()
            }
            # RLlib's own rule, which keeps the module of a state whose
            # weights sequence number is not above the learner's.
            super().set_state(state)
            if registrations != {
                module_id: tuple(names) for module_id, names in self._module_optimizers.items()
            }:
                raise CorrectionCheckpointError("restoring optimizer state changed learner registrations")
            for name, digest in expected.items():
                if optimizer_state_digest(self._named_optimizers[name].state_dict()) != digest:
                    raise CorrectionCheckpointError(f"restored optimizer {name!r} differs from the checkpoint")
        module = self.module[DEFAULT_MODULE_ID].unwrapped()
        module.set_state(weights)
        if learner_weights_digest(module.state_dict()) != weights_digest:
            raise CorrectionCheckpointError("restored learner weights differ from the checkpoint")
        self._partial_update = None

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
        padded_rows=None,
        _no_metrics_reduce=False,
    ):
        minibatch_size = configured_minibatch_size(self.config, minibatch_size)
        # The learner group sends every remote learner the same padded row
        # count, so their epochs hold equal numbers of minibatches.
        (padding,) = self._learner_connector[PadPPOEpoch]
        padding.padded_rows = padded_rows
        if training_data is None:
            has_episodes = episodes is not None or episodes_refs is not None
        else:
            has_episodes = (
                training_data.episodes is not None or training_data.episodes_refs is not None
            )
        if batch is not None or not has_episodes:
            raise ValueError("correction learner updates require sampled episodes")
        self._require_complete_update()
        if training_data is None:
            training_data = TrainingData(episodes=episodes, episodes_refs=episodes_refs)
        training_data.validate()
        training_data.solve_refs()
        # Admit every row before RLlib starts the update, so a refused update
        # leaves the learner unchanged, its weights sequence number included.
        LEARNER_MEMORY.admit(training_data.episodes, self._device, self._named_optimizers.values())
        device = self._device
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        self._stepped = False
        try:
            with training_settings(enabled=self.config.torch_compile_learner):
                result = super().update(
                    training_data=training_data,
                    timesteps=timesteps,
                    num_total_minibatches=num_total_minibatches,
                    num_epochs=num_epochs,
                    minibatch_size=minibatch_size,
                    shuffle_batch_per_epoch=shuffle_batch_per_epoch,
                    return_state=return_state,
                    _no_metrics_reduce=True,
                )
        except BaseException as error:
            if self._stepped:
                self._partial_update = f"{type(error).__name__}: {error}"
            raise
        log_memory(
            self.metrics, key=DEFAULT_MODULE_ID,
            gpu_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        )
        return result if _no_metrics_reduce else self.metrics.reduce()

    @classmethod
    def actor_concurrency_groups(cls, config):
        """One acting slot per runner this learner serves.

        Each request's native candidate query runs on the learner's host
        while the others score, so concurrent requests overlap on as many
        CPUs as the learner has.
        """
        slots = 1
        if config.sampling_forward is SamplingForward.LEARNER:
            slots = runners_per_learner(config.num_env_runners, config.num_learners)
        return {ACTING_GROUP: slots}

    def apply(self, func, *args, **kwargs):
        # Every call the learner group makes on a remote learner, by name or
        # by function, arrives here: an update, a weight or state install, a
        # restore, a module change or a state read. It changes or reads the
        # learner's state as a whole, so it runs apart from acting requests.
        with self._state_exclusion.changing_state():
            return super().apply(func, *args, **kwargs)

    @ray.method(concurrency_group=ACTING_GROUP)
    def act(self, observations, seed):
        """Act for an env runner with this learner's module on its device.

        Acting requests run concurrently with each other and never with a
        learner group call, so each runs whole under one set of weights,
        including a request whose runner has died. It is never called from
        inside a learner group call, which holds the learner's state; such a
        call fails with `LearnerStateReentryError`. Each reads the module's
        weights under no-grad with its own generator. It runs under the
        learner's allocator limit and frees what it allocates.
        """
        with self._state_exclusion.acting():
            module = self.module[DEFAULT_MODULE_ID].unwrapped()
            with torch.no_grad():
                return act(
                    module.actor, module.critic, observation_tensors(observations),
                    torch.Generator().manual_seed(seed),
                )

    @property
    def minibatch_scale(self):
        """The loss normalization of the minibatch being computed."""
        if self._minibatch_scale is None:
            world_size = torch.distributed.get_world_size() if self.distributed else 1
            self._minibatch_scale = minibatch_scale(
                self._minibatch_rows, self._minibatch_counts, world_size
            )
        return self._minibatch_scale

    @classmethod
    def accumulates_gradients(cls):
        return True

    def micro_batches(self, batch):
        # The minibatch stays on the host. Split its real transitions into
        # micro-batches that fit the learner device; RLlib materializes each
        # one's observation rows and copies them there just before computing
        # it.
        (module_id, data), = batch.items()
        # A rank with only padding still runs one masked row, so that it
        # reduces its gradients with the other ranks.
        rows = data[Columns.LOSS_MASK].nonzero().flatten().tolist() or [0]
        parts = LEARNER_MEMORY.partition(
            data[Columns.OBS], rows, self._device, self._named_optimizers.values(),
            self.config.minibatch_size,
        )
        self._minibatch_rows = int(data[Columns.LOSS_MASK].sum())
        self._minibatch_counts = minibatch_counts(data, self._device)
        self._minibatch_scale = None
        self._outcome_gradients.pop(module_id, None)
        return [{module_id: select_rows(data, part)} for part in parts]

    def minibatch_sums(self):
        return [self._minibatch_counts]

    def accumulated_sums(self):
        # Each rank's KL and outcome-channel encoder gradients, summed across
        # ranks by RLlib after the failure exchange.
        sums = []
        for module_id, (channels, active) in self._outcome_gradients.items():
            module = self.module[module_id].unwrapped()
            encoder = tuple(
                param for param in module.actor.core.encoder.parameters() if param.requires_grad
            )
            flats = flatten_channels(channels, active, encoder)
            kl = None
            if self.distributed and self.config.use_kl_loss:
                rows = self.minibatch_scale.rows
                kl = torch.zeros(2, dtype=torch.float64, device=self._device)
                kl[0] = rows
                if rows:
                    with torch.no_grad():
                        kl[1] = self.metrics.peek((module_id, LEARNER_RESULTS_KL_KEY)) * rows
                sums.append(kl)
            self._summed[module_id] = (flats, kl)
            sums.extend(flats)
        return sums

    def micro_batch_error(self, error, micro_batch):
        # RLlib raises this on every learner. Name the pass and its graphs.
        if isinstance(error, torch.OutOfMemoryError):
            (observations,) = (data[Columns.OBS] for data in micro_batch.values())
            rows = range(len(observations[NODE_COLUMN]))
            return LearnerMemoryError(
                f"a training pass over {graph_size(observations, rows)} "
                "ran out of device memory"
            )
        return super().micro_batch_error(error, micro_batch)

    def apply_gradients(self, gradients_dict):
        self._stepped = True
        super().apply_gradients(gradients_dict)
        # Release the step's gradients before the next forward pass. Across
        # learners they are views of one reduced buffer, which a replaced
        # encoder gradient would otherwise keep alive beside its replacement.
        for optimizer in self._named_optimizers.values():
            optimizer.zero_grad(set_to_none=True)

    def configure_optimizers_for_module(self, module_id, config=None):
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
        observations = batch[Columns.OBS]
        leaf, predictions = module.outcomes(pooled, observations["global"], observations[CLOCK])
        log_learner_rows(self.metrics, module_id, module, config, batch, fwd_out, predictions)
        scale = self.minibatch_scale
        losses = _outcome_losses(
            predictions, batch[OUTCOME_TARGETS], batch[Columns.LOSS_MASK], scale
        )
        encoder = tuple(
            param for param in module.actor.core.encoder.parameters() if param.requires_grad
        )
        # Keep each channel's encoder gradient separate, summed over the
        # micro-batches, until its projection.
        channels, active = self._outcome_gradients.setdefault(
            module_id, ({channel: {} for channel in OUTCOME_CHANNELS}, scale.active)
        )
        if encoder:
            for channel in active:
                _accumulate_channel(
                    channels[channel], _encoder_channel(pooled, leaf, losses[channel], encoder)
                )
        # The detached leaf keeps this backward confined to PPO and to each
        # head's own loss. DDP reduces those parameter gradients normally.
        # RLlib weights the returned loss by this micro-batch's share of the
        # minibatch, and the outcome losses are already those shares.
        return main_loss + sum(losses.values()) / self.micro_batch_weights[module_id]

    def postprocess_gradients_for_module(self, *, module_id, config, module_gradients_dict):
        flats, kl = self._summed.pop(module_id, ((), None))
        if kl is not None:
            # Each rank logged the mean KL over its own real transitions. Log
            # the mean over all ranks' transitions for RLlib's coefficient
            # update.
            self.metrics.log_value(
                (module_id, LEARNER_RESULTS_KL_KEY), (kl[1] / kl[0].clamp_min(1)).item(), window=1
            )
        # The channels are views into the summed flat tensors. Average them as
        # DDP averages the PPO gradient.
        world_size = torch.distributed.get_world_size() if self.distributed else 1
        for flat in flats:
            flat.div_(world_size)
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
