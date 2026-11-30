"""Tune W&B delivery verified against complete public run history."""

from hashlib import sha256
from multiprocessing import get_context

import wandb
from ray.air.integrations.wandb import WandbLoggerCallback, _WandbLoggingActor
from ray.tune.experiment import Trial
from ray.tune.result import TRAINING_ITERATION
from ray.tune.utils import flatten_dict

from loomml.train._corpus_codec import canonical_bytes

from .diagnostics import DIAGNOSTICS, EXACT_OBJECTIVES


_OBJECTIVE_KEY = f"{DIAGNOSTICS}/{EXACT_OBJECTIVES}"


class CorrectionTrackerDeliveryError(RuntimeError):
    """W&B did not confirm the correction trial's diagnostic history."""


def _receipt(flat):
    # Use the metric names and exact payload to detect rows with dropped fields.
    return sha256(canonical_bytes([sorted(flat), flat[_OBJECTIVE_KEY]])).hexdigest()


def _verify_history(connection, base_url, path, timeout, expected):
    with connection:
        try:
            api = wandb.Api(overrides={"base_url": base_url} if base_url else None, timeout=timeout)
            observed = set()
            for row in api.run(path).scan_history(use_cache=False):
                index = row.get(TRAINING_ITERATION)
                metrics = {key: value for key, value in row.items()
                           if key.startswith(f"{DIAGNOSTICS}/")}
                if index in observed or index not in expected:
                    raise ValueError(f"unexpected W&B history row for training iteration {index}")
                if _OBJECTIVE_KEY not in metrics or expected[index] != _receipt(metrics):
                    raise ValueError(f"incomplete W&B diagnostics for training iteration {index}")
                observed.add(index)
            if len(observed) != len(expected):
                raise ValueError(f"expected {len(expected)} history rows, read {len(observed)}")
            connection.send((len(observed), None))
        except Exception as error:
            connection.send((None, str(error)))


class _CorrectionWandbLoggingActor(_WandbLoggingActor):
    def _handle_result(self, result):
        metrics, config = super()._handle_result(result)
        # Tune filters ordinary text values. This one contains exact native
        # objective vectors whose integer codes can exceed binary64 precision.
        metrics[_OBJECTIVE_KEY] = result[DIAGNOSTICS][EXACT_OBJECTIVES]
        return metrics, config


class CorrectionWandbCallback(WandbLoggerCallback):
    """Send correction results through Tune and require one history row per iteration."""

    _logger_actor_cls = _CorrectionWandbLoggingActor

    def __init__(self, *, entity, project, name, settings=None, timeout=60):
        if any(not isinstance(value, str) or not value.strip() for value in (entity, project, name)):
            raise ValueError("correction tracking requires a W&B entity, project and run name")
        if "/" in entity or "/" in project:
            raise ValueError("correction tracker entity and project must be path components")
        if type(timeout) is not int or timeout <= 0:
            raise ValueError("correction tracker timeout must be positive seconds")
        self.entity = entity
        self.name = name
        self.timeout = timeout
        if settings is not None and settings.api_key:
            raise ValueError("use SDK authentication outside Tune's callback settings")
        self.base_url = settings.base_url if settings is not None else None
        self._trial_id = None
        self._expected = {}
        self.history_rows = None
        super().__init__(
            entity=entity, project=project, name=name, settings=settings,
            upload_timeout=timeout, resume="allow", config={},
        )

    def setup(self, *args, **kwargs):
        try:
            super().setup(*args, **kwargs)
        except Exception as error:
            raise CorrectionTrackerDeliveryError("W&B tracker setup failed") from error

    def log_trial_start(self, trial):
        if self._trial_id is not None and trial.trial_id != self._trial_id:
            raise CorrectionTrackerDeliveryError("correction tracking requires one Tune trial")
        self._trial_id = trial.trial_id
        try:
            super().log_trial_start(trial)
        except Exception as error:
            raise CorrectionTrackerDeliveryError("W&B tracker could not open the trial") from error

    def log_trial_result(self, iteration, trial, result):
        try:
            index = result[TRAINING_ITERATION]
            if type(index) is not int or index != len(self._expected) + 1:
                raise ValueError(f"unexpected training iteration {index}")
            diagnostics = result[DIAGNOSTICS]
            flat = flatten_dict({DIAGNOSTICS: diagnostics}, delimiter="/")
            receipt = _receipt(flat)
            super().log_trial_result(iteration, trial, {
                TRAINING_ITERATION: index,
                DIAGNOSTICS: diagnostics,
            })
            self._expected[index] = receipt
        except Exception as error:
            raise CorrectionTrackerDeliveryError("W&B tracker could not queue correction diagnostics") from error

    def log_trial_end(self, trial, failed=False):
        if trial in self._trial_logging_actors:
            try:
                super().log_trial_end(trial, failed=failed)
            except Exception as error:
                raise CorrectionTrackerDeliveryError("W&B tracker could not close the trial") from error

    def on_experiment_end(self, trials, **kwargs):
        self.history_rows = None
        try:
            super().on_experiment_end(trials, **kwargs)
            if len(trials) != 1:
                raise ValueError("correction tracking requires one Tune trial")
            if not self._expected:
                if trials[0].status == Trial.ERROR:
                    return
                raise ValueError("no correction iteration history to confirm")
            path = f"{self.entity}/{self.project}/{trials[0].trial_id}"
            self.history_rows = self._confirm_history(path)
        except Exception as error:
            raise CorrectionTrackerDeliveryError(f"W&B history could not be confirmed: {error}") from error

    def _confirm_history(self, path):
        # The SDK timeout does not cover every blocking scan_history request.
        # Bound the complete read, including SDK connection setup and paging.
        context = get_context("spawn")
        read, write = context.Pipe(duplex=False)
        with read, write:
            verifier = context.Process(
                target=_verify_history,
                args=(write, self.base_url, path, self.timeout, self._expected),
            )
            verifier.start()
            write.close()
            try:
                if not read.poll(self.timeout):
                    raise TimeoutError(f"public history read exceeded {self.timeout} seconds")
                count, error = read.recv()
                if error is not None:
                    raise ValueError(error)
                return count
            finally:
                verifier.join(timeout=1)
                if verifier.is_alive():
                    verifier.kill()
                    verifier.join()
                verifier.close()

    def get_state(self):
        return {"trial_id": self._trial_id, "expected": self._expected.copy()}

    def set_state(self, state):
        self._trial_id = state["trial_id"]
        self._expected = {int(index): receipt for index, receipt in state["expected"].items()}
