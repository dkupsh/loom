"""Tune W&B delivery verified against complete public run history."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from math import isfinite
from multiprocessing import get_context
from uuid import uuid4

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


@dataclass(frozen=True, slots=True)
class TrackerHistoryRange:
    run_id: str
    first_iteration: int
    last_iteration: int


@dataclass(frozen=True, slots=True)
class VerifiedTrackerReceipt:
    entity: str
    project: str
    history: tuple[TrackerHistoryRange, ...]
    history_sha256: str


def _receipt(flat):
    # The public API may return integral JSON numbers as either int or float.
    # Normalize their spelling while comparing every metric value exactly.
    normalized = {}
    for key, value in flat.items():
        if type(value) is float:
            if not isfinite(value):
                raise ValueError(f"non-finite W&B metric {key}")
            if value.is_integer():
                value = int(value)
        elif type(value) not in (str, int, bool):
            raise ValueError(f"unsupported W&B wire value for {key}")
        normalized[key] = value
    return sha256(canonical_bytes(normalized)).hexdigest()


def _scan_history(api, path, expected, *, max_iteration=None):
    observed = set()
    for row in api.run(path).scan_history(
        use_cache=False, max_step=None if max_iteration is None else max_iteration + 1,
    ):
        index = row.get(TRAINING_ITERATION)
        metrics = {key: value for key, value in row.items() if key.startswith(f"{DIAGNOSTICS}/")}
        if type(index) is not int or index in observed or index not in expected or row.get("_step") != index:
            raise ValueError(f"unexpected W&B history row for training iteration {index}")
        if expected[index] != _receipt(metrics):
            raise ValueError(f"W&B diagnostics differ for training iteration {index}")
        observed.add(index)
    if len(observed) != len(expected):
        raise ValueError(f"expected {len(expected)} history rows, read {len(observed)}")
    return len(observed)


def _verify_history(connection, base_url, path, timeout, expected, *, attempts=None, active_run=None):
    with connection:
        try:
            api = wandb.Api(overrides={"base_url": base_url} if base_url else None, timeout=timeout)
            if attempts is None:
                count = _scan_history(api, path, expected)
            else:
                count = sum(
                    _scan_history(
                        api, f"{path}/{segment.run_id}",
                        {index: expected[index][1] for index in range(
                            segment.first_iteration, segment.last_iteration + 1,
                        )},
                        max_iteration=segment.last_iteration if segment.run_id != active_run else None,
                    )
                    for segment in attempts
                )
            connection.send((count, None))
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
        self._run_id = None
        self._expected = {}
        self.receipt = None
        super().__init__(
            entity=entity, project=project, name=name, settings=settings,
            upload_timeout=timeout, resume="never",
        )

    @property
    def history_rows(self):
        return self.receipt.history[-1].last_iteration if self.receipt is not None else None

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
            # Tune calls this at actor startup before it schedules the saved restore.
            # Discard superseded expectations even if the old actor sent those rows.
            if trial in self._trial_logging_actors:
                self.log_trial_end(trial)
                super().on_experiment_end([trial])
            checkpoint = trial.latest_checkpoint_result
            restored = checkpoint.metrics[TRAINING_ITERATION] if checkpoint is not None else 0
            self._expected = {index: self._expected[index] for index in range(1, restored + 1)}
            self._run_id = uuid4().hex
            self.kwargs.update(
                id=self._run_id,
                config={"correction_trial_id": self._trial_id, "restored_iteration": restored},
            )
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
            self._expected[index] = (self._run_id, receipt)
        except Exception as error:
            raise CorrectionTrackerDeliveryError("W&B tracker could not queue correction diagnostics") from error

    def log_trial_end(self, trial, failed=False):
        if trial in self._trial_logging_actors:
            try:
                super().log_trial_end(trial, failed=failed)
            except Exception as error:
                raise CorrectionTrackerDeliveryError("W&B tracker could not close the trial") from error

    def on_experiment_end(self, trials, **kwargs):
        self.receipt = None
        try:
            super().on_experiment_end(trials, **kwargs)
            if len(trials) != 1:
                raise ValueError("correction tracking requires one Tune trial")
            if not self._expected:
                if trials[0].status == Trial.ERROR:
                    return
                raise ValueError("no correction iteration history to confirm")
            if trials[0].trial_id != self._trial_id:
                raise ValueError("W&B history belongs to a different Tune trial")
            segments = []
            for run, entries in groupby(sorted(self._expected), key=lambda i: self._expected[i][0]):
                indices = list(entries)
                segments.append(TrackerHistoryRange(run, indices[0], indices[-1]))
            history = tuple(segments)
            self._confirm_history(f"{self.entity}/{self.project}", history)
            digest = sha256(canonical_bytes(sorted(self._expected.items()))).hexdigest()
            self.receipt = VerifiedTrackerReceipt(self.entity, self.project, history, digest)
        except Exception as error:
            raise CorrectionTrackerDeliveryError(f"W&B history could not be confirmed: {error}") from error

    def _confirm_history(self, path, history):
        # The SDK timeout does not cover every blocking scan_history request.
        # Bound the complete read, including SDK connection setup and paging.
        context = get_context("spawn")
        read, write = context.Pipe(duplex=False)
        with read, write:
            verifier = context.Process(
                target=_verify_history,
                args=(write, self.base_url, path, self.timeout, self._expected),
                kwargs={"attempts": history, "active_run": self._run_id},
            )
            verifier.start()
            write.close()
            try:
                if not read.poll(self.timeout):
                    raise TimeoutError(f"public history read exceeded {self.timeout} seconds")
                count, error = read.recv()
                if error is not None:
                    raise ValueError(error)
                if count != len(self._expected):
                    raise ValueError("unexpected verified history count")
            finally:
                verifier.join(timeout=1)
                if verifier.is_alive():
                    verifier.kill()
                    verifier.join()
                verifier.close()

    def get_state(self):
        return {
            "trial_id": self._trial_id,
            "active_run_id": self._run_id,
            "expected": self._expected.copy(),
        }

    def set_state(self, state):
        expected = {int(index): tuple(receipt) for index, receipt in state["expected"].items()}
        active_run = state.get("active_run_id")
        if expected and not active_run:
            raise CorrectionTrackerDeliveryError("saved W&B history has no active run ID")
        self._trial_id = state["trial_id"]
        self._run_id = active_run
        self._expected = expected
