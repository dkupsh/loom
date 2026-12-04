"""Iteration diagnostics for correction PPO."""

from collections import Counter, defaultdict

import numpy as np
import psutil
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.core import DEFAULT_MODULE_ID
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    ENV_RUNNER_SAMPLING_TIMER,
    LEARNER_RESULTS,
    LEARNER_UPDATE_TIMER,
    TIMERS,
)

from loomml._core import correction as native
from loomml.env.correction import (
    ENDING,
    HANDOFF,
    OBJECTIVE,
    PROBE_OUTCOME,
    QUALITY_TARGET_PRESENT,
    RESOLUTION,
    ROOT_SHA256,
)
from loomml.train._corpus_codec import SOURCE_NAMES, canonical_json
from loomml.train.corpus import read_correction_root

from .curriculum import CurriculumStage
from .curriculum_callbacks import EPISODE_CURRICULUM_STAGE
from .gradient_channels import OUTCOME_CHANNELS


DIAGNOSTICS = "correction_diagnostics"
EXACT_OBJECTIVES = "exact_objectives"
DIAGNOSTIC_GROUP = "correction_diagnostic_group"
SAMPLED_ROWS = "correction_sampled_rows"
LEARNER_ROWS = "correction_learner_rows"
GRADIENT_ROWS = "correction_gradient_rows"
MEMORY = "correction_memory"
STALE_EPISODES = "correction_stale_episodes"
SKIPPED_UPDATES = "correction_skipped_updates"

_NO_HANDOFF = -1


def diagnostic_group(stage, cell, handoff, feasible):
    return (int(stage), cell.source.value, cell.size_class, int(cell.geometry_band),
            int(cell.burden_band), _NO_HANDOFF if handoff is None else handoff.value,
            int(feasible))


def _handoff_name(value):
    return "no_handoff" if value == _NO_HANDOFF else native.Handoff(value).name.lower()


def _breakdowns(group):
    stage, source, size, geometry, burden, _, feasible = group
    stage = CurriculumStage(stage).name.lower()
    source = SOURCE_NAMES[native.RecipeKind(source)]
    return (
        ("overall",),
        ("by_stage", stage),
        ("by_source", source),
        ("by_size_class", str(size)),
        ("by_geometry_band", str(geometry)),
        ("by_burden_band", str(burden)),
        ("by_outcome", "feasible" if feasible else "infeasible"),
        ("by_cell", stage, source, str(size), str(geometry), str(burden)),
    )


def _group_dict(result, path):
    for key in path:
        result = result.setdefault(key, {})
    return result


def log_memory(metrics, *, key=None, gpu_bytes=None):
    metrics.log_value((key, MEMORY) if key is not None else MEMORY,
                      (psutil.Process().memory_info().rss, gpu_bytes), reduce="item_series")


def _pop_series(metrics, key):
    rows = metrics.pop(key, [])
    # MetricsLogger.compile unwraps a series containing exactly one item.
    return (rows,) if isinstance(rows, tuple) else rows


class CorrectionDiagnosticsCallbacks(RLlibCallback):
    def __init__(self):
        super().__init__()
        self._start_objectives = {}

    def on_sample_end(self, *, env_runner, metrics_logger, samples, **kwargs):
        for episode in samples:
            digest = episode.get_infos(0)[ROOT_SHA256]
            root = env_runner.curriculum.root(digest)
            terminal = episode.get_infos(-1)
            group = diagnostic_group(
                episode.custom_data[EPISODE_CURRICULUM_STAGE], root.cell, terminal[HANDOFF],
                terminal[QUALITY_TARGET_PRESENT],
            )
            episode.custom_data[DIAGNOSTIC_GROUP] = group
            if digest not in self._start_objectives:
                record = read_correction_root(env_runner.config.sampling_corpus_directory, digest)
                self._start_objectives[digest] = tuple(record.objective_codes)
            refused = exchanges = 0
            for info in episode.get_infos(slice(1, None)):
                resolution, probe = info[RESOLUTION], info[PROBE_OUTCOME]
                refused += probe != native.ProbeOutcome.COMMITTED
                exchanges += resolution == native.Resolution.EXCHANGE
            metrics_logger.log_value(
                SAMPLED_ROWS,
                (group, len(episode), refused, exchanges, terminal[ENDING].name.lower(),
                 self._start_objectives[digest], terminal[OBJECTIVE]),
                reduce="item_series",
            )
        if samples:
            log_memory(metrics_logger)

    def on_train_result(self, *, result, **kwargs):
        sampler = result.get(ENV_RUNNER_RESULTS, {})
        learner = result.get(LEARNER_RESULTS, {}).get(DEFAULT_MODULE_ID, {})
        diagnostics = {}
        _sample_diagnostics(diagnostics, _pop_series(sampler, SAMPLED_ROWS))
        from .learner_diagnostics import compile_learner_rows

        compile_learner_rows(diagnostics, _pop_series(learner, LEARNER_ROWS))
        diagnostics["overall"].setdefault("trained_steps", 0)
        diagnostics["gradient_channels"] = _gradient_diagnostics(_pop_series(learner, GRADIENT_ROWS))
        timers = result.get(TIMERS, {})
        for name, timer, measurements in (
            ("collection", ENV_RUNNER_SAMPLING_TIMER, _pop_series(sampler, MEMORY)),
            ("learner", LEARNER_UPDATE_TIMER, _pop_series(learner, MEMORY)),
        ):
            resources = {"wall_seconds": float(timers[timer])} if timer in timers else {}
            if measurements:
                resources["max_worker_rss_bytes"] = max(rss for rss, _ in measurements)
                gpu = [value for _, value in measurements if value is not None]
                if gpu:
                    resources["max_worker_peak_cuda_allocated_bytes"] = max(gpu)
            diagnostics[name] = resources
        result[DIAGNOSTICS] = diagnostics


def _sample_diagnostics(diagnostics, rows):
    grouped = defaultdict(Counter, {("overall",): Counter()})
    objective_pairs = Counter()
    for group, steps, refused, exchanges, ending, start, terminal in rows:
        objective_pairs[group, start, terminal] += 1
        for path in _breakdowns(group):
            grouped[path].update(
                exposure=1,
                sampled_steps=steps,
                refused_steps=refused,
                exchange_steps=exchanges,
                feasible_episodes=group[-1],
            )
            grouped[path][("ending", ending)] += 1
    for path, counts in grouped.items():
        endings = {
            ending.name.lower(): counts[("ending", ending.name.lower())]
            for ending in native.Ending
        }
        group = _group_dict(diagnostics, path)
        group["correction_endings"] = endings
        for metric in ("exposure", "sampled_steps", "refused_steps", "exchange_steps",
                       "feasible_episodes"):
            group[metric] = counts[metric]
        if counts["exposure"]:
            group.update(
                feasible_outcome_rate=counts["feasible_episodes"] / counts["exposure"],
                refused_step_rate=counts["refused_steps"] / counts["sampled_steps"],
                exchange_rate=counts["exchange_steps"] / counts["sampled_steps"],
            )
    # JSON text preserves the ObjectiveVector integer codes beyond binary64.
    diagnostics[EXACT_OBJECTIVES] = canonical_json([
        {"stage": group[0], "source": SOURCE_NAMES[native.RecipeKind(group[1])],
         "size_class": group[2], "geometry_band": group[3], "burden_band": group[4],
         "handoff": _handoff_name(group[5]), "feasible": bool(group[6]), "start": start,
         "terminal": terminal, "episodes": count}
        for (group, start, terminal), count in sorted(objective_pairs.items())
    ])


def _gradient_diagnostics(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for channel, values in rows:
        for metric, value in values.items():
            if metric == "raw_main_cosine_defined":
                continue
            if metric != "raw_main_cosine" or values["raw_main_cosine_defined"]:
                grouped[channel][metric].append(value)
    return {
        channel.value: {
            "updates": len(grouped[channel.value]["raw_norm"]),
            **{
                metric: (int(sum(values)) if metric == "projected_tensors" else
                         sum(values) / len(values))
                for metric, values in grouped[channel.value].items() if values
            },
        }
        for channel in OUTCOME_CHANNELS
    }


class AddCorrectionDiagnosticGroups(ConnectorV2):
    def __call__(self, *, batch, episodes, **kwargs):
        for episode in episodes:
            group = np.asarray(episode.custom_data[DIAGNOSTIC_GROUP], dtype=np.int64)
            self.add_n_batch_items(batch, DIAGNOSTIC_GROUP, [group] * len(episode),
                                   len(episode), episode)
        return batch
