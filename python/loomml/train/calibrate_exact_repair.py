"""Measure the exact-repair routing ceiling on a correction population sample."""

import argparse
from collections import deque
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from . import _corpus_codec as codec
from .corpus import _check_fabric_dimensions, _read_populations, _selected_problems


def _replay(directory, counterpart, problem, timeout_ms):
    from loomml import _core
    from loomml._core import correction as core

    outcome = _core.generate_spatial_mappings(
        codec.decode_problem(problem), codec.decode_config(counterpart),
        _core.correction.ArtifactStore(str(directory / "artifact-store")),
        workers=1, timeout_ms=timeout_ms,
    )
    if isinstance(outcome, (core.SpatialPnrInternalError, core.SpatialPnrInvalid,
                            core.SpatialPnrUnsupported)):
        raise RuntimeError(f"{type(outcome).__name__}: {outcome.diagnostic}")
    if isinstance(outcome, core.SpatialPnrInterrupted):
        print(json.dumps({"interrupted": True,
                          "restart": outcome.snapshot.frontier.restart_ordinal}))
    else:
        print(json.dumps({"interrupted": False, "restart": None}))


def _measure(directory, counterpart, row, timeout_ms):
    env = {**os.environ, "LOOM_VERBOSE_LEVEL": "1"}
    request = json.dumps([counterpart, row["problem"], timeout_ms])
    command = [sys.executable, "-m", __spec__.name, str(directory), "--replay"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, env=env) as process:
        process.stdin.write(request)
        process.stdin.close()
        restarts = []
        errors = deque(maxlen=12)
        for line in process.stderr:
            if not line.startswith("{"):
                errors.append(line.rstrip())
                continue
            fields = json.loads(line).get("payload", {})
            if fields.get("statistics_kind") == "spatial_restart_report":
                restarts.append(fields)
        status = process.stdout.read()
        if process.wait() != 0:
            raise RuntimeError("\n".join(errors))
    outcome = json.loads(status)
    if outcome["interrupted"]:
        restarts = [r for r in restarts if r["restart"] != outcome["restart"]]
    return restarts, outcome["interrupted"]


def _sample(payloads, dimension, count):
    rows = [row for payload in payloads
            for row in _selected_problems(payload, {dimension})]
    return sorted(rows, key=lambda row: hashlib.sha256(
        codec.canonical_bytes(row["problem"])).digest())[:count]


def calibrate(directory, dimensions, problems_per_fabric, workers, timeout_ms):
    """Evaluate the population's ordinary counterpart with its configured ceiling."""
    from loomml._core import correction as core

    populations, _ = _read_populations(directory)
    payloads = [payload for _, payload in populations]
    _check_fabric_dimensions(payloads, set(dimensions))
    settings = payloads[0]
    counterpart = settings["counterpart_config"]
    view = core.EnvironmentView.project(codec.decode_config(settings["config"]))
    view.validate_counterpart(codec.decode_config(counterpart))
    budget_cause = core.SpatialPnrClosureStatus.route_expansion_budget_exhausted.name
    report = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for dimension in sorted(set(dimensions)):
            sampled = _sample(payloads, dimension, problems_per_fabric)
            jobs = [pool.submit(_measure, directory, counterpart, row, timeout_ms)
                    for row in sampled]
            reports = []
            interrupted = 0
            problems_without_reports = 0
            problems_with_budget_stops = 0
            for job in jobs:
                rows, censored = job.result()
                interrupted += censored
                problems_without_reports += not rows
                problems_with_budget_stops += any(
                    row.get("termination_cause") == budget_cause for row in rows)
                reports.extend(rows)
            counts = sorted(row["exact_repair_route_expansions"] for row in reports)
            hits = sum(row.get("termination_cause") == budget_cause for row in reports)
            report[dimension] = {
                "sampled_problems": len(sampled),
                "interrupted_problems": interrupted,
                "problems_without_restart_reports": problems_without_reports,
                "reported_restarts": len(reports),
                "budget_stops": hits,
                "problems_with_budget_stops": problems_with_budget_stops,
                "p99_route_expansions": counts[(99 * len(counts) + 99) // 100 - 1]
                if counts else None,
                "max_route_expansions": counts[-1] if counts else None,
            }
    return {"ceiling": view.exact_repair_max_route_expansions, "fabrics": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("population", type=Path)
    parser.add_argument("--dimension", type=int, action="append")
    parser.add_argument("--problems-per-fabric", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int)
    parser.add_argument("--replay", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.replay:
        _replay(args.population, *json.load(sys.stdin))
        return
    dimensions = args.dimension or [24, 32]
    for value in [*dimensions, args.problems_per_fabric, args.workers,
                  args.timeout_seconds if args.timeout_seconds is not None else 1]:
        if value <= 0:
            parser.error("dimensions, sample size, workers, and timeout must be positive")
    timeout_ms = args.timeout_seconds * 1000 if args.timeout_seconds else None
    report = calibrate(args.population.resolve(), dimensions, args.problems_per_fabric,
                       args.workers, timeout_ms)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
