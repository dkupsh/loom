#!/usr/bin/env python3
"""Validate the stable source-to-Dataflow conformance projection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TEST_ROOT = Path(__file__).resolve().parents[1]
if str(TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_ROOT))

from corpus_simulation_report import parse_dfg_simulation_report  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--require-operation", action="append", default=[])
    return parser.parse_args()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> int:
    args = parse_args()
    metrics, defect = parse_dfg_simulation_report(args.report)
    if metrics is None:
        raise ValueError(defect)

    report = json.loads(args.report.read_text())
    require(
        report["source_oracle"]["entry_result"] == 0,
        "source-backed independent oracle is incomplete",
    )
    for operation in args.require_operation:
        require(
            operation in metrics.operation_firings, f"{operation} did not execute"
        )
    expected_source = args.source.resolve()
    require(
        expected_source
        in {Path(source).resolve() for source in metrics.selected_source_files},
        "selected source provenance omitted the anchor source",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
