#!/usr/bin/env python3
"""Regenerate the correction policy architecture digest before the full run."""

import argparse
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIGEST = ROOT / "config/ml/correction-policy-architecture.2.0.sha256"
LOAD_RECORDS = DIGEST.with_name("correction-policy-load-records.2.0.sha256")


def native_digests(tool: Path, archive: bytes) -> tuple[str, str]:
    result = subprocess.run(
        [str(tool), "-"], input=archive, stdout=subprocess.PIPE, check=True
    )
    digest = result.stdout.decode("ascii")
    if re.fullmatch(r"(?:[0-9a-f]{64}\n){2}", digest) is None:
        raise ValueError("Native tool returned invalid correction policy digests")
    architecture, load_records = digest.splitlines(keepends=True)
    return architecture, load_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_digest_tool", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "python"))
    from loomml.rllib.correction.actor import (
        OPERATION_TABLE_FILENAME,
        CorrectionActor,
        script_actor,
    )

    actor = CorrectionActor(DIGEST.with_name(OPERATION_TABLE_FILENAME))
    architecture, load_records = native_digests(
        args.native_digest_tool.resolve(), script_actor(actor)
    )
    DIGEST.write_text(architecture, encoding="ascii")
    LOAD_RECORDS.write_text(load_records, encoding="ascii")


if __name__ == "__main__":
    main()
