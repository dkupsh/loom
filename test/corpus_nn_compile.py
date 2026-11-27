"""Compile a staged Unity translation unit under its logical source path."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def unity_compile_command(source_dir: Path, command: list[str]) -> list[str]:
    # CMake's Ninja C object rule ends with "-c <source>". The harness
    # exposes TestCases in Ninja's working directory so includes and depfiles
    # resolve normally while Clang uses the relative spelling for both
    # __FILE__ and the LLVM module's source filename (hence local GUIDs).
    if len(command) < 3 or command[-2] != "-c":
        raise ValueError("expected the Ninja C object compile rule")
    source = Path(command[-1])
    logical = source.relative_to(source_dir)
    if not logical.is_relative_to("TestCases") or not logical.samefile(source):
        raise ValueError(f"Unity source has no matching logical path: {source}")
    return [*command[:-1], str(logical)]


if __name__ == "__main__":
    try:
        invocation = unity_compile_command(Path(sys.argv[1]), sys.argv[2:])
        os.execv(invocation[0], invocation)
    except (OSError, ValueError) as exc:
        sys.exit(f"CMSIS-NN Unity compile: {exc}")
