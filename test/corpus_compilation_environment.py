"""The corpus owner's explicit environment for tools and provenance queries."""

from __future__ import annotations

import os
from collections.abc import Sequence


def environment() -> dict[str, str]:
    # Tool selection is explicit in the gate. Preserve only process discovery,
    # temporary storage, and loader inputs (whose resolved bytes are attested).
    # In particular, compiler overrides, implicit include paths, user config
    # lookup and CMake environment flags cannot amend the manifest's flags.
    result = {
        key: os.environ[key]
        for key in ("PATH", "TMPDIR", "TMP", "TEMP", "LD_LIBRARY_PATH", "LD_PRELOAD")
        if key in os.environ
    }
    result.update({
        "LC_ALL": "C", "LANG": "C", "TZ": "UTC",
        "CLANG_NO_DEFAULT_CONFIG": "1", "SOURCE_DATE_EPOCH": "0",
    })
    return result


def validate_flags(flags: Sequence[str]) -> None:
    # Manifest flags are recorded literally. Indirect flags would introduce
    # unrecorded content dependencies; they need their own owner before use.
    pending = list(flags)
    while pending:
        flag = pending.pop()
        # Clang splits these into separate arguments for the downstream tool;
        # a response-file token can occur anywhere in that forwarded list.
        if flag.startswith(("-Wl,", "-Wa,", "-Wp,")):
            pending.extend(flag.split(",")[1:])
            continue
        if flag.startswith("-Xthinlto-distributor="):
            pending.extend(flag.split("=", 1)[1].split(","))
            continue
        # Joined aliases from the pinned Clang option table. Separate aliases
        # already expose their payload as the next element of flags.
        if flag.startswith(("--for-linker=", "-Xclang=", "-Xclangas=", "-mllvm=",
                            "-Xlinker=", "-Xassembler=", "-Xpreprocessor=")):
            pending.append(flag.split("=", 1)[1])
            continue
        if flag.startswith("@") or flag == "--config" or flag.startswith("--config="):
            raise ValueError("corpus compilation requires explicit flags, not config or response files")
