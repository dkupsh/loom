"""Fresh CPU workers for correction actor parity and export."""

import importlib
import os
import subprocess
import sys
from pathlib import Path


_MKL_MODE = "COMPATIBLE"
_THREADS = 1


def run_canonical_cpu_worker(
    module: str,
    function: str,
    *arguments: str,
    payload: bytes = b"",
    import_path: Path | None = None,
) -> bytes:
    """Call an importable entry point in a fresh canonical interpreter."""
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("PYTHON") or key == "PYTHONHASHSEED"
    }
    environment.update(
        MKL_CBWR=_MKL_MODE,
        MKL_NUM_THREADS=str(_THREADS),
        OMP_NUM_THREADS=str(_THREADS),
    )
    launcher = Path(__file__).resolve()
    return subprocess.check_output(
        [
            sys.executable,
            "-BPs",
            str(launcher),
            str(launcher.parents[3]),
            str(import_path) if import_path is not None else "",
            module,
            function,
            *arguments,
        ],
        env=environment,
        input=payload,
    )


if __name__ == "__main__":
    package_root, import_path, module, function, *arguments = sys.argv[1:]
    if import_path:
        sys.path.insert(0, import_path)
    sys.path.insert(0, package_root)

    import torch

    torch.set_num_threads(_THREADS)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)

    result = getattr(importlib.import_module(module), function)(*arguments)
    if result is not None:
        sys.stdout.buffer.write(result)
