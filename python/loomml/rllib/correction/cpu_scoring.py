"""Fresh CPU workers for correction actor parity and export."""

import hashlib
import importlib
import os
import struct
import subprocess
import sys
import tempfile
from enum import Enum, auto
from pathlib import Path


_THREADS = 1
_WORKER_TIMEOUT_SECONDS = 180
_INHERITED_ENV = ("PATH", "LD_LIBRARY_PATH", "TMPDIR", "PYTHONHASHSEED")
_WORKER_ENV = {
    "ATEN_CPU_CAPABILITY": "default",
    "CUDA_VISIBLE_DEVICES": "",
    "MKL_CBWR": "COMPATIBLE",
    "MKL_NUM_THREADS": str(_THREADS),
    "OMP_NUM_THREADS": str(_THREADS),
}
_RESPONSE_HEADER = struct.Struct("!Q32s")


class ActorExportFailure(Enum):
    LAUNCH = auto()
    CRASH = auto()
    TIMEOUT = auto()
    INVALID_RESPONSE = auto()


class ActorExportError(RuntimeError):
    def __init__(self, reason: ActorExportFailure, message: str):
        super().__init__(message)
        self.reason = reason


def run_canonical_cpu_worker(
    module: str,
    function: str,
    *arguments: str,
    payload: bytes = b"",
    import_path: Path | None = None,
    timeout_seconds: int | None = _WORKER_TIMEOUT_SECONDS,
) -> bytes:
    """Call an importable entry point in a fresh canonical interpreter."""
    environment = {
        key: os.environ[key] for key in _INHERITED_ENV if key in os.environ
    }
    environment.update(_WORKER_ENV)
    launcher = Path(__file__).resolve()
    try:
        response = tempfile.TemporaryFile()
    except OSError as error:
        raise ActorExportError(
            ActorExportFailure.LAUNCH, "Could not open the actor worker response channel"
        ) from error

    with response:
        fd = response.fileno()
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-BPs",
                    str(launcher),
                    str(fd),
                    str(launcher.parents[3]),
                    str(import_path) if import_path is not None else "",
                    module,
                    function,
                    *arguments,
                ],
                env=environment,
                input=payload,
                stdout=subprocess.DEVNULL,
                pass_fds=(fd,),
                timeout=timeout_seconds,
                check=True,
            )
        except subprocess.TimeoutExpired as error:
            raise ActorExportError(
                ActorExportFailure.TIMEOUT,
                f"CPU worker timed out after {timeout_seconds} seconds",
            ) from error
        except subprocess.CalledProcessError as error:
            raise ActorExportError(
                ActorExportFailure.CRASH,
                f"Actor worker exited with status {error.returncode}",
            ) from error
        except OSError as error:
            raise ActorExportError(
                ActorExportFailure.LAUNCH, "Could not launch the actor worker"
            ) from error

        try:
            response.seek(0)
            size, digest = _RESPONSE_HEADER.unpack(response.read(_RESPONSE_HEADER.size))
            result = response.read()
        except (OSError, struct.error) as error:
            raise ActorExportError(
                ActorExportFailure.INVALID_RESPONSE,
                "Could not read the actor worker response",
            ) from error

    if len(result) != size or hashlib.sha256(result).digest() != digest:
        raise ActorExportError(
            ActorExportFailure.INVALID_RESPONSE,
            "Actor worker response failed its length or digest check",
        )
    return result


if __name__ == "__main__":
    fd, package_root, import_path, module, function, *arguments = sys.argv[1:]
    if import_path:
        sys.path.insert(0, import_path)
    sys.path.insert(0, package_root)

    import torch

    torch.set_num_threads(_THREADS)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)

    result = getattr(importlib.import_module(module), function)(*arguments)
    if result is None:
        result = b""
    with os.fdopen(int(fd), "wb") as response:
        response.write(_RESPONSE_HEADER.pack(len(result), hashlib.sha256(result).digest()))
        response.write(result)
