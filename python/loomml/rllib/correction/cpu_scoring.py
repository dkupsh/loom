"""Canonical CPU settings for correction actor parity and export."""

import os
from contextlib import contextmanager
from pathlib import Path


_MKL_MODE = "COMPATIBLE"
_THREADS = 1


def canonical_cpu_environment() -> dict[str, str]:
    """Set the worker environment before PyTorch initializes oneMKL."""
    return {
        **os.environ,
        "MKL_CBWR": _MKL_MODE,
        "MKL_NUM_THREADS": str(_THREADS),
        "OMP_NUM_THREADS": str(_THREADS),
    }


def has_canonical_mkl() -> bool:
    """Check the MKL mode in the Linux worker's startup environment."""
    setting = f"MKL_CBWR={_MKL_MODE}".encode()
    return (
        os.environ.get("MKL_CBWR") == _MKL_MODE
        and setting in Path("/proc/self/environ").read_bytes().split(b"\0")
    )


@contextmanager
def canonical_cpu_scoring():
    """Apply the scoring settings in a dedicated parity or export worker."""
    if not has_canonical_mkl():
        raise RuntimeError(
            "Launch the correction worker with canonical_cpu_environment()"
        )

    import torch

    threads = torch.get_num_threads()
    onednn = torch.backends.mkldnn.enabled
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(_THREADS)
        torch.backends.mkldnn.enabled = False
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.backends.mkldnn.enabled = onednn
        torch.set_num_threads(threads)
