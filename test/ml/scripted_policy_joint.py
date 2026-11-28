"""Exercise both Python loader orders and the CPU executable on one archive.

loomml._core statically owns OR-Tools and MLIR, so no second native library
carrying them may load into its process. The CPU executable runs the CP-SAT
and MLIR coexistence probe, and correction_environment_joint.py runs _core's
MLIR-parsing owners in both import orders.
"""

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict


def create_archive(path, contract):
    import torch
    from torch import Tensor

    class Actor(torch.nn.Module):
        @torch.jit.export
        def anchor_logits(self, input: Dict[str, Tensor]) -> Tensor:
            return input["node.Movable"].float()

        @torch.jit.export
        def value_logits(
            self, input: Dict[str, Tensor], anchor: int, candidates: Dict[str, Tensor]
        ) -> Tensor:
            return candidates["features"][:, 0].masked_fill(
                ~candidates["supported"], float("-inf")
            )

    module = torch.jit.script(Actor())
    torch.jit.save(module, str(path), _extra_files={"loom_contract": contract})


def check_torch_mappings(maps, library_dir, required):
    mapped = set()
    for line in maps.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) < 6:
            continue
        path = Path(fields[5])
        if path.is_absolute() and path.name.startswith(("libc10", "libtorch")):
            mapped.add(path.resolve())
    assert {path.name for path in mapped}.issuperset(required), mapped
    assert all(path.parent == library_dir for path in mapped), mapped
    print("Mapped Torch libraries", *sorted(mapped), sep="\n")


def check_python(archive, contract, order):
    if order == "torch-first":
        import torch
        import ray

    from loomml import _core

    data = archive.read_bytes()
    error = _core.ScriptedPolicyError
    assert _core.check_scripted_policy_interface(data, contract) == error.NONE
    assert (
        _core.check_scripted_policy_interface(data, contract + "\n")
        == error.CONTRACT_MISMATCH
    )
    assert (
        _core.check_scripted_policy_interface(b"invalid archive", contract)
        == error.TORCH_FAILURE
    )
    if order == "core-first":
        assert "torch" not in sys.modules
        import ray
        import torch

    assert _core.checked_pnr_index(5) == 5
    wheel_lib = Path(torch.__file__).resolve().parent / "lib"
    check_torch_mappings(
        Path("/proc/self/maps").read_text(), wheel_lib, {"libc10.so", "libtorch_cpu.so"}
    )
    print(
        f"{order}: TorchScript, typed failure and wheel libraries verified"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("native_probe", type=Path)
    parser.add_argument("--site", required=True, type=Path)
    parser.add_argument("--cpu-libtorch", required=True, type=Path)
    parser.add_argument("--order", choices=("torch-first", "core-first"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.site.resolve(strict=True)))
    contract = "loom.pnr.correction_policy 1.0 " + "0" * 64
    if args.order:
        check_python(args.archive, contract, args.order)
        return
    create_archive(args.archive, contract)
    for order in ("torch-first", "core-first"):
        subprocess.run(
            [sys.executable, "-I", __file__, *sys.argv[1:], "--order", order],
            check=True,
        )
    native = subprocess.run(
        [str(args.native_probe), str(args.archive), contract],
        check=True,
        capture_output=True,
        text=True,
    )
    status, maps = native.stdout.split("\n", 1)
    print(status)
    check_torch_mappings(
        maps,
        args.cpu_libtorch.resolve(strict=True) / "lib",
        {"libc10.so", "libtorch_cpu.so", "libtorch.so"},
    )


if __name__ == "__main__":
    main()
