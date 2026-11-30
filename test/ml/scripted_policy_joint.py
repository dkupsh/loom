"""Exercise both Python loader orders and the CPU executable on one archive."""

import argparse
import subprocess
import sys
from pathlib import Path


def create_archive(path, contract):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from correction_policy_contract import (
        DIGEST,
        OPERATION_TABLE_FILENAME,
        CorrectionActor,
        SetStateMarker,
        export,
        script_actor,
    )

    path.write_bytes(
        script_actor(
            CorrectionActor(DIGEST.with_name(OPERATION_TABLE_FILENAME)),
            loom_contract=contract,
        )
    )
    marker = path.with_suffix(".marker").resolve()
    marker.unlink(missing_ok=True)
    path.with_suffix(".refused.pt").write_bytes(
        export(SetStateMarker(str(marker)), contract)
    )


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
    assert (
        _core.check_scripted_policy_interface(
            archive.with_suffix(".refused.pt").read_bytes(), contract
        )
        == error.ARCHITECTURE_MISMATCH
    )
    assert not archive.with_suffix(".marker").exists()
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
        f"{order}: pinned TorchScript, passive refusal and wheel libraries verified"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("native_probe", type=Path)
    parser.add_argument("contract_tool", type=Path)
    parser.add_argument("--site", required=True, type=Path)
    parser.add_argument("--cpu-libtorch", required=True, type=Path)
    parser.add_argument("--order", choices=("torch-first", "core-first"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.site.resolve(strict=True)))
    contract = subprocess.check_output(
        [args.contract_tool, "--contract"], text=True
    ).strip()
    if args.order:
        check_python(args.archive, contract, args.order)
        return
    create_archive(args.archive, contract)
    for order in ("torch-first", "core-first"):
        subprocess.run(
            [sys.executable, "-BI", __file__, *sys.argv[1:], "--order", order],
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
