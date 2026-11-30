"""Check the registered correction policy digest and adoption through libtorch."""

import hashlib
import io
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict
from zipfile import ZipFile

import torch
from torch import Tensor, nn


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))
from generate_correction_policy_architecture import DIGEST, LOAD_RECORDS, native_digests
from loomml.rllib.correction.actor import (
    OPERATION_TABLE_FILENAME,
    CorrectionActor,
    script_actor,
)


class MissingValue(nn.Module):
    @torch.jit.export
    def anchor_logits(self, input: Dict[str, Tensor]) -> Tensor:
        return input["node.Movable"].float()


class ForeignArchitecture(MissingValue):
    @torch.jit.export
    def value_logits(
        self, input: Dict[str, Tensor], anchor: int, candidates: Dict[str, Tensor]
    ) -> Tensor:
        return candidates["features"][:, 0]


class SetStateMarker(ForeignArchitecture):
    def __init__(self, path: str):
        super().__init__()
        self.path = path

    @torch.jit.export
    def __getstate__(self) -> str:
        return self.path

    @torch.jit.export
    def __setstate__(self, state: str) -> None:
        self.path = state
        self.training = False
        torch.save(torch.ones(1), state)


def export(module, contract):
    archive = io.BytesIO()
    torch.jit.save(
        torch.jit.script(module.eval()), archive, _extra_files={"loom_contract": contract}
    )
    return archive.getvalue()


def repack(archive, change_state=False):
    output = io.BytesIO()
    with ZipFile(io.BytesIO(archive)) as source, ZipFile(output, "w") as target:
        for path in source.namelist():
            data = source.read(path)
            if change_state and path == "archive/data.pkl":
                data += b"\x00"
            target.writestr(path, data)
    return output.getvalue()


def main():
    work, digest_tool, adoption_tool = (Path(value).resolve() for value in sys.argv[1:])
    work.mkdir(parents=True, exist_ok=True)
    for name in ("artifacts", "blobs"):
        (work / name).mkdir(exist_ok=True)

    operation_table = DIGEST.with_name(OPERATION_TABLE_FILENAME)
    operations = json.loads(operation_table.read_text(encoding="utf-8"))
    operation_bytes = [operation.encode("utf-8") for operation in operations]
    operation_digest = hashlib.sha256(
        b"".join(struct.pack("!I", len(name)) + name for name in operation_bytes)
    ).hexdigest()
    contract = subprocess.check_output([adoption_tool, "--contract"], text=True).strip()
    assert contract == "loom.pnr.correction_policy 1.0 " + operation_digest, contract

    torch.manual_seed(17)
    actor = CorrectionActor(operation_table)
    archive = script_actor(actor, loom_contract=contract)
    expected = tuple(
        path.read_text(encoding="ascii") for path in (DIGEST, LOAD_RECORDS)
    )
    assert native_digests(digest_tool, archive) == expected
    repeated = script_actor(actor, loom_contract=contract)
    assert native_digests(digest_tool, repeated) == expected
    with torch.no_grad():
        next(actor.parameters()).fill_(0.5)
    changed = script_actor(actor, loom_contract=contract)
    assert archive != changed and native_digests(digest_tool, changed) == expected

    def adopt(name, data, reason=None):
        path = work / (name + ".pt")
        if data is not None:
            path.write_bytes(data)
        result = subprocess.run(
            [adoption_tool, path, work], capture_output=True, text=True
        )
        if reason is None:
            assert result.returncode == 0, (name, result)
        else:
            assert result.returncode == 1 and reason in result.stderr, (name, result)
        return path

    adopt("valid", archive)
    adopt("different_weights", changed)
    adopt("repacked", repack(archive))
    adopt(
        "foreign_contract",
        script_actor(actor, loom_contract=contract.replace("loom.pnr.", "other.pnr.")),
        "loom_contract",
    )
    wrong_operation = contract[:-1] + ("0" if contract[-1] != "0" else "1")
    adopt(
        "wrong_operation_table",
        script_actor(actor, loom_contract=wrong_operation),
        "loom_contract",
    )
    adopt("missing_method", export(MissingValue(), contract), "architecture digest")
    adopt("altered_state", repack(archive, change_state=True), "archive load records")

    marker = work / "setstate-marker"
    marker.unlink(missing_ok=True)
    side_effect = export(SetStateMarker(str(marker)), contract)
    adopt(
        "setstate_with_foreign_contract",
        export(SetStateMarker(str(marker)), contract + "\n"),
        "loom_contract",
    )
    adopt("setstate_with_matching_contract", side_effect, "architecture digest")
    assert not marker.exists()

    actor.critic_head = nn.Linear(64, 1)
    adopt("training_head", export(actor, contract), "architecture digest")
    del actor.critic_head

    scale = actor.core.logit_scale_unconstrained
    with torch.no_grad():
        scale.fill_(float("nan"))
    adopt("invalid_scale", script_actor(actor, loom_contract=contract), "logit_scale")
    for name, weight in (("scale_lower", -100.0), ("scale_upper", 100.0)):
        with torch.no_grad():
            scale.fill_(weight)
        adopt(name, script_actor(actor, loom_contract=contract))
    with torch.no_grad():
        scale.zero_()
    key, parameter = next(
        (key, value) for key, value in actor.named_parameters() if value.ndim == 2
    )
    parent, name = key.rsplit(".", 1)
    owner = actor.get_submodule(parent)
    dense = parameter.detach().clone()
    with torch.no_grad():
        parameter.flatten()[0] = float("nan")
    adopt("nonfinite", script_actor(actor, loom_contract=contract), "nonfinite")
    for label, weight in (
        ("noncontiguous", dense.t().contiguous().t()),
        ("sparse", dense.to_sparse()),
    ):
        setattr(owner, name, nn.Parameter(weight))
        adopt(
            label,
            script_actor(actor, loom_contract=contract),
            "archive load records",
        )

    adopt(
        "wrong_architecture",
        export(ForeignArchitecture(), contract),
        "architecture digest",
    )

    with (work / "oversize.pt").open("wb") as stream:
        stream.truncate((256 << 20) + 1)
    adopt("oversize", None, "exceeds the contract payload bound")
    expanded = bytearray(archive)
    directory = struct.unpack_from("<I", expanded, len(expanded) - 6)[0]
    struct.pack_into("<I", expanded, directory + 24, (256 << 20) + 1)
    adopt("oversize_expansion", expanded, "exceeds the contract payload bound")


if __name__ == "__main__":
    main()
