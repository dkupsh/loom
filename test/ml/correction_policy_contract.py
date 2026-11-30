"""Check the registered correction policy digest and adoption through libtorch."""

import hashlib
import io
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Dict

import torch
from torch import Tensor, nn


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "python"))
from generate_correction_policy_architecture import DIGEST, native_digest
from loomml.rllib.correction.actor import (
    OPERATION_TABLE_FILENAME,
    CorrectionActor,
    script_actor,
)


class MissingValue(nn.Module):
    @torch.jit.export
    def anchor_logits(self, input: Dict[str, Tensor]) -> Tensor:
        return input["node.Movable"].float()


class OutsideScale(nn.Module):
    @torch.jit.export
    def score_scale(self) -> Tensor:
        return torch.tensor(9.0)


class ForeignArchitecture(MissingValue):
    def __init__(self, weight: Tensor):
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.core = OutsideScale()

    @torch.jit.export
    def value_logits(
        self, input: Dict[str, Tensor], anchor: int, candidates: Dict[str, Tensor]
    ) -> Tensor:
        return candidates["features"][:, 0]


def export(module, contract):
    archive = io.BytesIO()
    torch.jit.save(
        torch.jit.script(module.eval()), archive, _extra_files={"loom_contract": contract}
    )
    return archive.getvalue()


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
    expected = DIGEST.read_text(encoding="ascii")
    assert native_digest(digest_tool, archive) == expected
    repeated = script_actor(actor, loom_contract=contract)
    assert native_digest(digest_tool, repeated) == expected
    with torch.no_grad():
        next(actor.parameters()).fill_(0.5)
    changed = script_actor(actor, loom_contract=contract)
    assert archive != changed and native_digest(digest_tool, changed) == expected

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
    adopt("missing_method", export(MissingValue(), contract), "interface signatures")

    actor.critic_head = nn.Linear(64, 1)
    adopt("training_head", export(actor, contract), "architecture digest")
    del actor.critic_head

    with torch.no_grad():
        next(actor.parameters()).flatten()[0] = float("nan")
    adopt("nonfinite", script_actor(actor, loom_contract=contract), "nonfinite")
    for name, weight in (
        ("noncontiguous", torch.zeros(2, 3).t()),
        ("sparse", torch.eye(3).to_sparse()),
    ):
        adopt(
            name,
            export(ForeignArchitecture(weight), contract),
            "not dense and contiguous",
        )

    path = adopt(
        "wrong_architecture",
        export(ForeignArchitecture(torch.zeros(3, 3)), contract),
        "architecture digest",
    )
    # Pin the fixture digest to exercise the range check independently.
    subprocess.run([adoption_tool, "--validate-scale", path], check=True)

    with (work / "oversize.pt").open("wb") as stream:
        stream.truncate((256 << 20) + 1)
    adopt("oversize", None, "exceeds the contract payload bound")


if __name__ == "__main__":
    main()
