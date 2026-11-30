"""Check the registered correction policy digest and adoption through libtorch."""

import hashlib
import io
import json
import struct
import subprocess
import sys
import zlib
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


# Report a command's peak resident set from a small parent process. A child
# inherits its parent's high-water mark, so the test process cannot measure it.
PEAK_RSS = """
import os, sys
pid = os.posix_spawn(sys.argv[1], sys.argv[1:], os.environ)
_, status, usage = os.wait4(pid, 0)
print(usage.ru_maxrss << 10)
sys.exit(os.waitstatus_to_exitcode(status))
"""


def hidden_directory(archive, expanded_bytes):
    """Name a second directory with a bomb record from a zip64 locator.

    The second directory lives in the last entry's comment, so the end record
    still frames the original directory and leaves no trailing bytes.
    """
    end = len(archive) - 22
    count, size, offset = struct.unpack_from("<HII", archive, end + 10)
    entries, cursor = [], offset
    for _ in range(count):
        name, extra, comment = struct.unpack_from("<HHH", archive, cursor + 28)
        length = 46 + name + extra + comment
        entries.append(bytearray(archive[cursor : cursor + length]))
        cursor += length
    first = struct.unpack_from("<H", entries[0], 28)[0]
    name = bytes(entries[0][46 : 46 + first]).split(b"/")[0] + b"/zz_bomb"

    compressor = zlib.compressobj(9, zlib.DEFLATED, -15)
    chunk = bytes(1 << 20)
    compressed, crc = [], 0
    for _ in range(expanded_bytes // len(chunk)):
        compressed.append(compressor.compress(chunk))
        crc = zlib.crc32(chunk, crc)
    compressed = b"".join(compressed) + compressor.flush()
    local = struct.pack(
        "<IHHHHHIIIHH", 0x04034B50, 20, 0, 8, 0, 0, crc,
        len(compressed), expanded_bytes, len(name), 0,
    ) + name + compressed
    files = archive[:offset] + local
    bomb = struct.pack(
        "<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 0, 8, 0, 0, crc,
        len(compressed), expanded_bytes, len(name), 0, 0, 0, 0, 0, offset,
    ) + name

    directory = len(files)
    hidden = b"".join(entries) + bomb
    hidden_offset = directory + sum(map(len, entries))
    end64 = struct.pack(
        "<IQHHIIQQQQ", 0x06064B50, 44, 45, 45, 0, 0, count + 1, count + 1,
        len(hidden), hidden_offset,
    )
    locator = struct.pack("<IIQI", 0x07064B50, 0, hidden_offset + len(hidden), 1)
    comment = hidden + end64 + locator
    struct.pack_into("<H", entries[-1], 32, len(comment))
    visible = b"".join(entries) + comment
    footer = struct.pack(
        "<IHHHHIIH", 0x06054B50, 0, 0, count, count, len(visible), directory, 0
    )
    return files + visible + footer, name.decode()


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
            [sys.executable, "-I", "-c", PEAK_RSS, adoption_tool, path, work],
            capture_output=True,
            text=True,
        )
        if reason is None:
            assert result.returncode == 0, (name, result)
        else:
            assert result.returncode == 1 and reason in result.stderr, (name, result)
        return int(result.stdout.split()[-1])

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
    adopt("missing_method", export(MissingValue(), contract), "archive load records")
    adopt("altered_state", repack(archive, change_state=True), "archive load records")

    marker = work / "setstate-marker"
    marker.unlink(missing_ok=True)
    side_effect = export(SetStateMarker(str(marker)), contract)
    adopt(
        "setstate_with_foreign_contract",
        export(SetStateMarker(str(marker)), contract + "\n"),
        "loom_contract",
    )
    adopt("setstate_with_matching_contract", side_effect, "archive load records")
    assert not marker.exists()

    actor.critic_head = nn.Linear(64, 1)
    adopt("training_head", export(actor, contract), "archive load records")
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
        "archive load records",
    )

    with (work / "oversize.pt").open("wb") as stream:
        stream.truncate((256 << 20) + 1)
    adopt("oversize", None, "exceeds the contract payload bound")
    expanded = bytearray(archive)
    directory = struct.unpack_from("<I", expanded, len(expanded) - 6)[0]
    struct.pack_into("<I", expanded, directory + 24, (256 << 20) + 1)
    adopt("oversize_expansion", expanded, "exceeds the contract payload bound")

    # A zip64 locator in the last entry's comment names a directory with a
    # record that expands to four times the payload bound. The zip64 reader
    # sees it, so the preflight must refuse the layout before any inflation.
    bomb_bytes = 4 * (256 << 20)
    hidden, bomb = hidden_directory(archive, bomb_bytes)
    with ZipFile(io.BytesIO(hidden)) as reader:
        assert reader.getinfo(bomb).file_size == bomb_bytes
    peak = adopt("hidden_directory", hidden, "libtorch rejected")
    assert peak < bomb_bytes // 2, peak


if __name__ == "__main__":
    main()
