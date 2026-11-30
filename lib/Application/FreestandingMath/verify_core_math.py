"""Verify the vendored runtime and recover the upstream bytes from its patch."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def check_digest(path, expected):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise SystemExit(f"{path.name} has SHA-256 {digest}, expected {expected}")


def verify(manifest, git, compiled_sources):
    root = manifest.parent
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    manifest_sources = {
        source["vendored_path"]
        for source in metadata["upstream_sources"]
        if source["vendored_path"].endswith(".inc")
    }
    if sorted(compiled_sources) != sorted(manifest_sources):
        raise SystemExit(
            f"compiled CORE-MATH sources {sorted(compiled_sources)} "
            f"do not match the manifest {sorted(manifest_sources)}"
        )
    for name, digest in metadata["vendored_sha256"].items():
        check_digest(root / name, digest)

    patch = metadata["adaptation_patch"]
    patch_path = root / patch["path"]
    check_digest(patch_path, patch["sha256"])
    patch_bytes = "".join(json.loads(patch_path.read_text(encoding="utf-8")))
    with tempfile.TemporaryDirectory(prefix="loom-core-math-") as workspace:
        recovered = Path(workspace)
        subprocess.run([git, "init", "--quiet", "--template="],
                       cwd=recovered, check=True)
        for source in metadata["upstream_sources"]:
            name = source["vendored_path"]
            (recovered / name).write_bytes((root / name).read_bytes())
        subprocess.run(
            [git, "apply", "--reverse", "--unidiff-zero", "--whitespace=nowarn", "-"],
            input=patch_bytes.encode("utf-8"),
            cwd=recovered,
            check=True,
        )
        for source in metadata["upstream_sources"]:
            check_digest(recovered / source["vendored_path"], source["upstream_sha256"])


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
