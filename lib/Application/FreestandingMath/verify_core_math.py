"""Verify the vendored runtime and recover the upstream bytes from its patch.

The offline build check verifies the recorded hashes and revision format. A
vendor refresh passes `--upstream` with an upstream checkout to also verify
that each recorded revision and path names the recorded upstream bytes.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

FULL_REVISION = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def digest_of(data):
    return hashlib.sha256(data).hexdigest()


def check_digest(path, expected):
    digest = digest_of(path.read_bytes())
    if digest != expected:
        raise SystemExit(f"{path.name} has SHA-256 {digest}, expected {expected}")


def check_revisions(metadata):
    for source in metadata["upstream_sources"]:
        revision = source["upstream_revision"]
        if not FULL_REVISION.fullmatch(revision):
            raise SystemExit(
                f"{source['vendored_path']} records upstream revision "
                f"{revision!r}, not a full commit hash"
            )


def verify_upstream(metadata, git, checkout):
    for source in metadata["upstream_sources"]:
        name = f"{source['upstream_revision']}:{source['upstream_path']}"
        shown = subprocess.run(
            [git, "-C", str(checkout), "show", name], capture_output=True
        )
        if shown.returncode != 0:
            raise SystemExit(f"upstream checkout has no {name}")
        digest = digest_of(shown.stdout)
        if digest != source["upstream_sha256"]:
            raise SystemExit(
                f"upstream {name} has SHA-256 {digest}, expected "
                f"{source['upstream_sha256']}"
            )


def verify(manifest, git, compiled_sources, upstream):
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
    check_revisions(metadata)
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
    if upstream:
        verify_upstream(metadata, git, upstream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("git")
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--upstream", type=Path,
                        help="upstream CORE-MATH checkout used by a vendor refresh")
    options = parser.parse_args()
    verify(options.manifest, options.git, options.sources, options.upstream)
