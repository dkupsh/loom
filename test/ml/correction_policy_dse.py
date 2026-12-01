"""Run the staged DSE Spatial generators with published correction bundles."""

import json
import subprocess
import sys
from pathlib import Path


def main(site, fixture, mapping_fixture, author, dse_test, work):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from correction_policy_inference import publish_fixture_bundles

    publish_fixture_bundles(site, author, work)
    valid, wrong, other = (work / "bundle-refs").read_text().splitlines()
    artifacts = work / "artifacts"
    report = json.loads(
        subprocess.check_output([fixture, artifacts, "--corpus"], text=True))
    report["bundles"] = {"valid": valid, "wrong": wrong, "other": other}
    # A problem whose frozen observation is unrepresentable.
    report["wide"] = json.loads(
        subprocess.check_output([fixture, artifacts, "--trace"], text=True))["wide"]
    routed = work / "routed.json"
    subprocess.run(
        [mapping_fixture, "correction-policy-fixture", artifacts, work / "blobs",
         valid, other, routed],
        check=True, stdout=subprocess.DEVNULL,
    )
    report["routed"] = json.loads(routed.read_text())
    path = work / "fixture.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    subprocess.run([dse_test, artifacts, work / "blobs", path, work], check=True)


if __name__ == "__main__":
    main(*(Path(value).resolve() for value in sys.argv[1:]))
