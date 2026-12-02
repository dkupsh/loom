"""Run the registry 3.5 DSE Spatial generators and the product driver
options with published correction bundles."""

import json
import subprocess
import sys
from pathlib import Path

BUNDLE_SCHEMA = "loom.model_parameter_bundle"


def require(condition, message):
    if not condition:
        raise SystemExit(f"correction policy DSE driver check failed: {message}")


def driver_profiles(config_tool, work):
    """The canonical default profile and its learned-correction counterpart."""
    annealing = json.loads(
        subprocess.check_output([config_tool, "--resolved-json"], text=True))
    learned = json.loads(json.dumps(annealing))
    learned["dse"]["spatial_pnr"]["search_policy"]["slot_search"] = {
        "kind": "learned_correction"}
    paths = {}
    for name, profile in (("annealing", annealing), ("learned", learned)):
        paths[name] = work / f"{name}-profile.json"
        paths[name].write_text(json.dumps(profile))
    return paths


def check_driver_options(application_build, config_tool, work, valid):
    """The direct driver requires the correction policy exactly under the
    learned_correction slot search, before any plan is built, and transports
    a selected bundle into its workspace."""
    profiles = driver_profiles(config_tool, work)
    root = work / "bundle-root.json"
    root.write_text(json.dumps(
        {"schema": BUNDLE_SCHEMA, "schema_version": "1.0", "artifact": valid}))
    missing = work / "missing-root.json"
    missing.write_text(json.dumps(
        {"schema": BUNDLE_SCHEMA, "schema_version": "1.0", "artifact": "0" * 64}))
    stores = [f"--mapping-correction-policy-artifact-store={work / 'artifacts'}",
              f"--mapping-correction-policy-blob-store={work / 'blobs'}"]

    def run(name, profile, policy):
        arguments = [application_build,
                     f"--driver-arguments-output={work / (name + '.args')}",
                     f"--deployment-output={work / (name + '-deployment')}",
                     f"--acceleration-profile={profiles[profile]}"]
        if policy is not None:
            arguments += [f"--mapping-correction-policy={policy}", *stores]
        return subprocess.run(arguments, text=True, capture_output=True)

    def refused(result, needle, context):
        require(result.returncode != 0, f"{context} was accepted")
        require(needle in result.stderr,
                f"{context} lost its diagnostic: {result.stderr}")

    refused(run("annealing-policy", "annealing", root),
            "requires the learned_correction Spatial slot search",
            "a correction policy under the annealing slot search")
    refused(run("learned-empty", "learned", None),
            "requires a Mapping correction policy bundle",
            "learned_correction without a correction policy")
    refused(run("learned-missing", "learned", missing),
            "loom_correction_policy_invalid",
            "a correction policy root absent from its ArtifactStore")
    partial = subprocess.run(
        [application_build, f"--driver-arguments-output={work / 'partial.args'}",
         f"--deployment-output={work / 'partial-deployment'}",
         f"--acceleration-profile={profiles['learned']}",
         f"--mapping-correction-policy={root}"],
        text=True, capture_output=True)
    refused(partial, "must be selected together",
            "a correction policy root without its stores")
    accepted = run("learned-policy", "learned", root)
    require(accepted.returncode == 0,
            f"learned_correction with its bundle was refused: {accepted.stderr}")
    annealing = run("annealing-empty", "annealing", None)
    require(annealing.returncode == 0,
            f"the annealing slot search was refused: {annealing.stderr}")
    print("product driver correction policy options passed")


def main(site, fixture, mapping_fixture, author, dse_test, application_build,
         config_tool, work):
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
    check_driver_options(application_build, config_tool, work, valid)


if __name__ == "__main__":
    main(*(Path(value).resolve() for value in sys.argv[1:]))
