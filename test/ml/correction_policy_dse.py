"""Run the registry 3.5 DSE Spatial generators, the product driver options,
and the learned product plan with published correction bundles."""

import json
import os
import subprocess
import sys
from pathlib import Path

BUNDLE_SCHEMA = "loom.model_parameter_bundle"
DESCRIPTOR_REGISTRY = (3, 5)
SPATIAL_KINDS = (0, 7)
PRODUCT_SOURCE = Path(__file__).resolve().parents[1] / "system" / "Inputs" / "product_scalar.c"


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
    for option in ("--mapping-correction-policy",
                   "--mapping-correction-policy-artifact-store",
                   "--mapping-correction-policy-blob-store"):
        empty = subprocess.run(
            [application_build,
             f"--driver-arguments-output={work / 'empty.args'}",
             f"--deployment-output={work / 'empty-deployment'}",
             f"--acceleration-profile={profiles['annealing']}", f"{option}="],
            text=True, capture_output=True)
        refused(empty, f"{option} requires a nonempty value",
                f"an empty {option}")
    accepted = run("learned-policy", "learned", root)
    require(accepted.returncode == 0,
            f"learned_correction with its bundle was refused: {accepted.stderr}")
    annealing = run("annealing-empty", "annealing", None)
    require(annealing.returncode == 0,
            f"the annealing slot search was refused: {annealing.stderr}")
    print("product driver correction policy options passed")


class PlanNodeReader:
    """Reads the canonical bytes of one resolved DSE plan node."""

    def __init__(self, data):
        self.data = data
        self.offset = 0

    def take(self, width):
        value = self.data[self.offset:self.offset + width]
        require(len(value) == width, "a resolved plan node is truncated")
        self.offset += width
        return value

    def u32(self):
        return int.from_bytes(self.take(4), "big")

    def u64(self):
        return int.from_bytes(self.take(8), "big")

    def root(self):
        schema = self.take(self.u64()).decode()
        version = (self.u32(), self.u32())
        return schema, version, self.take(32).hex()

    def roots(self):
        return [self.root() for _ in range(self.u64())]

    def plan_input(self):
        tag = self.u32()
        if tag == 0:
            return ("exact", self.roots())
        if tag == 1:
            return ("output", (self.u64(), self.u32()))
        require(2 <= tag <= 5, f"a resolved plan input has unknown tag {tag}")
        outputs = [(self.u64(), self.u32()) for _ in range(self.u64())]
        self.u64()
        if tag in (3, 5):
            self.u64()
        if tag in (4, 5):
            self.roots()
        return ("join", outputs)

    def generate_node(self):
        require(self.u64() == 1, "a resolved plan node holds another count")
        if self.u32() != 0:
            return None
        registry = (self.u32(), self.u32())
        kind = self.u32()
        inputs = [self.plan_input() for _ in range(self.u64())]
        return registry, kind, inputs


def published_plan_nodes(workspace):
    """The plan nodes of every plan-bearing ResolvedConfig the product
    published in its retained workspace."""
    nodes = []
    for artifact in sorted((workspace / "artifacts").iterdir()):
        data = artifact.read_bytes()
        if b"loom.config.resolved" not in data[:128]:
            continue
        config = json.loads(data[data.index(b"{"):])
        plan = config["dse"]["evaluation_and_objective_catalogs"].get(
            "resolved_plan_nodes", [])
        nodes += [PlanNodeReader(bytes.fromhex(node)).generate_node()
                  for node in plan]
    return [node for node in nodes if node is not None]


def compact_learned_profile(config_tool, work):
    """quick_explore on the compact builtin target scale, under the
    learned_correction slot search, so one product run stays short."""
    profile = json.loads(subprocess.check_output(
        [config_tool, "--resolved-json", "--loom-accel-profile=quick_explore"],
        text=True))

    def balanced(count):
        def ceil(divisor):
            return -(-count // divisor)
        return {"dedicated_scalar_add": max(1, ceil(8)), "mac": ceil(2),
                "vector_compute": ceil(4), "loop_control": ceil(4),
                "token_control": ceil(4), "vector_adapter": max(1, ceil(8)),
                "vector_structural": max(1, ceil(8)),
                "special_math": max(1, ceil(16))}

    profile["hardware_target"]["parameters"].update({
        "acc_core_count": 4, "mesh_dimension": 4,
        "spatial_mesh_lanes_per_direction": 2,
        "temporal_mesh_lanes_per_direction": 2, "spatial_pe_count": 12,
        "temporal_pe_count": 4, "spatial_fu_occurrences": balanced(12),
        "temporal_fu_occurrences": balanced(4), "spatial_memory_count": 1,
        "temporal_memory_count": 1, "temporal_resident_contexts": 2,
        "interconnect_fifo_depth": 2,
        "interconnect_fifo_queue_discipline": "strict_fifo",
        "interconnect_fifo_reserved_channels": 0,
        "cross_schedule_boundary_lanes_per_temporal_pe": 5,
        "gateway_count": 2, "memory_capacity_bytes": 65536})
    # The assertion needs only the published plan, so the smallest
    # correction budget keeps the product run short.
    profile["dse"]["spatial_pnr"]["search_policy"]["slot_search"] = {
        "kind": "learned_correction",
        "correction": {"step_limit_floor": 1, "steps_per_anchor": 0,
                       "no_progress_step_limit": 1}}
    path = work / "compact-learned-profile.json"
    path.write_text(json.dumps(profile))
    return path


def check_product_plan(loom_cc, config_tool, work, valid):
    """A learned product build publishes a Mapping plan whose every kind 0
    and kind 7 node binds the exact bundle on its policy_bundle slot. The
    check needs only the published plan, not a verified Mapping."""
    product = work / "product"
    product.mkdir()
    result = subprocess.run(
        [loom_cc, "-std=c11", "-O1", "-ffp-contract=off", "-fno-math-errno",
         PRODUCT_SOURCE, "-o", product / "a.elf",
         f"--loom-deploy-output={product / 'deployment'}",
         f"--loom-accel-profile={compact_learned_profile(config_tool, work)}",
         f"--loom-mapping-correction-policy={work / 'bundle-root.json'}",
         f"--loom-mapping-correction-policy-artifact-store={work / 'artifacts'}",
         f"--loom-mapping-correction-policy-blob-store={work / 'blobs'}"],
        text=True, capture_output=True,
        env=dict(os.environ, LOOM_PRODUCT_RETAIN_WORKSPACE="1"))
    workspaces = list(product.glob(".deployment.loom-work-*"))
    require(len(workspaces) == 1,
            f"the learned product run retained no workspace: {result.stderr}")
    spatial = [node for node in published_plan_nodes(workspaces[0])
               if node[1] in SPATIAL_KINDS]
    require(any(node[1] == 7 for node in spatial),
            "the learned product published no kind 7 plan node: "
            + result.stderr)
    bundle = [(BUNDLE_SCHEMA, (1, 0), valid)]
    for registry, kind, inputs in spatial:
        require(registry == DESCRIPTOR_REGISTRY,
                f"kind {kind} node names registry {registry}")
        require(inputs[-1] == ("exact", bundle),
                f"kind {kind} node binds {inputs[-1]} on its policy_bundle slot")
    print(f"learned product plan bound the bundle on {len(spatial)} "
          "Spatial PnR nodes")


def main(site, fixture, mapping_fixture, author, dse_test, application_build,
         loom_cc, config_tool, work):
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
    check_product_plan(loom_cc, config_tool, work, valid)


if __name__ == "__main__":
    main(*(Path(value).resolve() for value in sys.argv[1:]))
