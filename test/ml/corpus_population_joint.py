"""Exercise split populations with pinned generation and ordinary Dataflow imports."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace


def run(*args):
    return subprocess.check_output(args, text=True)


def load(path):
    return json.loads(path.read_bytes())


def encoded_root(reference):
    schema = reference["schema"].encode()
    major, minor = map(int, reference["schema_version"].split("."))
    return (struct.pack(">I", len(schema)) + schema + struct.pack(">II", major, minor)
            + bytes.fromhex(reference["artifact"])).hex()


def compile_inventory(args, work):
    source = Path(__file__).with_name("Inputs") / "corpus_workloads.c"
    llvm = work / "real.ll"
    run(args.loom_cc, "--target=riscv64-unknown-elf", "-march=rv64imafdc_zicsr_zifencei_zfh",
        "-mabi=lp64d", "-O1", "-ffp-contract=off", "-emit-llvm", "-S", source, "-o", llvm)
    rows = {}
    for selection, scopes in (
        ("band", ["--whole-callable-spatial=real_band"]),
        ("scalar", ["--whole-callable-spatial=real_scalar"]),
        ("application", ["--operator-protocol-symbol=real_band",
                         "--operator-protocol-symbol=real_scalar",
                         "--ownership-selection-mode=semantic-conformance"]),
    ):
        store = work / f"{selection}-store"
        store.mkdir()
        root = work / f"{selection}-root.json"
        run(args.pre_mapping, llvm, *scopes, f"--artifact-store={store}",
            f"--root-reference={root}", f"--counts={work / (selection + '-counts.json')}",
            "-o", work / f"{selection}.mlir")
        signatures = json.loads(run(args.generator, "signatures-reference", store, root))
        signatures.pop("actor_count")
        rows[selection] = {
            "identity": f"portfolio:corpus-fixture:{selection}",
            "application": "corpus-fixture",
            "signatures": signatures,
            "dataflow": {"store": store.name, "root": encoded_root(load(root))},
        }

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import corpus_target_profile
    from corpus_gate import CATEGORY_TARGET_PROFILE_UNSUPPORTED
    from corpus_inventory import SourceTranslationUnit

    arm = corpus_target_profile.resolve_target_profile("cmsis-nn", "mve", "riscv64-unknown-elf")
    assert arm.disposition is corpus_target_profile.TargetProfileDisposition.INCOMPATIBLE_ISA
    rows["arm"] = {
        "identity": "cmsis-nn:mve:fixture",
        "manifest_row": {"target_profile": "mve"},
        "failure": {"category": CATEGORY_TARGET_PROFILE_UNSUPPORTED,
                    "status": "unsupported", "detail": arm.detail},
    }
    rows["unsigned"] = {"identity": "portfolio:corpus-fixture:unsigned",
                        "application": "corpus-fixture"}
    inventory_tool = Path(__file__).resolve().parents[2] / "tools/loom-synthetic-workloads/inventory.py"
    spec = importlib.util.spec_from_file_location("synthetic_inventory", inventory_tool)
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    case = SourceTranslationUnit("corpus-fixture", source.name, (source.name,))
    missing = str(work / "missing-toolchain")
    unavailable = SimpleNamespace(corpus_report=None, output=work, riscv_gcc=None,
                                  gcc_toolchain=missing, sysroot=missing)
    outcomes_root, outcomes = producer.corpus_outcomes(unavailable, (case,), work)
    rows["toolchain"] = producer.corpus_row(args.generator, outcomes_root, case,
                                           outcomes[case.identity], work)
    # Keep the signed selection when its object store is unavailable.
    unavailable_band = {**rows["band"], "dataflow": {
        **rows["band"]["dataflow"], "store": "unavailable-store",
    }}
    inventory = work / "inventory.json"
    inventory.write_text(json.dumps({"workloads": [
        unavailable_band, rows["scalar"], rows["arm"], rows["unsigned"], rows["toolchain"],
    ]}))
    return inventory, rows


def corpus_config(args, work):
    from loomml.train import corpus

    train, validation, test = tuple(corpus.Split)
    fabric = corpus.Fabric
    fabrics = (
        fabric("train", train, 13, 1, 56, 125),
        fabric("other-train", train, 4, 2, 4, 0),
        fabric("validation", validation, 11, 3, 24, 250),
        fabric("test", test, 11, 4, 20, 125),
        fabric("small-test", test, 4, 4, 4, 0),
    )
    capacities = {item.name: item.dimension**2 + item.temporal_sites for item in fabrics}

    def leaf(archetype, parameters, element="I32", operations="ModularArithmetic"):
        return dict(archetype=archetype, parameters=parameters, element=element,
                    operations=operations)

    def lineage(split, fabric_name, tree, *targets):
        capacity = capacities[fabric_name]
        return corpus.Lineage(split, tree, tuple(
            corpus.Pairing(fabric_name, target * 1000 // capacity, 0) for target in targets
        ))

    chain = leaf("SerialChain", {"depth": 4})
    band = leaf("SimdBand", {"lanes": 4})
    lineages = (
        lineage(train, "train", chain, 91),
        lineage(train, "train", band, 121),
        lineage(train, "train", leaf("ReductionTree", {"kind": "Sum", "lanes": 8}), 120, 129),
        lineage(train, "train", dict(combinator="ForkJoin", children=[chain, band]), 221),
        lineage(validation, "validation", leaf("SerialChain", {"depth": 4}, "I64"), 91),
        lineage(validation, "validation", leaf("SimdBand", {"lanes": 4}, "I64"), 121),
        lineage(validation, "validation",
                leaf("Reconvergent", {"short_depth": 2, "long_depth": 6}), 130),
        lineage(test, "test", leaf("SimdBand", {"lanes": 4}, "F32", "FloatArithmetic"), 121),
        lineage(test, "test", leaf("SerialChain", {"depth": 4}, "I32", "BitwiseAndShift"), 91),
    )
    fixture_store = work / "config-store"
    fixture_store.mkdir()
    configs = json.loads(run(args.config_fixture, fixture_store))
    tech_profile = work / "tech.yaml"
    tech_profile.write_text(
        "inherits: quick_explore\n"
        "dse:\n  tech_mapping:\n    match_row_attempt_limit: 128\n"
        "    partial_cover_expansion_limit: 256\n"
        "    candidate_publication_limit: 2\n"
        "    candidate_evaluation_limit: 12\n"
    )

    def exact(name):
        cfg = configs[name]
        return corpus.ConfigBytes(*(bytes.fromhex(cfg[k]) for k in ("descriptor", "bytes", "digest")))

    return corpus.CorpusConfig(
        432, fabrics, lineages, corpus.native.tech_mapping_config(str(tech_profile)),
        exact("config"), exact("counterpart"), 2,
    )


def check_population(serial, parallel, first, second, real):
    from loomml.train import corpus

    for split in corpus.Split:
        manifest = first[split].canonical_bytes
        assert manifest == second[split].canonical_bytes
        assert first[split].digest == hashlib.sha256(manifest).hexdigest()
        directory = split.value.lower()
        assert (serial / f"{directory}.population.json").read_bytes() == manifest
        synthetic = (serial / directory / "manifest.json").read_bytes()
        assert synthetic == (parallel / directory / "manifest.json").read_bytes()

        data = json.loads(manifest)
        assert data["synthetic_manifests"] == [hashlib.sha256(synthetic).hexdigest()]
        paired = {row["workload"]: row["fabric"] for row in data["synthetic_pairings"]}
        fabric_names = {row["reference"]["artifact"]: row["name"] for row in data["fabrics"]}
        workloads = json.loads(synthetic)["workloads"]
        names = {row["name"]: row for row in workloads}
        assert set(paired) == set(names)
        assert {row["interconnect"] for row in data["fabrics"]} == {
            corpus.Split.TRAIN: {1, 2}, corpus.Split.VALIDATION: {3}, corpus.Split.TEST: {4},
        }[split]

        band, = [row for row in workloads if row["identity"]["tree"].get("archetype") == "SimdBand"]
        assert {"workload": {"identity": band["name"], "kind": "synthetic"}, "graph": None,
                "reason": "RealSignature"} in data["excluded_workloads"]
        real_pairs = {}
        assert data["problems"], data["failed_pairs"]
        for entry in data["problems"]:
            problem = entry["problem"]
            fabric = problem["fabric"]["artifact"]
            assert fabric in fabric_names
            assert problem["physical_timing_profile"]["schema_identity"] == (
                "loom.fabric.physical_timing_profile"
            )
            for key in ("dataflow", "tech_mapping", "fabric", "constraints",
                        "physical_timing_profile"):
                assert (serial / "artifact-store" / problem[key]["artifact"]).is_file()
            for workload in entry["workloads"]:
                if workload["kind"] == "synthetic":
                    selected = names[workload["identity"]]
                    assert selected["outcome"]["kind"] == "Admitted"
                    assert selected["outcome"]["dataflow_signature"] == problem["dataflow"]["artifact"]
                    assert paired[workload["identity"]] == fabric_names[fabric]
                else:
                    assert split is corpus.Split.TEST
                    assert workload["application"] == "corpus-fixture"
                    real_pairs.setdefault(workload["identity"], set()).add(fabric_names[fabric])

        if split is corpus.Split.TEST:
            for item in data["failed_pairs"]:
                workload = item["workload"]
                if workload["kind"] == "real":
                    real_pairs.setdefault(workload["identity"], set()).add(item["fabric"]["name"])
            assert real_pairs == {
                real[name]["identity"]: {"test", "small-test"}
                for name in ("band", "scalar", "arm", "unsigned", "toolchain")
            }
            failures = [(i["owner"], i["reason"]) for i in data["failed_pairs"]]
            assert failures.count(("TargetProfile", "target-profile-unsupported")) == 2
            assert failures.count(("RealInventory", "MissingSignatures")) == 2
            assert failures.count(("Dataflow", "DataflowImportFailed")) == 2
            assert failures.count(("Toolchain", "ToolchainUnavailable")) == 2
        else:
            assert not any(row["workload"]["kind"] == "real" for row in data["failed_pairs"])
            chain, = [row for row in workloads if
                      row["identity"]["tree"].get("archetype") == "SerialChain"]
            assert {"workload": {"identity": chain["name"], "kind": "synthetic"}, "graph": None,
                    "reason": "CrossSplitSignature"} in data["excluded_workloads"]

        if split is corpus.Split.TRAIN:
            earliest, later = [row for row in workloads if
                               row["identity"]["tree"].get("archetype") == "ReductionTree"]
            assert earliest["identity"]["target_size"] == 120
            assert later["identity"]["target_size"] == 129
            assert earliest["outcome"]["kind"] == "Admitted"
            assert later["outcome"]["reason"] == "DuplicateTopology"
            assert [(row["cell"]["size_bin"], row["admitted"], row["target"])
                    for row in data["cell_coverage"] if row["cell"]["name"] == "ReductionTree"
                    ] == [(7, 1, 2), (8, 0, 2)]
            assert {"cell": {"kind": "combinator", "name": "ForkJoin", "size_bin": 8},
                    "admitted": 1, "target": 2} in data["cell_coverage"]


def check_graph_siblings(config, work, real):
    from loomml.train import corpus

    def selected(name, split, kind):
        item = real[name]
        dataflow = corpus.native.decode_reference(item["dataflow"]["root"])
        signatures = json.dumps(item["signatures"], sort_keys=True, separators=(",", ":"))
        source = work / item["dataflow"]["store"]
        return corpus._Workload(corpus.WorkloadRef(item["identity"], kind), split,
                                ("test",), dataflow, signatures, source)

    # Ordinary whole-callable and multi-operator compilation share one graph.
    # Exercise the graph gate with those actual owner-selected Artifacts.
    band = selected("band", corpus.Split.TEST, corpus.WorkloadKind.REAL)
    multi = selected("application", corpus.Split.TRAIN, corpus.WorkloadKind.SYNTHETIC)
    real_signature, = real["band"]["signatures"]["graph_topology_signatures"]
    matched, sibling = sorted(real["application"]["signatures"]["graph_topology_signatures"],
                              key=lambda row: row["signature"] != real_signature["signature"])
    assert matched["signature"] == real_signature["signature"]
    kept, excluded = corpus._collisions((band, multi))
    assert kept[multi.ref] == (sibling["graph"],)
    assert excluded[corpus.Split.TRAIN] == [(multi.ref, matched["graph"],
                                            corpus.Collision.REAL_SIGNATURE)]
    cross_split = replace(band, split=corpus.Split.VALIDATION,
                          ref=replace(band.ref, kind=corpus.WorkloadKind.SYNTHETIC))
    kept, excluded = corpus._collisions((cross_split, multi))
    assert cross_split.ref not in kept and kept[multi.ref] == (sibling["graph"],)
    assert excluded[corpus.Split.TRAIN] == [(multi.ref, matched["graph"],
                                            corpus.Collision.CROSS_SPLIT_SIGNATURE)]
    assert excluded[corpus.Split.VALIDATION] == [
        (cross_split.ref, real_signature["graph"], corpus.Collision.CROSS_SPLIT_SIGNATURE)
    ]
    same_split = replace(cross_split, split=corpus.Split.TRAIN)
    store_path = work / "graph-collision-store"
    store_path.mkdir()
    store = corpus.ArtifactStore(str(store_path))
    assert corpus.native.import_workload(multi.dataflow, multi.signatures, str(multi.source), store) is None
    fabric = corpus.native.build_fabric(corpus.native.fabric_spec(4, 1, 4, 125), store, str(store_path))
    result, = corpus.native.populate(multi.dataflow, fabric, config.tech_mapping, kept[multi.ref], store)
    assert result.graph == sibling["graph"] and len(result.problems) == 2 and not result.failures
    timing = result.problems[0].physical_timing_profile
    assert result.problems[1].physical_timing_profile == timing
    assert result.problems[0].tech_mapping != result.problems[1].tech_mapping
    assert result.problems[0].constraints != result.problems[1].constraints
    assert b"loom.fabric.physical_timing.normalized_topology.1.0" in (
        store_path / timing.artifact.hex()
    ).read_bytes()
    kept, excluded = corpus._collisions((same_split, multi))
    assert kept[same_split.ref] == (real_signature["graph"],)
    assert set(kept[multi.ref]) == {matched["graph"], sibling["graph"]}
    assert not excluded[corpus.Split.TRAIN]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("site", "config_fixture", "generator", "clang", "loom_cc", "pre_mapping", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--order", choices=("torch-first", "core-first"))
    args = parser.parse_args()
    if args.order is None:
        for order in ("torch-first", "core-first"):
            subprocess.run([sys.executable, "-I", __file__, *sys.argv[1:], "--order", order],
                           check=True)
        return

    sys.path.insert(0, str(args.site.resolve(strict=True)))
    if args.order == "torch-first":
        import torch
        import ray
    from loomml.train import corpus
    if args.order == "core-first":
        assert "torch" not in sys.modules and "ray" not in sys.modules
        import ray
        import torch

    work = args.work.resolve() / args.order
    work.mkdir()
    inventory, real = compile_inventory(args, work)
    config = corpus_config(args, work)
    tools = corpus.SyntheticTools(args.generator, args.clang, args.loom_cc)
    serial, parallel = work / "serial", work / "parallel"
    populations = corpus.populate(config, inventory, tools, serial, workers=1)
    reversed_config = replace(config, fabrics=config.fabrics[::-1], lineages=config.lineages[::-1])
    parallel_populations = corpus.populate(reversed_config, inventory, tools, parallel, workers=4)
    check_population(serial, parallel, populations, parallel_populations, real)
    check_graph_siblings(config, work, real)
    print(args.order, "verified corpus problems and serial/parallel manifests")


if __name__ == "__main__":
    main()
