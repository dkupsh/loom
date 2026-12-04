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
from unittest.mock import patch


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
        ("application", ["--operator-protocol-symbol=real_scalar",
                         "--operator-protocol-symbol=real_mix",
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
    from corpus_inventory import SourceTranslationUnit
    from loomml.real_inventory import RealFailure
    from loomml.train import corpus

    arm = corpus_target_profile.resolve_target_profile("cmsis-nn", "mve", "riscv64-unknown-elf")
    assert arm.disposition is corpus_target_profile.TargetProfileDisposition.INCOMPATIBLE_ISA
    rows["arm"] = {
        "identity": "cmsis-nn:mve:fixture",
        "manifest_row": {"target_profile": "mve"},
        "failure": {"category": RealFailure.TARGET_PROFILE_UNSUPPORTED.value,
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
    inventory.write_text(json.dumps({
        "generator_revision": corpus.native.generator_revision,
        "workloads": [unavailable_band, rows["scalar"], rows["arm"], rows["unsigned"],
                      rows["toolchain"]],
    }))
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
        fabric("small-test", test, 4, 4, 4, 0, real_workload_fraction=(1, 2)),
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
        lineage(train, "train", chain, 25),
        lineage(train, "train", band, 38),
        lineage(train, "train", leaf("ReductionTree", {"kind": "Sum", "lanes": 6}), 28, 34),
        lineage(train, "train", dict(combinator="ForkJoin", children=[chain, band]), 119),
        lineage(validation, "validation", leaf("SerialChain", {"depth": 4}, "I64"), 25),
        lineage(validation, "validation", leaf("SimdBand", {"lanes": 4}, "I64"), 38),
        lineage(validation, "validation",
                leaf("Reconvergent", {"short_depth": 2, "long_depth": 6}), 47),
        lineage(test, "test", leaf("SimdBand", {"lanes": 4}, "F32", "FloatArithmetic"), 38),
        lineage(test, "test", leaf("SerialChain", {"depth": 4}, "I32", "BitwiseAndShift"), 27),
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
        exact("config"), exact("counterpart"), 2, minimum_target_size=10,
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
        excluded_ids = {
            item["workload"]["identity"] for item in data["excluded_workloads"]
            if item["graph"] is None
        }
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
                assert workload["identity"] not in excluded_ids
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
            assert {row["name"]: row["real_workload_fraction"] for row in data["fabrics"]} == {
                "test": [1, 1], "small-test": [1, 2],
            }
            small = {"toolchain", "band", "scalar"}
            assert real_pairs == {
                real[name]["identity"]: {"test", "small-test"} if name in small else {"test"}
                for name in ("band", "scalar", "arm", "unsigned", "toolchain")
            }
            failures = [(i["owner"], i["reason"]) for i in data["failed_pairs"]]
            assert failures.count(("TargetProfile", "target-profile-unsupported")) == 1
            assert failures.count(("RealInventory", "MissingSignatures")) == 1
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
            assert earliest["identity"]["target_size"] == 28
            assert later["identity"]["target_size"] == 34
            assert earliest["outcome"]["kind"] == "Admitted"
            assert later["outcome"]["reason"] == "DuplicateTopology"
            assert [(row["cell"]["size_bin"], row["admitted"], row["target"])
                    for row in data["cell_coverage"] if row["cell"]["name"] == "ReductionTree"
                    ] == [(5, 1, 2), (6, 0, 2)]
            assert {"cell": {"kind": "combinator", "name": "ForkJoin", "size_bin": 7},
                    "admitted": 1, "target": 2} in data["cell_coverage"]


def check_graph_siblings(config, work, real, tools):
    from loomml.train import corpus

    config = replace(config, fabrics=tuple(
        replace(fabric, dimension=4, temporal_sites=4) for fabric in config.fabrics
    ))
    # On these Fabrics every capacity-relative target except ForkJoin's falls
    # below the minimum target size, so placements and size bins take the floor.
    _, requests, _, _ = corpus._plan(replace(config, lineages=tuple(
        replace(lineage, pairings=lineage.pairings[:1]) for lineage in config.lineages
    )))
    assert sorted(json.loads(identity)["target_size"] for identity in requests) == [10] * 8 + [11]
    assert {cell.size_bin for request in requests.values() for cell in request.cells} == {4}
    # Generation is supplied below, so lift the floor that would merge the
    # ReductionTree pairings onto one identity.
    config = replace(config, minimum_target_size=1)

    def selected(name, split):
        item = real[name]
        dataflow = corpus.native.decode_reference(item["dataflow"]["root"])
        signatures = json.dumps(item["signatures"], sort_keys=True, separators=(",", ":"))
        source = work / item["dataflow"]["store"]
        fabric = next(fabric.name for fabric in config.fabrics if fabric.split is split)
        ref = corpus.WorkloadRef(item["identity"], corpus.WorkloadKind.SYNTHETIC)
        return corpus._Workload(ref, split, (fabric,), dataflow, signatures, source)

    train, validation, _ = tuple(corpus.Split)
    multi = selected("application", train)
    real_signature, = real["scalar"]["signatures"]["graph_topology_signatures"]
    application_graphs = real["application"]["signatures"]["graph_topology_signatures"]
    assert len(application_graphs) == 2
    matched, = [row for row in application_graphs if row["signature"] == real_signature["signature"]]
    sibling, = [row for row in application_graphs if row != matched]

    # Supply compiled selections at the generation boundary. Population still
    # imports the Artifacts and invokes the ordinary mapper for the retained graphs.
    def populate(name, expected_graphs, synthetic_split=None):
        path = work / f"{name}-inventory.json"
        rows = []
        generated = [multi]
        if synthetic_split is None:
            rows.append(real["scalar"])
        else:
            generated.insert(0, selected("scalar", synthetic_split))
        path.write_text(json.dumps({"generator_revision": corpus.native.generator_revision,
                                    "workloads": rows}))

        def generate(split, *_):
            selections = [workload for workload in generated if workload.split is split]
            digest = hashlib.sha256("".join(w.signatures for w in selections).encode()).hexdigest()
            return selections, [], [], digest

        with (
            patch.object(corpus, "_generate", generate),
            patch.object(corpus.native, "populate", wraps=corpus.native.populate) as mapper,
        ):
            populations = corpus.populate(config, path, tools, work / name, workers=2)
        graphs, = [call.args[3] for call in mapper.call_args_list if call.args[0] == multi.dataflow]
        assert sorted(graphs) == sorted(expected_graphs)
        return {split: json.loads(population.canonical_bytes)
                for split, population in populations.items()}

    def graph_exclusion(workload, graph, reason):
        return {"workload": {"identity": workload, "kind": "synthetic"},
                "graph": graph, "reason": reason.value}

    identity = multi.ref.identity
    against_real = populate("graph-real", [sibling["graph"]])
    across_splits = populate("graph-cross-split", [sibling["graph"]], validation)
    same_split = populate("graph-same-split", [matched["graph"], sibling["graph"]], train)
    assert against_real[train]["excluded_workloads"] == [
        graph_exclusion(identity, matched["graph"], corpus.Collision.REAL_SIGNATURE)
    ]
    assert across_splits[train]["excluded_workloads"] == [
        graph_exclusion(identity, matched["graph"], corpus.Collision.CROSS_SPLIT_SIGNATURE)
    ]
    assert across_splits[validation]["excluded_workloads"] == [
        graph_exclusion(real["scalar"]["identity"], real_signature["graph"],
                        corpus.Collision.CROSS_SPLIT_SIGNATURE)
    ]
    assert not across_splits[validation]["problems"]
    assert not across_splits[validation]["failed_pairs"]
    assert not same_split[train]["excluded_workloads"]
    assert not same_split[train]["failed_pairs"]

    siblings = against_real[train]["problems"]
    assert len(siblings) == 2 and siblings == across_splits[train]["problems"]
    assert not against_real[train]["failed_pairs"] and not across_splits[train]["failed_pairs"]
    first, second = (entry["problem"] for entry in siblings)
    timing = first["physical_timing_profile"]
    assert second["physical_timing_profile"] == timing
    assert first["tech_mapping"] != second["tech_mapping"]
    assert first["constraints"] != second["constraints"]
    assert b"loom.fabric.physical_timing.normalized_topology.1.0" in (
        work / "graph-real" / "artifact-store" / timing["artifact"]
    ).read_bytes()
    unfiltered = same_split[train]["problems"]
    multi_provenance = {"identity": identity, "kind": "synthetic"}
    scalar_provenance = {"identity": real["scalar"]["identity"], "kind": "synthetic"}
    assert all(entry in unfiltered for entry in siblings)
    assert any(entry not in siblings and multi_provenance in entry["workloads"]
               for entry in unfiltered)
    assert any(scalar_provenance in entry["workloads"] for entry in unfiltered)


def check_selection(parent, output):
    from loomml.train import _corpus_codec as codec, corpus

    corpus.select_population(parent, corpus.FabricSelection(frozenset({4})), output)
    for split in corpus.Split:
        name = f"{split.value.lower()}.population.json"
        upstream = (parent / name).read_bytes()
        expected = json.loads(upstream)
        fabrics = {codec.canonical_json(row["reference"]) for row in expected["fabrics"]
                   if row["dimension"] == 4}
        retained = [row for row in expected["problems"]
                    if codec.canonical_json(row["problem"]["fabric"]) in fabrics]
        expected.update(problems=retained, selection={
            "fabric_dimensions": [4], "population_sha256": hashlib.sha256(upstream).hexdigest(),
        })
        assert (output / name).read_bytes() == codec.canonical_bytes(expected)
    try:
        corpus.select_population(output, corpus.FabricSelection(frozenset({4})),
                                 output.with_name("nested"))
    except corpus.FabricSelectionError:
        pass
    else:
        raise AssertionError("selected a population from a selected parent")
    test_path = output / "test.population.json"
    original = test_path.read_bytes()
    test = json.loads(original)
    test["fabrics"][0]["real_workload_fraction"] = [0, 1]
    test_path.write_bytes(codec.canonical_bytes(test))
    try:
        corpus.construct_roots(output, workers=1)
    except ValueError as error:
        assert "real_workload_fraction" in str(error)
    else:
        raise AssertionError("construction accepted an invalid real-workload fraction")
    finally:
        test_path.write_bytes(original)
    train_path = output / "train.population.json"
    train = load(train_path)
    train["problems"] = load(parent / train_path.name)["problems"]
    train_path.write_bytes(codec.canonical_bytes(train))
    try:
        corpus.construct_roots(output, workers=1)
    except ValueError as error:
        assert "outside its Fabric selection" in str(error)
    else:
        raise AssertionError("construction accepted a problem outside the Fabric selection")


def check_stale_inventory(config, inventory, tools, work):
    from loomml.real_inventory import StaleRealInventory
    from loomml.train import corpus

    # An inventory signed under another size measure is refused as a whole
    # before any output exists, instead of losing its rows one by one.
    stale = work / "stale-inventory.json"
    stale.write_text(json.dumps({**json.loads(inventory.read_text()),
                                 "generator_revision": "loom.synthetic_workload.generator 1.0-pre.16"}))
    try:
        corpus.populate(config, stale, tools, work / "stale", workers=1)
    except StaleRealInventory as error:
        assert error.current == corpus.native.generator_revision
    else:
        raise AssertionError("a stale real inventory was accepted")
    assert not (work / "stale").exists()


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
    check_stale_inventory(config, inventory, tools, work)
    serial, parallel = work / "serial", work / "parallel"
    populations = corpus.populate(config, inventory, tools, serial, workers=1)
    reversed_inventory = inventory.with_name("reversed-inventory.json")
    document = load(inventory)
    document["workloads"].reverse()
    reversed_inventory.write_text(json.dumps(document))
    reversed_config = replace(config, fabrics=config.fabrics[::-1], lineages=config.lineages[::-1])
    parallel_populations = corpus.populate(reversed_config, reversed_inventory, tools, parallel,
                                           workers=4)
    check_population(serial, parallel, populations, parallel_populations, real)
    if args.order == "core-first":
        check_selection(serial, work / "selected")
    check_graph_siblings(config, work, real, tools)
    print(args.order, "verified corpus problems and serial/parallel manifests")


if __name__ == "__main__":
    main()
