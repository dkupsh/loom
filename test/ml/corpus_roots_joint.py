"""Build, relocate, and adopt a small corpus of actual Spatial problems."""

import argparse
import ctypes
import errno
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("site", "fixture", "generator", "clang", "loom_cc", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--order", choices=("torch-first", "core-first"))
    parser.add_argument("--relocated", action="store_true")
    parser.add_argument("--resource-case", choices=("address-space-limits", "allocation-failure"))
    return parser.parse_args()


def stage(args, work):
    # The fixture publishes ordinary exact Artifact inputs. Stage them at
    # the problem-population boundary independently of the root builder.
    store = work / "artifact-store"
    store.mkdir(parents=True)
    fixture = json.loads(subprocess.check_output([args.fixture, store, "--corpus"]))
    for key, row in fixture.items():
        if key.endswith("config") or key.endswith("counterpart"):
            row["canonical_bytes"] = row.pop("bytes")
    gen_store = work / "synthetic-store"
    gen_store.mkdir()
    for depth, split in enumerate(corpus.Split, 2):
        target = work / split.value.lower()
        request = work / f"{target.name}-requests.json"
        request.write_bytes(codec.canonical_bytes([{
            "tree": {"archetype": "SerialChain", "parameters": {"depth": depth},
                     "element": "I32", "operations": "ModularArithmetic"},
            "seed": 432, "target_size": 91,
        }]))
        subprocess.run([args.generator, "generate", request.resolve(), target.resolve(),
                        args.clang, args.loom_cc, "1", gen_store.resolve()],
                       check=True, stdout=subprocess.DEVNULL)
    return fixture, core.ArtifactStore(str(store))


def write_populations(work, fixture, config_name, counterpart_name):
    names = {corpus.Split.TRAIN: ("crossbar",), corpus.Split.VALIDATION: ("problem",),
             corpus.Split.TEST: ("small_crossbar",)}
    config = fixture[config_name]
    view = core.EnvironmentView.project(codec.decode_config(config))
    for split, problems in names.items():
        directory = split.value.lower()
        generated = (work / directory / "manifest.json").read_bytes()
        rows = json.loads(generated)["workloads"]
        (work / f"{directory}.population.json").write_bytes(codec.canonical_bytes({
            "schema": "loom.ml.correction_problem_population 1.1", "split": split.value,
            "config": config, "counterpart_config": fixture[counterpart_name],
            "environment_descriptor_version": view.identity.environment_descriptor,
            "generator_revision": corpus.native.generator_revision, "corpus_seed": 432,
            "minimum_target_size": 10,
            "tech_mapping_config": {}, "synthetic_pairings": [], "fabrics": [],
            "synthetic_manifests": [hashlib.sha256(generated).hexdigest()],
            "lineages": [row["lineage"] for row in rows], "cell_coverage": [],
            "excluded_workloads": [], "failed_pairs": [],
            "problems": [{"problem": fixture[name], "workloads": [
                {"identity": name, "kind": "synthetic"},
            ]} for name in problems],
        }))
    return view, codec.decode_config(fixture[counterpart_name])


def candidates(work, manifest, kind):
    data = json.loads(manifest.canonical_bytes)
    admitted = [json.loads((work / "roots" / row["root_file_sha256"]).read_bytes())["recipe"]
                for row in data["admitted"] if row["source"] == kind]
    rejected = [(row["candidate_root"]["recipe"], row["reason"])
                for row in data["rejected"] if "candidate_root" in row
                and row["candidate_root"]["recipe"]["kind"] == kind]
    return admitted, rejected


def conflicting_assignment(problem, witness):
    first, second = witness.anchor_bindings[:2]
    bindings = witness.bindings
    a, b = bindings[first], bindings[second]
    assert a.context is not None and b.context is not None and a.occurrence != b.occurrence
    conflict = bindings.copy()
    conflict[second] = core.AssignmentBinding.compute(b.entity, a.occurrence, a.context)
    return corpus.ListedAssignment(problem, tuple(conflict))


def verify_roots(work, serial_workers, fixture, store):
    view, counterpart = write_populations(work, fixture, "config", "counterpart")
    feedback = codec.decode_problem(fixture["feedback"])
    unbound = core.prepare_root(view, feedback, core.RootRecipe.empty(0), store)
    assert unbound.facts.unplaced > 0
    named = view.counterpart_from_preset("quick_explore")
    view.validate_counterpart(named)
    assert named.digest != counterpart.digest
    crossbar = codec.decode_problem(fixture["crossbar"])
    witnesses = core.counterpart_witnesses(view, crossbar, store, counterpart)
    assert witnesses and all(len(row.anchor_bindings) == 9 for row in witnesses)
    bound = len(witnesses[0].bindings)
    conflict = conflicting_assignment(crossbar, witnesses[0])

    result = corpus.construct_roots(work, assignments=(conflict,), workers=serial_workers)
    records = [json.loads(path.read_bytes())
               for path in (work / "construction-records").glob("*.json")]
    assert len(records) == len(corpus.Split)
    for record in records:
        assert record["schema"] == "loom.ml.correction_construction_record 1.4"
        assert record["exact_repair_max_route_expansions"] is None
    train, validation, test = result.manifests
    for manifest, name in ((train, "crossbar"), (validation, "problem")):
        for kind in ("Empty", "RestartStart"):
            accepted, rejected = candidates(work, manifest, kind)
            assert [row["restart_ordinal"] for row in accepted] == list(range(view.restart_count))
            assert not rejected
        accepted, rejected = candidates(work, manifest, "AnnealingFailure")
        ordinals = sorted(row["restart_ordinal"] for row in accepted + [row for row, _ in rejected])
        problem = codec.decode_problem(fixture[name])
        feasible_slots = set()
        for ordinal in range(view.restart_count):
            root = core.prepare_root(view, problem, core.RootRecipe.annealing_failure(ordinal),
                                     store, counterpart)
            if isinstance(root, core.RootRejection) and root.reason is core.Failure.ANNEALING_FEASIBLE:
                feasible_slots.add(ordinal)
        assert feasible_slots
        assert ordinals == [ordinal for ordinal in range(view.restart_count)
                            if ordinal not in feasible_slots]
    assert candidates(work, validation, "Assignment") == ([], [])
    accepted, rejected = candidates(work, train, "Assignment")
    assert all(row["restart_ordinal"] == 0 for row in accepted)
    failed = [reason for _, reason in rejected]
    assert {"kind": "Failure", "code": "ASSIGNMENT_INTRINSIC_INVALID"} in failed
    duplicate_counts = Counter(len(row["assignment"]) for row, reason in rejected
                               if reason["code"] == "DuplicateStart")
    assert duplicate_counts[bound - 2] >= len(witnesses)

    # Every listed witness contributes all five removal counts, including
    # the repeated count. An admitted or rejected recipe must retain exact
    # witness values, without drawing outside the anchor inventory.
    derived = [row for row in accepted if len(row["assignment"]) != bound]
    derived += [row for row, _ in rejected if len(row["assignment"]) != bound]
    assert Counter(bound - len(row["assignment"]) for row in derived) == {
        2: 2 * len(witnesses), 3: len(witnesses), 4: len(witnesses), 8: len(witnesses),
    }
    witness_keys = [{codec.canonical_json(codec.binding(item)) for item in w.bindings}
                    for w in witnesses]
    for row in derived:
        keys = {codec.canonical_json(item) for item in row["assignment"]}
        assert any(keys < witness for witness in witness_keys)
    expected = Counter()
    for witness in witnesses:
        for count in (2, 4, 8, 2, 3):
            stream = hashlib.sha256(b"loom.ml.correction_corpus.witness_removals.1.0"
                                    + (432).to_bytes(8, "big") + witness.reference.artifact
                                    + count.to_bytes(8, "big")).digest()
            draws = sorted((hashlib.sha256(stream + i.to_bytes(8, "big")).digest(), i)
                           for i in witness.anchor_bindings)[:count]
            removed = {i for _, i in draws}
            expected[codec.canonical_json([codec.binding(binding)
                                           for i, binding in enumerate(witness.bindings)
                                           if i not in removed])] += 1
    assert Counter(codec.canonical_json(row["assignment"]) for row in derived) == expected

    small = codec.decode_problem(fixture["small_crossbar"])
    small_witnesses = core.counterpart_witnesses(view, small, store, counterpart)
    assert small_witnesses and all(len(row.anchor_bindings) == 2 for row in small_witnesses)
    accepted, rejected = candidates(work, test, "Assignment")
    small_candidates = accepted + [row for row, _ in rejected]
    assert len(small_candidates) == 2 * len(small_witnesses)
    assert all(len(row["assignment"]) == 1 for row in small_candidates)

    for manifest in result.manifests:
        payload = json.loads(manifest.canonical_bytes)
        recipes = [json.loads((work / "roots" / row["root_file_sha256"]).read_bytes())["recipe"]
                   for row in payload["admitted"]]
        order = {name: index for index, name in enumerate(
            ("Empty", "RestartStart", "AnnealingFailure", "Assignment"))}
        keys = [(order[row["kind"]], row["restart_ordinal"]) for row in recipes]
        assert keys == sorted(keys)
    assert corpus.CorrectionCorpus.open(work).digest == result.digest
    snapshot = work / "corpus-publications" / train.publication
    raw = b"".join(hashlib.sha256((snapshot / f"{s}.manifest.json").read_bytes()).digest()
                   for s in ("train", "validation", "test"))
    assert result.digest == hashlib.sha256(raw).hexdigest()
    if serial_workers == 1:
        verify_failed_publication(work, result, conflict)


def verify_failed_publication(work, previous, assignment):
    from loomml.train import _corpus_starts as starts

    write = starts._write_atomically

    def refuse_validation(path, data, **options):
        if path.name == "validation.manifest.json":
            raise OSError(errno.ENOSPC, "injected publication failure")
        return write(path, data, **options)

    unchanged = corpus.construct_roots(work, assignments=(assignment,), workers=1)
    assert unchanged.manifests[0].publication == previous.manifests[0].publication
    generations = set((work / "corpus-publications").iterdir())
    path = work / "train.population.json"
    original = path.read_bytes()
    payload = json.loads(original)
    payload["cell_coverage"].append({"cell": {"kind": "archetype", "name": "fixture", "size_bin": 0},
                                     "target": 1, "admitted": 0})
    path.write_bytes(codec.canonical_bytes(payload))
    try:
        with patch.object(starts, "_write_atomically", refuse_validation):
            try:
                corpus.construct_roots(work, assignments=(assignment,), workers=1)
            except OSError as error:
                assert error.errno == errno.ENOSPC
            else:
                raise AssertionError("the selected publication fault did not stop construction")
    finally:
        path.write_bytes(original)
    assert set((work / "corpus-publications").iterdir()) == generations
    current = corpus.CorrectionCorpus.open(work)
    assert current == previous
    assert current.manifests[0].publication == previous.manifests[0].publication
    for manifest in current.manifests:
        manifest.check_starts(work)

    original_starts = {root: data for manifest in current.manifests
                       for root, data in receipt_starts(work, manifest).items()}
    validation_receipt = current.manifest(corpus.Split.VALIDATION).digest + ".json"

    def refuse_receipt(path, data, **options):
        if path.name == validation_receipt:
            raise OSError(errno.ENOSPC, "injected receipt publication failure")
        return write(path, data, **options)

    with (patch.object(starts, "build_sha256", lambda: "f" * 64),
          patch.object(starts, "_write_atomically", refuse_receipt),
          patch.object(corpus._AdmissionInputs, "verify",
                       lambda _, raw: original_starts[raw.hex()])):
        try:
            current.verify_starts(work, workers=1)
        except OSError as error:
            assert error.errno == errno.ENOSPC
        else:
            raise AssertionError("the selected receipt fault did not stop verification")
        reopened = corpus.CorrectionCorpus.open(work)
        assert reopened.manifests[0].publication == previous.manifests[0].publication
        for manifest in reopened.manifests:
            location = manifest._inputs(work, None).location
            assert not location._receipt_path(manifest.digest).exists()
    assert set((work / "corpus-publications").iterdir()) == generations


def verify_temporary_violation_policy(fixture, store):
    strict = core.EnvironmentView.project(codec.decode_config(fixture["strict_debt_config"]))
    admitted = core.EnvironmentView.project(codec.decode_config(fixture["admitted_debt_config"]))
    crossbar = codec.decode_problem(fixture["crossbar"])
    start = core.prepare_root(strict, crossbar, core.RootRecipe.restart_start(0), store)
    recipe = core.RootRecipe.assignment(start.facts.assignment, 0)
    permitted = core.prepare_root(admitted, crossbar, recipe, store)
    assert permitted.facts.unplaced == 0
    assert permitted.facts.violations["ProgressProofDebt"] > 0
    refused = core.prepare_root(strict, crossbar, recipe, store)
    assert isinstance(refused, core.RootRejection)
    assert refused.reason is core.Failure.ASSIGNMENT_INTRINSIC_INVALID


def verify_rejections(work, fixture):
    rejected = work.with_name(work.name + "-rejections")
    shutil.copytree(work, rejected, ignore=shutil.ignore_patterns(
        "roots", "current-corpus", "corpus-publications"))
    view, _ = write_populations(rejected, fixture, "limited_config", "limited_counterpart")
    crossbar = codec.decode_problem(fixture["crossbar"])
    store = core.ArtifactStore(str(rejected / "artifact-store"))
    start = core.prepare_root(view, crossbar, core.RootRecipe.restart_start(0), store)
    a, b, *bindings = start.facts.assignment
    moved = (core.AssignmentBinding.compute(a.entity, b.occurrence, b.context),
             core.AssignmentBinding.compute(b.entity, a.occurrence, a.context), *bindings)
    listed = corpus.ListedAssignment(crossbar, moved)
    limited = corpus.construct_roots(rejected, assignments=(listed,), workers=2)
    train = limited.manifest(corpus.Split.TRAIN)
    accepted, _ = candidates(rejected, train, "Assignment")
    assert len(accepted) == 1 and accepted[0]["restart_ordinal"] == 0
    assert len(accepted[0]["assignment"]) == start.facts.anchors
    validation = limited.manifest(corpus.Split.VALIDATION)
    accepted, failures = candidates(rejected, validation, "AnnealingFailure")
    assert sorted(row["restart_ordinal"] for row in accepted + [row for row, _ in failures]) == list(
        range(view.restart_count)
    )
    temperature_limit = corpus.construct_roots(
        rejected, workers=2, construction_work_limits={core.WorkUnit.TemperatureLevel: 0},
    )
    rejected_slots = temperature_limit.manifest(corpus.Split.VALIDATION)
    under_limit, above_limit = candidates(rejected, rejected_slots, "AnnealingFailure")
    assert not under_limit
    assert [recipe["restart_ordinal"] for recipe, _ in above_limit] == list(range(view.restart_count))
    assert all(reason == {
        "kind": "RootAdmissionReason", "code": "ConstructionWorkLimit",
        "exceeded": [{"unit": "TemperatureLevel", "limit": 0, "consumed": 1}],
    } for _, reason in above_limit)
    # A configured per-unit ceiling applies after native construction.
    limit = corpus.construct_roots(rejected, workers=2,
                                  construction_work_limits={core.WorkUnit.SeedAttempt: 0})
    validation = limit.manifest(corpus.Split.VALIDATION)
    accepted, failures = candidates(rejected, validation, "RestartStart")
    assert not accepted and len(failures) == view.restart_count
    assert all(reason["code"] == "ConstructionWorkLimit" and reason["exceeded"] == [
        {"unit": "SeedAttempt", "limit": 0, "consumed": 1},
    ] for _, reason in failures)
    assert len(candidates(rejected, validation, "Empty")[0]) == view.restart_count

    verify_witness_failure(rejected, fixture, limited, listed)

    write_populations(rejected, fixture, "route_budget_config", "route_budget_counterpart")
    budget_records = rejected / "route-budget-records"
    result = corpus.construct_roots(rejected, workers=2, records=budget_records)
    cause = core.SpatialPnrClosureStatus.route_expansion_budget_exhausted
    for manifest in result.manifests:
        payload = json.loads(manifest.canonical_bytes)
        assert payload["admitted"]
        assert all(row["feasibility"] == "Unknown" for row in payload["admitted"])
        assert {
            "problem": payload["problems"][0]["problem"],
            "source": "Assignment",
            "reason": {"kind": type(cause).__name__, "code": cause.name},
        } in payload["rejected"]
    records = [json.loads(path.read_bytes()) for path in budget_records.glob("*.json")]
    assert len(records) == len(corpus.Split)
    for record in records:
        assert record["exact_repair_max_route_expansions"] == 1
        assert any(row["reason"]["code"] == cause.name for _, row in record["rejected"])
    reused = corpus.construct_roots(rejected, workers=1, records=budget_records)
    assert result.digest == reused.digest

    write_populations(rejected, fixture, "overflow_config", "counterpart")
    overflow = corpus.construct_roots(rejected, workers=2).manifest(corpus.Split.TRAIN)
    payload = json.loads(overflow.canonical_bytes)
    assert not payload["admitted"] and len(payload["problems"]) == 1
    assert payload["rejected"] == [{
        "problem": payload["problems"][0]["problem"],
        "reason": {"kind": "InvalidProblem", "code": "FrozenInput"},
    }]
    overflow.adopt(rejected)
    payload["correction_replay_descriptor"] = "loom.spatial_pnr.correction 2.2"
    stale = codec.canonical_bytes(payload)
    try:
        corpus.CorrectionCorpusManifest(corpus.Split.TRAIN, stale)
    except core.PreconditionError as error:
        assert error.reason is core.Failure.REPLAY_DESCRIPTOR
    else:
        raise AssertionError("an empty split accepted stale rejection rows")


def receipt_starts(directory, manifest, start_directory=None):
    inputs = manifest._inputs(directory, start_directory)
    return inputs.location.read(manifest.digest, inputs.rows)


def verify_shared_start_directory(work, fixture):
    # Two corpora differ only in their counterpart, so they share a replay
    # directory and admit an AnnealingFailure root digest with different
    # starts. Each corpus directory keeps the starts its construction wrote.
    corpora = {}
    for counterpart in ("limited_counterpart", "recalibrated_counterpart"):
        target = work.with_name(f"{work.name}-{counterpart}")
        for directory in ("artifact-store", "train", "validation", "test"):
            shutil.copytree(work / directory, target / directory)
        write_populations(target, fixture, "limited_config", counterpart)
        corpora[target] = corpus.construct_roots(target, workers=2)
    own = {target: {split: receipt_starts(target, result.manifest(split)) for split in corpus.Split}
           for target, result in corpora.items()}
    limited, recalibrated = own.values()
    assert any(root in recalibrated[split] and recalibrated[split][root] != start
               for split in corpus.Split for root, start in limited[split].items())

    shared = work.with_name(work.name + "-shared-starts")
    shared.mkdir()
    for target, result in corpora.items():
        result.verify_starts(target, workers=2, start_directory=shared)
    replay_directories = {
        manifest._inputs(target, shared).location.directory
        for target, result in corpora.items() for manifest in result.manifests
    }
    assert len(replay_directories) == 1
    for target, result in corpora.items():
        for manifest in result.manifests:
            assert receipt_starts(target, manifest, shared) == own[target][manifest.split]
            manifest.adopt(target, shared)


def verify_witness_failure(work, fixture, ordinary, listed):
    for counterpart_name in ("unrepresentable_calibration_counterpart",
                             "oversized_proposals_counterpart"):
        view, counterpart = write_populations(work, fixture, "limited_config", counterpart_name)
        view.validate_counterpart(counterpart)
        failed = corpus.construct_roots(work, assignments=(listed,), workers=2)
        reopened = corpus.CorrectionCorpus.open(work)
        for split in corpus.Split:
            before = ordinary.manifest(split)
            after = reopened.manifest(split)
            assert failed.manifest(split).canonical_bytes == after.canonical_bytes
            after.adopt(work)
            for kind in ("Empty", "RestartStart", "Assignment"):
                assert candidates(work, after, kind) == candidates(work, before, kind)
        train = failed.manifest(corpus.Split.TRAIN)
        payload = json.loads(train.canonical_bytes)
        reason = {"kind": "Failure", "code": "OWNER_INTERNAL", "owner": "ANNEALING"}
        assert {"problem": fixture["crossbar"], "source": "Assignment",
                "reason": reason} in payload["rejected"]
        accepted, failures = candidates(work, train, "AnnealingFailure")
        assert not accepted and len(failures) == view.restart_count
        assert all(failure == reason for _, failure in failures)
        assert all(row["feasibility"] == "Unknown" for row in payload["admitted"])


def verify_resource_cases(args, work, fixture):
    command = [sys.executable, "-I", __file__,
               *(str(getattr(args, name)) for name in
                 ("site", "fixture", "generator", "clang", "loom_cc", "work")),
               "--order", "core-first", "--resource-case"]
    for case, counterpart in (
        ("address-space-limits", "oversized_calibration_counterpart"),
        ("allocation-failure", "allocation_failure_counterpart"),
    ):
        target = args.work / case
        target.mkdir()
        for directory in ("artifact-store", "train", "validation", "test"):
            shutil.copytree(work / directory, target / directory)
        write_populations(target, fixture, "limited_config", counterpart)
        env = os.environ | {"OPENBLAS_NUM_THREADS": "1"}
        if case == "allocation-failure":
            publication = args.work / "publication-io"
            publication.mkdir()
            for directory in ("artifact-store", "train", "validation", "test"):
                shutil.copytree(work / directory, publication / directory)
            write_populations(publication, fixture, "config", "counterpart")
            source = Path(__file__).with_name("CalibrationAllocationFault.c")
            library = target / "fail-allocation.so"
            subprocess.run([args.clang, "-shared", "-fPIC", source, "-o", library], check=True)
            env["LD_PRELOAD"] = str(library.resolve())
            env["LOOM_TEST_CALIBRATION_ALLOC_BYTES"] = str(fixture["calibration_fault_bytes"])
        subprocess.run([*command, case], env=env, check=True)


def assert_deterministic_reservation(work):
    settings = json.loads((work / "train.population.json").read_bytes())
    view = core.EnvironmentView.project(codec.decode_config(settings["config"]))
    counterpart = codec.decode_config(settings["counterpart_config"])
    limits = resource.getrlimit(resource.RLIMIT_AS)
    high = 8 << 30 if limits[1] == resource.RLIM_INFINITY else min(8 << 30, limits[1])
    low = min(4 << 30, high * 3 // 4)
    results = []
    try:
        # At 8 GiB process mappings leave no room for an 8 GiB allocation.
        for address_space, workers in ((low, 1), (high, 4)):
            resource.setrlimit(resource.RLIMIT_AS, (address_space, limits[1]))
            view.validate_counterpart(counterpart)
            result = corpus.construct_roots(work, workers=workers,
                                            records=work / f"records-{address_space}")
            for manifest in result.manifests:
                manifest.adopt(work)
            results.append(result)
    finally:
        resource.setrlimit(resource.RLIMIT_AS, limits)
    assert tuple(m.canonical_bytes for m in results[0].manifests) == tuple(
        m.canonical_bytes for m in results[1].manifests)
    train = results[1].manifest(corpus.Split.TRAIN)
    accepted, rejected = candidates(work, train, "AnnealingFailure")
    assert not accepted and len(rejected) == view.restart_count
    reason = {"kind": "Failure", "code": "OWNER_INTERNAL", "owner": "ANNEALING"}
    assert all(failure == reason for _, failure in rejected)
    assert {
        "problem": settings["problems"][0]["problem"],
        "source": "Assignment", "reason": reason,
    } in json.loads(train.canonical_bytes)["rejected"]


def assert_resource_exhausted(invoke, owner):
    try:
        invoke()
    except core.ResourceExhaustedError as error:
        assert error.reason is core.Failure.RESOURCE_EXHAUSTED
        assert error.owner is owner
    else:
        raise AssertionError("the selected resource fault did not stop native work")


def assert_artifact_io(work, owner, diagnostic, detail, *, records=None):
    try:
        corpus.construct_roots(work, workers=1, records=records)
    except core.ArtifactIOError as error:
        assert error.reason is core.Failure.ARTIFACT_IO
        assert error.owner is owner
        assert diagnostic in str(error)
        assert detail in str(error)
    else:
        raise AssertionError("the selected Artifact fault did not stop construction")
    assert not (work / "current-corpus").exists()


def assert_publication_io(work, fault):
    clean = work.with_name(work.name + "-clean")
    shutil.copytree(work, clean)
    reference = corpus.construct_roots(clean, workers=1)
    settings = json.loads((work / "validation.population.json").read_bytes())
    view = core.EnvironmentView.project(codec.decode_config(settings["config"]))
    counterpart = codec.decode_config(settings["counterpart_config"])
    problem = codec.decode_problem(settings["problems"][0]["problem"])
    store = core.ArtifactStore(str(clean / "artifact-store"))
    witnesses = core.RootConstruction().counterpart_witnesses(view, problem, store, counterpart)
    digest = witnesses[0].reference.artifact.hex()
    path = work / "artifact-store" / digest
    path.unlink(missing_ok=True)
    for already_exists in (False, True):
        assert path.exists() == already_exists
        assert fault.loom_test_refuse_artifact_io(os.fsencode(path), errno.ENOENT, True) == 0
        assert_artifact_io(work, core.OwnerReason.CANDIDATE_FINALIZATION,
                           "artifact_store_io:", os.strerror(errno.ENOENT))
        assert path.is_file()
    assert corpus.construct_roots(work, workers=1).digest == reference.digest


def assert_incomplete_construction(work):
    fault = ctypes.CDLL(os.environ["LD_PRELOAD"])
    fault.loom_test_refuse_allocation.argtypes = [ctypes.c_size_t]
    fault.loom_test_refuse_allocation.restype = None
    fault.loom_test_refuse_artifact_io.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_bool,
    ]
    fault.loom_test_end_artifact_read.argtypes = [ctypes.c_char_p]
    allocation = int(os.environ["LOOM_TEST_CALIBRATION_ALLOC_BYTES"])

    clean = work.with_name(work.name + "-clean")
    shutil.copytree(work, clean)
    reference = corpus.construct_roots(clean, workers=1)
    train = reference.manifest(corpus.Split.TRAIN)
    assert candidates(clean, train, "AnnealingFailure")[0]

    settings = json.loads((work / "train.population.json").read_bytes())
    view = core.EnvironmentView.project(codec.decode_config(settings["config"]))
    counterpart = codec.decode_config(settings["counterpart_config"])
    problem = codec.decode_problem(settings["problems"][0]["problem"])
    store = core.ArtifactStore(str(work / "artifact-store"))
    construction = core.RootConstruction()
    annealing = core.OwnerReason.ANNEALING
    fault.loom_test_refuse_allocation(allocation)
    assert_resource_exhausted(
        lambda: construction.counterpart_witnesses(view, problem, store, counterpart), annealing,
    )

    fault.loom_test_refuse_allocation(allocation)
    assert_resource_exhausted(
        lambda: corpus.construct_roots(work, workers=1, records=work / "allocation-records"),
        annealing,
    )
    assert not (work / "current-corpus").exists()

    for split, opening, code in (
        ("train", True, errno.EMFILE),
        ("train", False, errno.EIO),
        ("validation", False, errno.ENOMEM),
    ):
        population = json.loads((work / f"{split}.population.json").read_bytes())
        artifact = population["problems"][0]["problem"]["dataflow"]["artifact"]
        path = work / "artifact-store" / artifact
        assert fault.loom_test_refuse_artifact_io(os.fsencode(path), code, opening) == 0
        assert_artifact_io(work, core.OwnerReason.FROZEN_MODEL_CONSTRUCTION,
                           "artifact_store_lookup:", os.strerror(code),
                           records=work / f"records-{code}")
    validation = json.loads((work / "validation.population.json").read_bytes())
    fabric = validation["problems"][0]["problem"]["fabric"]["artifact"]
    path = work / "artifact-store" / fabric
    assert fault.loom_test_end_artifact_read(os.fsencode(path)) == 0
    assert_artifact_io(work, core.OwnerReason.FROZEN_MODEL_CONSTRUCTION,
                       "artifact_store_lookup:", "premature end")
    staged = {path.name: path.read_bytes() for path in (work / "roots").iterdir()}
    assert staged, "the earlier Train problem left no files to check on retry"
    record_pool = work / "construction-records"
    completed = {json.loads(path.read_bytes())["split"] for path in record_pool.glob("*.json")}
    assert "Train" in completed and "Validation" not in completed
    rebuilt = []
    lookup = corpus._ConstructionRecords.get_or_construct

    def observe(records, fields, construct, **options):
        def count_construction():
            rebuilt.append(fields["split"])
            return construct()
        return lookup(records, fields, count_construction, **options)

    with patch.object(corpus._ConstructionRecords, "get_or_construct", observe):
        retry = corpus.construct_roots(work, workers=1)
    assert rebuilt == [split.value for split in corpus.Split if split.value not in completed]
    assert retry.digest == reference.digest
    for digest, data in staged.items():
        assert (clean / "roots" / digest).read_bytes() == data
        assert (work / "roots" / digest).read_bytes() == data

    # Construction verified its starts from per-problem caches. A standalone
    # verification enters the process cache cold, fails during
    # AnnealingFailure replay alone, and leaves no receipt.
    assert train.adopt(clean).split is core.Split.TRAIN
    starts = work.with_name(work.name + "-starts")
    starts.mkdir()
    fault.loom_test_refuse_allocation(allocation)
    assert_resource_exhausted(
        lambda: reference.verify_starts(clean, workers=1, start_directory=starts), annealing)
    assert not train._inputs(clean, starts).location._receipt_path(train.digest).exists()
    reference.verify_starts(clean, workers=1, start_directory=starts)
    assert train.adopt(clean, starts).split is core.Split.TRAIN
    assert_publication_io(work.with_name("publication-io"), fault)


def verify_relocated(work):
    result = corpus.CorrectionCorpus.open(work)
    train = result.manifest(corpus.Split.TRAIN)
    validation = result.manifest(corpus.Split.VALIDATION)
    manifest = json.loads(train.canonical_bytes)
    view = core.EnvironmentView.project(codec.decode_config(manifest["config"]))
    adopted = train.adopt(work)
    environment = core.Environment(view, adopted, core.Split.TRAIN, core.EpisodeId(0, 0, 0, 0),
                                   view.identity)
    target = manifest["admitted"][0]["root_file_sha256"]
    _, restored = environment.reset(bytes.fromhex(target))
    assert restored.hex() == target
    holdout = json.loads(validation.canonical_bytes)["admitted"][0]["root_file_sha256"]
    assert (work / "roots" / holdout).is_file()
    for digest in (holdout, (work / "unused-root-digest").read_text()):
        try:
            environment.reset(bytes.fromhex(digest))
        except core.PreconditionError as error:
            assert error.reason is core.Failure.ROOT_MEMBERSHIP
        else:
            raise AssertionError("a file outside this split's admitted list was restored")
    (work / "roots" / target).write_bytes(b"corrupted")
    try:
        train.adopt(work)
    except ValueError as error:
        assert target in str(error)
    else:
        raise AssertionError("a corrupt content-addressed root was adopted")


def main():
    global core, corpus, codec
    args = arguments()
    if args.order is None:
        command = [sys.executable, "-I", __file__, *sys.argv[1:]]
        for order in ("torch-first", "core-first"):
            subprocess.run([*command, "--order", order], check=True)
        serial, concurrent = (args.work / order for order in ("torch-first", "core-first"))
        sys.path.insert(0, str(args.site.resolve(strict=True)))
        from loomml.train import _corpus_codec as codec, corpus
        first = corpus.CorrectionCorpus.open(serial)
        second = corpus.CorrectionCorpus.open(concurrent)
        assert first == second
        stale = args.work / "old-environment"
        stale.mkdir()
        for manifest in first.manifests:
            payload = json.loads(manifest.canonical_bytes)
            payload["environment_descriptor_version"] = "loom.ml.correction_environment 1.0"
            (stale / f"{manifest.split.value.lower()}.manifest.json").write_bytes(
                codec.canonical_bytes(payload),
            )
        try:
            corpus.CorrectionCorpus.open(stale)
        except ValueError as error:
            assert str(error) == "corpus environment descriptor mismatch"
        else:
            raise AssertionError("opened a corpus with the old environment descriptor")
        for a, b in zip(first.manifests, second.manifests, strict=True):
            assert receipt_starts(serial, a) == receipt_starts(concurrent, b)
        paths = [path.relative_to(serial) for path in (serial / "roots").iterdir()]
        assert len(list((serial / "roots").iterdir())) == len(list((concurrent / "roots").iterdir()))
        for path in paths:
            assert (serial / path).read_bytes() == (concurrent / path).read_bytes(), path

        # A cold process receives only digest-addressed content and the
        # three manifests. Neither staging files nor generator paths exist.
        relocated = args.work / "relocated"
        shutil.copytree(serial, relocated, ignore=shutil.ignore_patterns(
            "*.population.json", "*-requests.json", "synthetic-store", "train", "validation", "test",
            "construction-records",
        ))
        real_file = next((relocated / "roots").iterdir())
        extra = json.loads(real_file.read_bytes())
        extra["feasibility"] = "Unknown" if extra["feasibility"] == "WitnessKnown" else "WitnessKnown"
        data = json.dumps(extra, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(data).hexdigest()
        assert not (relocated / "roots" / digest).exists()
        (relocated / "roots" / digest).write_bytes(data)
        nested = relocated / "roots" / "logs"
        nested.mkdir()
        (nested / digest).write_bytes(data)
        (relocated / "unused-root-digest").write_text(digest)
        subprocess.run([*command, "--order", "core-first", "--relocated"], check=True)
        return

    sys.path.insert(0, str(args.site.resolve(strict=True)))
    if args.order == "torch-first":
        import torch
        import ray
    from loomml._core import correction as core
    from loomml.train import _corpus_codec as codec, corpus
    if args.resource_case:
        check = (assert_deterministic_reservation if args.resource_case == "address-space-limits"
                 else assert_incomplete_construction)
        check(args.work / args.resource_case)
        return
    if args.order == "core-first":
        assert "torch" not in sys.modules and "ray" not in sys.modules
        import torch
        import ray
    if args.relocated:
        verify_relocated(args.work / "relocated")
        return
    work = (args.work / args.order).resolve()
    fixture, store = stage(args, work)
    verify_roots(work, 1 if args.order == "torch-first" else 4, fixture, store)
    if args.order == "core-first":
        verify_rejections(work, fixture)
        verify_shared_start_directory(work, fixture)
        verify_temporary_violation_policy(fixture, store)
        verify_resource_cases(args, work, fixture)
    print(args.order, "verified correction corpus manifest and native construction")


if __name__ == "__main__":
    main()
