"""Build, relocate, and adopt a small corpus of actual Spatial problems."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("site", "fixture", "generator", "clang", "loom_cc", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--order", choices=("torch-first", "core-first"))
    parser.add_argument("--relocated", action="store_true")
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
            "schema": "loom.ml.correction_problem_population 1.0", "split": split.value,
            "config": config, "counterpart_config": fixture[counterpart_name],
            "environment_descriptor_version": view.identity.environment_descriptor,
            "generator_revision": corpus.native.generator_revision, "corpus_seed": 432,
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
    raw = b"".join(hashlib.sha256((work / f"{s}.manifest.json").read_bytes()).digest()
                   for s in ("train", "validation", "test"))
    assert result.digest == hashlib.sha256(raw).hexdigest()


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
    shutil.copytree(work, rejected, ignore=shutil.ignore_patterns("roots", "*.manifest.json"))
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

    write_populations(rejected, fixture, "overflow_config", "counterpart")
    overflow = corpus.construct_roots(rejected, workers=2).manifest(corpus.Split.TRAIN)
    payload = json.loads(overflow.canonical_bytes)
    assert not payload["admitted"] and len(payload["problems"]) == 1
    assert payload["rejected"] == [{
        "problem": payload["problems"][0]["problem"],
        "reason": {"kind": "InvalidProblem", "code": "FrozenInput"},
    }]


def verify_witness_failure(work, fixture, ordinary, listed):
    write_populations(work, fixture, "limited_config", "unrepresentable_calibration_counterpart")
    try:
        corpus.construct_roots(work, workers=2)
    except core.MalformedViewError as error:
        assert error.reason is core.Failure.COUNTERPART_CONFIG
    else:
        raise AssertionError("a shared calibration count exceeding native capacity was accepted")

    for counterpart_name in ("oversized_calibration_counterpart", "oversized_proposals_counterpart"):
        view, counterpart = write_populations(work, fixture, "limited_config", counterpart_name)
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
        if counterpart_name == "oversized_calibration_counterpart":
            try:
                view.validate_counterpart(counterpart)
            except core.OwnerInternalError as error:
                assert error.reason is core.Failure.OWNER_INTERNAL
                assert error.owner is core.OwnerReason.ANNEALING
            else:
                raise AssertionError("the calibration reservation exceeded scratch capacity")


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
    args = arguments()
    if args.order is None:
        command = [sys.executable, "-I", __file__, *sys.argv[1:]]
        for order in ("torch-first", "core-first"):
            subprocess.run([*command, "--order", order], check=True)
        serial, concurrent = (args.work / order for order in ("torch-first", "core-first"))
        paths = (
            *(path.relative_to(serial) for path in serial.glob("*.manifest.json")),
            *(path.relative_to(serial) for path in (serial / "roots").iterdir()),
        )
        assert len(list((serial / "roots").iterdir())) == len(list((concurrent / "roots").iterdir()))
        for path in paths:
            assert (serial / path).read_bytes() == (concurrent / path).read_bytes(), path

        # A cold process receives only digest-addressed content and the
        # three manifests. Neither staging files nor generator paths exist.
        relocated = args.work / "relocated"
        shutil.copytree(serial, relocated, ignore=shutil.ignore_patterns(
            "*.population.json", "*-requests.json", "synthetic-store", "train", "validation", "test",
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
    global core, corpus, codec
    from loomml._core import correction as core
    from loomml.train import _corpus_codec as codec, corpus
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
        verify_temporary_violation_policy(fixture, store)
    print(args.order, "verified correction corpus manifest and native construction")


if __name__ == "__main__":
    main()
