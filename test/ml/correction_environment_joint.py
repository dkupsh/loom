"""Exercise loomml._core.correction and loomml.env.correction on a real problem.

Usage: correction_environment_joint.py <loomml-site> <fixture-tool> <work-dir>

The fixture tool publishes one correction problem into a store under
<work-dir> and prints its exact configs and Artifact references. Every check
runs the real native environment, real threads, and a real os.fork(). The
checks run once per import order of torch, ray, and loomml, so _core's
statically linked MLIR and OR-Tools load and parse beside both runtimes.
"""

import argparse
import gc
import hashlib
import json
import os
import select
import signal
import subprocess
import sys
import threading
import types
import warnings
import weakref
from pathlib import Path

ORDERS = ("torch-first", "core-first")


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--order", choices=ORDERS)
    return parser.parse_args()


ARGUMENTS = parse_arguments()
if ARGUMENTS.order is None:
    for order in ORDERS:
        subprocess.run(
            [sys.executable, "-I", __file__, *sys.argv[1:], "--order", order],
            check=True,
        )
    sys.exit(0)

sys.path.insert(0, str(ARGUMENTS.site.resolve(strict=True)))
if ARGUMENTS.order == "torch-first":
    import ray  # noqa: E402, F401
    import torch  # noqa: E402, F401

import numpy as np  # noqa: E402

from loomml._core import correction as core  # noqa: E402
from loomml.env import correction as env  # noqa: E402

if ARGUMENTS.order == "core-first":
    assert "torch" not in sys.modules and "ray" not in sys.modules
    import ray  # noqa: E402, F401
    import torch  # noqa: E402, F401

STEP_INFO = {
    env.PROBE_OUTCOME: core.ProbeOutcome,
    env.RESOLUTION: core.Resolution,
    env.ENERGY_DIFFERENCE_SIGN: core.DifferenceSign,
    env.ENDING: (core.Ending, type(None)),
    env.HANDOFF: (core.Handoff, type(None)),
}
TERMINAL_INFO = {
    env.OBJECTIVE: tuple,
    env.VIOLATIONS: tuple,
    env.QUALITY_TARGET: float,
    env.QUALITY_TARGET_PRESENT: bool,
}
HIDDEN_TYPES = (
    core.FeasibilityLabel,
    core.RootRecord,
    core.PreparedRoot,
    core.Corpus,
    core.RootRecipe,
    core.ProblemRef,
)


class Fixture:
    def __init__(self, work):
        store = work / "store"
        store.mkdir(parents=True, exist_ok=True)
        output = subprocess.run(
            [str(ARGUMENTS.fixture), str(store)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        fixture = json.loads(output)
        self.config = config_bytes(fixture["config"])
        self.counterpart = config_bytes(fixture["counterpart"])
        self.unbounded = config_bytes(fixture["unbounded_config"])
        self.step_limited = config_bytes(fixture["step_limited_config"])
        problem = fixture["problem"]
        self.problem = core.ProblemRef(
            *(
                reference(problem[name])
                for name in (
                    "dataflow",
                    "tech_mapping",
                    "fabric",
                    "constraints",
                    "physical_timing_profile",
                )
            ),
            bytes.fromhex(problem["physical_timing_digest"]),
        )
        self.store = core.ArtifactStore(str(store))
        self.view = core.EnvironmentView.project(self.config)


def config_bytes(value):
    return core.ConfigBytes(
        bytes.fromhex(value["descriptor"]),
        bytes.fromhex(value["bytes"]),
        bytes.fromhex(value["digest"]),
    )


def reference(value):
    return core.ArtifactRootReference(
        value["schema_identity"],
        tuple(value["schema_version"]),
        bytes.fromhex(value["artifact"]),
    )


def raises(error_type, reason, call):
    """Classify only by exception type and native discriminant."""
    try:
        call()
    except core.CorrectionError as error:
        assert type(error) is error_type, (type(error), error_type)
        assert error.reason == reason, (error.reason, reason)
        # The published table is the classification the binding raises.
        assert reason is None or core.FAILURE_EXCEPTIONS[reason] is error_type
        return error
    raise AssertionError(f"expected {error_type.__name__}")


def snapshot(observation):
    return {name: array.copy() for name, array in observation.items()}


def same(left, right):
    return left.keys() == right.keys() and all(
        left[name].dtype == right[name].dtype
        and np.array_equal(left[name], right[name])
        for name in left
    )


def check_observation(observation):
    members = {
        name: (dtype, length)
        for name, dtype, length in (*core.OBSERVATION_MEMBERS, core.ENVIRONMENT_CLOCK_MEMBER)
    }
    assert observation.keys() == members.keys() == env.OBSERVATION_SPACE.keys()
    for name, array in observation.items():
        dtype, length = members[name]
        assert isinstance(array, np.ndarray) and array.ndim == 1, name
        assert array.dtype == np.dtype(dtype), (name, array.dtype)
        assert length is None or array.shape == (length,), name
        # A zero-copy view over native buffers, never writable from Python.
        assert not array.flags.writeable and not array.flags.owndata, name
    assert env.OBSERVATION_SPACE.contains(observation)


def check_no_hidden(value):
    assert not isinstance(value, HIDDEN_TYPES), type(value)
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str), key
            check_no_hidden(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            check_no_hidden(item)


def check_step_info(info, terminated):
    expected = dict(STEP_INFO)
    if terminated:
        expected.update(TERMINAL_INFO)
    assert info.keys() == expected.keys(), info.keys()
    for name, kind in expected.items():
        assert isinstance(info[name], kind), (name, info[name])
    assert (info[env.ENDING] is not None) == terminated
    if terminated:
        assert len(info[env.VIOLATIONS]) == 8
        assert all(isinstance(code, int) for code in info[env.OBJECTIVE])
        if not info[env.QUALITY_TARGET_PRESENT]:
            assert info[env.QUALITY_TARGET] == 0.0
    check_no_hidden(info)


def anchor_state(observation):
    """The one anchor's domain size and whether it is bound."""
    movable = np.flatnonzero(observation["node_movable"] == 1)
    assert movable.size == 1, movable
    node = int(movable[0])
    return int(observation["node_domain_size"][node]), bool(
        observation["node_bound"][node] == 1
    )


class Trajectory:
    """Runs episodes and records everything a policy or controller sees."""

    def __init__(self, gym_env):
        self.gym_env = gym_env

    def episode(self, root, values):
        observation, info = self.gym_env.reset(options={env.START_ROOT: root})
        record = [(snapshot(observation), info)]
        for value in values:
            observation, reward, terminated, truncated, info = self.gym_env.step(
                np.array([0, value], np.int32)
            )
            assert truncated is False
            record.append((snapshot(observation), reward, terminated, info))
            if terminated:
                return record
        raise AssertionError("episode did not terminate")


def encode_reference(reference):
    return {
        "schema_identity": reference.schema_identity,
        "schema_version": list(reference.schema_version),
        "artifact": reference.artifact.hex(),
    }


PROBLEM_FIELDS = ("dataflow", "tech_mapping", "fabric", "constraints",
                  "physical_timing_profile")
RECIPES = {
    core.RecipeKind.EMPTY: core.RootRecipe.empty,
    core.RecipeKind.RESTART_START: core.RootRecipe.restart_start,
    core.RecipeKind.ANNEALING_FAILURE: core.RootRecipe.annealing_failure,
}


def encode_record(record):
    """A test-local root file codec over the record's persisted fields."""
    problem, replay = record.problem, record.replay
    return json.dumps(
        {
            "problem": {
                **{name: encode_reference(getattr(problem, name))
                   for name in PROBLEM_FIELDS},
                "physical_timing_digest": problem.physical_timing_digest.hex(),
            },
            "recipe": [record.recipe.kind.name, record.recipe.restart_ordinal],
            "replay": {
                "spatial_config_descriptor": replay.spatial_config_descriptor,
                "spatial_config_digest": replay.spatial_config_digest.hex(),
                "freeze_descriptor": replay.freeze_descriptor,
                "objective_registry": replay.objective_registry,
                "objective_registry_version": list(replay.objective_registry_version),
                "physical_timing_profile": encode_reference(
                    replay.physical_timing_profile),
                "physical_timing_digest": replay.physical_timing_digest.hex(),
                "correction_descriptor": replay.correction_descriptor,
            },
            "objective_codes": record.objective_codes,
            "quality_anchor": record.quality_anchor,
            "feasibility": record.feasibility.name,
        },
        sort_keys=True,
    ).encode()


def decode_record(data, record_type=None):
    record_type = record_type or core.RootRecord
    value = json.loads(data)
    problem, replay = value["problem"], value["replay"]
    kind, ordinal = value["recipe"]
    return record_type(
        core.ProblemRef(
            *(reference(problem[name]) for name in PROBLEM_FIELDS),
            bytes.fromhex(problem["physical_timing_digest"]),
        ),
        RECIPES[core.RecipeKind[kind]](ordinal),
        core.RootReplay(
            replay["spatial_config_descriptor"],
            bytes.fromhex(replay["spatial_config_digest"]),
            replay["freeze_descriptor"],
            replay["objective_registry"],
            tuple(replay["objective_registry_version"]),
            reference(replay["physical_timing_profile"]),
            bytes.fromhex(replay["physical_timing_digest"]),
            replay["correction_descriptor"],
        ),
        value["objective_codes"],
        [tuple(pair) for pair in value["quality_anchor"]],
        core.FeasibilityLabel[value["feasibility"]],
    )


def replay(fixture, files):
    return core.Corpus.replay(
        fixture.view,
        fixture.view.identity,
        fixture.config,
        fixture.counterpart,
        core.Split.TRAIN,
        [(hashlib.sha256(data).digest(), data) for data in files],
        decode_record,
        fixture.store,
        core.Corpus.current_replay(),
    )


def adopt(fixture, files, starts):
    return core.Corpus.adopt(
        fixture.view,
        fixture.view.identity,
        fixture.config,
        fixture.counterpart,
        core.Split.TRAIN,
        [(hashlib.sha256(data).digest(), data, start) for data, start in zip(files, starts)],
        decode_record,
        fixture.store,
        core.Corpus.current_replay(),
    )


def prepare(fixture):
    view, problem, store = fixture.view, fixture.problem, fixture.store
    roots = [
        core.prepare_root(view, problem, recipe, store)
        for recipe in (core.RootRecipe.empty(0), core.RootRecipe.restart_start(0))
    ]
    assert all(isinstance(root, core.PreparedRoot) for root in roots)
    return roots


LABELS = (core.FeasibilityLabel.UNKNOWN, core.FeasibilityLabel.WITNESS_KNOWN)


def root_files(fixture, labels=LABELS):
    return [encode_record(root.record(label)) for root, label in zip(prepare(fixture), labels)]


def build(fixture, labels=LABELS):
    """Adopts Empty and RestartStart roots from the starts their replay persists."""
    files = root_files(fixture, labels)
    roots = [hashlib.sha256(data).digest() for data in files]
    replayed = replay(fixture, files)
    return adopt(fixture, files, [replayed.root(root).start for root in roots]), roots


def check_persisted_starts(fixture, corpus, roots):
    """A restored start re-encodes to its bytes and resets to the replayed
    observation; adoption refuses a start that does not restore its root."""
    files = root_files(fixture)
    replayed = replay(fixture, files)
    starts = [corpus.root(root).start for root in roots]
    assert starts == [replayed.root(root).start for root in roots]
    for root in roots:
        observations = [
            snapshot(create(fixture, admitted).reset(root)[0]) for admitted in (replayed, corpus)
        ]
        assert same(*observations)
    empty, restart = starts
    for start in (restart[:-1], restart + b"\0", restart[:len(restart) // 2], empty):
        raises(core.PreconditionError, core.Failure.MALFORMED_START,
               lambda: adopt(fixture, files[1:], [start]))


def check_persisted_records(fixture):
    """Adoption validates decoded records, not regenerated ones."""
    correction, annealing = core.Corpus.current_replay()
    for descriptors in ((correction, ""), ("loom.spatial_pnr.correction 2.2", annealing)):
        raises(core.PreconditionError, core.Failure.REPLAY_DESCRIPTOR,
               lambda: core.Corpus.replay(
                   fixture.view, fixture.view.identity, fixture.config,
                   fixture.counterpart, core.Split.TRAIN, [], None, fixture.store, descriptors,
               ))

    restart = prepare(fixture)[1].record(core.FeasibilityLabel.UNKNOWN)
    record = json.loads(encode_record(restart))
    assert decode_record(encode_record(restart)).recipe == restart.recipe
    for field, alter, reason in (
        ("objective_codes", lambda v: [v[0] + 1, *v[1:]], core.Failure.OBJECTIVE),
        ("quality_anchor", lambda v: [[v[0][0], v[0][1] + 1], *v[1:]],
         core.Failure.QUALITY_ANCHOR),
        ("replay", lambda v: v | {"freeze_descriptor": v["freeze_descriptor"] + "."},
         core.Failure.REPLAY_DESCRIPTOR),
    ):
        altered = json.dumps(record | {field: alter(record[field])}).encode()
        raises(core.PreconditionError, reason, lambda: replay(fixture, [altered]))

    class Unreadable(Exception):
        pass

    def refuse(data):
        raise Unreadable

    try:
        core.Corpus.replay(
            fixture.view, fixture.view.identity, fixture.config,
            fixture.counterpart, core.Split.TRAIN,
            [(hashlib.sha256(b"x").digest(), b"x")], refuse, fixture.store,
            core.Corpus.current_replay(),
        )
    except Unreadable:
        pass
    else:
        raise AssertionError("the decoder's exception was not rethrown")
    files = [encode_record(restart)]
    for decoder, reason in ((42, core.Failure.PRECONDITION),
                            (None, core.Failure.PRECONDITION),
                            (lambda data: data, core.Failure.MALFORMED_ROOT)):
        raises(core.PreconditionError, reason, lambda: core.Corpus.replay(
            fixture.view, fixture.view.identity, fixture.config,
            fixture.counterpart, core.Split.TRAIN,
            [(hashlib.sha256(data).digest(), data) for data in files], decoder,
            fixture.store, core.Corpus.current_replay()))
    raises(
        core.PreconditionError,
        core.Failure.ROOT_DIGEST,
        lambda: core.Corpus.replay(
            fixture.view, fixture.view.identity, fixture.config,
            fixture.counterpart, core.Split.TRAIN,
            [(hashlib.sha256(b"y").digest(), b"x")], decode_record, fixture.store,
            core.Corpus.current_replay(),
        ),
    )


def create(fixture, corpus, index=0):
    return core.Environment(
        fixture.view,
        corpus,
        core.Split.TRAIN,
        core.EpisodeId(7, 1, index, 0),
        fixture.view.identity,
    )


def check_outcomes_as_data(fixture):
    rejected = core.prepare_root(
        fixture.view,
        fixture.problem,
        core.RootRecipe.annealing_failure(0),
        fixture.store,
        fixture.counterpart,
    )
    assert isinstance(rejected, core.RootRejection)
    assert rejected.reason == core.Failure.ANNEALING_FEASIBLE


class Disguised(int):
    """An int that converts to another value than it holds."""

    def __int__(self):
        return 1

    __index__ = __int__


class DisguisedPair(list):
    """A list that always reports two items: a stored pair iterates as (0, 1),
    and a stored triple iterates as all three."""

    def __len__(self):
        return 2

    def __iter__(self):
        stored = list.__len__(self)
        return iter([0, 1]) if stored == 2 else list.__iter__(self)


def check_episodes(fixture, corpus, roots):
    native = create(fixture, corpus)
    gym_env = env.CorrectionEnv(native)
    empty, restart = roots

    observation, info = gym_env.reset(options={env.START_ROOT: restart})
    assert info == {env.ROOT_SHA256: restart}
    check_observation(observation)
    check_no_hidden(info)
    initial = snapshot(observation)
    domain, bound = anchor_state(observation)
    assert domain == 2 and bound

    # An unsupported action is refused before any mutation or work charge,
    # whatever the width of its integers.
    for anchor, value, dtype in (
        (5, 0, np.int32),
        (-1, 0, np.int64),
        (0, 2, np.int16),
        (0, 1 << 40, np.int64),
        (0, 1 << 63, np.uint64),
    ):
        error = raises(
            core.UnsupportedActionError,
            None,
            lambda: gym_env.step(np.array([anchor, value], dtype)),
        )
        assert (error.anchor, error.value) == (anchor, value)
    error = raises(core.UnsupportedActionError, None, lambda: native.step(1 << 70, 0))
    assert (error.anchor, error.value) == (1 << 70, 0)
    for anchor, value in ((0, True), (0, Disguised(999)), (False, 1), (0, 1.0),
                          ("0", 1), (None, 0)):
        raises(core.PreconditionError, core.Failure.PRECONDITION,
               lambda: native.step(anchor, value))
    for call in (
        lambda: gym_env.step(np.array([0.0, 1.0])),
        lambda: gym_env.reset(seed=4.2),
        lambda: gym_env.reset(options={"seed": 1}),
        lambda: gym_env.reset(options={env.START_ROOT: None}),
        lambda: gym_env.reset(options={env.START_ROOT: restart.hex()}),
    ):
        raises(core.PreconditionError, core.Failure.PRECONDITION, call)
    raises(core.PreconditionError, core.Failure.PRECONDITION,
           lambda: gym_env.np_random)
    # Type checks run no caller code, even through a metaclass, and refuse
    # before the native call.
    episode = native.next_episode
    for call in (
        lambda: gym_env.step([0, LoudInt(1)]),
        lambda: gym_env.step(LoudList([0, 1])),
        lambda: gym_env.reset(seed=LoudInt(1)),
        lambda: native.reset("not a digest"),
        lambda: native.reset(bytearray(32)),
        lambda: native.reset(LoudDigest(restart)),
    ):
        raises(core.PreconditionError, core.Failure.PRECONDITION, call)
    assert native.next_episode == episode and LoudMeta.calls == 0
    # The wrapper holds nothing but its native instance.
    assert vars(gym_env).keys() == {"_environment"}
    assert same(initial, snapshot(observation))
    current = None
    for value in range(domain):
        try:
            observation, reward, terminated, truncated, info = gym_env.step(
                np.array([0, value], np.int32)
            )
        except core.UnsupportedActionError as error:
            assert (error.anchor, error.value) == (0, value)
            current = value
            continue
        break
    assert current is not None and not terminated
    check_step_info(info, False)
    assert info[env.PROBE_OUTCOME] == core.ProbeOutcome.COMMITTED
    # The retained copy is intact after the next state change.
    assert not same(initial, snapshot(observation))
    restored, _ = gym_env.reset(options={env.START_ROOT: restart})
    assert same(initial, restored)

    # A feasible ending carries its quality target, an infeasible one does not.
    trajectory = Trajectory(gym_env)
    feasible_actions = [1 - current, current] * 3
    infeasible_actions = [0, 1] * 3
    feasible = trajectory.episode(restart, feasible_actions)
    infeasible = trajectory.episode(empty, infeasible_actions)
    for record in (feasible, infeasible):
        for _, _, terminated, step_info in record[1:]:
            check_step_info(step_info, terminated)
    final = feasible[-1][3]
    assert final[env.QUALITY_TARGET_PRESENT] is True
    assert 0.0 < final[env.QUALITY_TARGET] <= 1.0
    assert final[env.VIOLATIONS] == (0,) * 8
    final = infeasible[-1][3]
    assert final[env.QUALITY_TARGET_PRESENT] is False
    assert any(final[env.VIOLATIONS])
    statistics = native.reset_statistics
    assert (statistics.restores, statistics.draws) == (4, 0)
    assert native.next_episode == core.EpisodeId(7, 1, 0, 4)

    # Any pair of integer ordinals is an action, whatever their types.
    gym_env.reset(options={env.START_ROOT: empty})
    for action in ([np.uint64(0), 0], (np.int8(0), np.uint16(1))):
        assert env.ACTION_SPACE.contains(np.asarray(action, np.int32))
        info = gym_env.step(action)[4]
        assert info[env.PROBE_OUTCOME] == core.ProbeOutcome.COMMITTED, action
    for action in ([0.0, 1.0], [True, 0], [0], np.zeros((1, 2), np.int32), 7,
                   {0: 8, 1: 9}, {0, 1}, iter([0, 1]), (o for o in (0, 1)),
                   np.array([0.0, 1.0]), [np.bool_(False), 0], "01",
                   [0, np.timedelta64(1, "ns")], [0, np.timedelta64(1, "D")],
                   np.array([0, 1], "m8[ns]"),
                   np.ma.masked_array([0, 1], [False, True], np.int32),
                   [0, Disguised(999)], DisguisedPair([0, 999]),
                   DisguisedPair([0, 1, 2])):
        raises(core.PreconditionError, core.Failure.PRECONDITION,
               lambda: gym_env.step(action))

    # Observation views keep their native owner alive.
    observation, _ = gym_env.reset(options={env.START_ROOT: empty})
    copy = snapshot(observation)
    del gym_env, native, trajectory
    assert same(copy, observation)
    return [
        (restart, feasible_actions, feasible),
        (empty, infeasible_actions, infeasible),
    ]


def check_hidden_labels(fixture, observed, roots):
    """Swapping every feasibility label changes nothing a consumer sees.

    The label is part of the root file, so the swapped files have other
    SHA-256 identifiers; everything else must be identical."""
    labels = (core.FeasibilityLabel.WITNESS_KNOWN, core.FeasibilityLabel.UNKNOWN)
    corpus, swapped = build(fixture, labels)
    assert set(swapped).isdisjoint(roots)
    trajectory = Trajectory(env.CorrectionEnv(create(fixture, corpus)))
    for root, actions, expected in observed:
        relabeled = swapped[roots.index(root)]
        replayed = trajectory.episode(relabeled, actions)
        assert len(replayed) == len(expected)
        assert same(replayed[0][0], expected[0][0])
        assert replayed[0][1] == {env.ROOT_SHA256: relabeled}
        for left, right in zip(replayed[1:], expected[1:]):
            assert same(left[0], right[0])
            assert left[1:] == right[1:], (left[1:], right[1:])


def check_failure_table():
    """Every native reason maps to exactly one typed exception family."""
    table = core.FAILURE_EXCEPTIONS
    assert set(table) == set(core.Failure)
    families = {
        core.PreconditionError, core.MalformedViewError,
        core.FingerprintMismatchError, core.OwnerInternalError,
        core.ResourceExhaustedError, core.ArtifactIOError,
    }
    assert set(table.values()) == families
    assert all(issubclass(family, core.CorrectionError) for family in families)
    assert {reason for reason, family in table.items()
            if family is core.OwnerInternalError} == {
        core.Failure.OWNER_INTERNAL, core.Failure.REWARD_CAPACITY}
    assert table[core.Failure.RESOURCE_EXHAUSTED] is core.ResourceExhaustedError
    assert table[core.Failure.ARTIFACT_IO] is core.ArtifactIOError
    assert core.Failure.ANNEALING_FEASIBLE in core.ROOT_REJECTION_REASONS
    assert all(table[reason] is core.PreconditionError
               for reason in core.ROOT_REJECTION_REASONS)


def check_episode_steps(fixture):
    """The fewest steps of an exhaustive run is the smaller ending threshold."""
    # Step limit 4 and no-progress limit 3, then step limit 2.
    assert fixture.view.episode_steps(2) == (3, 4)
    assert core.EnvironmentView.project(fixture.step_limited).episode_steps(2) == (2, 2)


def check_owner_internal(fixture):
    """A step limit beyond the native decision capacity is an owner failure."""
    view = core.EnvironmentView.project(fixture.unbounded)
    error = raises(
        core.OwnerInternalError,
        core.Failure.OWNER_INTERNAL,
        lambda: core.prepare_root(
            view, fixture.problem, core.RootRecipe.empty(0), fixture.store),
    )
    assert error.owner == core.OwnerReason.CORRECTION


def check_failures(fixture, corpus, roots):
    view = fixture.view
    native = create(fixture, corpus)
    precondition = core.PreconditionError
    raises(precondition, core.Failure.PRECONDITION, lambda: native.step(0, 0))
    raises(precondition, core.Failure.PRECONDITION, lambda: native.reset())
    raises(
        precondition,
        core.Failure.ROOT_MEMBERSHIP,
        lambda: native.reset(hashlib.sha256(b"not admitted").digest()),
    )
    # The same discriminant from another native path and diagnostic.
    raises(
        precondition,
        core.Failure.ROOT_MEMBERSHIP,
        lambda: native.install_distribution(
            view.identity,
            core.Split.TRAIN,
            [hashlib.sha256(b"not admitted").digest()],
            lambda stream: roots[0],
        ),
    )
    assert native.reset_statistics.restores == 0
    raises(
        core.MalformedViewError,
        core.Failure.SLOT_SEARCH,
        lambda: core.EnvironmentView.project(fixture.counterpart),
    )
    raises(
        core.MalformedViewError,
        core.Failure.MALFORMED_VIEW,
        lambda: core.EnvironmentView.adopt(
            "loom.ml.correction_environment 1.0", view.canonical_bytes, fixture.config
        ),
    )
    adopted = core.EnvironmentView.adopt(
        core.ENVIRONMENT_DESCRIPTOR, view.canonical_bytes, fixture.config
    )
    assert adopted.identity == view.identity
    foreign = core.EnvironmentIdentity(
        view.identity.fingerprint,
        view.identity.config_digest,
        view.identity.environment_descriptor + ".changed",
    )
    mismatch = core.FingerprintMismatchError
    raises(
        mismatch,
        core.Failure.FINGERPRINT_MISMATCH,
        lambda: core.Environment(
            view, corpus, core.Split.TRAIN, core.EpisodeId(7, 1, 0, 0), foreign
        ),
    )
    raises(
        mismatch,
        core.Failure.FINGERPRINT_MISMATCH,
        lambda: native.install_distribution(
            foreign, core.Split.TRAIN, roots, lambda stream: roots[0]
        ),
    )
    raises(
        precondition,
        core.Failure.SPLIT_MISMATCH,
        lambda: core.Environment(
            view, corpus, core.Split.TEST, core.EpisodeId(7, 1, 0, 0), view.identity
        ),
    )


def check_distribution(fixture, corpus, roots):
    native = create(fixture, corpus)
    retained = []

    def draw(stream):
        retained.append(stream)
        return roots[stream.next_bounded(len(roots))]

    native.install_distribution(fixture.view.identity, core.Split.TRAIN, roots, draw)
    _, drawn = native.reset()
    assert drawn in roots
    statistics = native.reset_statistics
    assert (statistics.restores, statistics.draws) == (1, 1)
    assert statistics.random_words >= 1
    raises(core.PreconditionError, core.Failure.PRECONDITION, retained[0].next_u64)

    class Refusal(Exception):
        pass

    def refuse(stream):
        raise Refusal

    native.install_distribution(fixture.view.identity, core.Split.TRAIN, roots, refuse)
    try:
        native.reset()
    except Refusal:
        pass
    else:
        raise AssertionError("the training owner's exception was not rethrown")
    native.install_distribution(
        fixture.view.identity, core.Split.TRAIN, roots, lambda stream: b"short"
    )
    raises(core.PreconditionError, core.Failure.DISTRIBUTION, native.reset)
    # A bytes subclass is not a digest, and its own code never runs.
    for digest in (LoudDigest(b"short"), LoudDigest(roots[0])):
        native.install_distribution(
            fixture.view.identity, core.Split.TRAIN, roots,
            lambda stream, digest=digest: digest)
        raises(core.PreconditionError, core.Failure.DISTRIBUTION, native.reset)
    assert LoudDigest.calls == 0

    # A missing callable is refused and keeps the installed draw.
    native.install_distribution(
        fixture.view.identity, core.Split.TRAIN, roots, lambda stream: roots[1])
    for draw in (42, None):
        raises(core.PreconditionError, core.Failure.PRECONDITION,
               lambda: native.install_distribution(
                   fixture.view.identity, core.Split.TRAIN, roots, draw))
    assert native.reset()[1] == roots[1]

    # The stream belongs to the owning thread even while its draw runs.
    foreign = {}

    def lend(stream):
        def use():
            try:
                stream.next_u64()
                foreign["result"] = "admitted"
            except core.PreconditionError as error:
                foreign["result"] = error.reason
        worker = threading.Thread(target=use)
        worker.start()
        worker.join()
        return roots[stream.next_bounded(len(roots))]

    native.install_distribution(fixture.view.identity, core.Split.TRAIN, roots, lend)
    foreign_bound = {}

    def lend_bound(stream):
        def use():
            try:
                stream.next_bounded(LoudIndex(2))
                foreign_bound["result"] = "admitted"
            except core.PreconditionError as error:
                foreign_bound["result"] = error.reason
        worker = threading.Thread(target=use)
        worker.start()
        worker.join()
        for bound in (LoudIndex(2), 2.0, -1, 1 << 64):
            raises(core.PreconditionError, core.Failure.PRECONDITION,
                   lambda: stream.next_bounded(bound))
        return roots[stream.next_bounded(len(roots))]
    words = native.reset_statistics.random_words
    native.reset()
    assert foreign["result"] == core.Failure.PRECONDITION
    assert native.reset_statistics.random_words == words + 1
    native.install_distribution(
        fixture.view.identity, core.Split.TRAIN, roots, lend_bound)
    native.reset()
    assert foreign_bound["result"] == core.Failure.PRECONDITION
    assert LoudIndex.calls == 0


class LoudMeta(type):
    """A metaclass whose hash and equality are caller code."""

    calls = 0

    def __hash__(cls):
        LoudMeta.calls += 1
        raise RuntimeError("caller code ran")

    def __eq__(cls, other):
        LoudMeta.calls += 1
        raise RuntimeError("caller code ran")


class LoudInt(int, metaclass=LoudMeta):
    pass


class LoudList(list, metaclass=LoudMeta):
    pass


class LoudIndex(int):
    """An int whose index conversion is caller code."""

    calls = 0

    def __index__(self):
        LoudIndex.calls += 1
        raise RuntimeError("caller code ran")

    __int__ = __index__


class LoudKey(str):
    """A str key that raises from every method a formatter could call."""

    def __repr__(self):
        raise RuntimeError("caller code ran")

    __str__ = __repr__


class LoudDigest(bytes):
    """A digest that reports another length than it stores."""

    calls = 0

    def __len__(self):
        LoudDigest.calls += 1
        return 32


CANDIDATE_COLUMNS = {
    "occurrence": np.int32,
    "context": np.int16,
    "context_state": np.int8,
    "supported": np.bool_,
}


def check_candidate_sets(fixture, corpus, roots):
    """Candidate sets come from the native owner for the observation copy a
    policy scored, and a copy is checked before the native builder reads it."""
    native = create(fixture, corpus)
    gym_env = env.CorrectionEnv(native)
    empty, restart = roots
    observed = {}
    for root in roots:
        observation, _ = gym_env.reset(options={env.START_ROOT: root})
        domain, bound = anchor_state(observation)
        copy = env.contract_observation(snapshot(observation))
        candidates = core.candidate_set(copy, 0)
        assert candidates.keys() == CANDIDATE_COLUMNS.keys() | {"features"}
        for name, dtype in CANDIDATE_COLUMNS.items():
            assert candidates[name].dtype == dtype and candidates[name].shape == (domain,)
        features = candidates["features"]
        assert features.dtype == np.float32 and features.shape == (domain, 11)
        # Every value but the current binding is supported.
        assert int(candidates["supported"].sum()) == domain - int(bound)
        live = core.candidate_set(env.contract_observation(observation), 0)
        assert all(np.array_equal(live[name], candidates[name]) for name in live)
        observed[root] = (copy, {name: array.copy() for name, array in candidates.items()})
        for anchor in (1, -1, True, 1.0):
            raises(core.PreconditionError, core.Failure.PRECONDITION,
                   lambda: core.candidate_set(copy, anchor))

    # The scored copy keeps its candidates after the environment moves on.
    copy, expected = observed[restart]
    supported = int(np.flatnonzero(expected["supported"])[0])
    full, _ = gym_env.reset(options={env.START_ROOT: restart})
    full = snapshot(full)
    gym_env.step([0, supported])
    again = core.candidate_set(copy, 0)
    assert all(np.array_equal(again[name], expected[name]) for name in again)

    def altered(**members):
        return {**copy, **members}

    def unaligned(array):
        raw = np.frombuffer(array.tobytes(), np.uint8)
        buffer = np.zeros(raw.size + 1, np.uint8)
        buffer[1:] = raw
        return buffer[1:].view(array.dtype)

    # Unaligned and strided columns are read by value and give the same set.
    def packed(array):
        # A field of a packed record: a byte stride that is not a multiple of
        # the element size.
        record = np.zeros(array.size, np.dtype([("pad", np.uint8), ("value", array.dtype)]))
        record["value"] = array
        return record["value"]

    shifted = {name: unaligned(array) for name, array in copy.items()}
    strided = {name: np.repeat(array, 2)[::2] for name, array in copy.items()}
    fields = {name: packed(array) for name, array in copy.items()}
    assert not shifted["node_fan_in"].flags.aligned
    assert not strided["node_fan_in"].flags.c_contiguous
    assert fields["node_domain_size"].strides == (5,)
    for layout in (shifted, strided, fields):
        moved = core.candidate_set(layout, 0)
        assert all(np.array_equal(moved[name], expected[name]) for name in moved)

    contained_in = np.int8(3)  # CorrectionArcKind::ContainedIn
    parent_of = dict(zip(copy["arc_source"][copy["arc_kind"] == contained_in].tolist(),
                         copy["arc_target"][copy["arc_kind"] == contained_in].tolist()))
    # A PE in the anchor's domain whose contexts exceed the ordinal width,
    # with the anchor's domain size grown to match so only the width differs.
    candidate_occurrences = set(expected["occurrence"].tolist())
    pe = parent_of[min(candidate_occurrences)]
    on_pe = sum(parent_of.get(occurrence) == pe for occurrence in candidate_occurrences)
    wide = copy["node_context_capacity"].copy()
    grown = copy["node_domain_size"].copy()
    anchor_node = int(np.flatnonzero(copy["node_movable"] == 1)[0])
    grown[anchor_node] += on_pe * (40000 - int(wide[pe]))
    wide[pe] = 40000
    unpaired = copy["node_context_occupied"].copy()
    unpaired[pe] = -1

    kind = copy["node_kind"]
    arc_target = copy["arc_target"].copy()
    arc_target[0] = len(kind)
    domain = copy["node_domain_size"].copy()
    domain[domain > 0] += 1
    exclusions = {
        "domain_exclusion_anchor": np.array([0], np.int32),
        "domain_exclusion_occurrence": np.array([0], np.int32),
        "domain_exclusion_context": np.array([999], np.int16),
    }
    for malformed in (
        [copy], dict(list(copy.items())[:-1]), {**copy, "extra": copy["global"]}, full,
        altered(node_kind=copy["node_kind"].astype(np.int16)),
        altered(node_kind=copy["node_kind"][:-1]),
        altered(node_kind=copy["node_kind"].tolist()),
        altered(node_kind=np.ma.masked_array(copy["node_kind"])),
        altered(node_kind=np.full_like(copy["node_kind"], 42)),
        altered(arc_target=arc_target),
        altered(**{"global": copy["global"][:-1]}),
        altered(class_support=copy["class_support"][:-1]),
        altered(node_domain_size=domain),
        altered(node_context_capacity=wide, node_domain_size=grown),
        altered(node_context_occupied=unpaired),
        altered(**exclusions),
        {LoudKey(name): value for name, value in copy.items()},
    ):
        raises(core.PreconditionError, core.Failure.PRECONDITION,
               lambda: core.candidate_set(malformed, 0))

    # Support is validated inside the ownership guard, without caller code.
    for support in (LoudList(roots), iter(roots), [roots[0], LoudDigest(roots[1])],
                    [roots[0], bytearray(roots[1])], roots[0]):
        raises(core.PreconditionError, core.Failure.PRECONDITION,
               lambda: native.install_distribution(
                   fixture.view.identity, core.Split.TRAIN, support,
                   lambda stream: roots[0]))
    native.install_distribution(fixture.view.identity, core.Split.TRAIN,
                                tuple(roots), lambda stream: roots[0])
    assert LoudMeta.calls == 0 and LoudDigest.calls == 0


def check_seed_inert(fixture, corpus, roots):
    """A framework seed changes no draw and creates no Python state, so the
    native episode-keyed stream alone selects roots."""
    outcomes = []
    for seed in (None, 42, np.int64(7)):
        native = create(fixture, corpus)
        native.install_distribution(
            fixture.view.identity, core.Split.TRAIN, roots,
            lambda stream: roots[stream.next_bounded(len(roots))])
        gym_env = env.CorrectionEnv(native)
        observation, info = gym_env.reset(seed=seed)
        assert vars(gym_env).keys() == {"_environment"}
        statistics = native.reset_statistics
        outcomes.append((info[env.ROOT_SHA256], snapshot(observation),
                         statistics.draws, statistics.random_words,
                         native.next_episode))
    for root, observation, draws, words, episode in outcomes[1:]:
        assert (root, draws, words, episode) == (
            outcomes[0][0], outcomes[0][2], outcomes[0][3], outcomes[0][4])
        assert same(observation, outcomes[0][1])
    # A refused override or malformed options consume nothing.
    native = create(fixture, corpus)
    native.install_distribution(
        fixture.view.identity, core.Split.TRAIN, roots, lambda stream: roots[0])
    gym_env = env.CorrectionEnv(native)
    for options in ({env.START_ROOT: None}, False, [(env.START_ROOT, roots[0])],
                    {1: 0, "unknown": 0}, {LoudKey("unknown"): 0},
                    types.MappingProxyType({env.START_ROOT: roots[0]})):
        raises(core.PreconditionError, core.Failure.PRECONDITION,
               lambda: gym_env.reset(options=options))
    statistics = native.reset_statistics
    assert (statistics.restores, statistics.draws, statistics.random_words) == (
        0, 0, 0)
    assert native.next_episode == core.EpisodeId(7, 1, 0, 0)


def check_collectable(fixture, corpus, roots):
    """A draw that refers back to its instance is reclaimed with it."""

    class Holder:
        pass

    holder = Holder()
    holder.native = create(fixture, corpus)
    holder.native.install_distribution(
        fixture.view.identity, core.Split.TRAIN, roots,
        lambda stream, holder=holder: roots[0])
    holder.native.reset()
    alive = weakref.ref(holder)
    del holder
    gc.collect()
    assert alive() is None


def check_threads(fixture, corpus, roots):
    native = create(fixture, corpus)
    native.reset(roots[1])
    observed = {}

    # Ownership never passes to a later thread, even one that reuses the
    # creator's interpreter thread identifier.
    created = {}
    creator = threading.Thread(
        target=lambda: created.update(native=create(fixture, corpus)))
    creator.start()
    creator.join()
    for _ in range(8):
        later = {}

        def successor():
            try:
                created["native"].reset(roots[0])
                later["result"] = "admitted"
            except core.PreconditionError as error:
                later["result"] = error.reason

        worker = threading.Thread(target=successor)
        worker.start()
        worker.join()
        assert later["result"] == core.Failure.PRECONDITION, later

    def foreign():
        try:
            native.step(0, 0)
        except core.CorrectionError as error:
            observed["foreign"] = (type(error), error.reason)

    def owned(index):
        # Instances share only the immutable root cache.
        own = create(fixture, corpus, index)
        observation, root = own.reset(roots[index % 2])
        observed[index] = (root, snapshot(observation))

    workers = [threading.Thread(target=foreign)]
    workers += [threading.Thread(target=owned, args=(index,)) for index in range(4)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert observed["foreign"] == (core.PreconditionError, core.Failure.PRECONDITION)
    first, _ = native.reset(roots[0])
    for index in range(4):
        root, observation = observed[index]
        assert root == roots[index % 2]
        assert same(observation, observed[index % 2][1])
    assert same(observed[0][1], snapshot(first))


def check_fork(fixture, corpus, roots):
    native = create(fixture, corpus)
    native.reset(roots[1])
    read, write = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(read)
        status = b""
        try:
            for call in (lambda: native.reset(roots[0]), lambda: native.step(0, 0)):
                try:
                    call()
                    status += b"admitted;"
                except core.PreconditionError as error:
                    status += b"refused;" if error.reason == core.Failure.PRECONDITION else b"other;"
            # A fresh instance in the child may still share immutable roots.
            fresh = create(fixture, corpus)
            fresh.reset(roots[0])
            status += b"fresh"
        except BaseException as error:  # noqa: BLE001 - reported to parent
            status += repr(error).encode()
        os.write(write, status)
        os._exit(0)
    os.close(write)
    with os.fdopen(read, "rb") as pipe:
        status = pipe.read()
    _, code = os.waitpid(child, 0)
    assert code == 0 and status == b"refused;refused;fresh", status
    native.reset(roots[0])

    # A callback that forks inside a running call leaves the child nothing,
    # however the callback then returns.
    class Refusal(Exception):
        pass

    def returning(fork):
        def draw(stream):
            fork()
            return roots[0]
        native.install_distribution(fixture.view.identity, core.Split.TRAIN,
                                    roots, draw)
        native.reset()

    def raising(fork):
        def draw(stream):
            fork()
            raise Refusal
        native.install_distribution(fixture.view.identity, core.Split.TRAIN,
                                    roots, draw)
        native.reset()

    def finalizing(fork):
        class Draw:
            def __call__(self, stream):
                return roots[0]

            def __del__(self):
                fork()
        native.install_distribution(fixture.view.identity, core.Split.TRAIN,
                                    roots, Draw())
        native.install_distribution(fixture.view.identity, core.Split.TRAIN,
                                    roots, lambda stream: roots[1])

    def exporting(fork):
        # Converting the observation runs Python through numpy.asarray.
        EXPORT_HOOK.action = fork
        native.reset(roots[1])
        assert EXPORT_HOOK.action is None

    class ExportFailure(Exception):
        pass

    def failing_export(fork):
        def fork_and_raise():
            fork()
            raise ExportFailure
        EXPORT_HOOK.action = fork_and_raise
        native.reset(roots[1])

    record = encode_record(prepare(fixture)[1].record(core.FeasibilityLabel.UNKNOWN))

    def decoding(fork):
        def decode(data):
            fork()
            return decode_record(data)
        core.Corpus.replay(
            fixture.view, fixture.view.identity, fixture.config,
            fixture.counterpart, core.Split.TRAIN,
            [(hashlib.sha256(record).digest(), record)], decode, fixture.store,
            core.Corpus.current_replay(),
        )

    def decoding_then_raising(fork):
        def decode(data):
            fork()
            raise Refusal
        core.Corpus.replay(
            fixture.view, fixture.view.identity, fixture.config,
            fixture.counterpart, core.Split.TRAIN,
            [(hashlib.sha256(record).digest(), record)], decode, fixture.store,
            core.Corpus.current_replay(),
        )

    for call, parent in ((decoding, b"admitted"),
                         (decoding_then_raising, b"Refusal"),
                         (returning, b"admitted"), (raising, b"Refusal"),
                         (finalizing, b"admitted"), (exporting, b"admitted"),
                         (failing_export, b"ExportFailure")):
        result = run_forking(call)
        assert result == (parent, b"refused"), (call.__name__, result)
    assert native.reset()[1] == roots[1]


def check_fork_during_native_work(fixture, corpus, roots):
    """A child forked while another thread runs native work may inherit held
    native locks, so it is refused every native operation instead of
    blocking on them; the parent's work completes."""
    record = encode_record(prepare(fixture)[1].record(core.FeasibilityLabel.UNKNOWN))
    started, forked = threading.Event(), threading.Event()

    def decode(data):
        # Corpus adoption is in flight without the lock while this waits.
        started.set()
        forked.wait()
        return decode_record(data)

    adopted = {}
    worker = threading.Thread(target=lambda: adopted.update(corpus=core.Corpus.replay(
        fixture.view, fixture.view.identity, fixture.config, fixture.counterpart,
        core.Split.TRAIN, [(hashlib.sha256(record).digest(), record)], decode,
        fixture.store, core.Corpus.current_replay())))
    worker.start()
    assert started.wait(60)
    read, write = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(read)
        results = []
        for call in (
            lambda: core.prepare_root(fixture.view, fixture.problem,
                                      core.RootRecipe.empty(5), fixture.store),
            lambda: create(fixture, corpus),
            lambda: core.EnvironmentView.project(fixture.config),
        ):
            results.append(outcome(call))
        os.write(write, b";".join(results))
        os._exit(0)
    os.close(write)
    forked.set()
    worker.join()
    assert isinstance(adopted["corpus"], core.Corpus)
    ready, _, _ = select.select([read], [], [], 120)
    if not ready:
        os.kill(child, signal.SIGKILL)
        os.waitpid(child, 0)
        raise AssertionError("a child forked during native work blocked")
    with os.fdopen(read, "rb") as pipe:
        status = pipe.read()
    _, code = os.waitpid(child, 0)
    assert code == 0 and status == b"refused;refused;refused", status


def report_from_child(run):
    """Runs run(); a callback in it forks once. Returns the child's report."""
    read, write = os.pipe()
    state = {"child": False}

    def fork():
        state["child"] = os.fork() == 0

    report = run(fork)
    if state["child"]:
        os.close(read)
        os.write(write, report)
        os._exit(0)
    os.close(write)
    with os.fdopen(read, "rb") as pipe:
        status = pipe.read()
    _, code = os.waitpid(-1, 0)
    assert code == 0
    return report, status


def check_fork_between_exports(fixture, corpus, roots):
    """A fork inside one observation export leaves the child no later one."""
    native = create(fixture, corpus)

    def run(fork):
        EXPORT_HOOK.action = fork
        before = EXPORT_HOOK.calls
        result = outcome(lambda: native.reset(roots[1]))
        return result + b";exports=%d" % (EXPORT_HOOK.calls - before)

    parent, child = report_from_child(run)
    exports = len(core.OBSERVATION_MEMBERS) + 1
    assert parent == b"admitted;exports=%d" % exports, parent
    assert child == b"refused;exports=1", child


def check_fork_before_record_conversion(fixture):
    """A decoder that forks and returns an unconverted record leaves the
    child refused before conversion can run Python, such as a warning."""
    record = encode_record(prepare(fixture)[1].record(core.FeasibilityLabel.UNKNOWN))

    def run(fork):
        def decode(data):
            fork()
            return core.RootRecord.__new__(core.RootRecord)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = outcome(lambda: core.Corpus.replay(
                fixture.view, fixture.view.identity, fixture.config,
                fixture.counterpart, core.Split.TRAIN,
                [(hashlib.sha256(record).digest(), record)], decode,
                fixture.store, core.Corpus.current_replay()))
        return result + b";warnings=%d" % len(caught)

    parent, child = report_from_child(run)
    assert parent.startswith(b"other;"), parent
    assert child == b"refused;warnings=0", child


def check_fork_in_decoded_finalizer(fixture):
    """A decoded record whose finalizer forks leaves the child no further
    native adoption work: it never reaches the next decoder call."""
    files = [encode_record(root.record(core.FeasibilityLabel.UNKNOWN))
             for root in prepare(fixture)]
    read, write = os.pipe()
    state = {"armed": True, "child": False, "calls": 0}

    class ForkingRecord(core.RootRecord):
        def __del__(self):
            if state["armed"]:
                state["armed"] = False
                state["child"] = os.fork() == 0

    def decode(data):
        state["calls"] += 1
        record_type = ForkingRecord if state["calls"] == 1 else None
        return decode_record(data, record_type)

    result = outcome(lambda: core.Corpus.replay(
        fixture.view, fixture.view.identity, fixture.config,
        fixture.counterpart, core.Split.TRAIN,
        [(hashlib.sha256(data).digest(), data) for data in files], decode,
        fixture.store, core.Corpus.current_replay()))
    if state["child"]:
        os.close(read)
        os.write(write, result + b";calls=%d" % state["calls"])
        os._exit(0)
    os.close(write)
    with os.fdopen(read, "rb") as pipe:
        status = pipe.read()
    assert result == b"admitted" and state["calls"] == 2, (result, state)
    assert status == b"refused;calls=1", status
    os.wait()


def outcome(call):
    try:
        call()
        return b"admitted"
    except core.PreconditionError as error:
        return b"refused" if error.reason == core.Failure.PRECONDITION else b"other"
    except Exception as error:  # noqa: BLE001 - reported by name
        return type(error).__name__.encode()


def run_forking(call):
    """Runs call, whose callback forks once; returns parent and child outcomes."""
    read, write = os.pipe()
    forked = []

    def fork():
        forked.append(os.fork())

    result = outcome(lambda: call(fork))
    if forked == [0]:
        os.close(read)
        os.write(write, result)
        os._exit(0)
    os.close(write)
    with os.fdopen(read, "rb") as pipe:
        status = pipe.read()
    _, code = os.waitpid(forked[0], 0)
    assert code == 0
    return result, status


class ExportHook:
    """Wraps numpy.asarray, which nanobind resolves once and then calls for
    every native array export; an armed action runs inside the next one."""

    def __init__(self):
        self.real = np.asarray
        self.action = None
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        action, self.action = self.action, None
        if action is not None:
            action()
        return self.real(*args, **kwargs)


EXPORT_HOOK = ExportHook()


def main():
    # Install before the first observation export so nanobind resolves it.
    np.asarray = EXPORT_HOOK
    fixture = Fixture(ARGUMENTS.work.resolve() / ARGUMENTS.order)
    check_failure_table()
    check_episode_steps(fixture)
    check_owner_internal(fixture)
    check_outcomes_as_data(fixture)
    check_persisted_records(fixture)
    corpus, roots = build(fixture)
    check_persisted_starts(fixture, corpus, roots)
    observed = check_episodes(fixture, corpus, roots)
    check_hidden_labels(fixture, observed, roots)
    check_failures(fixture, corpus, roots)
    check_distribution(fixture, corpus, roots)
    check_seed_inert(fixture, corpus, roots)
    check_candidate_sets(fixture, corpus, roots)
    check_collectable(fixture, corpus, roots)
    check_threads(fixture, corpus, roots)
    check_fork(fixture, corpus, roots)
    check_fork_during_native_work(fixture, corpus, roots)
    check_fork_in_decoded_finalizer(fixture)
    check_fork_between_exports(fixture, corpus, roots)
    check_fork_before_record_conversion(fixture)
    print(f"{ARGUMENTS.order}: correction environment boundary verified")


if __name__ == "__main__":
    main()
