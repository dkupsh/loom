"""Exercise loomml._core.correction and loomml.env.correction on a real problem.

Usage: correction_environment_joint.py <loomml-site> <fixture-tool> <work-dir>

The fixture tool publishes one correction problem into a store under
<work-dir> and prints its exact configs and Artifact references. Every check
runs the real native environment, real threads, and a real os.fork(). The
checks run once per import order of torch, ray, and loomml, so _core's
statically linked MLIR and OR-Tools load and parse beside both runtimes.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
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
    members = {name: (dtype, length) for name, dtype, length in core.OBSERVATION_MEMBERS}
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


def build(fixture, labels):
    """Prepares Empty and RestartStart roots and adopts them as one corpus."""
    view, problem, store = fixture.view, fixture.problem, fixture.store
    empty = core.prepare_root(view, problem, core.RootRecipe.empty(0), store)
    restart = core.prepare_root(view, problem, core.RootRecipe.restart_start(0), store)
    assert isinstance(empty, core.PreparedRoot)
    assert isinstance(restart, core.PreparedRoot)
    files = {
        b"empty root": empty.record(labels[0]),
        b"restart root": restart.record(labels[1]),
    }
    corpus = core.Corpus.adopt(
        view,
        view.identity,
        fixture.config,
        fixture.counterpart,
        core.Split.TRAIN,
        [(hashlib.sha256(data).digest(), data) for data in files],
        lambda data: files[data],
        store,
    )
    roots = [hashlib.sha256(data).digest() for data in files]
    return corpus, roots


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

    # An unsupported action is refused before any mutation or work charge.
    for anchor, value in ((5, 0), (-1, 0), (0, 2), (0, 1 << 40)):
        error = raises(
            core.UnsupportedActionError,
            None,
            lambda: gym_env.step(np.array([anchor, value], np.int64)),
        )
        assert (error.anchor, error.value) == (anchor, value)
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

    # Observation views keep their native owner alive.
    observation, _ = gym_env.reset(options={env.START_ROOT: empty})
    copy = snapshot(observation)
    del gym_env, native, trajectory
    assert same(copy, observation)
    return [
        (restart, feasible_actions, feasible),
        (empty, infeasible_actions, infeasible),
    ]


def check_hidden_labels(fixture, observed):
    """Swapping every feasibility label changes nothing a consumer sees."""
    labels = (core.FeasibilityLabel.WITNESS_KNOWN, core.FeasibilityLabel.UNKNOWN)
    corpus, roots = build(fixture, labels)
    trajectory = Trajectory(env.CorrectionEnv(create(fixture, corpus)))
    for root, actions, expected in observed:
        assert root in roots
        replayed = trajectory.episode(root, actions)
        assert len(replayed) == len(expected)
        assert same(replayed[0][0], expected[0][0])
        assert replayed[0][1] == expected[0][1]
        for left, right in zip(replayed[1:], expected[1:]):
            assert same(left[0], right[0])
            assert left[1:] == right[1:], (left[1:], right[1:])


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
            "loom.ml.correction_environment 2.0", view.canonical_bytes, fixture.config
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


def check_threads(fixture, corpus, roots):
    native = create(fixture, corpus)
    native.reset(roots[1])
    observed = {}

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


def main():
    fixture = Fixture(ARGUMENTS.work.resolve() / ARGUMENTS.order)
    check_outcomes_as_data(fixture)
    corpus, roots = build(
        fixture, (core.FeasibilityLabel.UNKNOWN, core.FeasibilityLabel.WITNESS_KNOWN)
    )
    observed = check_episodes(fixture, corpus, roots)
    check_hidden_labels(fixture, observed)
    check_failures(fixture, corpus, roots)
    check_distribution(fixture, corpus, roots)
    check_threads(fixture, corpus, roots)
    check_fork(fixture, corpus, roots)
    print(f"{ARGUMENTS.order}: correction environment boundary verified")


if __name__ == "__main__":
    main()
