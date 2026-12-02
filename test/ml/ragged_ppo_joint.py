"""Prove ragged columns, chunked GAE, and accumulation through distributed learners."""

import argparse
import contextlib
import functools
import importlib.metadata
import json
import os
import pickle
import runpy
import subprocess
import sys
import threading
import time
import types
import unittest.mock
from pathlib import Path

import gymnasium as gym
import numpy as np
import psutil
import ray
import torch
from ray.rllib.algorithms.callbacks import RLlibCallback
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.algorithms.ppo.ppo import LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import (
    PPOTorchLearner,
    _explained_variance_from_moments,
    _value_moments,
)
from ray.rllib.connectors.learner import GeneralAdvantageEstimation
from ray.rllib.core import COMPONENT_LEARNER
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.learner_group import LearnerFailure
from ray.rllib.core.learner.torch.torch_learner import TorchLearner
from ray.rllib.core.rl_module.apis import ValueFunctionAPI
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.policy.sample_batch import MultiAgentBatch, SampleBatch
from ray.rllib.utils.spaces import graph_space_utils
from ray.rllib.utils.spaces.ragged import RaggedBatch
from ray.rllib.utils.torch_utils import explained_variance
from ray.util.tracing.tracing_helper import _inject_tracing_into_class
from ray.train._internal.storage import StorageContext
from ray.train.torch import config as train_torch_config


OBS_COLUMNS = {
    "a_i8": (np.int8, -80),
    "i16": (np.int16, 20_000),
    "i32": (np.int32, 100_000_000),
    "i64": (np.int64, 2**54),
    "u64": (np.uint64, 2**63 + 7),
}
CANDIDATES = "candidate_set"
BEHAVIOR_WEIGHT = 0.125


def ray_provenance():
    return (
        str(Path(ray.rllib.__file__).resolve()),
        ray.__commit__,
        str(Path(ray._raylet.__file__).resolve()),
    )


def observation(code):
    return {
        "code": np.array([code], dtype=np.int32),
        **{
            key: np.arange(start + code, start + code + (code % 5), dtype=dtype)
            for key, (dtype, start) in OBS_COLUMNS.items()
        },
    }


class RaggedEnv(gym.Env):
    def __init__(self, config):
        self.offset = 2 * config.worker_index + config.vector_index
        self.length = 3 + (config.worker_index % 2)
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Dict(
            {
                "code": gym.spaces.Box(0, 100, (1,), np.int32),
                **{
                    key: gym.spaces.Sequence(
                        gym.spaces.Box(
                            np.array(start, dtype=dtype),
                            np.array(start + 100, dtype=dtype),
                            dtype=dtype,
                        ),
                        stack=True,
                    )
                    for key, (dtype, start) in OBS_COLUMNS.items()
                },
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.time = 0
        return observation(self.offset), {}

    def step(self, action):
        assert self.action_space.contains(action)
        self.time += 1
        return (
            observation(self.offset + self.time),
            float(action + self.time),
            self.time == self.length,
            False,
            {},
        )


def check_observations(batch, device):
    assert batch["code"].device.type == device
    codes = batch["code"].cpu().numpy().ravel()
    for key in OBS_COLUMNS:
        assert isinstance(batch[key], RaggedBatch)
        assert len(batch[key]) == len(codes)
        for code, actual in zip(codes, batch[key]):
            assert actual.device.type == device
            expected = observation(int(code))[key]
            assert actual.cpu().numpy().dtype == expected.dtype
            np.testing.assert_array_equal(actual.cpu().numpy(), expected)
    return codes


class StubDistribution:
    """A two-factor categorical distribution with per-row support sizes."""

    @classmethod
    def from_logits(cls, logits, *, model):
        del model
        assert isinstance(logits["anchor"], RaggedBatch)
        assert isinstance(logits["value"], RaggedBatch)
        return cls(logits)

    def __init__(self, logits):
        self.anchors = [
            torch.distributions.Categorical(logits=row) for row in logits["anchor"]
        ]
        self.values = [
            torch.distributions.Categorical(logits=row) for row in logits["value"]
        ]

    def logp(self, actions):
        return torch.stack(
            [
                anchor.log_prob(torch.zeros_like(action)) + value.log_prob(action)
                for anchor, value, action in zip(self.anchors, self.values, actions)
            ]
        )

    def entropy(self):
        return torch.stack(
            [a.entropy() + v.entropy() for a, v in zip(self.anchors, self.values)]
        )

    def kl(self, other):
        kl = torch.distributions.kl_divergence
        return torch.stack(
            [
                kl(a, b) + kl(v, w)
                for a, b, v, w in zip(
                    self.anchors, other.anchors, self.values, other.values
                )
            ]
        )


def make_candidate_sets(codes, device):
    def rows(dtype, data):
        return RaggedBatch(
            torch.tensor(data(int(code)), dtype=dtype, device=device) for code in codes
        )

    return {
        "occurrence": rows(torch.int32, lambda code: range(code, code + 2 + code % 4)),
        "context": rows(torch.int16, lambda code: [-1] + [code] * (1 + code % 4)),
        "features": rows(
            torch.float32, lambda code: [[float(code)] * 11] * (2 + code % 4)
        ),
        "context_state": rows(torch.int8, lambda code: [0, 1] + [2] * (code % 4)),
        "supported": rows(torch.bool, lambda code: [True, True] + [False] * (code % 4)),
    }


class ProbeModule(TorchRLModule, ValueFunctionAPI):
    def setup(self):
        self.weight = torch.nn.Parameter(torch.tensor(BEHAVIOR_WEIGHT))

    def get_inference_action_dist_cls(self):
        return StubDistribution

    get_exploration_action_dist_cls = get_inference_action_dist_cls
    get_train_action_dist_cls = get_inference_action_dist_cls

    def logits(self, codes, candidates):
        return {
            "anchor": RaggedBatch(
                self.weight
                * (1 + torch.arange(1 + int(code) % 3, device=self.weight.device))
                for code in codes
            ),
            "value": RaggedBatch(
                (self.weight * occurrence.float()).masked_fill(~supported, -torch.inf)
                for occurrence, supported in zip(
                    candidates["occurrence"], candidates["supported"]
                )
            ),
        }

    def _forward(self, batch, **kwargs):
        assert not torch.cuda.is_available()
        codes = check_observations(batch[Columns.OBS], "cpu")
        candidates = make_candidate_sets(codes, "cpu")
        logits = self.logits(codes, candidates)
        dist = StubDistribution.from_logits(logits, model=self)
        actions = torch.stack([value.sample() for value in dist.values])
        logp = dist.logp(actions)
        corrupt_factor = self.model_config.get("corrupt_behavior_logits")
        if corrupt_factor:
            logits[corrupt_factor] = logits[corrupt_factor].map(
                lambda row: row.masked_fill(torch.isfinite(row), 0.0)
            )
        return {
            Columns.ACTIONS: actions,
            Columns.ACTION_LOGP: logp,
            Columns.ACTION_DIST_INPUTS: logits,
            CANDIDATES: candidates,
        }

    def _forward_train(self, batch, **kwargs):
        codes = check_observations(batch[Columns.OBS], "cuda")
        return {Columns.ACTION_DIST_INPUTS: self.logits(codes, batch[CANDIDATES])}

    def compute_values(self, batch, embeddings=None):
        return self.weight * batch[Columns.OBS]["code"].flatten().float()


class ProbeCallbacks(RLlibCallback):
    def on_sample_end(self, *, env_runner, samples, **kwargs):
        assert env_runner.config.batch_mode == "complete_episodes"
        assert not ray.get_runtime_context().get_accelerator_ids()["GPU"]
        assert samples
        assert all(
            ep.is_terminated
            and not ep.is_truncated
            and ep.t_started == 0
            and len(ep) in (3, 4)
            for ep in samples
        )
        for ep in samples:
            codes = ep.get_observations(slice(0, len(ep)))["code"].ravel()
            for key in OBS_COLUMNS:
                for code, row in zip(
                    codes, ep.get_observations(slice(0, len(ep)))[key]
                ):
                    assert row.dtype == OBS_COLUMNS[key][0]
                    np.testing.assert_array_equal(row, observation(int(code))[key])
        print(
            f"CPU EnvRunner pid={os.getpid()} complete_lengths={[len(ep) for ep in samples]} "
            f"ray={ray_provenance()}",
            flush=True,
        )


class CpuEnvRunner(SingleAgentEnvRunner):
    def __init__(self, *, worker_index=0, **kwargs):
        if worker_index > 0:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        super().__init__(worker_index=worker_index, **kwargs)


VALUE_PART_ROWS = 3


def slice_rows(data, start, stop):
    return {
        key: graph_space_utils.map_structure(lambda column: column[start:stop], value)
        for key, value in data.items()
    }


class ComparedAdvantageEstimation(GeneralAdvantageEstimation):
    """Compute GAE over value parts and check it against whole-batch GAE."""

    def __init__(self, *, gamma, lambda_):
        super().__init__(gamma=gamma, lambda_=lambda_, value_batches=self.value_parts)
        self.whole = GeneralAdvantageEstimation(gamma=gamma, lambda_=lambda_)
        self.parts = 0
        self.grad_enabled = set()

    def value_parts(self, batch):
        rows = len(batch[Columns.LOSS_MASK])
        for start in range(0, rows, VALUE_PART_ROWS):
            self.grad_enabled.add(torch.is_grad_enabled())
            self.parts += 1
            yield slice_rows(batch, start, start + VALUE_PART_ROWS)

    def __call__(self, *, batch, **kwargs):
        reference = self.whole(
            batch={module_id: dict(data) for module_id, data in batch.items()}, **kwargs
        )
        batch = super().__call__(batch=batch, **kwargs)
        for module_id, data in batch.items():
            for column in (Postprocessing.ADVANTAGES, Postprocessing.VALUE_TARGETS):
                torch.testing.assert_close(
                    data[column], reference[module_id][column], rtol=0, atol=0
                )
        return batch


class ProbeLearner(PPOTorchLearner):
    checked_batches = 0
    bootstrap_rows = 0
    checked_variances = 0
    micro_batch_counts = ()

    @classmethod
    def accumulates_gradients(cls):
        return True

    def build(self):
        super().build()
        self._learner_connector.remove(GeneralAdvantageEstimation)
        self._learner_connector.append(
            ComparedAdvantageEstimation(gamma=self.config.gamma, lambda_=self.config.lambda_)
        )

    def micro_batches(self, batch):
        # Each rank splits its minibatch into a different number of
        # micro-batches, so DDP must reduce once after uneven accumulation.
        (module_id, data), = batch.items()
        rows = len(data[Columns.LOSS_MASK])
        parts = 2 + torch.distributed.get_rank()
        bounds = sorted({rows * k // parts for k in range(parts + 1)})
        micro_batches = [
            {module_id: slice_rows(data, start, stop)}
            for start, stop in zip(bounds, bounds[1:])
        ]
        self.micro_batch_counts += (len(micro_batches),)
        # Micro-batch boundaries put the masked rows in different micro-batches
        # on each rank. The minibatch's explained variance covers its loss rows.
        mask = data[Columns.LOSS_MASK]
        module = self.module[module_id].unwrapped()
        with torch.no_grad():
            values = module.compute_values(self._on_device({module_id: data})[module_id])
        self.expected_variance = explained_variance(
            data[Postprocessing.VALUE_TARGETS][mask], values[mask.to(values.device)]
        ).item()
        return micro_batches

    def postprocess_gradients_for_module(self, *, module_id, **kwargs):
        result = super().postprocess_gradients_for_module(module_id=module_id, **kwargs)
        logged = self.metrics.peek((module_id, LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY))
        np.testing.assert_allclose(float(logged), self.expected_variance, rtol=1e-5, atol=1e-6)
        self.checked_variances += 1
        return result

    def compute_loss_for_module(self, *, module_id, config, batch, fwd_out):
        codes = check_observations(batch[Columns.OBS], "cuda")
        expected = make_candidate_sets(codes, "cuda")
        mask = batch[Columns.LOSS_MASK]
        assert mask.dtype == torch.bool and mask.shape == (len(codes),)
        assert torch.any(mask)
        assert not torch.any(batch[Columns.TERMINATEDS] & ~mask)
        self.bootstrap_rows += (~mask).sum().item()
        assert batch[CANDIDATES].keys() == expected.keys()
        for key, column in batch[CANDIDATES].items():
            assert isinstance(column, RaggedBatch)
            assert len(column) == len(codes)
            for row, reference in zip(column, expected[key]):
                assert row.is_cuda and row.dtype == reference.dtype
                torch.testing.assert_close(row, reference, rtol=0, atol=0)
        behavior = batch[Columns.ACTION_DIST_INPUTS]
        assert all(
            isinstance(behavior[factor], RaggedBatch) for factor in ("anchor", "value")
        )
        assert len(behavior["anchor"]) == len(behavior["value"]) == len(codes)
        for code, anchor, value in zip(codes, behavior["anchor"], behavior["value"]):
            assert anchor.is_cuda and anchor.dtype == torch.float32
            assert value.is_cuda and value.dtype == torch.float32
            # In complete terminated episodes the learner connector duplicates the
            # last actionable observation and its outputs for the masked bootstrap row.
            # Both rows use the sampled policy's weight, even after optimizer steps.
            code = int(code)
            anchor_expected = [
                BEHAVIOR_WEIGHT * rank for rank in range(1, 2 + code % 3)
            ]
            value_expected = [
                BEHAVIOR_WEIGHT * code,
                BEHAVIOR_WEIGHT * (code + 1),
                *([float("-inf")] * (code % 4)),
            ]
            for factor, row, reference in (
                ("anchor", anchor, anchor_expected),
                ("value", value, value_expected),
            ):
                expected_row = row.new_tensor(reference)
                assert torch.equal(row, expected_row), (
                    f"Transported behavior {factor} logits differ at observation {code}. "
                    f"Expected {reference}, got {row.tolist()}"
                )
        loss = super().compute_loss_for_module(
            module_id=module_id,
            config=config,
            batch=batch,
            fwd_out=fwd_out,
        )
        assert loss.is_cuda and loss.requires_grad and torch.isfinite(loss)
        devices = ray.get_runtime_context().get_accelerator_ids()["GPU"]
        assert len(devices) == 1
        self.checked_batches += 1
        print(
            f"GPU Learner pid={os.getpid()} device={devices[0]} rows={len(codes)} loss={loss.item()}",
            flush=True,
        )
        return loss


class StampModule(TorchRLModule):
    """One weight, a buffer whose value identifies its module, and a buffer
    that DDP ignores, which keeps each rank's own value."""

    def setup(self):
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.register_buffer("stamp", torch.tensor(0.0))
        self.register_buffer("local", torch.tensor(0.0))
        torch.nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(
            self, ["local"]
        )

    def _forward(self, batch, **kwargs):
        return {"y": self.weight * batch[Columns.OBS].float() + 0 * self.stamp}

    _forward_train = _forward


class StampLearner(TorchLearner):
    """Train the stamp modules on their squared outputs."""

    def compute_loss_for_module(self, *, module_id, config, batch, fwd_out):
        return fwd_out["y"].square().mean()


class TwoModuleLearner(StampLearner):
    """Visit two modules in a different order and count on each rank."""

    @classmethod
    def accumulates_gradients(cls):
        return True

    def micro_batches(self, batch):
        rank = torch.distributed.get_rank()
        a, b = batch["a"], batch["b"]
        half = len(a[Columns.OBS]) // 2
        if rank == 0:
            return [{"a": a, "b": b}]
        return [
            {"b": slice_rows(b, 0, half)},
            {"a": slice_rows(a, 0, half), "b": slice_rows(b, half, None)},
            {"a": slice_rows(a, half, None)},
        ]


STAMPS = {"a": 10.0, "b": 20.0}
LOCAL = 30.0


def stamp_receipt(learner):
    modules = {mid: learner.module[mid].unwrapped() for mid in STAMPS}
    return (
        torch.distributed.get_rank(),
        {mid: module.stamp.item() for mid, module in modules.items()},
        {mid: module.weight.item() for mid, module in modules.items()},
        {mid: module.local.item() for mid, module in modules.items()},
    )


def set_rank_stamps(learner):
    # Only rank 0's broadcast buffers survive. Give the other rank values that
    # would show any exchange between the two modules. The DDP-ignored buffer
    # keeps each rank's own value.
    rank = torch.distributed.get_rank()
    for mid, stamp in STAMPS.items():
        module = learner.module[mid].unwrapped()
        module.stamp.fill_(stamp + rank)
        module.local.fill_(LOCAL + rank)


def stamp_spec(module_class=StampModule):
    space = gym.spaces.Box(-10.0, 10.0, (1,), np.float32)
    return RLModuleSpec(module_class=module_class, observation_space=space, action_space=space)


def two_module_group(learner_class=None, module_class=StampModule):
    spec = MultiRLModuleSpec(
        rl_module_specs={mid: stamp_spec(module_class) for mid in STAMPS}
    )
    config = (
        PPOConfig()
        .framework("torch")
        .learners(
            learner_class=learner_class or TwoModuleLearner,
            num_learners=2,
            num_gpus_per_learner=1,
        )
    )
    return config.build_learner_group(rl_module_spec=spec)


def two_module_batch():
    rows = np.arange(1, 9, dtype=np.float32)[:, None]
    return MultiAgentBatch(
        {mid: SampleBatch({Columns.OBS: rows * (1 + i)}) for i, mid in enumerate(STAMPS)},
        env_steps=len(rows),
    )


def check_two_modules():
    """Uneven, differently ordered micro-batches keep each module's buffers."""
    group = two_module_group()
    try:
        group.foreach_learner(set_rank_stamps)
        group.update(batch=two_module_batch())
        receipts = sorted(result.get() for result in group.foreach_learner(stamp_receipt))
        print(f"Two-module learner receipts {receipts}", flush=True)
        assert [stamps for _, stamps, _, _ in receipts] == [STAMPS, STAMPS], receipts
        assert [local for *_, local in receipts] == [
            dict.fromkeys(STAMPS, LOCAL + rank) for rank in range(2)
        ], receipts
        weights = {tuple(sorted(weight.items())) for _, _, weight, _ in receipts}
        assert len(weights) == 1 and all(value != 1.0 for _, value in weights.pop())
    finally:
        group.shutdown()


INJECTED_OOM = "injected device out of memory"


def _probe_error(module_name, class_name, keyword_only):
    # An exception whose class exists only in the failing Learner's process.
    # A keyword-only class pickles but cannot be rebuilt from its arguments.
    module = types.ModuleType(module_name)
    sys.modules[module_name] = module

    class ProbeError(Exception):
        if keyword_only:
            def __init__(self, *, reason):
                super().__init__(reason)
        else:
            def __init__(self, reason):
                super().__init__(reason)

    ProbeError.__module__ = module_name
    ProbeError.__name__ = ProbeError.__qualname__ = class_name
    setattr(module, class_name, ProbeError)
    pickle.dumps(ProbeError(reason="check"))
    return ProbeError(reason=f"{class_name} on rank 0")


def inject_failure(learner, *, where):
    """Fail rank 0 at one rank-local step of an accumulating update."""
    if torch.distributed.get_rank() != 0:
        return os.getpid()

    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError(INJECTED_OOM)

    if where in ("forward", "status"):
        learner.module.forward_train = oom
    elif where == "micro_batches":
        learner.micro_batches = oom
    elif where == "reduction":
        learner._reduce_gradients = oom
    elif where == "entry":
        learner.before_gradient_based_update = oom
    elif where == "hook":
        learner.module["a"].register_comm_hook(None, lambda state, bucket: None)
    elif where in ("keyword", "sender_only", "noted"):
        error = _probe_error(
            f"probe_{where}", "KeywordError" if where == "keyword" else "RankLocalError",
            where == "keyword",
        )
        if where == "noted":
            # A note indented like the frames of a traceback.
            error.add_note(INDENTED_NOTE)

        def fail(*args, **kwargs):
            raise error

        learner.module.forward_train = fail
    elif where == "tolist":
        # Between the presence reduction and the gradient reductions.
        def fail(self, *args, **kwargs):
            raise MemoryError("injected presence flags read")

        torch.Tensor.tolist = fail
    if where == "status":
        # No new tensor can be allocated either.
        torch.tensor = oom
    return os.getpid()


def _record_pid(directory, rank):
    # Publish the PID file whole, so a reader never sees it empty.
    staged = Path(directory) / f"{rank}.staged"
    staged.write_text(str(os.getpid()))
    staged.rename(staged.with_suffix(""))


def _await_pid(directory, rank):
    while not (Path(directory) / str(rank)).exists():
        time.sleep(0.01)


class FailingBuildLearner(TwoModuleLearner):
    """Fail rank 0 while the other rank constructs DDP and waits in its collectives.

    Each rank records its PID as its build starts, before rank 0 fails.
    """

    pid_directory = None

    def build(self):
        _record_pid(self.pid_directory, torch.distributed.get_rank())
        super().build()

    def _make_modules_ddp_if_necessary(self):
        if torch.distributed.get_rank() == 0:
            _await_pid(self.pid_directory, 1)
            raise torch.OutOfMemoryError(INJECTED_OOM)
        super()._make_modules_ddp_if_necessary()


class FailingConstructionLearner(TwoModuleLearner):
    """One Learner's constructor fails while the other's blocks in it."""

    pid_directory = None

    def __init__(self, **kwargs):
        directory = Path(self.pid_directory)
        try:
            (directory / "claim").open("x").close()
        except FileExistsError:
            _record_pid(directory, 1)
            threading.Event().wait()
        _record_pid(directory, 0)
        _await_pid(directory, 1)
        raise ValueError(CONSTRUCTOR_FAILURE)


def failing_process_group_setup(directory):
    """Fail rank 0's process-group setup while the other rank waits to rendezvous."""
    setup = train_torch_config._setup_torch_process_group

    def fail(*args, world_rank, **kwargs):
        _record_pid(directory, world_rank)
        if world_rank == 0:
            _await_pid(directory, 1)
            raise ValueError(STARTUP_FAILURE)
        return setup(*args, world_rank=world_rank, **kwargs)

    return fail


def fail_owner_call(learner, *, method):
    """Fail rank 0 in a group call. The other rank runs it, or stalls outside
    any collective for a call without one."""
    if torch.distributed.get_rank() == 0:
        def fail(*args, **kwargs):
            raise ValueError(f"rank 0 failed in {method}")

        setattr(learner, method, fail)
    elif method == "set_state":
        def stall(*args, **kwargs):
            threading.Event().wait()

        learner.set_state = stall
    return os.getpid()


# Group calls other than the update. A remote add_module wraps the new module
# in DDP, whose construction runs collectives.
OWNER_CALLS = {
    "add_module": lambda group: group.add_module(module_id="c", module_spec=stamp_spec()),
    "set_state": lambda group: group.set_state({COMPONENT_LEARNER: {}}),
}
STARTUP_FAILURE = "rank 0 failed to set up its process group"
CONSTRUCTOR_FAILURE = "a Learner constructor failed while the other blocked"
INDENTED_NOTE = "  indented final note"


FAILURES = {
    "forward": ("OutOfMemoryError", INJECTED_OOM),
    "micro_batches": ("OutOfMemoryError", INJECTED_OOM),
    "reduction": ("OutOfMemoryError", INJECTED_OOM),
    "status": ("OutOfMemoryError", INJECTED_OOM),
    "entry": ("OutOfMemoryError", INJECTED_OOM),
    "tolist": ("MemoryError", "injected presence flags read"),
    "hook": ("ValueError", "DDP communication hooks"),
    "keyword": ("LearnerFailure", "probe_keyword.KeywordError: KeywordError on rank 0"),
    "sender_only": ("LearnerFailure", "probe_sender_only.RankLocalError: RankLocalError on rank 0"),
    # The fallback keeps the whole remote error text.
    "noted": ("LearnerFailure", f"RankLocalError on rank 0\n{INDENTED_NOTE}"),
}


def _expect_group_failure(call, kind, message, pids):
    """The driver raises one typed error promptly and no learner survives."""
    started = time.monotonic()
    try:
        call()
    except Exception as error:
        elapsed = time.monotonic() - started
        assert type(error).__name__ == kind and message in str(error), (type(error), error)
    else:
        raise AssertionError(f"expected {kind}")
    pids = list(pids)
    assert len(pids) == 2, pids
    deadline = time.monotonic() + 60
    while any(psutil.pid_exists(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(0.5)
    survivors = [pid for pid in pids if psutil.pid_exists(pid)]
    assert not survivors, survivors
    assert elapsed < 120, elapsed
    return elapsed


def check_failures_end_the_learner_group(run_dir):
    """Any failure on one rank ends the whole learner group promptly."""
    for where, (kind, message) in FAILURES.items():
        group = two_module_group()
        try:
            pids = [result.get() for result in group.foreach_learner(inject_failure, where=where)]
            elapsed = _expect_group_failure(
                lambda: group.update(batch=two_module_batch()), kind, message, pids
            )
            print(f"Injected {where} failure: driver raised {kind} after {elapsed:.1f} s", flush=True)
        finally:
            group.shutdown()

    for method, call in OWNER_CALLS.items():
        group = two_module_group()
        try:
            pids = [
                result.get() for result in group.foreach_learner(fail_owner_call, method=method)
            ]
            elapsed = _expect_group_failure(
                lambda: call(group), "ValueError", f"rank 0 failed in {method}", pids
            )
            print(f"Injected {method} failure: driver raised after {elapsed:.1f} s", flush=True)
        finally:
            group.shutdown()

    # Rank 0's process-group setup fails while rank 1 waits to rendezvous.
    startup = run_dir / "startup"
    startup.mkdir(parents=True)
    with unittest.mock.patch.object(
        train_torch_config, "_setup_torch_process_group", failing_process_group_setup(str(startup))
    ):
        elapsed = _expect_group_failure(
            two_module_group, "ValueError", STARTUP_FAILURE, _RecordedPids(startup)
        )
    print(f"Injected process-group setup failure: driver raised after {elapsed:.1f} s", flush=True)

    # One Learner constructor fails while the other blocks in its constructor.
    construction = run_dir / "construction"
    construction.mkdir()
    FailingConstructionLearner.pid_directory = str(construction)
    elapsed = _expect_group_failure(
        lambda: two_module_group(FailingConstructionLearner), "LearnerFailure",
        CONSTRUCTOR_FAILURE, _RecordedPids(construction),
    )
    print(f"Injected constructor failure: driver raised after {elapsed:.1f} s", flush=True)

    # DDP construction fails on rank 0 while rank 1 waits in its collectives.
    build = run_dir / "build"
    build.mkdir()
    FailingBuildLearner.pid_directory = str(build)
    elapsed = _expect_group_failure(
        lambda: two_module_group(FailingBuildLearner), "OutOfMemoryError", INJECTED_OOM,
        _RecordedPids(build),
    )
    print(f"Injected DDP construction failure: driver raised after {elapsed:.1f} s", flush=True)

    # The group does not supervise asynchronous updates, so an accumulating
    # learner refuses them before any learner receives work.
    group = two_module_group()
    try:
        try:
            group.update(batch=two_module_batch(), async_update=True)
        except ValueError as error:
            assert "async_update=True" in str(error), error
        else:
            raise AssertionError("an accumulating learner accepted an asynchronous update")
        assert len(group.update(batch=two_module_batch())) == 2
        print("Accumulating learners refused an asynchronous update", flush=True)
        check_partial_calls_refused(group)
    finally:
        group.shutdown()

    # A rank whose modules are all filtered out holds zero minibatches, and
    # the other rank's minibatches refuse the update.
    group = two_module_group()
    try:
        pids = [result.get() for result in group.foreach_learner(filter_every_module)]
        elapsed = _expect_group_failure(
            lambda: group.update(batch=two_module_batch()),
            "ValueError", "between 0 and", pids,
        )
        print(f"Zero against positive minibatches: driver raised ValueError after {elapsed:.1f} s",
              flush=True)
    finally:
        group.shutdown()

    # Learners holding different numbers of minibatches refuse the update.
    group = two_module_group()
    try:
        pids = [result.get() for result in group.foreach_learner(lambda learner: os.getpid())]
        large = two_module_batch()
        small = MultiAgentBatch(
            {mid: data.slice(0, 4) for mid, data in large.policy_batches.items()}, 4
        )
        elapsed = _expect_group_failure(
            lambda: group.update(batches=[small, large], minibatch_size=2),
            "ValueError", "same number of minibatches", pids,
        )
        print(f"Uneven minibatches: driver raised ValueError after {elapsed:.1f} s", flush=True)
    finally:
        group.shutdown()


class OrdinaryLearner(StampLearner):
    """A Learner without accumulation or DDP, whose updates run no collective."""

    def _make_modules_ddp_if_necessary(self):
        pass


class LocalStampModule(StampModule):
    """A module outside DDP that offers DDP's `no_sync()`, which the ordinary
    distributed update enters."""

    def no_sync(self):
        return contextlib.nullcontext()


def micro_batch_owners(learner):
    return [
        ("__ray_actor_class__" in vars(cls), cls.__qualname__)
        for cls in type(learner).__mro__
        if "micro_batches" in vars(cls)
    ]


def check_ordinary_healthy_only_update():
    """Ordinary Learners keep upstream's update of the healthy Learners only."""
    group = two_module_group(OrdinaryLearner, LocalStampModule)
    try:
        assert not OrdinaryLearner.accumulates_gradients()
        # Ray's actor subclass rebinds the inherited hook, yet the Learner built.
        owners = [result.get() for result in group.foreach_learner(micro_batch_owners)]
        assert all(rows[0][0] and rows[1:] == [(False, "Learner")] for rows in owners), owners
        assert len(group.update(batch=two_module_batch())) == 2
        group._worker_manager.set_actor_state(0, healthy=False)
        assert len(group.update(batch=two_module_batch())) == 1
        print("Ordinary learners updated the healthy learner alone", flush=True)
    finally:
        group.shutdown()


def halved(hook):
    """Split each micro-batch of `hook` in two. The split hook carries the
    name of `hook`, here Learner's own."""

    @functools.wraps(hook)
    def micro_batches(self, batch):
        parts = []
        for part in hook(self, batch):
            half = {mid: len(data[Columns.OBS]) // 2 for mid, data in part.items()}
            parts += [
                {mid: slice_rows(data, 0, half[mid]) for mid, data in part.items()},
                {mid: slice_rows(data, half[mid], None) for mid, data in part.items()},
            ]
        self.micro_batch_counts += (len(parts),)
        return parts

    return micro_batches


class DecoratedLearner(StampLearner):
    """Accumulate over micro-batches from a decorated override."""

    micro_batch_counts = ()
    micro_batches = halved(TorchLearner.micro_batches)

    @classmethod
    def accumulates_gradients(cls):
        return True


class RecordedBuild:
    """Each rank records its PID before its build, which fails."""

    pid_directory = None

    def build(self):
        rank = torch.distributed.get_rank()
        _record_pid(self.pid_directory, rank)
        _await_pid(self.pid_directory, 1 - rank)
        super().build()


class UndeclaredLearner(RecordedBuild, StampLearner):
    """Override `micro_batches()` without declaring accumulation."""

    micro_batches = halved(TorchLearner.micro_batches)


@_inject_tracing_into_class
class TracedStampLearner(StampLearner):
    """A Learner class that Ray's tracing wrapped in place."""


class CopiedMarkerLearner(RecordedBuild, TracedStampLearner):
    """Decorate the traced hook, copying its tracing marker, without declaring
    accumulation."""

    @functools.wraps(TracedStampLearner.micro_batches)
    def micro_batches(self, batch):
        raise AssertionError("an undeclared hook computed micro-batches")


def micro_batch_counts(learner):
    return learner.micro_batch_counts


def check_accumulation_declaration(run_dir):
    """A decorated override accumulates when declared and fails the build when not,
    including one whose decorator copies the tracing marker of a traced hook."""
    group = two_module_group(DecoratedLearner)
    try:
        assert DecoratedLearner.micro_batches.__qualname__ == "Learner.micro_batches"
        group.update(batch=two_module_batch())
        counts = [result.get() for result in group.foreach_learner(micro_batch_counts)]
        # Learner's hook yields the whole minibatch, which the decorator halves.
        assert len(counts) == 2 and all(c and set(c) == {2} for c in counts), counts
        print(f"Declared decorated override accumulated micro-batches {counts}", flush=True)
    finally:
        group.shutdown()

    assert CopiedMarkerLearner.micro_batches.__ray_tracing_wrapped__
    for learner_class in (UndeclaredLearner, CopiedMarkerLearner):
        directory = run_dir / learner_class.__name__
        directory.mkdir(parents=True)
        learner_class.pid_directory = str(directory)
        elapsed = _expect_group_failure(
            lambda: two_module_group(learner_class), "ValueError",
            "overrides `micro_batches()` but its `accumulates_gradients()` returns False",
            _RecordedPids(directory),
        )
        print(
            f"{learner_class.__name__}: build raised ValueError after {elapsed:.1f} s",
            flush=True,
        )


def filter_every_module(learner):
    if torch.distributed.get_rank() == 0:
        learner.should_module_be_updated = lambda *args: False
    return os.getpid()


def witness_state(learner):
    learner.set_state = lambda state: setattr(learner, "witness", state)
    learner.before_gradient_based_update = lambda **kwargs: setattr(learner, "updated", True)


def witnessed_state(learner):
    return torch.distributed.get_rank(), getattr(learner, "witness", None)


def witnessed_update(learner):
    return getattr(learner, "updated", False)


def check_partial_calls_refused(group):
    """Accumulating learners take no call that could reach only some ranks."""
    group.foreach_learner(witness_state)
    for unsupervised in ({"timeout_seconds": 2}, {"return_obj_refs": True}):
        try:
            group.foreach_learner(witnessed_state, **unsupervised)
        except ValueError as error:
            assert "only synchronous calls" in str(error), error
        else:
            raise AssertionError(f"accumulating learners accepted {unsupervised}")
    assert group._worker_manager.healthy_actor_ids() == [0, 1]
    group.set_state({COMPONENT_LEARNER: "every rank"})
    states = sorted(result.get() for result in group.foreach_learner(witnessed_state))
    assert states == [(0, "every rank"), (1, "every rank")], states
    # A rank out of service refuses a call rather than letting it skip that rank.
    group._worker_manager.set_actor_state(0, healthy=False)
    for name, call in (
        ("set_state", lambda: group.set_state({COMPONENT_LEARNER: "some ranks"})),
        ("update", lambda: group.update(batch=two_module_batch())),
    ):
        try:
            call()
        except LearnerFailure as error:
            assert "out of service" in str(error), error
        else:
            raise AssertionError(f"{name} skipped a rank out of service")
    group._worker_manager.set_actor_state(0, healthy=True)
    states = sorted(result.get() for result in group.foreach_learner(witnessed_state))
    assert states == [(0, "every rank"), (1, "every rank")], states
    assert not any(result.get() for result in group.foreach_learner(witnessed_update))
    print("Accumulating learners refused timed, object-ref, and partial calls", flush=True)


class _RecordedPids:
    """The learner PIDs that a failing startup recorded, read after it failed."""

    def __init__(self, directory):
        self.directory = Path(directory)

    def __iter__(self):
        return (int(path.read_text()) for path in sorted(self.directory.glob("[0-9]")))


def check_recurrent_variance():
    """Explained variance over [batch, time] rows ignores padding wherever it lands."""
    targets = torch.tensor([[1.0, 2.0], [3.0, 9999.0]])
    values = torch.tensor([[0.0, 2.0], [2.0, -9999.0]])
    mask = torch.tensor([[True, True], [True, False]])
    split = sum(
        _value_moments(targets[rows], values[rows], mask[rows])
        for rows in (slice(0, 1), slice(1, 2))
    )
    expected = explained_variance(targets[mask], values[mask])
    torch.testing.assert_close(_explained_variance_from_moments(split), expected.squeeze())


def git_output(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def learner_receipt(learner):
    module = learner.module["default_policy"].unwrapped()
    estimation = learner._learner_connector.connectors[-1]
    return (
        os.getpid(),
        tuple(ray.get_runtime_context().get_accelerator_ids()["GPU"]),
        learner.checked_batches,
        learner.bootstrap_rows,
        module.weight.item(),
        ray_provenance(),
        learner.micro_batch_counts,
        (estimation.parts, tuple(estimation.grad_enabled)),
        learner.checked_variances,
    )


def learner_receipts(algorithm):
    receipts = [
        result.get()
        for result in algorithm.learner_group.foreach_learner(learner_receipt)
    ]
    assert len(receipts) == 2
    devices = {receipt[1] for receipt in receipts}
    assert len(devices) == 2 and all(len(assigned) == 1 for assigned in devices)
    assert all(receipt[5] == ray_provenance() for receipt in receipts)
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--corrupt-behavior-logits", choices=("anchor", "value"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    fork = root / "externals" / "ray"
    ray_source = Path(ray.rllib.__file__).resolve()
    assert ray_source == fork / "rllib" / "__init__.py", ray_source
    fork_pin = git_output(root, "rev-parse", "HEAD:externals/ray")
    assert git_output(fork, "rev-parse", "HEAD") == fork_pin
    assert not git_output(fork, "status", "--porcelain")
    version = runpy.run_path(str(fork / "python" / "ray" / "_version.py"))["version"]
    assert ray.__version__ == importlib.metadata.version("ray") == version
    core_delta = git_output(fork, "diff", "--name-only", ray.__commit__, fork_pin)
    assert all(path.startswith("rllib/") for path in core_delta.splitlines())
    git_output(fork, "merge-base", "--is-ancestor", ray.__commit__, fork_pin)
    print(
        json.dumps(
            {
                "fork": fork_pin,
                "rllib": str(ray_source),
                "core_commit": ray.__commit__,
                "core_version": importlib.metadata.version("ray"),
                "raylet": ray._raylet.__file__,
                "torch": torch.__version__,
                "gymnasium": gym.__version__,
            }
        ),
        flush=True,
    )
    assert torch.cuda.device_count() == 2
    ray.init(
        num_cpus=8,
        num_gpus=2,
        object_store_memory=128 * 1024 * 1024,
        include_dashboard=False,
        _temp_dir=str(args.run_dir.resolve()),
        log_to_driver=True,
    )
    algorithm = None
    try:
        config = (
            PPOConfig()
            .environment(RaggedEnv)
            .env_runners(
                env_runner_cls=CpuEnvRunner,
                num_env_runners=2,
                num_envs_per_env_runner=2,
                num_gpus_per_env_runner=0,
                batch_mode="complete_episodes",
            )
            .fault_tolerance(restart_failed_env_runners=False)
            .learners(
                learner_class=ProbeLearner, num_learners=2, num_gpus_per_learner=1
            )
            .training(
                train_batch_size_per_learner=16,
                minibatch_size=8,
                num_epochs=1,
            )
            .rl_module(
                rl_module_spec=RLModuleSpec(
                    module_class=ProbeModule,
                    model_config={
                        "corrupt_behavior_logits": args.corrupt_behavior_logits
                    },
                )
            )
            .callbacks(ProbeCallbacks)
        )
        storage = StorageContext(
            storage_path=str(args.run_dir.resolve()),
            experiment_dir_name="ragged-ppo",
            trial_dir_name="probe",
        )
        algorithm = PPO(config=config, storage=storage)
        initial = learner_receipts(algorithm)
        print(f"Initial learner receipts {initial}", flush=True)
        before = {receipt[0]: receipt[4] for receipt in initial}
        assert all(weight == BEHAVIOR_WEIGHT for weight in before.values())
        try:
            algorithm.train()
        except AssertionError as error:
            # The learner group raises the failing learner's own error.
            factor = args.corrupt_behavior_logits
            mismatch = f"Transported behavior {factor} logits differ"
            if not factor or mismatch not in str(error):
                raise
            print(
                f"Distributed ragged PPO joint rejected corruption. {error}",
                flush=True,
            )
            return
        assert (
            not args.corrupt_behavior_logits
        ), "PPO accepted corrupted behavior logits"
        learners = learner_receipts(algorithm)
        for pid, _, batches, bootstrap_rows, weight, _, micro, values, variances in learners:
            assert batches > 0 and bootstrap_rows > 0 and weight != before[pid]
            assert variances == len(micro)
            assert micro and all(count > 1 for count in micro)
            # Chunked GAE ran without gradients and matched whole-batch GAE.
            parts, grad_enabled = values
            assert parts > 1 and grad_enabled == (False,), values
        counts = {receipt[6] for receipt in learners}
        assert len(counts) == 2, counts
        assert len({receipt[4] for receipt in learners}) == 1
        print(f"Learner receipts {learners}", flush=True)
        algorithm.stop()
        algorithm = None
        check_recurrent_variance()
        check_two_modules()
        check_ordinary_healthy_only_update()
        check_accumulation_declaration(args.run_dir.resolve() / "undeclared-pids")
        check_failures_end_the_learner_group(args.run_dir.resolve() / "failure-pids")
        print("Distributed ragged PPO joint passed", flush=True)
    finally:
        if algorithm is not None:
            algorithm.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
