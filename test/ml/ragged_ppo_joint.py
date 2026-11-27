"""Prove unpadded observations and policy columns through distributed PPO."""

import argparse
import importlib.metadata
import json
import os
import runpy
import subprocess
from pathlib import Path

import gymnasium as gym
import numpy as np
import ray
import torch
from ray.rllib.algorithms.callbacks import RLlibCallback
from ray.rllib.algorithms.ppo import PPO, PPOConfig
from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.apis import ValueFunctionAPI
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.env.single_agent_env_runner import SingleAgentEnvRunner
from ray.rllib.utils.spaces.ragged import RaggedBatch
from ray.train._internal.storage import StorageContext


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


class ProbeLearner(PPOTorchLearner):
    checked_batches = 0
    bootstrap_rows = 0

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


def git_output(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def learner_receipt(learner):
    module = learner.module["default_policy"].unwrapped()
    return (
        os.getpid(),
        tuple(ray.get_runtime_context().get_accelerator_ids()["GPU"]),
        learner.checked_batches,
        learner.bootstrap_rows,
        module.weight.item(),
        ray_provenance(),
    )


def learner_receipts(algorithm):
    receipts = [
        result.get()
        for result in algorithm.learner_group.foreach_learner(learner_receipt)
    ]
    assert len(receipts) == 2
    devices = {devices for _, devices, _, _, _, _ in receipts}
    assert len(devices) == 2 and all(len(assigned) == 1 for assigned in devices)
    assert all(source == ray_provenance() for _, _, _, _, _, source in receipts)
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
        before = {pid: weight for pid, _, _, _, weight, _ in initial}
        assert all(weight == BEHAVIOR_WEIGHT for weight in before.values())
        try:
            algorithm.train()
        except ray.exceptions.RayTaskError as error:
            factor = args.corrupt_behavior_logits
            mismatch = f"Transported behavior {factor} logits differ"
            if not factor or mismatch not in str(error):
                raise
            detail = next(
                line.strip()
                for line in str(error).splitlines()
                if mismatch in line and "Expected" in line
            )
            print(
                f"Distributed ragged PPO joint rejected corruption. {detail}",
                flush=True,
            )
            return
        assert (
            not args.corrupt_behavior_logits
        ), "PPO accepted corrupted behavior logits"
        learners = learner_receipts(algorithm)
        for pid, _, batches, bootstrap_rows, weight, _ in learners:
            assert batches > 0 and bootstrap_rows > 0 and weight != before[pid]
        print(f"Learner receipts {learners}", flush=True)
        print("Distributed ragged PPO joint passed", flush=True)
    finally:
        if algorithm is not None:
            algorithm.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
