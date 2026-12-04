"""The training backend refuses unsafe graphs and reuses its own cached graphs.

Each case runs in a fresh process over one persistent cache. Stock Inductor
first caches a training graph whose backward decomposes the embedding
backward. The backend then compiles under global Inductor settings that would
skip its guard and its routing, and it must miss both caches and call its own
embedding backward. The backend under another identity, with only the FX
graph cache enabled, must miss that cache too. Later processes must reuse
those graphs through the FX cache alone and through both caches.
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from pathlib import Path
from unittest.mock import patch

_TRAINING_EMBEDDING_BACKWARD = "loom_correction::embedding_dense_backward"


class Case(Enum):
    CHECKS = "checks"
    STOCK = "stock"
    TRAINING = "training"
    OTHER = "other"
    WARM_FX = "warm_fx"
    WORKER_UPDATE = "worker_update"


def expect_refusal(action, message):
    try:
        action()
    except RuntimeError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"expected refusal mentioning {message}")


def check_guard():
    import torch

    from loomml.rllib.correction import training_compile

    guard = training_compile._KeepTrainingEmbeddingBackward()
    raw = torch.ops.aten.embedding_dense_backward
    wrapper = torch.ops.loom_correction.embedding_dense_backward.default

    def graph(target, original_aten=None):
        result = torch.fx.Graph()
        node = result.call_function(target, ())
        if original_aten is not None:
            node.meta["original_aten"] = original_aten
        result.output(node)
        return result

    for overload in raw.overloads():
        operator = getattr(raw, overload)
        expect_refusal(lambda: guard(graph(operator)), "embedding backward")
        expect_refusal(
            lambda: guard(graph(torch.ops.aten.add.Tensor, operator)), "embedding backward"
        )
        guard(graph(wrapper, operator))
    guard(graph(torch.ops.aten.add.Tensor))


def check_settings():
    from torch._dynamo import config as dynamo_config
    from torch._inductor import config as inductor_config
    from torch._inductor.compiler_bisector import CompilerBisector

    from loomml.rllib.correction import training_compile

    backend = training_compile.training_backend()

    def check(message):
        expect_refusal(training_compile.training_backend, message)
        expect_refusal(lambda: backend(None, []), message)

    with inductor_config.patch(disabled_passes="JOINT_CUSTOM_PRE_PASS"):
        check("joint_custom_pre_pass")
    with patch.object(CompilerBisector, "get_backend", return_value="inductor"):
        check("compiler bisection")
    with dynamo_config.patch(suppress_errors=True):
        check("suppress_errors=False")
    with inductor_config.patch(fallback_embedding_bag_byte_unpack=True, fallback_random=False):
        check("fallback_embedding_bag_byte_unpack")


def check_worker_update(fixture, scratch):
    sys.path.append(str(Path(__file__).resolve().parent))
    from correction_learner_joint import (
        ACTION_SPACE,
        DEFAULT_MODULE_ID,
        NUM_ENV_STEPS_SAMPLED_LIFETIME,
        OBSERVATION_SPACE,
        actor_cases,
        recipe,
        sample_episode,
    )
    from torch._dynamo import config as dynamo_config
    from torch._dynamo.utils import counters
    from torch._functorch import config as functorch_config

    from loomml.rllib.correction import learner as correction_learner

    def settings():
        return (
            dynamo_config.suppress_errors,
            dynamo_config.fail_on_recompile_limit_hit,
            functorch_config.donated_buffer,
        )

    config = recipe(fixture, scratch / "corpus").framework(torch_compile_learner=True)
    spaces = {DEFAULT_MODULE_ID: (OBSERVATION_SPACE, ACTION_SPACE)}
    build_settings = settings()
    assert build_settings == (True, False, True), build_settings
    learner = config.build_learner(spaces=spaces)
    module = learner.module[DEFAULT_MODULE_ID].unwrapped()
    _, observation = actor_cases()
    episode = sample_episode(module, observation, [0.2, -0.6, 1.5], 0.75)
    graphs = counters["stats"]["unique_graphs"]
    outcome_settings = []
    encoder_channel = correction_learner._encoder_channel

    def record_channel(*args):
        outcome_settings.append(settings())
        return encoder_channel(*args)

    def update():
        before = settings()
        with patch.object(correction_learner, "_encoder_channel", record_channel):
            learner.update(episodes=[episode], timesteps={NUM_ENV_STEPS_SAMPLED_LIFETIME: 50_000})
        return before, settings()

    with ThreadPoolExecutor(max_workers=1) as worker:
        before, after = worker.submit(update).result()

    assert counters["stats"]["unique_graphs"] > graphs, "worker update ran eagerly"
    assert outcome_settings and set(outcome_settings) == {(False, True, False)}, outcome_settings
    assert before == after == build_settings, (before, after)
    assert settings() == build_settings, settings()


def score(indices, table):
    import torch

    return torch.nn.functional.embedding(indices, table).sin().sum()


def compile_once(case):
    import torch
    import torch._functorch.config
    import torch._inductor.config
    from torch._dynamo.utils import counters
    from torch.profiler import ProfilerActivity, profile

    from loomml.rllib.correction import training_compile

    if case is not Case.STOCK:
        torch._inductor.config.use_joint_graph_passes = False
        torch._inductor.config.selective_decompose = True
    if case in (Case.OTHER, Case.WARM_FX):
        torch._functorch.config.enable_autograd_cache = False
    if case is Case.OTHER:
        training_compile._KeepTrainingEmbeddingBackward.uuid = lambda self: "another backend"
    table = torch.ones(8, 3, requires_grad=True)
    with training_compile.training_settings(), profile(activities=[ProfilerActivity.CPU]) as trace:
        backend = "inductor" if case is Case.STOCK else training_compile.training_backend()
        torch.compile(score, dynamic=True, backend=backend)(torch.arange(6), table).backward()
    calls = sum(event.name == _TRAINING_EMBEDDING_BACKWARD for event in trace.events())
    print(json.dumps({**counters["aot_autograd"], **counters["inductor"], "backend_calls": calls}))


def run(site, case):
    command = [sys.executable, "-I", __file__, site, case.value]
    output = subprocess.run(command, capture_output=True, text=True, env=os.environ)
    assert output.returncode == 0, output.stderr
    return json.loads(output.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    site = str(Path(sys.argv[1]).resolve(strict=True))
    if len(sys.argv) > 2:
        case = Case(sys.argv[2])
        sys.path.insert(0, site)
        if case is Case.CHECKS:
            check_guard()
            check_settings()
            print("{}")
        elif case is Case.WORKER_UPDATE:
            check_worker_update(*map(Path, sys.argv[3:]))
        else:
            compile_once(case)
        sys.exit()
    run(site, Case.CHECKS)
    stock = run(site, Case.STOCK)
    assert stock.get("autograd_cache_saved") == 1 and stock.get("fxgraph_cache_miss"), stock
    assert not stock["backend_calls"], stock
    first = run(site, Case.TRAINING)
    assert first.get("autograd_cache_miss") == 1 and first.get("fxgraph_cache_miss"), first
    assert not first.get("fxgraph_cache_hit") and first["backend_calls"], first
    other = run(site, Case.OTHER)
    assert not other.get("autograd_cache_miss") and not other.get("autograd_cache_hit"), other
    assert other.get("fxgraph_cache_miss") and not other.get("fxgraph_cache_hit"), other
    warm_fx = run(site, Case.WARM_FX)
    assert not warm_fx.get("autograd_cache_miss") and not warm_fx.get("autograd_cache_hit"), warm_fx
    again = run(site, Case.TRAINING)
    assert again.get("autograd_cache_hit") == 1, again
    for warm in (warm_fx, again):
        assert not warm.get("fxgraph_cache_bypass"), warm
        assert warm.get("fxgraph_cache_hit") == 2 and not warm.get("fxgraph_cache_miss"), warm
        assert warm["backend_calls"], warm
