"""The training backend refuses unsafe graphs and reuses its own cached graphs.

Each case runs in a fresh process over one persistent cache. Stock Inductor
first caches a training graph whose backward decomposes the embedding
backward. The backend then compiles under global Inductor settings that would
skip its guard and its routing, and it must miss both caches and call ATen's
embedding backward. The backend under another identity, with only the FX
graph cache enabled, must miss that cache too. Later processes must reuse
those graphs through the FX cache alone and through both caches.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

_ATEN_EMBEDDING_BACKWARD = "loom_correction::embedding_dense_backward"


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

    guard = training_compile._KeepAtenEmbeddingBackward()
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

    training_compile.configure_compiled_learner_process()
    if case == "stock":
        backend = "inductor"
    else:
        torch._inductor.config.use_joint_graph_passes = False
        torch._inductor.config.selective_decompose = True
        backend = training_compile.training_backend()
    if case in ("other", "warm_fx"):
        torch._functorch.config.enable_autograd_cache = False
    if case == "other":
        training_compile._KeepAtenEmbeddingBackward.uuid = lambda self: "another backend"
    table = torch.ones(8, 3, requires_grad=True)
    with profile(activities=[ProfilerActivity.CPU]) as trace:
        torch.compile(score, dynamic=True, backend=backend)(torch.arange(6), table).backward()
    calls = sum(event.name == _ATEN_EMBEDDING_BACKWARD for event in trace.events())
    print(json.dumps({**counters["aot_autograd"], **counters["inductor"], "aten_calls": calls}))


def run(site, case):
    command = [sys.executable, "-I", __file__, site, case]
    output = subprocess.run(command, capture_output=True, text=True, env=os.environ)
    assert output.returncode == 0, output.stderr
    return json.loads(output.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    site = str(Path(sys.argv[1]).resolve(strict=True))
    if len(sys.argv) > 2:
        sys.path.insert(0, site)
        if sys.argv[2] == "checks":
            check_guard()
            check_settings()
            print("{}")
        else:
            compile_once(sys.argv[2])
        sys.exit()
    run(site, "checks")
    stock = run(site, "stock")
    assert stock.get("autograd_cache_saved") == 1 and stock.get("fxgraph_cache_miss"), stock
    assert not stock["aten_calls"], stock
    first = run(site, "training")
    assert first.get("autograd_cache_miss") == 1 and first.get("fxgraph_cache_miss"), first
    assert not first.get("fxgraph_cache_hit") and first["aten_calls"], first
    other = run(site, "other")
    assert not other.get("autograd_cache_miss") and not other.get("autograd_cache_hit"), other
    assert other.get("fxgraph_cache_miss") and not other.get("fxgraph_cache_hit"), other
    warm_fx = run(site, "warm_fx")
    assert not warm_fx.get("autograd_cache_miss") and not warm_fx.get("autograd_cache_hit"), warm_fx
    assert warm_fx.get("fxgraph_cache_hit") and not warm_fx.get("fxgraph_cache_miss"), warm_fx
    assert warm_fx["aten_calls"], warm_fx
    again = run(site, "training")
    assert again.get("autograd_cache_hit") == 1 and again.get("fxgraph_cache_hit"), again
    assert not again.get("fxgraph_cache_miss") and again["aten_calls"], again
