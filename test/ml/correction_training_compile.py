"""The training backend compiles and reuses only its own training graphs.

Each case runs in a fresh process over one persistent cache. Stock Inductor
first caches a training graph whose backward decomposes the embedding
backward. The backend then compiles under global Inductor settings that would
skip its guard and its routing, and it must miss both caches and call ATen's
embedding backward. The backend under another identity, with only the FX
graph cache enabled, must miss that cache too. A later process must reuse the
backend's graphs from both caches.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

_ATEN_EMBEDDING_BACKWARD = "loom_correction::embedding_dense_backward"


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

    if case == "stock":
        backend = "inductor"
    else:
        torch._inductor.config.use_joint_graph_passes = False
        torch._inductor.config.selective_decompose = True
        backend = training_compile.training_backend()
    if case == "other":
        torch._functorch.config.enable_autograd_cache = False
        training_compile._KeepAtenEmbeddingBackward.uuid = lambda self: "another backend"
    table = torch.ones(8, 3, requires_grad=True)
    with training_compile.training_settings(), profile(activities=[ProfilerActivity.CPU]) as trace:
        torch.compile(score, dynamic=True, backend=backend)(torch.arange(6), table).backward()
    calls = sum(event.name == _ATEN_EMBEDDING_BACKWARD for event in trace.events())
    print(json.dumps({**counters["aot_autograd"], **counters["inductor"], "aten_calls": calls}))


def run(site, case):
    command = [sys.executable, "-I", __file__, site, case]
    output = subprocess.run(command, check=True, capture_output=True, text=True, env=os.environ)
    return json.loads(output.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    site = str(Path(sys.argv[1]).resolve(strict=True))
    if len(sys.argv) > 2:
        sys.path.insert(0, site)
        compile_once(sys.argv[2])
        sys.exit()
    stock = run(site, "stock")
    assert stock.get("autograd_cache_saved") == 1 and stock.get("fxgraph_cache_miss"), stock
    assert not stock["aten_calls"], stock
    first = run(site, "training")
    assert first.get("autograd_cache_miss") == 1 and first.get("fxgraph_cache_miss"), first
    assert not first.get("fxgraph_cache_hit") and first["aten_calls"], first
    other = run(site, "other")
    assert not other.get("autograd_cache_miss") and not other.get("autograd_cache_hit"), other
    assert other.get("fxgraph_cache_miss") and not other.get("fxgraph_cache_hit"), other
    again = run(site, "training")
    assert again.get("autograd_cache_hit") == 1 and again.get("fxgraph_cache_hit"), again
    assert not again.get("fxgraph_cache_miss") and again["aten_calls"], again
