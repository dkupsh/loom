"""The training backend never reuses a graph that stock Inductor cached.

Each case runs in a fresh process over one persistent cache. Stock Inductor
first caches a training graph whose backward decomposes the embedding
backward. The training backend must then compile its own graph and call
ATen's embedding backward, and a later process must reuse that graph.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import torch._functorch.config


def score(indices, table):
    return torch.nn.functional.embedding(indices, table).sin().sum()


def compile_once(site, stock):
    sys.path.insert(0, site)
    from torch._dynamo.utils import counters

    from loomml.rllib.correction.training_compile import training_backend

    torch._functorch.config.donated_buffer = False
    backend = "inductor" if stock else training_backend()
    table = torch.ones(8, 3, requires_grad=True)
    torch.compile(score, dynamic=True, backend=backend)(torch.arange(6), table).backward()
    print(json.dumps({**counters["aot_autograd"], **counters["inductor"]}))


def run(site, stock):
    command = [sys.executable, "-I", __file__, site, "stock" if stock else "training"]
    output = subprocess.run(command, check=True, capture_output=True, text=True, env=os.environ)
    return json.loads(output.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    site = str(Path(sys.argv[1]).resolve(strict=True))
    if len(sys.argv) > 2:
        compile_once(site, sys.argv[2] == "stock")
        sys.exit()
    stock = run(site, stock=True)
    assert stock.get("autograd_cache_saved") == 1 and not stock.get("extern_calls"), stock
    first = run(site, stock=False)
    assert first.get("autograd_cache_miss") == 1 and first.get("extern_calls"), first
    again = run(site, stock=False)
    assert again.get("autograd_cache_hit") == 1 and again.get("extern_calls"), again
