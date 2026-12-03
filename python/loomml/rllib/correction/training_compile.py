"""The compile backend of the correction learner's training forward."""

from functools import cache

import torch
from torch import Tensor
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files

# Measured cold compile of every graph of the training forward in one CUDA
# learner process on an RTX 4090: over curriculum-mix minibatches, 86 to 98
# seconds for its two graphs, one for single-row passes and one for larger
# passes.
TRAINING_COMPILE_SECONDS = 100

_EMBEDDING_BACKWARD = torch.ops.aten.embedding_dense_backward.default


def learner_compiles(config):
    """Whether a learner of this configuration compiles its training forward.

    A configuration that leaves `torch_compile_learner` unset compiles CUDA
    learners only. A CPU learner's group reductions count rows with an output
    whose shape depends on data, so its training forward would compile as
    several graphs that no CUDA learner runs, at a cost above its eager
    training. An explicit setting applies to either device.
    """
    if config.torch_compile_learner is None:
        return config.num_gpus_per_learner > 0
    return config.torch_compile_learner


@torch.library.custom_op("loom_correction::embedding_dense_backward", mutates_args=())
def _aten_embedding_backward(
    grad: Tensor, indices: Tensor, num_weights: int, padding_idx: int, scale_grad_by_freq: bool
) -> Tensor:
    """ATen's embedding backward, which Inductor calls as an opaque kernel."""
    return _EMBEDDING_BACKWARD(grad, indices, num_weights, padding_idx, scale_grad_by_freq)


@_aten_embedding_backward.register_fake
def _(grad, indices, num_weights, padding_idx, scale_grad_by_freq):
    return grad.new_empty((num_weights, *grad.shape[indices.dim():]))


_ATEN_EMBEDDING_BACKWARD = torch.ops.loom_correction.embedding_dense_backward.default


class _KeepAtenEmbeddingBackward(CustomGraphPass):
    """Refuse a joint training graph that decomposed the embedding backward.

    Every node traced from the embedding backward records that operator as its
    original ATen operator, and the backend maps the operator to the ATen
    kernel. Any other node traced from it is a decomposition. A graph without
    an embedding gradient has no such node.

    Inductor and AOTAutograd key their caches by this pass's identity, a hash
    of this file, which defines the backend. A cached graph that stock
    Inductor or another version of this backend compiled is never reused.
    """

    def __call__(self, graph):
        # Graph copies copy each node's operators, so operators compare by name.
        for node in graph.nodes:
            if str(node.meta.get("original_aten")) == str(_EMBEDDING_BACKWARD) and str(
                node.target
            ) != str(_ATEN_EMBEDDING_BACKWARD):
                raise RuntimeError(
                    "the compiled training backward decomposed the embedding backward"
                )

    def uuid(self):
        return get_hash_for_files((__file__,))


@cache
def training_backend():
    """Inductor with the embedding backward left to ATen.

    Inductor decomposes the embedding backward into atomic adds, which contend
    on the node embeddings' few-row tables and dominate the compiled backward.
    ATen reduces sorted segments instead. Only this backend's decomposition
    table maps the operator to ATen's kernel, so no other compile changes.

    Dynamo keys compiled code by backend identity, so a process has one
    backend. A module built later in the same process reuses the compiled
    code instead of recompiling, which would fall back to eager after the
    recompile limit.
    """
    from torch._inductor.compile_fx import compile_fx
    from torch._inductor.decomposition import select_decomp_table

    def backend(graph, example_inputs):
        decompositions = {**select_decomp_table(), _EMBEDDING_BACKWARD: _ATEN_EMBEDDING_BACKWARD}
        return compile_fx(
            graph,
            example_inputs,
            decompositions=decompositions,
            config_patches={"joint_custom_pre_pass": _KeepAtenEmbeddingBackward()},
        )

    return backend
