"""The compile backend of the correction learner's training forward."""

from contextlib import contextmanager
from pathlib import Path

import torch
from torch import Tensor
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files

# Measured cold compile of every graph of the training forward in one CUDA
# learner process on an RTX 4090: over curriculum-mix minibatches, 86 to 98
# seconds for its two graphs, one for single-row passes and one for larger
# passes.
TRAINING_COMPILE_SECONDS = 100

_EMBEDDING_BACKWARD = torch.ops.aten.embedding_dense_backward
# The grouped CUDA reduction, imported only by a CUDA backward.
_GROUPED_EMBEDDING_BACKWARD = Path(__file__).with_name("embedding_backward.py")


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
def _training_embedding_backward(
    grad: Tensor, indices: Tensor, num_weights: int, padding_idx: int, scale_grad_by_freq: bool
) -> Tensor:
    """The training graphs' embedding backward, which Inductor calls as an opaque kernel.

    On CUDA, a float32 backward without a padding row or frequency scaling,
    into a table the grouped reduction serves and from enough rows, is that
    reduction. Any other backward, including every CPU one, is ATen's sorted
    segment reduction.
    """
    plain = padding_idx == -1 and not scale_grad_by_freq
    if grad.is_cuda and grad.dtype == torch.float32 and grad.size(-1) > 0 and plain:
        from .embedding_backward import (
            GROUPED_MIN_ROWS,
            GROUPED_TABLE_ROWS,
            grouped_embedding_backward,
        )

        if num_weights <= GROUPED_TABLE_ROWS and indices.numel() >= GROUPED_MIN_ROWS:
            return grouped_embedding_backward(grad, indices, num_weights)
    return _EMBEDDING_BACKWARD.default(grad, indices, num_weights, padding_idx, scale_grad_by_freq)


@_training_embedding_backward.register_fake
def _(grad, indices, num_weights, padding_idx, scale_grad_by_freq):
    return grad.new_empty((num_weights, *grad.shape[indices.dim():]))


_TRAINING_EMBEDDING_BACKWARD = torch.ops.loom_correction.embedding_dense_backward.default


class _KeepTrainingEmbeddingBackward(CustomGraphPass):
    """Refuse a joint training graph whose embedding backward is not the backend's.

    Every node traced from the embedding backward records that operator as its
    original ATen operator, and the backend maps the operator to its own
    opaque kernel. Any other node traced from it is a decomposition, and the
    operator itself left in the graph is one that Inductor would lower. A
    graph without an embedding gradient has neither.

    Inductor and AOTAutograd key their caches by this pass's identity, a hash
    of this file and the grouped reduction's, which define the backend. A
    cached graph that stock Inductor or another version of this backend
    compiled is never reused.
    """

    def __call__(self, graph):
        # Graph copies copy each node's operators, so operators compare by name.
        family = str(_EMBEDDING_BACKWARD)
        overload_prefix = f"{family}."
        wrapper = str(_TRAINING_EMBEDDING_BACKWARD)
        for node in graph.nodes:
            target = str(node.target)
            operators = (target, str(node.meta.get("original_aten")))
            if target != wrapper and any(
                name == family or name.startswith(overload_prefix) for name in operators
            ):
                raise RuntimeError(
                    "the compiled training backward does not call the backend's embedding backward"
                )

    def uuid(self):
        return get_hash_for_files((__file__, str(_GROUPED_EMBEDDING_BACKWARD)))


@contextmanager
def training_settings(*, enabled=True):
    """Apply compiler settings in the context executing correction training.

    AOTAutograd chooses donation while compiling and checks it during the
    retained backwards. Dynamo reads the recompile limit before entering the
    backend, and error suppression would hide the backend's refusals.
    """
    if not enabled:
        yield
        return

    from torch._dynamo import config as dynamo_config
    from torch._functorch import config as functorch_config

    # A fresh Torch config patch creates a ContextVar that the executing
    # context retains after exit. Use the existing config entries so the
    # number of context variables stays bounded across training forwards.
    suppress_errors = dynamo_config.suppress_errors
    fail_on_recompile = dynamo_config.fail_on_recompile_limit_hit
    donated_buffer = functorch_config.donated_buffer
    try:
        dynamo_config.suppress_errors = False
        dynamo_config.fail_on_recompile_limit_hit = True
        functorch_config.donated_buffer = False
        yield
    finally:
        functorch_config.donated_buffer = donated_buffer
        dynamo_config.fail_on_recompile_limit_hit = fail_on_recompile
        dynamo_config.suppress_errors = suppress_errors


def _require_supported_settings():
    from torch._dynamo import config as dynamo_config
    from torch._inductor import config as inductor_config
    from torch._inductor.compiler_bisector import CompilerBisector

    if "JOINT_CUSTOM_PRE_PASS" in inductor_config.disabled_passes.upper():
        raise RuntimeError("correction training requires Inductor's joint_custom_pre_pass")
    if CompilerBisector.get_backend() is not None:
        raise RuntimeError("correction training is incompatible with compiler bisection")
    if dynamo_config.suppress_errors:
        raise RuntimeError("correction training requires Dynamo suppress_errors=False")
    if inductor_config.fallback_embedding_bag_byte_unpack and not inductor_config.fallback_random:
        raise RuntimeError(
            "correction training cannot use fallback_embedding_bag_byte_unpack with "
            "fallback_random=False because it mutates the shared decomposition table"
        )


class _TrainingDecompositions(dict):
    """Represent the stock decomposition selection and the local embedding override.

    Inductor can hash its stock selector by reference. An explicit table also
    needs a reference because its entries include unpicklable bindings.
    """

    def __init__(self, expected_settings=None):
        from torch._inductor import config
        from torch._inductor.decomposition import select_decomp_table

        self._settings = (
            config.fallback_random,
            config.fallback_embedding_bag_byte_unpack,
            config.emulate_precision_casts,
        )
        if expected_settings is not None and expected_settings != self._settings:
            raise RuntimeError("correction decomposition settings changed during serialization")
        super().__init__(select_decomp_table())
        self[_EMBEDDING_BACKWARD.default] = _TRAINING_EMBEDDING_BACKWARD

    def __reduce__(self):
        return type(self), (self._settings,)


def _compile_training(graph, example_inputs):
    # Check before selecting a decomposition table or consulting either cache.
    _require_supported_settings()

    from torch._inductor.compile_fx import compile_fx

    # Inductor decomposes the embedding backward into contended atomic adds.
    # The correction backend calls its own embedding backward instead.
    return compile_fx(
        graph,
        example_inputs,
        decompositions=_TrainingDecompositions(),
        config_patches={
            "selective_decompose": False,
            "use_joint_graph_passes": True,
            "joint_custom_pre_pass": _KeepTrainingEmbeddingBackward(),
        },
    )


def training_backend():
    """Return the training backend with a stable identity for Dynamo's cache."""
    # Compiler bisection can replace the callable when torch.compile receives it.
    _require_supported_settings()
    return _compile_training
