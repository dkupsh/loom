"""The scriptable actor for CorrectionPolicyRecipe 2.0."""

import io
import json
import math
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple
from zipfile import is_zipfile

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cpu_scoring import ActorExportError, ActorExportFailure, run_canonical_cpu_worker


OPERATION_TABLE_FILENAME = "correction-policy-operations.1.0.json"
_WIDTH = 64
_GLOBAL_WIDTH = 41
_HEADS = 4
_CPU_PROJECTION_ROWS = 64

# Node Kind's four contiguous blocks, in contract order.
_NODE_BLOCK_SIZES = (7, 1, 2, 1)


class GraphUnion(NamedTuple):
    observation: Dict[str, Tensor]
    node_graph: Tensor
    node_offsets: Tensor
    anchor_nodes: Tensor
    anchor_offsets: Tensor


class GraphEncoding(NamedTuple):
    nodes: Tensor
    context: Tensor


class _Groups(NamedTuple):
    index: Tensor
    size: int
    lengths: Tensor


def _groups(index: Tensor, size: int) -> _Groups:
    lengths = (
        torch.bincount(index, minlength=size)
        if index.device.type == "cpu"
        else index.new_empty(0)
    )
    return _Groups(index, size, lengths)


_ROLLOUT_KERNELS = ContextVar("correction_rollout_kernels", default=False)


@contextmanager
def rollout_kernels():
    """Run eager CPU forwards in this context with parallel rollout kernels.

    They compute the canonical path's function in another summation order.
    Only an env runner's sampler opts in, around the forward that chooses its
    actions; every other caller, including the runner's callbacks, bundle
    export's parity check, learners, and value scoring, keeps the canonical
    path.
    """
    token = _ROLLOUT_KERNELS.set(True)
    try:
        yield
    finally:
        _ROLLOUT_KERNELS.reset(token)


def _rollout_cpu(rows: Tensor) -> bool:
    # Callers test this inside `if not torch.jit.is_scripting()`, which
    # TorchScript does not compile, so the archive's code records are
    # unchanged. A compiled forward never opts in, and Dynamo folds the test
    # before it would trace the context variable.
    return (
        not torch.compiler.is_compiling()
        and rows.device.type == "cpu"
        and _ROLLOUT_KERNELS.get()
    )


def _group_sum(rows: Tensor, groups: _Groups) -> Tensor:
    if not torch.jit.is_scripting():
        if _rollout_cpu(rows):
            # CPU rows arrive in segment order, described by the lengths.
            owners = _row_owners(groups.lengths, rows.size(0))
            return rows.new_zeros((groups.size, rows.size(1))).index_add_(0, owners, rows)
    if rows.device.type == "cpu":
        return torch.segment_reduce(rows, "sum", lengths=groups.lengths, unsafe=True)
    return rows.new_zeros((groups.size, rows.size(1))).index_add_(0, groups.index, rows)


def _pooled_max(rows: Tensor, groups: _Groups) -> Tensor:
    """Each owner's maximum, splitting the gradient evenly among tied rows.

    An owner without rows gets -inf. The amax backward counts the initializer
    as tied wherever it equals the maximum, even when the reduction excludes
    it, so the initializer is NaN, which equals no maximum.
    """
    maxima = rows.new_full((groups.size, rows.size(1)), float("nan")).scatter_reduce_(
        0, groups.index[:, None].expand_as(rows), rows, "amax", include_self=False
    )
    present = torch.zeros(groups.size, dtype=torch.bool, device=rows.device)
    present = present.index_fill_(0, groups.index, True)
    return maxima.masked_fill(~present[:, None], float("-inf"))


def _segment_max(rows: Tensor, groups: _Groups) -> Tensor:
    """Each owner's maximum over rows sorted by owner, without a gradient.

    CPU segment_reduce's max backward gives each tied row the whole gradient
    when that gradient is negative, so maxima with gradients use _pooled_max.
    Without a gradient, the -inf initializer needs no presence mask.
    """
    rows = rows.detach()
    if not torch.jit.is_scripting():
        if _rollout_cpu(rows):
            owners = _row_owners(groups.lengths, rows.size(0))
            maxima = rows.new_full((groups.size, rows.size(1)), float("-inf"))
            return maxima.scatter_reduce_(
                0, owners[:, None].expand_as(rows), rows, "amax", include_self=True
            )
    if rows.device.type == "cpu":
        return torch.segment_reduce(rows, "max", lengths=groups.lengths, unsafe=True)
    maxima = rows.new_full((groups.size, rows.size(1)), float("-inf"))
    return maxima.scatter_reduce_(
        0, groups.index[:, None].expand_as(rows), rows, "amax", include_self=True
    )


def _offsets(counts: Tensor) -> Tensor:
    return torch.cat([counts.new_zeros(1), counts.cumsum(0)])


def _row_owners(counts: Tensor, rows: int) -> Tensor:
    return torch.repeat_interleave(
        torch.arange(counts.numel(), device=counts.device), counts, output_size=rows
    )


def disjoint_union(observations: List[Dict[str, Tensor]]) -> GraphUnion:
    """Batch contract observations with independent node and anchor ordinals."""
    node_lengths: List[int] = []
    arc_lengths: List[int] = []
    for observation in observations:
        node_lengths.append(observation["node.Kind"].numel())
        arc_lengths.append(observation["arc.source"].numel())

    union: Dict[str, Tensor] = {}
    for key in observations[0]:
        rows: List[Tensor] = []
        for observation in observations:
            rows.append(observation[key])
        union[key] = torch.stack(rows) if key == "global" else torch.cat(rows)

    device = union["node.Kind"].device
    node_counts = torch.tensor(node_lengths, dtype=torch.long, device=device)
    arc_counts = torch.tensor(arc_lengths, dtype=torch.long, device=device)
    node_offsets = _offsets(node_counts)
    node_graph = _row_owners(node_counts, union["node.Kind"].numel())
    arc_graph = _row_owners(arc_counts, union["arc.source"].numel())
    arc_offsets = node_offsets.index_select(0, arc_graph)
    union["arc.source"] = union["arc.source"].long() + arc_offsets
    union["arc.target"] = union["arc.target"].long() + arc_offsets
    anchor_nodes = torch.nonzero(union["node.Movable"] == 1).flatten()
    anchor_graph = node_graph.index_select(0, anchor_nodes)
    anchor_counts = torch.zeros_like(node_counts).index_add_(
        0, anchor_graph, torch.ones_like(anchor_graph)
    )
    return GraphUnion(
        union, node_graph, node_offsets, anchor_nodes, _offsets(anchor_counts)
    )


def _numeric(values: Tensor) -> Tensor:
    values = values.float()
    absent = values == -1
    magnitude = values.sign() * values.abs().log1p()
    return torch.cat([magnitude.masked_fill(absent, 0.0), absent.float()], dim=-1)


def _embedding(entries: int, width: int) -> nn.Embedding:
    # TorchScript registers constants from a set. One key preserves
    # vocabulary specialization without depending on that set's order.
    embedding = nn.Embedding(entries, width)
    embedding.__constants__ = ["num_embeddings"]
    return embedding


def _row_norm(width: int) -> nn.LayerNorm:
    norm = nn.LayerNorm(width)
    norm.__constants__ = ["normalized_shape"]
    return norm


class _RowLinear(nn.Linear):
    """Project canonical CPU rows with a batch-size-independent reduction."""

    __constants__ = ["projection_shape"]
    panel_rows: int

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        self.projection_shape = (in_features, out_features)
        self.panel_rows = _CPU_PROJECTION_ROWS

    def forward(self, input: Tensor) -> Tensor:
        rows = input.size(0)
        if input.device.type != "cpu" or rows == 0:
            return F.linear(input, self.weight, self.bias)
        if not torch.jit.is_scripting():
            if _rollout_cpu(input):
                return F.linear(input, self.weight, self.bias)
        if self.projection_shape[1] == 1:
            output = (input * self.weight).sum(dim=-1, keepdim=True)
            bias = self.bias
            return output if bias is None else output + bias

        # Each panel uses its own GEMM with the same shape, including a
        # partial final panel. Batch size cannot select a batched GEMM.
        extra = (-rows) % self.panel_rows
        panels = F.pad(input, [0, 0, 0, extra]).split(self.panel_rows)
        projected = [F.linear(panel, self.weight, self.bias) for panel in panels]
        return torch.cat(projected)[:rows]


class _NodeEmbedding(nn.Module):
    def __init__(self, operations: int):
        super().__init__()
        # Index zero is a learned row for the contract's -1 sentinel.
        self.kind = _embedding(sum(_NODE_BLOCK_SIZES) + 1, _WIDTH)
        self.operation = _embedding(operations + 1, _WIDTH)
        self.movable = _embedding(3, _WIDTH)
        self.bound = _embedding(3, _WIDTH)
        self.tag_state = _embedding(5, _WIDTH)
        self.numeric_columns = (
            "node.CoveredOperations",
            "node.BitWidth",
            "node.ContextCapacity",
            "node.ContextOccupied",
            "node.Overuse",
            "node.RoutePressure",
            "node.RouteHeadroom",
            "node.DomainSize",
            "node.ResidentDemand",
            "node.FanIn",
            "node.FanOut",
            "node.Sinks",
            "node.UnroutedSinks",
        )
        self.numeric = _RowLinear(2 * len(self.numeric_columns), _WIDTH)

    def forward(self, observation: Dict[str, Tensor]) -> Tensor:
        counts = torch.stack([observation[key] for key in self.numeric_columns], dim=1)
        return (
            self.kind(observation["node.Kind"].long() + 1)
            + self.operation(observation["node.Operation"].long() + 1)
            + self.movable(observation["node.Movable"].long() + 1)
            + self.bound(observation["node.Bound"].long() + 1)
            + self.tag_state(observation["node.TagState"].long() + 1)
            + self.numeric(_numeric(counts))
        )


class _GraphAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = _HEADS
        self.head_width = _WIDTH // _HEADS
        self.width = _WIDTH
        self.attention_scale = 1.0 / math.sqrt(self.head_width)
        self.attention_norm = _row_norm(_WIDTH)
        self.qkv = _RowLinear(_WIDTH, 3 * _WIDTH)
        self.arc_kind = _embedding(9, 2 * _WIDTH)
        self.arc_attribute = _RowLinear(2, 2 * _WIDTH, bias=False)
        self.update = _RowLinear(_WIDTH, _WIDTH)
        self.ffn_norm = _row_norm(_WIDTH)
        self.ffn = nn.Sequential(
            _RowLinear(_WIDTH, 256), nn.GELU(), _RowLinear(256, _WIDTH)
        )

    def forward(
        self,
        nodes: Tensor,
        source: Tensor,
        incoming: _Groups,
        kind: Tensor,
        attribute: Tensor,
    ) -> Tensor:
        target = incoming.index
        q, k, v = self.qkv(self.attention_norm(nodes)).chunk(3, dim=-1)
        edge_key, edge_value = (self.arc_kind(kind) + self.arc_attribute(attribute)).chunk(
            2, dim=-1
        )
        queries = q.index_select(0, target).reshape(-1, self.heads, self.head_width)
        keys = (k.index_select(0, source) + edge_key).reshape(-1, self.heads, self.head_width)
        values = (v.index_select(0, source) + edge_value).reshape(
            -1, self.heads, self.head_width
        )
        scores = (queries * keys).sum(-1) * self.attention_scale

        # A stable softmax over incoming arcs for each destination and head.
        maxima = _segment_max(scores, incoming)
        weights = (scores - maxima.index_select(0, target)).exp()
        totals = _group_sum(weights, incoming)
        weights = weights / totals.index_select(0, target)

        messages = (values * weights.unsqueeze(-1)).reshape(-1, self.width)
        aggregate = _group_sum(messages, incoming)
        nodes = nodes + self.update(aggregate)
        return nodes + self.ffn(self.ffn_norm(nodes))


def _typed_pool(nodes: Tensor, groups: _Groups, order: Tensor) -> Tensor:
    maxima = _pooled_max(nodes, groups)
    if nodes.device.type == "cpu":
        nodes = nodes.index_select(0, order)
        counts = groups.lengths.to(dtype=nodes.dtype)
    else:
        counts = nodes.new_zeros(groups.size).index_add_(
            0, groups.index, torch.ones_like(groups.index, dtype=nodes.dtype)
        )
    totals = _group_sum(nodes, groups)
    means = totals / counts.clamp_min(1).unsqueeze(1)
    present = counts > 0
    maxima = maxima.masked_fill(~present[:, None], 0.0)
    return torch.cat(
        [means, maxima, counts.log1p()[:, None], present.float()[:, None]], dim=1
    )


class _TypedExchange(nn.Module):
    def __init__(self, block_count: int, pool_width: int):
        super().__init__()
        self.width = _WIDTH
        self.projection = _RowLinear(pool_width, block_count * _WIDTH)
        self.gate = nn.Parameter(torch.ones(block_count, _WIDTH))
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, nodes: Tensor, pooled: Tensor, groups: Tensor) -> Tensor:
        updates = self.projection(pooled).reshape(pooled.size(0), -1, self.width)
        return nodes + (updates * self.gate).reshape(-1, self.width).index_select(0, groups)


class _GraphEncoder(nn.Module):
    def __init__(self, operations: int):
        super().__init__()
        self.embedding = _NodeEmbedding(operations)
        self.blocks = nn.ModuleList(_GraphAttention() for _ in range(6))
        self.block_count = len(_NODE_BLOCK_SIZES)
        self.register_buffer(
            "node_block",
            torch.tensor(
                [block for block, size in enumerate(_NODE_BLOCK_SIZES) for _ in range(size)]
            ),
        )
        self.pool_width = self.block_count * (2 * _WIDTH + 2)
        self.exchange_after_two = _TypedExchange(self.block_count, self.pool_width)
        self.exchange_after_four = _TypedExchange(self.block_count, self.pool_width)
        self.final_norm = _row_norm(_WIDTH)
        self.global_projection = _RowLinear(_GLOBAL_WIDTH, _WIDTH)
        self.context_width = self.pool_width + _WIDTH

    def forward(self, graphs: GraphUnion) -> GraphEncoding:
        obs = graphs.observation
        nodes = self.embedding(obs)
        source, target = obs["arc.source"], obs["arc.target"]
        kind = obs["arc.kind"].long()
        attribute = _numeric(obs["arc.attribute"].unsqueeze(-1))
        graph_count = obs["global"].size(0)
        blocks = self.node_block[obs["node.Kind"].long()]
        groups = graphs.node_graph * self.block_count + blocks
        pool_groups = _groups(groups, graph_count * self.block_count)
        pool_order = groups.new_empty(0)
        if nodes.device.type == "cpu":
            # Each segment reduces in the original local arc or node order.
            arc_order = torch.argsort(target, stable=True)
            source, target = source.index_select(0, arc_order), target.index_select(0, arc_order)
            kind, attribute = kind.index_select(0, arc_order), attribute.index_select(0, arc_order)
            pool_order = torch.argsort(groups, stable=True)
        incoming = _groups(target, nodes.size(0))

        for index, block in enumerate(self.blocks):
            nodes = block(nodes, source, incoming, kind, attribute)
            if index == 1:
                pooled = _typed_pool(nodes, pool_groups, pool_order).reshape(
                    graph_count, self.pool_width
                )
                nodes = self.exchange_after_two(nodes, pooled, groups)
            if index == 3:
                pooled = _typed_pool(nodes, pool_groups, pool_order).reshape(
                    graph_count, self.pool_width
                )
                nodes = self.exchange_after_four(nodes, pooled, groups)

        nodes = self.final_norm(nodes)
        pooled = _typed_pool(nodes, pool_groups, pool_order).reshape(
            graph_count, self.pool_width
        )
        context = torch.cat([pooled, self.global_projection(obs["global"])], dim=-1)
        return GraphEncoding(nodes, context)


def _readout(inputs: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(_RowLinear(inputs, hidden), nn.GELU(), _RowLinear(hidden, 1))


class _HardwareCompatibility(nn.Module):
    def __init__(self, context_width: int):
        super().__init__()
        self.query = _RowLinear(_WIDTH, _WIDTH)
        self.context_query = _RowLinear(context_width, _WIDTH, bias=False)
        self.key = _RowLinear(_WIDTH, _WIDTH)
        self.bilinear_scale = 1.0 / math.sqrt(_WIDTH)
        self.pair_residual = _readout(4 * _WIDTH + 11, 128)
        nn.init.zeros_(self.query.weight)
        nn.init.zeros_(self.query.bias)
        nn.init.zeros_(self.context_query.weight)
        nn.init.zeros_(self.pair_residual[-1].weight)
        nn.init.zeros_(self.pair_residual[-1].bias)

    def forward(
        self, anchors: Tensor, context: Tensor, values: Tensor,
        candidate_graph: Tensor, features: Tensor,
    ) -> Tensor:
        q = self.query(anchors).index_select(0, candidate_graph)
        q = q + self.context_query(context).index_select(0, candidate_graph)
        k = self.key(values)
        product = q * k
        bilinear = product.sum(-1) * self.bilinear_scale
        pair = self.pair_residual(torch.cat([q, k, product, q - k, features], dim=-1))
        return bilinear + pair.squeeze(-1)


class CorrectionActorCore(nn.Module):
    """Encode a disjoint union and score its anchors and selected domains."""

    def __init__(self, operations: int):
        super().__init__()
        self.encoder = _GraphEncoder(operations)
        self.context_norm = _row_norm(self.encoder.context_width)
        self.anchor_head = _readout(_WIDTH + self.encoder.context_width, _WIDTH)
        self.context_state = _embedding(3, _WIDTH)
        self.hardware_head = _readout(_WIDTH, _WIDTH)
        self.hardware_compatibility = _HardwareCompatibility(self.encoder.context_width)
        nn.init.zeros_(self.hardware_head[-1].weight)
        nn.init.zeros_(self.hardware_head[-1].bias)
        self.logit_scale_unconstrained = nn.Parameter(torch.zeros(()))

    def score_scale(self) -> Tensor:
        return 1.0 + 7.0 * self.logit_scale_unconstrained.sigmoid()

    def encode(self, graphs: GraphUnion) -> GraphEncoding:
        return self.encoder(graphs)

    def score_anchors(self, graphs: GraphUnion, encoding: GraphEncoding) -> Tensor:
        anchors = graphs.anchor_nodes
        context = self.context_norm(encoding.context)
        features = torch.cat(
            [
                encoding.nodes.index_select(0, anchors),
                context.index_select(0, graphs.node_graph.index_select(0, anchors)),
            ],
            dim=-1,
        )
        return self.anchor_head(features).squeeze(-1) * self.score_scale()

    def score_values(
        self,
        graphs: GraphUnion,
        encoding: GraphEncoding,
        anchors: Tensor,
        candidates: Dict[str, Tensor],
        candidate_graph: Tensor,
    ) -> Tensor:
        queries = encoding.nodes[:0]
        if graphs.anchor_nodes.numel() > 0:
            # Graphs without anchors own no candidate rows. Their query is
            # unused, so give them a valid index even at the end of the batch.
            starts = graphs.anchor_offsets[:-1]
            selected = (starts + anchors).masked_fill(
                starts == graphs.anchor_offsets[1:], 0
            )
            queries = encoding.nodes.index_select(0, graphs.anchor_nodes.index_select(0, selected))
        occurrences = (
            graphs.node_offsets.index_select(0, candidate_graph) + candidates["occurrence"].long()
        )
        context_state = self.context_state(candidates["context_state"].long())
        values = encoding.nodes.index_select(0, occurrences) + context_state
        context = self.context_norm(encoding.context)
        scores = self.hardware_head(values).squeeze(-1) + self.hardware_compatibility(
            queries, context, values, candidate_graph, candidates["features"]
        )
        return (scores * self.score_scale()).masked_fill(
            ~candidates["supported"], float("-inf")
        )

    def forward(
        self,
        graphs: GraphUnion,
        anchors: Tensor,
        candidates: Dict[str, Tensor],
        candidate_graph: Tensor,
    ) -> Tuple[GraphEncoding, Tensor, Tensor]:
        encoding = self.encode(graphs)
        return (
            encoding,
            self.score_anchors(graphs, encoding),
            self.score_values(graphs, encoding, anchors, candidates, candidate_graph),
        )


class CorrectionActor(nn.Module):
    """The exported single-graph interface over the learner's actor core."""

    __jit_ignored_attributes__ = ["_operation_table"]

    def __init__(self, operation_table: Path):
        super().__init__()
        self._operation_table = operation_table.resolve()
        operations = json.loads(self._operation_table.read_text(encoding="utf-8"))
        self.core = CorrectionActorCore(len(operations))

    @torch.jit.export
    def anchor_logits(self, input: Dict[str, Tensor]) -> Tensor:
        graphs = disjoint_union([input])
        return self.core.score_anchors(graphs, self.core.encode(graphs))

    @torch.jit.export
    def value_logits(
        self, input: Dict[str, Tensor], anchor: int, candidates: Dict[str, Tensor]
    ) -> Tensor:
        graphs = disjoint_union([input])
        occurrences = candidates["occurrence"]
        anchors = torch.tensor([anchor], dtype=torch.long, device=occurrences.device)
        candidate_graph = torch.zeros_like(occurrences, dtype=torch.long)
        return self.core.score_values(
            graphs, self.core.encode(graphs), anchors, candidates, candidate_graph
        )


def script_actor(actor: CorrectionActor, *, loom_contract: str | None = None) -> bytes:
    """Return the evaluation-mode archive produced by a fresh CPU worker."""
    request = io.BytesIO()
    torch.save((actor.state_dict(), loom_contract), request)
    archive = run_canonical_cpu_worker(
        __name__,
        "_script_actor_worker",
        str(actor._operation_table),
        payload=request.getvalue(),
    )
    if not is_zipfile(io.BytesIO(archive)):
        raise ActorExportError(
            ActorExportFailure.INVALID_RESPONSE, "Actor worker did not return a ZIP archive"
        )
    return archive


def _script_actor_worker(operation_table: str) -> bytes:
    state, contract = torch.load(
        io.BytesIO(sys.stdin.buffer.read()), map_location="cpu", weights_only=True
    )
    actor = CorrectionActor(Path(operation_table))
    actor.load_state_dict(state, assign=True)
    archive = io.BytesIO()
    extra = {} if contract is None else {"loom_contract": contract}
    torch.jit.save(torch.jit.script(actor.eval()), archive, _extra_files=extra)
    return archive.getvalue()
