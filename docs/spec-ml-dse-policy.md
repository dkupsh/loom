# Hardware Search Policy Contract

This document owns the observation schema, candidate features, outcome
channels, and parameter payload for the learned arm of
[Hardware Search](spec-dse-hardware-search.md). Hardware Search defines the
actions, native support, state transitions, and trace. The
[Graph Policy Core](spec-ml-graph-policy.md) defines the model, factorized
distribution, and training and inference interfaces.

## Contract Scope

The search-policy consumer form under
[Model Parameters and Training](spec-dse-feedback.md#model-parameters-and-training)
registers `ModelParameterContractRef("loom.dse.hardware_search_policy", 1.0, 0)`.
The contract pins the observation-schema digest, operation-table digest, and
the core's architecture and load-records digests. Its operation table is
the exact table registered for the
[Correction Policy Contract](spec-ml-correction-policy.md#contract-scope),
including `Composite`. The search version pins that table independently of
the correction contract version.

The trusted reference export uses the actor and scripted export source in
`loomml.rllib.graph_policy` with this contract's schema and operation table.
The native build compiles the digests from
`config/ml/hardware-search-policy-architecture.1.0.sha256` and
`config/ml/hardware-search-policy-load-records.1.0.sha256`. The native CPU
libtorch digest implementation computes both from that export. Bootstrap
exports may regenerate the digests for an unregistered contract version.
Smoke bundles are discarded. A registered contract version fixes both
digests. Changing either requires a new contract version.

## Observation

The native observation projects the occupied design, each slot's carried
schedule, the settled projection, and the restart's incumbent and accounting.
Training and deployment use the same native projection and candidate set.
Each observation and candidate member uses the narrowest fixed dtype that
holds its full admitted range over every state reachable from a root.
Integer facts use integer dtypes, with unsigned storage for nonnegative
members without an absence sentinel, except that members whose only exact
bound grows with the reachable graph size `S` and is not implied by an
admitted index check use `int64`. Inherited correction members keep their registered dtypes, except
`arc.attribute` under [Arcs](#arcs). Real-valued features use `binary32`, including the
numeric candidate vector required by the core. A count-valued entry in
that vector is the correctly rounded `binary32` of the exact count.

The native admission and reset check uses the reachable bounds in
[Corpus And Splits](spec-ml-dse-training.md#corpus-and-splits), the base
inventory, and the owner magnitude limits below. It validates every
member's range and reports `ObservationUnrepresentable { member }` if
a bound cannot be represented. This includes inherited correction fields
whose bounds change through qualification, rewritten graph size, or
derived magnitudes. Apply the correction field checks to those reachable
bounds, including port and instruction-context ordinals, per-launch
coverage and net counts, capacity and route-resource projections, and
Spatial domain and class sizes. Reductions across qualified launches
preserve the per-mapping maximum bound. Check the typed failure before
exposing a root observation or starting a learned search. Training
excludes a failing root, and deployment returns the typed `Unsupported`
outcome. Admitted runs cannot overflow a field mid-restart.

One policy accepts variable-length graphs for any representable nonempty
workload set. For a given state, the observation is a function of the
workload set independent of caller enumeration. The actor reads structural
membership through arcs. No actor feature encodes a workload slot or root
thread ordinal. Per-block mean, maximum, log-count, and presence pooling
in the [Graph Policy Core](spec-ml-graph-policy.md) introduces no positional
dependence.

This contract instantiates the [Observation Schema](spec-ml-graph-policy.md#observation-schema)
record with the fields below. It inherits correction's node and arc tensor
keys, vocabularies, and absence encodings, with the
changes declared here. `HardwareClass` is the only node column with `actor`
false. The anchor column key is `node.HasAction`.

### Node Blocks

The four blocks retain their order, kinds, and inherited columns from the
[Correction observation](spec-ml-correction-policy.md#observation), with the
additions below. `AccCore`, `PointConnection`, `GraphExecution`, `Workload`,
and `RootThread` append to the inherited kind vocabulary in that order.
Nodes within a block use canonical owner-key order, with the qualifiers
below compared before their local keys. Workload-qualified nodes use the
canonical slot order defined by [Hardware Search](spec-dse-hardware-search.md).
Within each slot in the `Realization` block, visit rooted graph launches
in canonical order and place each `GraphExecution` after its realizations.
After the launches, place the slot's `Workload` node, then its `RootThread`
nodes in canonical `RootThreadLaunchRef` order.

| Block | Scope and appended kinds |
|---|---|
| `FabricOccurrence` | Each Spatial occurrence is qualified by its AccCore. `AccCore` adds one node per AccCore in the design. |
| `FabricLink` | Each `RoutingLink` retains its traversal meaning and is qualified by AccCore. `PointConnection` adds one node per connected destination input, keyed by AccCore and destination endpoint. |
| `Realization` | Each compute or memory realization is qualified by workload slot and `RootedGraphLaunchRef`, using the selected SpatialMapping for that launch. `GraphExecution` adds one node per rooted graph launch, `Workload` adds one node per slot, and `RootThread` adds one node per slot and root thread launch, including InstructionCore-only threads. |
| `Net` | The carried logical nets share the block across workloads and are qualified by workload slot and rooted graph launch. |

Inherited columns read the corresponding carried Spatial facts at the
qualified keys. A newly appended kind uses `-1` for inherited columns with
no corresponding fact. The inherited `Movable` column retains its Spatial
meaning. `HasAction` is the anchor column for this contract. Inherited
actor inputs keep their correction widths and vocabularies.

For schedule-dependent inherited hardware columns, project each selected
SpatialMapping separately at the node's exact AccCore. Include selections
from all workload slots and rooted launches on that AccCore. Reduce the
applicable values as follows.

| Column | Reduction | Empty case |
|---|---|---|
| `ContextOccupied` | Maximum | 0 when `ContextCapacity` applies, otherwise `-1`. |
| `Overuse` | Maximum | 0 on PEs, memory occurrences, and `RoutingLink` nodes, otherwise `-1`. |
| `RoutePressure` | Maximum | 0 on a `RoutingLink`, otherwise `-1`. |
| `RouteHeadroom` | Minimum over nonnegative values | `-1` when no selected Mapping supplies an applicable headroom value. |

The following actor columns are appended in table order and add no
categorical vocabulary. Single-component columns have shape `[nodes]`.
Signed integers use `-1` for inapplicable facts. A present count or claim
may be zero.
The table gives each column's absence encoding.

| Column | Dtype | Absence | Meaning |
|---|---|---|---|
| `HardwareCost` | `binary32` | `-1` | Analytic area contribution of the node's exact physical entity or point connection in the current design. |
| `Claim<suffix>` | per magnitude | per magnitude | Claimed capacity from the [settled projection](spec-dse-hardware-search.md#settled-projection), in the magnitude's native units. |
| `Slack<suffix>` | per magnitude | per magnitude | Current design magnitude minus the claim, which is nonnegative for every occupied state. |
| `HasLocalMemory` | `bool` | `null` | True exactly for a memory occurrence with a Local Memory Service. |
| `RealizedLoad` | `int32` | `-1` | Sum of `CoveredOperations` over the carried realizations at the node, with zero for an empty sum on an applicable node. A realization contributes its own count, a `GraphExecution` its contained realizations, a `Workload` or `RootThread` the realizations in its graph launches, a Fabric occurrence the realizations placed on it or its contained FUs, and an AccCore the realizations in the launches of the threads it hosts. The sum is at most `U * S`, below `2^30` because the node count `N` includes `2 * U * S` and admission checks `N - 1` against signed 32-bit arc endpoints. |
| `InProjection` | `bool` | `null` | True exactly for a hardware node whose entity survives in the settled projection through the owner correspondences. |
| `HasAction` | `bool` | `null` | True exactly when the node has a supported value after the native masks and rejection memory. |
| `RejectedHere` | `uint32` | `null` | Number of distinct payloads at the anchor in the native rejection memory for the current state. Its bound is the smaller of the restart budget and the pre-mask row bound per anchor. |
| `FloorMargin` | `binary32 [nodes, 11]` | `null` | Per-measure floor margins for the slot on its `Workload` node, and zero on other node kinds. |

Expand all `Claim<suffix>` columns in table order, then all `Slack<suffix>`
columns in the same order. Each column is scalar per node. The signed
columns use `-1` where the magnitude is inapplicable. For the two memory
columns, `HasLocalMemory` gives applicability and an inapplicable value
is zero. This preserves the full byte range and a present zero.

| Suffix | Claim dtype | Slack dtype | Absence | Owner bound |
|---|---|---|---|---|
| `FifoDepth` | `int32` | `int32` | `-1` | FIFO `max_depth` is a positive `i32` in [`Fabric_FifoOp`](../include/Fabric/IR/FabricOps.td). |
| `InstructionStore` | `int32` | `int32` | `-1` | [Temporal PE `num_instruction`](spec-fabric-pe-temporal.md#hardware-parameters) is a positive `i32`. |
| `MemoryBytes` | `uint64` | `uint64` | `null` | [`Fabric_LocalMemoryServiceAttr`](../include/Fabric/IR/FabricAttrs.td) `capacity_bytes` spans positive `uint64`. |
| `RouteTable` | `int32` | `int32` | `-1` | [Temporal switch `route_table_size`](spec-fabric-switch.md#route_table_size-temporal-only) is a positive `i32`. |
| `OperandBuffer` | `int8` | `int32` | `-1` | An admitted ingress group selects at most one queue per allocation unit. [Temporal PE `operand_buffer_size`](spec-fabric-pe-temporal.md#hardware-parameters) is a positive `i32`. |

The `FloorMargin` components follow the eleven `loom.mapping.pnr.objective`
3.5 measure kinds in registry order. At each floor level, subtract the
slot's settled-projection level value from its floor-anchor level value.
Each component takes the minimum difference over levels naming that kind,
or zero if the kind is absent. A kind is present exactly when some level
in the configured floor ordering names it. The node kind gives
applicability.
[Hardware Search](spec-dse-hardware-search.md) defines the floor tuple comparison.

The contract pins `EvaluationModelDescriptorRef(3.3, 13)` for both
`HardwareCost` and candidate removed cost, including when
`SearchEnergyRef` contains only Mapping measures. Both use its
[per-entity projection](spec-fpa-estimation.md#dse-boundary) of `TotalArea`
over the current System, in the original physical units before objective
quantization.

### Arcs

The observation retains the nine correction arc kinds and correction's
`int32` source and target node indices, bounded by `N - 1`, and `int8`
kind ordinal. `arc.attribute` is `int32`, including `-1`, because derived
instruction-store growth can carry a context ordinal past `int16` up to
the Fabric's `int32` capacity limit. Sort arc rows in ascending
lexicographic order by kind ordinal, source node index, target node index,
then signed attribute.
Within an AccCore, a `PointConnection` uses the `FabricForward` and
`FabricReverse` incidences of a directed connection, from source occurrence
through the connection node to the destination occurrence.

`Contains` connects a PE to each of its FU occurrences, an AccCore to each
of its Spatial occurrence instances, a `Workload` to each of its
`RootThread` nodes, a `RootThread` to each `GraphExecution` it launches,
and a `GraphExecution` to each realization and net of its selected
SpatialMapping. Each has the inverse `ContainedIn` arc. A `RootThread`
is `PlacedOn` its carried schedule's AccCore, with inverse `Hosts`. Its graph
launches execute on the same AccCore by the in-loop System binding rule in
[Hardware Search](spec-dse-hardware-search.md). The added arcs have
attribute `-1`.

Inherited dataflow incidence and placement attributes retain their correction
meaning within the qualified scopes. `RoutedOver` continues to name carried
traversals through `RoutingLink` nodes.

### Globals

The `global` tensor is a closed `binary32 [16]` table in this order.

| Entry | Value |
|---|---|
| Current energy | `log((E + 1) / (E_seed + 1))`, with `E` from the occupied state's settled projection. |
| Incumbent energy | `log((E_inc + 1) / (E_seed + 1))`. |
| Work remaining | Remaining restart work divided by the configured restart budget. |
| Rejection rate | Fraction of attempted actions in this restart that produced a non-advancing outcome admitted to rejection memory. |
| Closure-round rate | Mean number of closure rounds used per attempted action in this restart. |
| Floor margins | One entry per `FloorMargin` component, in the same order, taking the minimum over workload slots. |

Rates with a zero denominator are zero.

The schema names these entries `current_energy`, `incumbent_energy`,
`work_remaining`, `rejection_rate`, `closure_round_rate`, and
`floor_margin.<Kind>` in the order above. Substitute the exact registry
spelling for `<Kind>`. All sixteen entries declare `null` absence.

## Candidate Set

The native candidate set returns value rows and support for the selected
anchor in the order defined by Hardware Search. A row identifies its typed
payload as defined there. The sampled ordinals select that exact row for
the current observation. The payload is the identity used by the native
search and trace.

The observation carries the following actor-hidden columns from the
completed, charged scan. For `N` observation nodes and `C` candidate rows,
the rows are grouped in observation node order and retain the native value
order and exact support bits within each node, including masked rows.

| Native observation key | Type and shape | Content |
|---|---|---|
| `candidate.offsets` | `int64 [N + 1]` | Candidate row offsets by node, from 0 through `C` |
| `candidate.payload_offsets` | `int64 [C + 1]` | Byte offsets by candidate row, from 0 through the payload byte count |
| `candidate.payload_bytes` | `uint8 [payload byte count]` | Concatenated action encodings from [HardwareSearchTrace](spec-dse-hardware-search.md#hardwaresearchtrace) |
| `candidate.<key>` | candidate column dtype and trailing shape, with leading dimension `C` | Each candidate field below, including `supported` |

The native builder resolves the anchor ordinal to its node and slices that
node's rows from the observation copy. The same row supplies the action's
typed payload. This recovery reads the recorded scan result without running
rewrite enumeration, recomputing support, charging scan work, or consulting
live environment state. When a scan reservation cuts off the restart before
enumeration, the terminal observation has zero candidate rows and all
`HasAction` values are false.

The actor reads the actor-visible `node.<Column>` entries, the four arc
columns, and `global`. For `n` values of the selected anchor, the builder
supplies these candidate fields.

| Entry | Type and shape | Role |
|---|---|---|
| `target` | `int32 [n]` | `target` |
| `value_kind` | `uint8 [n]` | `categorical` |
| `context_state`, `rewrite_kind` | each `int8 [n]` | `categorical` |
| `features` | `binary32 [n, 24]` | `numeric` |
| `supported` | `bool [n]` | `support` |

Value kind uses the four native ordinals in Hardware Search.
`context_state` uses the [Correction context states](spec-ml-correction-policy.md#candidate-features)
for `SpatialMove`. `rewrite_kind` is the kind ordinal of the
[Canonical Dataflow Rewrite Catalog](spec-compiler-part-3-dfg.md#canonical-dataflow-rewrite-catalog)
for `Rewrite`. Inapplicable categories are `-1`. A move row targets its host
node by index, bounded by `H - 1` because the hardware blocks come first.
`Delete` and `Rewrite` use `-1` for the Graph Policy Core's absent target.
`supported` is true exactly when the row survives the native masks,
including the static checks and rejection memory.

A row with `supported` false has every numeric feature at the `-1`
absence, so its bytes do not depend on which checks or owner results an
implementation computed.

The schema lists the candidate keys in table order, expanding the three
categorical keys in their listed order and using their exact owner names as
vocabulary entries. Its candidate target key is `target`. The `target`,
`context_state`, `rewrite_kind`, and `features` fields declare `-1` absence.
The other candidate fields have `null` absence. Fields without a vocabulary
use `null` for `vocabulary`.

### Numeric Features

The 24 `binary32` features occur in group order and in the order listed
within each group. An inapplicable feature is `-1`. Every applicable
feature is nonnegative, so the sentinel lies outside each applicable
range.

1. The [eleven correction features](spec-ml-correction-policy.md#candidate-features)
   for `SpatialMove`. They use the qualified launch and AccCore and count
   `RoutingLink` traversals in distances and placement pressure. All eleven
   are `-1` for `SystemMove`.
2. For `SystemMove`, the moved thread's InstructionCore-resident
   `ResourceUse` count.
3. For every value, the count of displaced realizations, the count of
   released routes, the analytic cost removed, and Delete rewiring's
   route-derived coverage. Displacement and release count the bindings and
   routes the action invalidates in native carry, before re-solve or further
   derivation. Cost removed sums each owner area contribution removed by
   the action once, using the same descriptor as `HardwareCost`. It is zero
   for an action that removes no hardware. For a Delete with rewiring,
   coverage is the fraction of affected carried route segments preserved by
   the selected assignment, with zero when there are no affected segments.
   Values without rewiring use the absence marker for coverage.
4. For `Rewrite`, the catalog's normalized direction, variant, or mode
   ordinal, the cardinality of its actor set and its launch set in separate
   entries, `log2(C)` for a chunk extent `C`, and the actor-count quotient: the
   total actor count over the distinct graph definitions of the rewritten
   slot in the child, divided by that total in the parent, as the
   correctly rounded `binary32` quotient of the exact totals, or 1 when
   the parent total is zero. A decision selecting a launch or actor set also
   supplies that set's share of the graph's `RealizedLoad` and its distinct
   AccCore count. A static launch set selects its rooted instances. An actor
   set selects the realizations covering those actors, counted once per
   selected launch and realization. For the load share, use the graph's
   total load across its rooted launches in the slot, with zero for zero
   total load. The last entry is the decision's zero-based position in the
   anchor's canonical prefix divided by `rewrite_fan`.

## Training Outcome Channels

The [Graph Policy Core](spec-ml-graph-policy.md#training-only-heads) scalar
critic reads all 16 raw `global` columns declared under [Globals](#globals).

The core consumes these training-only targets.

| Channel | Scope and presence | Target and loss |
|---|---|---|
| Step feasibility | Each real transition with a native outcome. | Whether the taken action reached `Advanced`, using binary cross-entropy. |
| Final quality | Every real transition of an episode with a native termination. | The normalized return of the [Hardware Search Training Environment](spec-ml-dse-environment.md), using squared error. |

The effective training recipe records head state inputs, initial priors,
priority order, and budgets for these channels.

## Bundle Payload

The payload is the exported TorchScript actor archive defined by the
[Graph Policy Core](spec-ml-graph-policy.md), bound to this contract's
schema, operation table, and architecture. Its `loom_contract` bytes are
exactly the UTF-8 text `loom.dse.hardware_search_policy 1.0 ` followed by the
64 lowercase hexadecimal digits of the operation-table digest, with no
trailing newline. The contract's `maximum_payload_bytes` is 268435456
(256 MiB). The ordinary bundle authoring path applies the core's export,
adoption, and parity contract. The payload exposes the two shared actor
methods with the schema defined here.
