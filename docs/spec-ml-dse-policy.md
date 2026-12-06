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
Column, index, and count overflow is a typed representability failure.
One policy accepts variable-length graphs for any representable nonempty
workload set. For a given state, the observation is a function of the
workload set independent of caller enumeration. The actor reads structural
membership through arcs. No actor feature encodes a workload slot or root
thread ordinal. Per-block mean, maximum, log-count, and presence pooling
in the [Graph Policy Core](spec-ml-graph-policy.md) introduces no positional
dependence.

This contract instantiates the [Observation Schema](spec-ml-graph-policy.md#observation-schema)
record with the fields below. It inherits correction's node and arc tensor
keys, ordering, dtypes, vocabularies, and absence encodings, with the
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
`HasAction`, `RejectedHere`, and `FloorMargin` declare `null` absence.
The other appended columns declare `-1` absence.

| Column | Width | Meaning |
|---|---|---|
| `HardwareCost` | `binary32` | The analytic area contribution of the node's exact physical entity or point connection in the current design. Use `-1` where the node has no corresponding area fact. |
| `Claim` | `int64` per magnitude | Claimed capacity defined by the [settled projection](spec-dse-hardware-search.md#settled-projection), in the magnitude's native units. |
| `Slack` | `int64` per magnitude | Current design magnitude minus `Claim` when that claim is present. |
| `RealizedLoad` | `int64` | Sum of `CoveredOperations` over the carried realizations at the node, with zero for an empty sum on an applicable node. A realization contributes its own count, a `GraphExecution` contributes its contained realizations, a `Workload` or `RootThread` contributes the realizations in its graph launches, a Fabric occurrence contributes the realizations placed on it or its contained FUs, and an AccCore contributes the realizations in the launches of the threads it hosts. |
| `InProjection` | `int8` | On hardware nodes, 1 if the entity survives in the current settled projection through the owner correspondences, otherwise 0. |
| `HasAction` | `int8` | On every node, 1 exactly when the native masked value set is nonempty, otherwise 0. |
| `RejectedHere` | `int32` | On every node, the number of distinct payloads at that anchor in the native rejection memory for the current state. |
| `FloorMargin` | `binary32 [nodes, 11]` | Per-measure floor margins for the slot on its `Workload` node, and zero on other node kinds. |

`Claim` and `Slack` each have shape `[nodes, 5]`. Their components are FIFO
depth, instruction-store capacity, memory bytes, route-table entries, and
operand-buffer entries, in that order. A component is absent where its
magnitude is inapplicable to the node.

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

The observation retains the nine correction arc kinds and their column
widths. The `arc.source` and `arc.target` columns are `int32` node indices,
`arc.kind` is the `int8` kind ordinal, and `arc.attribute` is `int16`.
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
`HasAction` values are zero.

The actor reads the actor-visible `node.<Column>` entries, the four arc
columns, and `global`. For `n` values of the selected anchor, the builder
supplies these candidate fields.

| Entry | Type and shape | Role |
|---|---|---|
| `target` | `int32 [n]` | `target` |
| `value_kind`, `context_state`, `rewrite_kind` | each `int8 [n]` | `categorical` |
| `features` | `binary32 [n, 24]` | `numeric` |
| `supported` | `bool [n]` | `support` |

Value kind uses the native order in Hardware Search.
`context_state` uses the [Correction context states](spec-ml-correction-policy.md#candidate-features)
for `SpatialMove`. `rewrite_kind` is the kind ordinal of the
[Canonical Dataflow Rewrite Catalog](spec-compiler-part-3-dfg.md#canonical-dataflow-rewrite-catalog)
for `Rewrite`. Inapplicable categories are `-1`. A move row targets its
host node by index. `Delete` and `Rewrite` use `-1` for the Graph Policy
Core's absent target.

The schema lists the candidate keys in table order, expanding the three
categorical keys in their listed order and using their exact owner names as
vocabulary entries. Its candidate target key is `target`. The `target`,
`context_state`, `rewrite_kind`, and `features` fields declare `-1` absence.
The other candidate fields have `null` absence. Fields without a vocabulary
use `null` for `vocabulary`.

### Numeric Features

The 24 `binary32` features occur in group order and in the order listed
within each group. An inapplicable feature is `-1`.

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
   entries, `log2(C)` for a chunk extent `C`, and the child-minus-parent
   actor-count delta. A decision selecting a launch or actor set also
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
