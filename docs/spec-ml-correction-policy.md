# Correction Policy Contract

This document owns
`ModelParameterContractRef("loom.pnr.correction_policy", 3.0, 0)`. It
defines correction's observation, candidate features, support encoding,
and the schema and payload bindings for the
[Graph Policy Core](spec-ml-graph-policy.md). The
[Learned Correction PnR Profile](spec-pnr-provider-learned-correction.md)
owns step support, decoding, and termination. The
[Correction Training Environment](spec-ml-correction-environment.md)
exposes the same native observation and candidate builder during training.

The contract is registered in the Mapping-provider-policy form under
[Model Parameters and Training](spec-dse-feedback.md#model-parameters-and-training).

## Contract Scope

The contract pins the core's schema digest, operation-table digest,
architecture and load-records digests, and the interface below. Each
bundle is accepted under its exact contract reference.

The **operation table** is the canonical list of Dataflow operation names in
the checked-in file `config/ml/correction-policy-operations.1.0.json`, a JSON
array of strings first registered with contract 1.0 and retained by this contract.
The file holds every Dataflow operation name that the TechMapping owner
could realize at that revision, in lexicographic order of UTF-8 bytes.
The table ends with one reserved entry, `Composite`. Its
**operation-table digest** is the SHA-256 of its canonical bytes: the names
in table order, each as a big-endian `uint32` length followed by its UTF-8
bytes. The native build compiles the table from that file.


The reference actor for this contract is the correction configuration of
the [core encoder and scoring heads](spec-ml-graph-policy.md#encoder-and-scoring-heads).
It has four node blocks, giving a typed pool of width 520 and a context
of width 584. Its global projection reads 41 columns. All values have a
target. The value embedding adds the target occurrence embedding to the
single candidate categorical embedding, `context_state`. The actor and
installed RLModule receive the canonical operation table.

The native build compiles the digests from
`config/ml/correction-policy-architecture.3.0.sha256` and
`config/ml/correction-policy-load-records.3.0.sha256`. The trusted reference
export uses the actor and scripted export source in `loomml.rllib.graph_policy`
with the correction configuration. The reference digest generator is
`scripts/generate_correction_policy_architecture.py`,
with the CPU libtorch `loom-correction-policy-digest` executable. Bootstrap
exports may regenerate the digests for an unregistered contract version.
Smoke bundles are discarded. A registered contract version fixes both
digests. Changing either requires a new contract version.

Contract 3.0 preserves the correction observation, network, and parameter
names of contract 2.0. The relocated scripted source changes the
architecture digest. A 2.0 checkpoint supplies the original actor weights
for a fresh 3.0 export. The bundle itself carries the version it was
authored under.

A realization covering exactly one Dataflow operation takes that operation's
table ordinal. A realization covering several operations takes `Composite`.

## Observation

The observation is a pure function of three inputs:

* the frozen Spatial problem;
* the current `SpatialCandidateState`; and
* the run-start objective and the retained feasible-incumbent flag.

```text
ObservationOutcome = Observation(CorrectionObservation)
                   | OutOfCatalog { realization, operation name }
                   | ObservationUnrepresentable { member }
```

`OutOfCatalog` arises only when a single-operation realization's operation is
absent from the operation table. `ObservationUnrepresentable` identifies a
member whose column, index, or count can exceed its native width under the
frozen problem's bounds. Both checks depend only on the frozen problem and
yield `Unsupported` before search. Every state-dependent column uses a
closed contract-owned enum that is total over owner facts.

```text
CorrectionObservation {
  nodes:                 column store over node blocks
  arcs:                  (source node, target node, arc kind, arc attribute)
  global:                fixed-width scalar features
  class_support:         FabricOccurrence node -> packed bitset over the
                         problem's hardware classes
  domain_exclusions:     sorted (anchor, FabricOccurrence node,
                         instruction-context ordinal) values that match
                         the anchor's class but are not in D_s(a)
}
```

Node blocks appear in this fixed order, and nodes within a block appear in
canonical owner-key order:

```text
FabricOccurrence   // every frozen-problem occurrence, including each FU
                   // occurrence inside a PE
FabricLink         // every physical traversal of the frozen routing topology
Realization        // every compute and memory realization of T
Net                // every residual logical net
```

The node kind and arc kind enums are:

```text
CorrectionNodeKind =
    SpatialPe | TemporalPe | FunctionUnit | MemoryEngine | Switch
  | BoundaryPort | OtherOccurrence          // FabricOccurrence
  | RoutingLink                             // FabricLink
  | ComputeRealization | MemoryRealization  // Realization
  | LogicalNet                              // Net

CorrectionArcKind =
    FabricForward | FabricReverse      // occurrence <-> traversal, through the
                                       // occurrences owning its source and
                                       // destination endpoints
  | Contains | ContainedIn            // PE <-> each FU occurrence inside it
  | DataflowForward | DataflowReverse  // realization <-> net, along and
                                       // against dataflow; attribute below
  | PlacedOn | Hosts                   // realization <-> its bound FU or
                                       // memory occurrence, attribute:
                                       // instruction-context ordinal, or -1
                                       // for memory
  | RoutedOver                         // net -> traversal its current,
                                       // possibly partial, RouteTree uses

CorrectionTagState = Untagged | Assigned | Unassigned | Conflicting
```

Every node carries the same column set. A column that does not apply to a
node's block holds `-1`, and absence is never encoded as zero. Numeric
columns hold exact integers; the model's embedding normalizes them.

| Column | Blocks | Width | Meaning |
|---|---|---|---|
| `Kind` | all | int8 | `CorrectionNodeKind` ordinal |
| `Operation` | realization | int16 | operation-table ordinal |
| `CoveredOperations` | realization | int32 | number of Dataflow operations covered |
| `BitWidth` | link, realization, net | int16 | datapath width in bits; for a realization, the widest of its data ports as TechMapping projects them, or `-1` without a data port |
| `ContextCapacity` | occurrence | int32 | resident units offered under the owner's capacity relation: a PE's resident contexts, or memory resident rows or operation ports; `-1` on every other occurrence kind (FU, Switch, BoundaryPort, Other), which has no resident capacity relation |
| `ContextOccupied` | occurrence | int32 | resident units consumed by current bindings, in the same units; `-1` where `ContextCapacity` is `-1` |
| `Overuse` | occurrence, link | int32 | for a PE or memory occurrence, resident occupancy beyond capacity; for a link, the maximum over the cells of its positive-amount claims, or 0 when it has none; `-1` on every other occurrence kind |
| `RoutePressure` | link | int32 | number of nets whose RouteTree, or selected local transfer, uses the traversal |
| `RouteHeadroom` | link | int32 | minimum over the traversal's positive-amount capacity claims of `floor((capacity - occupancy) / amount)`, floored at 0; `-1` when it has none |
| `DomainSize` | realization | int32 | size of `D_s` |
| `Movable` | realization | int8 | 1 for an anchor |
| `HardwareClass` | realization | int32 | ordinal of the realization's hardware class in the frozen problem |
| `ResidentDemand` | realization | int32 | resident units the realization consumes when bound, in its occurrence's units |
| `Bound` | realization | int8 | 1 when the realization is bound, 0 when it is unbound |
| `FanIn`, `FanOut` | realization | int32 | incident net counts |
| `Sinks`, `UnroutedSinks` | net | int32 | sink count, and count of non-pending sinks that are not routed |
| `TagState` | net | int8 | `CorrectionTagState` ordinal, derived by precedence: `Untagged` when no segment requires a tag; otherwise `Conflicting` when any segment is in a tag conflict; otherwise `Unassigned` when any required tag is unassigned; otherwise `Assigned` |

Every member uses the narrowest fixed-width type that holds its full range,
so observations cost as little memory as possible:

| Member | Width |
|---|---|
| node columns | the column's width above, signed so that `-1` is representable |
| arc source and target | int32 node index |
| arc kind | int8 |
| arc attribute | int16 |
| `class_support` | packed bits in `uint8` bytes |
| `domain_exclusions` entry | int32 anchor ordinal, int32 occurrence node index, int16 instruction-context ordinal |
| `global` | binary32 |

Members keep these widths in environment buffers, RLlib episodes, and
sample batches. A consumer widens a member only where a computation requires
it, never for storage or transport. A value outside its member's width is the
representability failure stated below.

Each realization-net incidence has one `DataflowForward` arc in the
direction of dataflow and one `DataflowReverse` arc against it. For the
net's producer, the forward arc runs realization to net and carries the
producer's result ordinal. For each sink, the forward arc runs net to
realization and carries the consumer's operand ordinal. Each reverse arc
carries its forward arc's attribute. The arc's direction therefore tells
producer from sink. Every arc of any other kind without an attribute above
carries `-1`.

An unbound realization has no `PlacedOn` or `Hosts` arc. A net whose
producer is bound may already route some sinks while others are pending; its
`RoutedOver` arcs cover exactly the traversals of its current RouteTree, and
a pending sink contributes none. A net on a selected register-FIFO local
transfer has `RoutedOver` arcs to the option's write and read traversals,
and its sinks count as routed.

The 41 global features appear in the following order.

1. For each of the 8 closed violation kinds of objective registry 3.5, in
   registry order: `log1p(v)` and `v / (v + N)`, where `N` is the anchor
   count.
2. For each of the 11 measures of registry 3.5, in registry order: whether
   the measure appears in a term of a level of `C`'s selected total
   ordering, and `log((v + 1) / (a + 1))`, where `a` is the run-start value.
   The log term is `0` when the measure does not appear.
3. The unplaced count `p`: `log1p(p)` and `p / (p + N)`.
4. Whether a feasible incumbent exists.

The schema names these entries `violation.<Kind>.log1p` and
`violation.<Kind>.fraction`, `measure.<Kind>.present` and
`measure.<Kind>.log_ratio`, `unplaced.log1p` and `unplaced.fraction`,
and `feasible_incumbent`, in the order above. Substitute the exact
registry spelling for `<Kind>`. All entries have `null` absence.

The correction step budget caps the episode. The actor uses a stationary
policy and receives neither the budget nor the step and no-progress counts.

For the count fractions `v / (v + N)` and `p / (p + N)`, a zero
denominator gives `0`. Thus a `NoAnchors` observation has a fraction of
`0` for a zero count and `1` for a positive count.

The observation stores no domain lists and no action mask. Both are
computed:

* **Hardware classes.** Two realizations share a class exactly when their
  frozen domains `D_s` name the same FU or memory occurrences.
  `class_support(o)` holds the classes whose domains include occurrence `o`.
  The classes are local to the frozen problem and are used only for this
  computation, never as model input.
* **Domains.** `D_s(a)` is every `(o, c)` such that `o` supports `a`'s class
  and `c` is an instruction context of `o`'s PE (`0` through that PE's
  `ContextCapacity - 1`), or `-1` for a memory occurrence, minus `a`'s
  `domain_exclusions`, in canonical order: occurrence-major, then context.
  The exclusions are usually empty; they keep the computed domain exact.
* **Resident resources.** A compute value's resident resource is its PE and
  context, so the profile's room and exchange relations are read at the PE,
  across all of its FUs.
* **Choices.** An anchor's `PlacedOn` arc gives its current binding, so
  the profile's
  [Correction Choices](spec-pnr-provider-learned-correction.md#correction-choices)
  and [Step Support](spec-pnr-provider-learned-correction.md#step-support)
  follow exactly.

The observation has no size cap. Its only limits are integer
representability in the native column widths and resource exhaustion.
Every column, index, and count is bounded by frozen-problem sizes.
Representability is checked before search and a failure reports
`ObservationUnrepresentable { member }`. Worker memory admission bounds the
buffers. Members are never silently truncated, and the policy imposes no
additional limit.

## Candidate Features

The hardware scorer reads candidate-relative features for every value of the
selected anchor's `D_s`, in canonical domain order. A value is a hardware element:
an FU occurrence together with an instruction context for a compute anchor,
or a memory occurrence.

```text
CandidateFeatures(anchor, value) {
  has_producers, producer_reach_fraction,
  producer_mean_log_distance, producer_max_log_distance
  has_consumers, consumer_reach_fraction,
  consumer_mean_log_distance, consumer_max_log_distance
  placement_overuse, placement_route_pressure, placement_free_contexts
  context_state                    // CorrectionContextState ordinal
}

CorrectionContextState = Memory | Free | Occupied
```

A value's **resident occurrence** is its PE for a compute value and its
memory occurrence otherwise; a bound realization's resident occurrence is
that of its binding. A distance `hops` is the number of `FabricLink`
traversals on the shortest directed `FabricForward` path between resident
occurrences. Distances run from the anchor's producers to the value, and
from the value to its consumers. They are never derived from coordinates.
Each distance is encoded as `log1p(hops)`.

The edge cases are fixed:

* Producers and consumers are realizations only, each distinct realization
  counted once however many incidences connect it to the anchor, and the
  anchor itself is excluded. A graph-ingress or graph-egress endpoint has no
  Dataflow arc and enters no producer or consumer statistic.
* With no producers, `has_producers` is 0 and the other producer features are
  0.
* An unbound or unreachable endpoint lowers the reach fraction and is
  excluded from the distance statistics.
* With no reachable endpoint, both distance statistics are 0.

The same rules apply to consumers.

The three placement features are read from the value's resident occurrence
node:

* `placement_overuse` is its `Overuse`;
* `placement_route_pressure` is the sum of `RoutePressure` over the links
  adjacent to it; and
* `placement_free_contexts` is `ContextCapacity - ContextOccupied`.

`context_state` is `Memory` for a memory value. For a compute value it is
`Occupied` when a `PlacedOn` arc to any FU of the value's PE carries the
value's instruction-context ordinal, and `Free` otherwise.

The features are a pure function of the observation and are invariant under
node relabeling. Training obtains them from the native implementation
through the Python boundary and never reimplements them. Caches are not part
of the contract.

## Action Distribution

Correction uses the core's
[anchored pointer distribution](spec-ml-graph-policy.md#anchored-pointer-distribution).
Its anchor column is `Movable`. Its value rows enumerate the chosen
anchor's computed `D_s`, and its support mask removes the current binding.
Occupied values remain available for Exchange or displacement. The
[profile's transition](spec-pnr-provider-learned-correction.md#transition)
owns refusals, including a fixed occupant that cannot be displaced or a
remaining caller constraint.

## Module Interface

Correction implements the core's
[Module Interface](spec-ml-graph-policy.md#module-interface). The tables
below instantiate the core's
[Observation Schema](spec-ml-graph-policy.md#observation-schema) record.
`node_blocks`, `node_columns`, `arc_columns`, and `candidate_columns` use
the declared orders. Expand grouped columns in the listed order.
`HardwareClass` is the only node column with `actor` false.

The ordered node categorical inputs are `Kind`, `Operation`, `Movable`,
`Bound`, and `TagState`. Use the exact enum names and operation table
entries in their declared orders. `Movable` and `Bound` use the vocabulary
`["false", "true"]`. Every node column declares `-1` absence.
The numeric node inputs follow the observation table order after omitting
categorical inputs and `HardwareClass`. The candidate target key is
`occurrence`, and the `context_state` vocabulary uses the declared
`CorrectionContextState` names. The anchor column key is `node.Movable`.

`input` holds the observation with exactly these entries:

| Key | Type | Content |
|---|---|---|
| `node.<Column>` | `[nodes]` at the column's width | one entry per node column except `HardwareClass`, in node order |
| `arc.source`, `arc.target` | `int32 [arcs]` | node indices |
| `arc.kind` | `int8 [arcs]` | `CorrectionArcKind` ordinal |
| `arc.attribute` | `int16 [arcs]` | arc attribute |
| `global` | `float32 [41]` | global features |

`anchor` is the anchor ordinal: the index among realization nodes with
`Movable` equal to 1, in node order. The native **candidate set** has one
row per value of `D_s(anchor)` in canonical domain order. The actor's
`candidates` dictionary holds the actor-visible columns from this set.

| Key | Type | Role | Content |
|---|---|---|---|
| `occurrence` | `int32 [n]` | `target` | node index of the value's FU or memory occurrence |
| `context` | `int16 [n]` | `native` | instruction-context ordinal, or `-1` |
| `features` | `float32 [n, 11]` | `numeric` | the numeric candidate features, in declaration order |
| `context_state` | `int8 [n]` | `categorical` | `CorrectionContextState` ordinal |
| `supported` | `bool [n]` | `support` | true exactly for the anchor's choices |

These roles preserve the 2.0 actor's candidate inputs. The native builder
retains `context` for the binding identity.

The `arc.kind` vocabulary uses the `CorrectionArcKind` names in order.
The `arc.attribute` and `context` columns declare `-1` absence. All
remaining fields without a declared absence or vocabulary encode `null`
for that member. The schema encodes the table's `float32` types as `binary32`.

The candidate set is a pure function of the observation and the anchor. It
has one native implementation, which the deployed provider calls and
`loomml._core` exposes to training, so neither the module nor training
derives `D_s` or the mask. `HardwareClass`, `class_support`, and
`domain_exclusions` are inputs of that native function, not of the module.

## Payload

This contract uses the core's
[Payload And Adoption](spec-ml-graph-policy.md#payload-and-adoption). Its
`loom_contract` bytes are exactly the UTF-8 text
`loom.pnr.correction_policy 3.0 ` followed by the 64 lowercase hexadecimal
digits of the operation-table digest, with no trailing newline. The
contract's `maximum_payload_bytes` is 268435456 (256 MiB).
The profile runs the adopted actor through the core's
[Inference](spec-ml-graph-policy.md#inference).

## Validation Anchors

Retained evidence must cover:

* bit-identical canonical CPU scores for the 2.0 reference export and its
  3.0 re-export from the same weights on the correction
  [Validation parity panel](spec-ml-correction-training.md#bundle-export)
* the core's [adoption and export checks](spec-ml-graph-policy.md#payload-and-adoption)
  for correction bundles, including rejection of a foreign contract, a
  missing interface method, and a nonfinite parameter
* exact correspondence between the observation's support encoding and the
  profile's step support on a real problem with exchangeable and occupied
  values.
