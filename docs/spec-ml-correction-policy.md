# Correction Policy Contract

This document owns the parameter contract
`ModelParameterContractRef("loom.pnr.correction_policy", 2.0, 0)`. That
contract defines what a correction policy bundle means:

* the observation the policy reads;
* the candidate features derived from that observation;
* the network recipe;
* the action distribution and the module interface;
* inference through libtorch; and
* the payload, an exported TorchScript module.

The contract is consumed by the
[Learned Correction PnR Profile](spec-pnr-provider-learned-correction.md) at
inference and by the
[Correction Training Environment](spec-ml-correction-environment.md) during
training. It is registered in the Mapping-provider-policy form under
[Model Parameters and Training](spec-dse-feedback.md#model-parameters-and-training).

This document does not own:

* step support, decoding, or termination, which the profile owns; or
* the training-only critic and outcome heads, or parameter initialization,
  which [Correction Policy Training](spec-ml-correction-training.md) owns.

## Contract Scope

One contract version pins all of the following together:

* the observation catalog, including the closed enums below;
* the operation table;
* the candidate-feature definition;
* `CorrectionPolicyRecipe 2.0`, pinned by the architecture digest; and
* the module interface.

A bundle is meaningful only under the exact contract it was encoded for.
Except for the architecture digest bootstrap below, changing any of these
requires a new contract version. Bundles are never migrated between versions.

The **operation table** is the canonical list of Dataflow operation names in
the checked-in file `config/ml/correction-policy-operations.1.0.json`, a JSON
array of strings first registered with contract 1.0 and retained in 2.0.
The file holds every Dataflow operation name that the TechMapping owner
could realize at that revision, in lexicographic order of UTF-8 bytes.
The table ends with one reserved entry, `Composite`. Its
**operation-table digest** is the SHA-256 of its canonical bytes: the names
in table order, each as a big-endian `uint32` length followed by its UTF-8
bytes. The native build compiles the table from that file.

The **architecture digest** is the SHA-256 of three parts, each as a
big-endian `uint64` length followed by its bytes:

1. the exported archive's TorchScript code records, the `code/` entries
   excluding debug records, in archive-path order, each length-prefixed the
   same way;
2. the scripted module's attribute tree, encoded below; and
3. the code's tensor constants, in the archive's constants-table order, each
   encoded as a tensor value below.

The attribute tree is encoded depth-first. A module is its attribute count
followed by its attributes, submodules included, sorted by UTF-8 name bytes.
Each attribute is its length-prefixed UTF-8 name, a one-byte type tag, and
its value:

| Tag | Type | Value |
|---:|---|---|
| 0 | `None` | nothing |
| 1 | boolean | big-endian `int64`, 0 or 1 |
| 2 | integer | big-endian `int64` |
| 3 | float | IEEE-754 binary64 bit pattern, big-endian |
| 4 | string | length-prefixed UTF-8 |
| 5 | tuple | element count, then each element as a tag and value |
| 6 | list | element count, then each element as a tag and value |
| 7 | dict | entry count, then each key and value as tags and values, sorted by the key's encoded bytes |
| 8 | submodule | its encoded module |
| 9 | parameter | dtype as its length-prefixed c10 `ScalarType` name, then shape as a dimension count and big-endian `int64` sizes |
| 10 | other tensor, buffer or not | dtype and shape as for a parameter, then the SHA-256 of its contiguous little-endian bytes |

An attribute of any other type fails `adopt`. Lengths and counts are
big-endian `uint64`. Layer widths, head counts, and other sizes are
attributes and tensor shapes, so the digest pins them. Parameter values
are free. Scoring cost is a function of observation size for a fixed
architecture.

The native implementation takes the registered 2.0 digest from the reference
export of the recipe's pinned module source at
`python/loomml/rllib/correction/actor.py`. The generator constructs the actor
from that source and passes the canonical operation table from `config/ml`.
The registered value is compiled from
`config/ml/correction-policy-architecture.2.0.sha256`. The reference export
also pins the loader inputs in `correction-policy-load-records.2.0.sha256`
in the same directory. Generate both files
with `scripts/generate_correction_policy_architecture.py`, passing the
`build/lib/LearnedPolicy/loom-correction-policy-digest` executable from a
CPU libtorch build. The executable computes both digests from the trusted
reference archive.
The generator and bundle exporter use the archive bytes returned by
`script_actor`. Each call scripts and saves an evaluation-mode copy in a
fresh canonical CPU worker, so the caller's previous TorchScript work
cannot affect the archive's code records or paths.
The worker returns the archive on a dedicated file descriptor with its byte
length and SHA-256 digest. `script_actor` returns bytes only after these
checks succeed and the payload is recognized as a ZIP archive. Launch,
crash, timeout, and invalid-response failures raise `ActorExportError` with
an `ActorExportFailure` reason. The worker timeout is 180 seconds.
The architecture digest includes the scripted `training` attributes.
Actor layers declare at most one TorchScript constant each. Projection
widths form an ordered pair in one constant, so Python hash order cannot
change the scripted code records.
The module path is part of the architecture pin because moving or renaming
the source changes the digest. Version 2.0 may regenerate the two digests only
before the full training run starts. Smoke bundles are discarded. Both
digests are frozen from the start of the full training run. Any change after
that point, including a PyTorch pin change that alters the code records,
requires a new contract version.

A realization covering exactly one Dataflow operation takes that operation's
table ordinal. A realization covering several operations takes `Composite`.

Observation construction, candidate features, and the candidate set have one
native Loom implementation, which serves both training, through `loomml._core`, and the
deployed provider. The network has one implementation: the PyTorch module
trained under RLlib, exported unchanged as the bundle's TorchScript module.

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

## Recipe

`CorrectionPolicyRecipe 2.0` has the following structure. The module source
is the sole owner of the exact equations: activation functions, MLP depths,
embedding widths, the attention form and how it reads arc attributes,
pooling, and logit-scale parameterization. The contract's architecture digest
pins them, as [Contract Scope](#contract-scope) defines.

```text
encoder:
  categorical columns -> embeddings with a dedicated absence row
  numeric columns     -> signed log1p projection plus absence indicator
  width 64; 6 edge-aware graph-transformer blocks; 4 heads; FFN 256;
  pre-LayerNorm; residual; arc-kind embeddings
  typed global exchange after blocks 2 and 4:
    per (graph, node block) mean, max, log-count, presence
    -> gated broadcast update
  final width-64 LayerNorm after block 6, before the pool and every node readout
  context = typed pool (520) ++ projection(global features, 41 -> 64)

heads:
  c_norm = row-wise LayerNorm(context, width 584), owned by the actor core
  anchor:    MLP(anchor embedding ++ c_norm) -> scalar per anchor
  hardware:  MLP(value embedding)
             + dot(query, key) / sqrt(64)
             + PairResidual(query, key, CandidateFeatures)
             -> scalar per supported value
  query = W_q h_a + W_c c_norm with the W_q bias included in the anchor term
  key = projection(value embedding)
  value embedding = occurrence embedding + context_state embedding
  PairResidual = MLP width 128 over [q, k, q*k, q-k, CandidateFeatures]
  logit_scale in [1, 8] multiplies anchor and hardware scores
```

The actor encodes an unpadded disjoint graph union. Node, arc, anchor, and
candidate indices are resolved with their own graph offsets. Attention
normalizes over incoming arcs at each destination and head, and typed
exchange reduces only within a graph and node block. Absent blocks have
zero mean, maximum, log-count, and presence. Both exported methods are
single-graph calls into this same actor core.

The core normalizes each context row in its scoring methods. The anchor
head and the bias-free hardware context projection `W_c` read the normalized
row. Hardware scoring projects context once per graph and gathers the anchor
and context query terms separately to candidate rows before adding them.
The encoder returns the raw context for the training value heads' typed-pool
input.

The context LayerNorm standardizes each row before applying learned affine
parameters. On the 8x8 to 32x32 fixtures, the four standardized log-count
columns range from 4.4 to 7.0 and carry 39–55% of the normalized row's norm.
On synthetic 427k-node log-count variants they reach 8.5 and 68%. Before the
affine transform, the magnitude of any standardized column is at most
√583, about 24.1. A real typed pool reached 16.3. The learned affine
parameters can exceed that bound. The global segment carries 14–40% of the
anchor input on the 8x8 to 32x32 fixtures and 12–33% on the synthetic
427k-node variants, compared with 4–15% on the fixtures before context
normalization. The shaping potential remains linearly recoverable from the
global segment with R² at least 0.989, compared with 0.907 under
per-segment normalization.

On the canonical CPU path, the scripted single-graph methods and the batched
core yield identical logit bits at the same dtype.
`loomml.rllib.correction.cpu_scoring` launches a fresh interpreter for
canonical work. The worker starts with `MKL_CBWR=COMPATIBLE` and one
intra-op thread, pins ATen CPU dispatch to `default`, masks CUDA, disables
oneDNN, and enables deterministic algorithms before running its entry point.
The launch environment inherits only `PATH`, `LD_LIBRARY_PATH`, `TMPDIR`,
and `PYTHONHASHSEED`. The worker uses the caller's Python executable and
explicit package paths for imports. Torch, BLAS, and threading overrides in
the caller's environment are excluded by the allowlist.
Exact parity tests run in these workers.
Architecture digest generation and bundle export call `script_actor`,
which launches its own fresh worker and returns the archive. Rollout
runners use their configured thread and backend settings.

On the canonical CPU path, each matrix panel uses the same GEMM shape,
scalar readouts reduce each row, and segments reduce in original local arc
or node order with `segment_reduce`. The added panel rows are internal to
the projection. The scripted archive always computes this way, and so does
every eager CPU forward unless its caller opts into rollout kernels. Only
an env runner's sampler opts in: it enters the actor's `rollout_kernels`
context around the RLModule forward that chooses its actions, through the
RLlib fork's `_policy_forward` hook. Those forwards project each layer with
one `F.linear` and reduce the same ordered segments with `index_add_` and
`scatter_reduce`. Episode callbacks receive the same module, but RLlib calls
them outside that forward, so a forward they run keeps the canonical path,
as do bundle export's parity check and CPU learner and value forwards. A
compiled forward never opts in. The CUDA learner uses `F.linear`,
`index_add_` and `scatter_reduce` for its forward computation. All of these compute the same
function of the same weights and differ only in floating-point summation
order. Other CPU settings and cross-device comparisons follow the
[bundle export tolerance](spec-ml-correction-training.md#bundle-export).

The operation embedding's size comes from the canonical operation table
passed to the actor constructor. The installed RLModule passes the packaged
copy of that table. The native candidate builder uses the hardware
class ordinals. Value rows use the native candidate occurrence, context
state, features, and support. The instruction context ordinal identifies
the candidate in the native domain.

The effective `logit_scale` is `1 + 7 * sigmoid(raw)`, where the actor
stores the learned scalar `core.logit_scale_unconstrained`. A raw value of
zero maps to the midpoint of `[1, 8]`.
`core.score_scale()` computes the effective scale inside the scripted
archive.

## Action Distribution

The policy defines one autoregressive distribution over the profile's step
support. One action is a joint choice of a software element, an anchor
realization, and a hardware element, a value of that anchor's domain. The
distribution factors that joint choice into the software element and the
hardware element given it. Every factor ranges only over supported values:

```text
P(anchor)           = softmax(anchor logits)
P(value | anchor)   = softmax(value logits over D_s(anchor),
                              masked to the anchor's choices)
```

Masks are computed from the observation, never stored:

* **Anchors.** Every anchor always has a choice, so the anchor factor is
  unmasked.
* **Hardware mask.** Over the chosen anchor's computed domain `D_s(a)`,
  which holds exactly its type-compatible values, the mask removes its
  current binding. Occupied values stay available, because placing onto
  one is an Exchange or a displacement. The native candidate set computes
  the mask for the chosen anchor when it is needed, as
  [Module Interface](#module-interface) defines; the module never derives it.

A masked entry's logit is exactly negative infinity, so its probability is
exactly zero. Every supported entry's logit is finite. A taken action's
log-probability is the sum of the log-probabilities of the factors it took,
each under its mask.

A value that passes the mask is still refused when room would require
unbinding a fixed realization, which the `Movable` and `Hosts` columns show,
or when it fails a root relation the observation does not encode, such as a
caller-constraint clause. That step is non-advancing, as the profile's
[Transition](spec-pnr-provider-learned-correction.md#transition) defines.

The profile's decoding samples each factor in turn.

## Module Interface

The policy is one TorchScript module, exported from the training module's
actor with `torch.jit.script` in evaluation mode. Its two methods are pure
functions with exactly these signatures:

```text
anchor_logits(input: Dict[str, Tensor]) -> Tensor
value_logits(input: Dict[str, Tensor], anchor: int,
             candidates: Dict[str, Tensor]) -> Tensor
```

`input` holds the observation with exactly these entries:

| Key | Type | Content |
|---|---|---|
| `node.<Column>` | `[nodes]` at the column's width | one entry per node column except `HardwareClass`, in node order |
| `arc.source`, `arc.target` | `int32 [arcs]` | node indices |
| `arc.kind` | `int8 [arcs]` | `CorrectionArcKind` ordinal |
| `arc.attribute` | `int16 [arcs]` | arc attribute |
| `global` | `float32 [41]` | global features |

`anchor` is the anchor ordinal: the index among realization nodes with
`Movable` equal to 1, in node order. `candidates` holds the selected
anchor's **candidate set**, one row per value of `D_s(anchor)` in canonical
domain order:

| Key | Type | Content |
|---|---|---|
| `occurrence` | `int32 [n]` | node index of the value's FU or memory occurrence |
| `context` | `int16 [n]` | instruction-context ordinal, or `-1` |
| `features` | `float32 [n, 11]` | the numeric candidate features, in declaration order |
| `context_state` | `int8 [n]` | `CorrectionContextState` ordinal |
| `supported` | `bool [n]` | true exactly for the anchor's choices |

The candidate set is a pure function of the observation and the anchor. It
has one native implementation, which the deployed provider calls and
`loomml._core` exposes to training, so neither the module nor training
derives `D_s` or the mask. `HardwareClass`, `class_support`, and
`domain_exclusions` are inputs of that native function, not of the module.

`anchor_logits` returns `float32 [anchors]`. `value_logits` returns
`float32 [n]`, exactly negative infinity where `supported` is false. The
consumer samples each factor in decoding order, and the value index it
samples is the action's value ordinal.

## Inference

The deployed provider runs the module through libtorch inside its own
process. Training runs the same module in PyTorch, so the network has no
second implementation and no parity check between two.

The native scorer calls the two single-graph exports in inference mode. It
adopts the observation's CPU columns at their native widths, samples the
anchor, and projects the native candidate set only for that anchor. Each
export must return a one-dimensional CPU float32 tensor of the exact factor
size. The scorer validates the logits, then samples each factor with
Gumbel-max over its supported rows. It selects the largest
`logit - log(-log(u))`, where each `u` is a float64 uniform draw strictly
inside `(0, 1)` from the restart's own CPU generator. Masked rows consume no
draws. The scorer returns typed failures across
the native boundary, including failures raised by libtorch. It computes a
checked worker reservation from the graph and maximum candidate-set shape
and the adopted layer dimensions. The shared reservation includes the archive,
loaded tensor storage, and model metadata.

Inference need not be deterministic. Thread count, instruction-set dispatch,
and the runtime's random source may change scores and samples between runs
or hosts. Reproducibility comes from the profile's
[Decision Trace](spec-pnr-provider-learned-correction.md#decision-trace),
not from inference.

Scores only choose actions. Every objective comparison, incumbent selection,
and legality decision stays exact and owned by the profile. A nonfinite
logit on a supported entry, or a masked entry whose logit is not exactly
negative infinity, is reported to the consumer as an error and is never
clamped.

## Payload

The payload is the TorchScript archive written by `torch.jit.save`, with one
extra file `loom_contract`. Its bytes are exactly the UTF-8 text
`loom.pnr.correction_policy 2.0 ` followed by the 64 lowercase hexadecimal
digits of the operation-table digest, with no trailing newline, and `adopt`
compares them byte for byte. It contains only the actor.
Training-only heads are never exported.

`adopt` checks the ZIP layout and its read bounds for stored and expanded
data before opening the archive. It accepts only the layout `torch.jit.save`
writes: one end record at the end of the archive, no archive or entry
comments, no central-directory extra fields, and a central directory
followed either by nothing or by exactly the zip64 end record and locator
that name it. Without that trailer, a zip64 locator signature in the 20
bytes before the end record is refused, because the reader would take its
directory from the zip64 record instead. The directory checked for bounds
is therefore the one the reader uses. `adopt` then compares the
`loom_contract` bytes and verifies the load-records digest by reading ZIP
records without running the JIT.
That digest begins with the same framed code part as the architecture
digest. It appends records in archive-path order, each with its
length-prefixed path. Code record paths bind the already hashed code to
the loader's lookups. For tensor-storage records the path is followed by
the length, and for other records it is followed by the length and bytes.
The contract file, serialization identifier, and debug records are omitted
from this digest. TorchScript module state and constants metadata are
included, so a changed pickle cannot introduce different deserialization
behavior. Parameter values remain free within the pinned storage layout.
A mismatch is reported as `LoadRecordsMismatch` before anything is loaded;
`ArchitectureMismatch` is reserved for the digest of the loaded module.

After the passive checks, `adopt` loads the pinned actor through libtorch
with debug loading disabled and rejects it, without repair, unless all of
the following hold:

* it loads;
* it hashes to the contract's architecture digest, and every tensor is
  dense and contiguous;
* it exposes the interface methods with exactly the interface signatures;
  and
* every parameter is finite, and the logit scale is within its range.

The architecture comparison rejects additional exported code and attributes,
including training-only heads. After the digest matches, adoption reads the
actor's effective scale from its scripted `score_scale` method. An accepted
archive yields an opaque CPU scorer and the original archive bytes.

The contract is registered in every build. Only `adopt` needs libtorch; in a
build without it, `adopt` reports `Unsupported`, never an unknown contract.
The native runtime uses the pinned CPU libtorch distribution. The Python
extension uses the matching PyTorch wheel runtime. The runtime translates
libtorch exceptions into typed failures at its boundary.
The Python interface check uses the same adoption path. On Linux, the
extension exports its Python initialization symbol and exactly the type-ID
data it defines and shares with the pinned MLIR library. Its link derives
that list from the type IDs the linked extension defines, so the version
script never names an undefined symbol.

For this contract, `encode` returns the adopted archive's bytes unchanged,
so the shared adopt and re-encode check holds trivially. The bundle's
identity is the digest of exactly the exported bytes; re-exporting the same
weights is a different bundle. The contract's `maximum_payload_bytes` is
268435456 (256 MiB).

## Validation Anchors

Retained evidence must cover:

* rejection by `adopt` of an archive with a foreign contract, a missing
  interface method, or a nonfinite parameter;
* agreement between the exported module under libtorch and the training
  module on a fixed real-problem panel, under the rule owned by
  [Bundle Export](spec-ml-correction-training.md#bundle-export); and
* exact correspondence between the observation's support encoding and the
  profile's step support. This must hold on a real problem with
  exchangeable and occupied values.
