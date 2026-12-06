# Learned Correction PnR Profile

This document owns the observable bounded-search behavior of Spatial PnR when
the resolved Spatial search policy selects the `LearnedCorrection` slot
search. It is a versioned replay profile under the provider-independent
contract in [Place And Route](spec-pnr.md).

It reuses every stage of the
[Builtin Mapping PnR Replay Profile](spec-pnr-provider-builtin.md) except the
slot search of a Spatial restart slot. In that search, a learned policy
binds one realization at a time, whether it is unbound or already bound,
from the cold or admitted carried start defined in [Restart Slot](#restart-slot).
One action space and one loop both build the mapping and correct it, so
construction mistakes are fixed by later steps.
The run must end with every realization bound.

This document does not redefine Mapping legality, Fabric semantics,
constraint admission, final closure, or independent verification. It also
does not own:

* the slot-search union and its preset rule, owned by
  [Spatial Slot Search](spec-pnr-provider-builtin.md#spatial-slot-search);
* the policy's observation, action distribution, network, and parameter
  encoding, owned by [Correction Policy Contract](spec-ml-correction-policy.md);
* the training environment, owned by
  [Correction Training Environment](spec-ml-correction-environment.md); or
* training and evaluation, owned by
  [Correction Policy Training](spec-ml-correction-training.md).

The words **must**, **must not**, **required**, **shall**, **shall not**,
**should**, **should not**, **may**, and **optional** are normative.

## Replay Identity

The replay identity combines the shared Spatial descriptors, the correction
profile descriptor, and the exact policy bundle:

```text
loom.spatial_pnr.config.17.2
loom.spatial_pnr.freeze.2.28
loom.mapping.pnr.objective 3.5
selected FabricPhysicalTimingProfile descriptor and digest
loom.spatial_pnr.correction 2.3
ModelParameterBundle root of the selected policy, or under replay the
  SpatialCorrectionTrace that names it
```

The baseline builtin Spatial annealing descriptor `loom.spatial_pnr.annealing 2.0` applies when replaying the
annealing counterpart.

The correction descriptor owns the following behaviors:

* the start state and partial candidate states;
* correction choices;
* exchange resolution, including batch order;
* step support;
* sampled decoding;
* the decision trace and its replay;
* transition handling;
* termination;
* incumbent handoff; and
* correction work accounting.

An incompatible change to any of them requires a new major version. The
bundle's contract owns the scoring function, so bundles with different
payloads have distinct replay identities under one descriptor.

## Correction Policy And Inputs

The `LearnedCorrection` arm carries:

```text
ResolvedPnrCorrectionPolicy {
  step_limit_floor: positive uint64        // default 64
  steps_per_anchor: uint64                 // default 2
  no_progress_step_limit: positive uint64  // default 128
}
```

The resolver emits every value explicitly. Under this stage, the Spatial
invocation takes exactly one more exact input, as
[Spatial PnR](spec-pnr.md#spatial-pnr) defines: a policy bundle `P` for
inference, or a decision trace `Q` for replay. This descriptor accepts exactly
the Mapping-provider-policy contract `("loom.pnr.correction_policy", 3.0, 0)`
for `P`.

Bundle cardinality and this descriptor's contract acceptance are checked
under the rules of [Input Admission](spec-pnr.md#input-admission). Strict
import follows the one bundle import rule of
[Model Parameters and Training](spec-dse-feedback.md#model-parameters-and-training).

The ordinary native invocation takes the bundle's exact Artifact reference
and its Blob Store. It checks the root's contract before adopting the
payload. A caller that has already imported the bundle may hand over that
adopted handle with its exact reference. Admission checks the handle and
reference agree. It also checks the configured step bound against the total
realization count before freezing the problem.

The Python harness exposes this invocation as
`loomml._core.generate_spatial_mappings`. It takes the exact problem
references, canonical Spatial config bytes, and the Artifact Store. For
inference it also takes a Blob Store and the bundle reference. Annealing
uses the same entry point without a bundle. The invocation returns a typed
Spatial PnR outcome with accounting and any published Mapping references.
An admitted inference outcome that publishes a trace also returns its exact
Artifact reference as `correction_trace`.
Refused root content returns `Invalid(FrozenInput)` and an Artifact Store
I/O failure returns `InternalError` with an Artifact I/O abort. An interrupted
result includes the owner's complete interruption snapshot.

The contract's observation has static checks over the frozen problem.
`OutOfCatalog` identifies an operation absent from the operation table.
`ObservationUnrepresentable { member }` identifies a member whose column,
index, or count can exceed its native width under the frozen problem's bounds.
Either reason makes the invocation `Unsupported` before search begins.
Observation construction therefore cannot fail during a run.

The identity rule for `P` is owned by [Spatial PnR](spec-pnr.md#spatial-pnr).

## Restart Slot

Learned correction keeps the builtin restart-slot structure, restart count,
ordinal reduction, worker allocation, publication caps, and interruption
rules. Each slot executes:

```text
cold or carried start
  -> learned correction
  -> incumbent handoff
  -> bounded repair/global-closure loop
  -> route lengthening
  -> candidate invariant verification
```

The profile uses an admitted
[carried start](spec-pnr.md#in-process-invocation-controls) in place of the
cold start. The Spatial owner restores the partial candidate through
candidate capture. The ordinary partial-state rules still govern unbound
realizations, dependent decisions, and ready routes. The restored state then
receives the [cold start state](#partial-candidate-states)'s initialization
for what the carry leaves open: each still-unbound realization whose frozen
domain has exactly one value is bound in canonical realization order, and
every ready obligation that no binding has routed is routed, with the
ordinary charges. If one of those bindings is refused, its probe rolls
back, or a ready route fails without being retainable, the carried start
is a rejected preference with its typed disposition under
[Place And Route](spec-pnr.md#in-process-invocation-controls),
and the slot runs from the cold start state under the same invocation
constraints and remaining work cap. An empty carry thus initializes exactly
as the cold start state does.

The stages after handoff are the builtin stages under the same `C`, with
exact repair's restart-keyed stream. Restart zero accepts no transferred
builtin seed, because learned correction has no relation-initialization
seed. The root-complete DSE adapter's learned ranking path therefore keeps
the builtin seed it ranks by, as
[Resolved DSE Policy](spec-dse-feedback.md#resolved-dse-policy) defines.

The policy's sampling need not be deterministic. Reproducibility comes from
the slot's recorded decisions instead, as
[Decision Trace](#decision-trace) defines: replaying a trace reproduces every
`Completed` slot exactly.

## Partial Candidate States

A correction state is a `SpatialCandidateState` in which a realization may be
**unbound**. A state with no unbound realization is **complete**. This
profile requires the Spatial owner to support partial states as follows:

* An unbound realization has no attachments.
* An obligation with an unbound endpoint is **pending**. It is neither routed
  nor an `UnroutedObligation`.
* The objective of a partial state is evaluated over its bound realizations
  and non-pending obligations.
* Binding an unbound realization is an ordinary binding action. Its probe's
  dependency closure attaches the realization and routes every obligation it
  makes non-pending, in one transaction with exact rollback.
* Readiness is per source-sink obligation: an obligation is ready when each
  endpoint is a bound realization or a graph boundary. An obligation whose
  endpoints are all graph boundaries, such as one from a graph's start
  boundary straight to its completion frontier, is ready from the start,
  even on a net whose other sinks are pending. After the fixed bindings,
  both cold and carried initialization route every ready obligation that
  no binding has routed, in canonical net and then sink order, through the
  ordinary routing action over each net's ready sink subset and its
  dependency closure, with the ordinary charges.
* If the router cannot find a route within its ordinary bounds, it leaves
  the obligation an `UnroutedObligation` only when `C` admits that violation
  as temporary. A non-retainable failure rolls back a binding probe as
  `IntrinsicInvalid` or `WorkLimit`, according to the router's failure kind.
  In the ready-route pass, a non-retainable failure from the cold start
  state ends the slot before correction as `UnplacedRealizations`,
  reaching a semantic limit exactly when the failure is `WorkLimit`.
  The corresponding failure during carried initialization takes the
  fallback in [Restart Slot](#restart-slot). Routing interruptions and
  internal errors propagate under [Transition](#transition) and
  [Work Units](#work-units).
* **Unbinding** is an owner-typed mutation of one realization. It removes the
  binding and releases its dependency closure, and it composes with binding
  actions in one batch.
* **Candidate capture** is one lossless capture and restore of a partial or
  complete state, including incomplete routing, tags, allocations, derived
  projections, and router state. Restoring a capture and applying any action
  sequence yields exactly the states that sequence yields from the captured
  state. The training environment's root capture is the same mechanism.
  A capture has one canonical byte encoding per native build: the state's
  snapshot, then the router's present pressure, its nonzero history
  entries, and its work counters. The snapshot records every selected
  decision, unbound ones included, whether the state supports unbinding,
  and each RouteTree flattened to its source, its bound sinks with their
  forward arc paths, and its Physical Tag values. Decoding replays the
  snapshot through ordinary routing transactions into a fresh state, derives
  every other projection again from its semantic owner, and verifies it.
* Every dependent selection belongs to that dependency closure: port and
  graph-boundary attachments, RegFIFO versus external disposition, logical
  memory binding, memory operation plan, memory-use dispatch, memory
  exposure, routes, and tags. The executor reconciles them for the changed
  bindings in the builtin
  [Relation Initialization](spec-pnr-provider-builtin.md#relation-initialization)
  order, and unbinding a realization releases them. Correction never selects
  one directly.

The **unplaced count** is the number of unbound realizations. It is a
correction quantity, not an objective violation kind.

A partial state is never an incumbent, never handed to repair, and never
published.

The **cold start state** binds every realization whose frozen domain has
exactly one value, in canonical realization order through the executor, and
leaves every other realization unbound. When one of those bindings is refused,
including through a root relation check of
[Correction Choices](#correction-choices), or its probe rolls back as
`IntrinsicInvalid` or `WorkLimit`, no later cold start binding is attempted,
the realization stays unbound, and the slot
ends before correction as the typed incomplete slot result
`UnplacedRealizations` of [Incumbent Handoff](#incumbent-handoff). It keeps
its ordinary probe charges and charges no correction work. An interrupted
probe leaves the slot `Interrupted`, and any other error follows the builtin
rules. The training environment may start from
other states, as
[Correction Training Environment](spec-ml-correction-environment.md) owns.

## Correction Choices

Violations admitted by `C`'s temporary-violation policy may be present in
any state.

An **anchor** is a realization whose frozen realization-binding domain
`D_s(a)` has more than one value. Anchors are ordered by canonical
realization key. Values are in canonical domain order: placement-major, then
instruction context.

A compute value is a `(FabricFuOccurrenceRef, InstructionContextRef)` pair,
and a memory value is a memory occurrence. Each value projects through the
frozen problem to its **resident resource**:

* a compute value projects to its instruction context, a PE occurrence and
  context ordinal, so values on different FUs of one PE that name the same
  context share one resident resource;
* a memory value projects to its memory occurrence.

Values of different realizations are compared only through these
projections, never through realization-local ordinals.

Binding `a` to a value places a **resident claim** on its resident resource,
following the owner's hard root relations:

* **compute:** the instruction context, held exclusively;
* **Spatial Memory:** `a`'s template-relative operation ports on the
  occurrence, each held exclusively; and
* **Temporal Memory:** `a`'s weighted rows of the occurrence's row capacity.

A value has **room** for `a` when no other bound realization's claim
conflicts with `a`'s. For compute and Spatial Memory, claims conflict when
they share a context or a port. For Temporal Memory, the occurrence's free
rows, counting `a`'s own rows as free when `a` is already bound there, must
be at least `a`'s rows. A value's **occupants** are the other bound
realizations holding a claim on its resident resource; its **conflicting
occupants** are those whose claims conflict with `a`'s.

For a bound anchor, a value `v` without room is **exchangeable** when all of
the following hold:

1. One other bound realization `r'` of the same kind, the **blocker**,
   alone stands in the way: for compute and Spatial Memory, `r'` is the only
   conflicting occupant of `v`; for Temporal Memory, `r'` is the only
   occupant whose removal alone gives `v` room for `a`.
2. `D_s(r')` contains exactly one value `v'` whose resident resource equals
   that of `a`'s current binding, and that resource has room for `r'` once
   `a` leaves it.

An unbound anchor has no current binding, so none of its values is
exchangeable. A blocker is always an anchor, because its domain holds both
its current value and `v'`, whose resident resources differ.

Realizations that are not anchors are **fixed**. They are bound in the start
state and are never unbound, moved, or exchanged.

The anchor's **choices** are every value of `D_s(a)` except its current
binding. Occupancy does not restrict them: placing onto an occupied resource
is an Exchange or a displacement, as
[Exchange Resolution](#exchange-resolution) defines. Bound and unbound
anchors share this one action space: an action binds an anchor to a value.
Every anchor always has a choice, because `D_s(a)` has more than one value.

Choices depend only on the frozen domains and the current bindings, which
the policy contract's observation encodes, so a policy computes them exactly
and cheaply and no choice set is stored.

The remaining root relations, such as Temporal Memory external-ingress
uniqueness, attachment and RegFIFO compatibility, and caller-constraint
clauses, are checked on each binding's complete transaction overlay:

* A relation or clause decidable from the provisional bindings is checked
  before the probe. A mutation that fails one is refused without a probe.
* One that reads facts the probe selects, such as routes for a `Disjoint`
  clause on selected traversals, is checked by its ordinary owner inside the
  probe's transaction before commit. A failure rolls the transaction back,
  with the probe's ordinary charges. A route relation failure rolls it back
  as `WorkLimit`, by the move close rule of
  [PathFinder Routing](spec-pnr-provider-builtin.md#pathfinder-routing):
  correction never selects a route directly, so the router chose every route
  the relation compares, a retained `UnroutedObligation` included. Any other
  such failure rolls it back as `IntrinsicInvalid`.
* One that reads a projection not yet complete is deferred until every
  projection it reads is complete, and is then checked in the transaction
  that completes the last of them. A realization projection is complete
  when its realization is bound. A whole-net projection, such as a net's
  selected traversals, is complete when its net has no pending obligation,
  so a clause such as `Equal` over whole-net projections waits until every
  member net is fully ready. Any other projection, such as one over a
  logical memory root, is complete when every binding it aggregates and
  their dependent selections are resolved, as its projection owner defines.

These checks apply to every binding, including cold and carried
initialization and the environment's root construction. Both initialization
routing passes check clauses like a binding probe. A clause rollback
follows the corresponding ready-route failure rule in
[Partial Candidate States](#partial-candidate-states). A binding outside a
correction step has no Exchange or displacement. When its value lacks room,
the executor refuses it before the probe.
Exact `K` admission of the finalized Mapping is unchanged.

Correction never adds a value to `D_s(a)`.

## Exchange Resolution

A chosen value resolves to exactly one mutation:

* **Exchange.** When the value is exchangeable, the mutation is the batch
  `{a -> v, r' -> v'}`. It is ordered by canonical anchor key and executed
  through `SpatialActionExecutorScratch::probeBatch`. The batch order is part
  of the replay identity.
* **Move.** When the value has room, the mutation is the single binding
  action, executed through `SpatialActionExecutorScratch::probe`. For an
  unbound anchor, it binds the anchor from no prior binding.
* **Displace.** Otherwise, victims are selected. For compute and Spatial
  Memory they are exactly the conflicting occupants. For Temporal Memory they
  are anchor occupants taken in reverse canonical realization order until
  removing them gives the value room. The batch holds an unbinding of
  each victim and the binding `a -> v`, submitted in canonical key order
  through `SpatialActionExecutorScratch::probeBatch`. Room and every
  dependent relation are checked against the batch's complete transaction
  overlay. Each displaced anchor is left unbound for a later step to place.
* **Refusal.** The step is refused without a probe when room would require
  unbinding a fixed realization: for compute and Spatial Memory, a fixed
  conflicting occupant; for Temporal Memory, no room after removing every
  anchor occupant. It is also refused when the mutation fails a remaining
  root relation check.

Both mutations execute in Search context. The owner's transaction updates
every dependent attachment, route, capacity, tag, packed-row, timing, and
progress fact. Correction has no routing, tag, or resource-allocation action
of its own.

## Step Support

The **step support** is every anchor's choices. It is computed from the
frozen domains and current bindings alone, and it never changes a domain.

## Decoding

The policy contract's native scoring function returns, in decoding order:

* one score per anchor; and
* for the selected anchor, one score per value of `D_s(anchor)`, in canonical
  domain order. Its choices are the finite entries; the current binding's
  entry is masked.

The sampled value's index in `D_s(anchor)` is the action's value ordinal.

Decoding samples each factor of the contract's
[Action Distribution](spec-ml-correction-policy.md#action-distribution), in
that order:

1. an anchor, the software element;
2. then one of its choices, the hardware element.

Each factor uses Gumbel-max over its supported rows. Sampling uses the
inference runtime's own random source. An invocation
draws a fresh seed and derives independent generator streams from that
seed, the problem and search seed, and the restart ordinal. Worker scheduling
does not assign or consume another restart's draws. Replaying decisions
remains the reproducibility contract. A masked entry's score is exactly negative
infinity, as the contract's
[Action Distribution](spec-ml-correction-policy.md#action-distribution)
defines, and every supported entry's score is finite. A score that breaks
either rule is a scoring failure, classified by
[Decision Trace](#decision-trace).

The policy's choice is the only nondeterministic part of a step. Resolving,
probing, committing or refusing, and charging the chosen action are
deterministic functions of the state and the action.

## Decision Trace

Each slot the invocation executes records its **decision trace**: the ordered
list of its decoded actions whose transitions completed, refused actions
included. A step whose probe is interrupted is rolled back and is not
recorded. The slot also records its `CorrectionEnding`, when one occurred,
and how it stopped:

```text
SlotStop =
    Completed          // tag 0: its processing finished uninterrupted
  | Interrupted        // tag 1: execution control stopped it at any stage
  | SuffixFailed       // tag 2: a slot-local failure beyond the result prefix
```

A slot's processing is everything the builtin does for it: its search and
candidate invariant verification, or its typed slot result, and then the
decision on its candidate, finalized or not, under the publication cap and
prefix rules, by whichever owner the builtin assigns in that mode. A slot is
`Completed` when all of that ran without interruption. A slot whose
processing, including a pending finalization or decision, execution control
stopped is `Interrupted`, so replay never finalizes a candidate that
inference left undecided. A slot that ends before correction records no
decisions and no ending. A speculative slot that the reducer's prefix closure
stopped is `Interrupted`.

A **scoring failure** is a module call that raises, or returns a score that
breaks the mask or finiteness rule of [Decoding](#decoding). A scoring failure
or any other slot-local internal failure is an `InternalError` of the
invocation, except in a slot beyond the canonical result prefix of
`FirstVerifiedCandidate`, where, as for any builtin suffix failure, it cannot
replace the prefix result; that slot is `SuffixFailed`. The failure is
classified once the prefix closes, whenever it occurred; when the prefix
never closes, it is an `InternalError`. A failure
the builtin keeps globally fatal, such as an accounting failure, remains an
`InternalError` wherever it occurs.

The correction transition callback supplies decisions and an ending before
publication finalization. The invocation reducer owns slot stop
classification after finalization and prefix closure, including
interruption during a pending finalization.

An in-process inference invocation inside
[Hardware Search](spec-dse-hardware-search.md) publishes no
`SpatialCorrectionTrace`. It returns its ordinary unpublished candidate
result and accounting.

Every publishing inference invocation that passes Input Admission publishes
its slots' traces as one `SpatialCorrectionTrace` Artifact with its terminal
outcome, whatever the outcome class and whether or not it retained a candidate. An
invocation that ends before executing any restart slot, such as one whose
problem fails the observation's static checks or has a whole-domain freeze
proof, publishes a trace with no slots. The pre-restart checks run in one
order, in inference and replay alike: freeze proofs, then the observation's
static checks, then the builtin's other pre-restart checks in the order of
[Frozen Domains](spec-pnr-provider-builtin.md#frozen-domains). The first
that fails decides the outcome.

Two outcomes publish no trace: `InternalError`, whose diagnostics carry the
decisions taken, and an `Invalid` reached by frozen-input validation, which
is an Input Admission failure. An interruption observed during Input Admission has no trace. An interruption
after admission publishes the recorded transitions, including an empty slot
list if processing stopped before the first restart. Publication errors
return `InternalError`, with the Artifact I/O abort for store I/O failures.
This profile owns the family, schema `loom.spatial_pnr.correction_trace 1.0`:

```text
SpatialCorrectionTrace {
  dataflow, tech_mapping, fabric, constraints, policy_bundle:
      ArtifactRootReference
  config:                  Spatial PnR config view descriptor and digest  // C
  physical_timing_profile: profile view descriptor and digest
  descriptors:             freeze, objective registry, and correction
                           descriptor versions
  publication_cap:         uint64 | absent    // the invocation's cap
  outcome:                 TraceOutcome
  candidates: [ ArtifactRootReference ]   // canonical finalized set
  slots: [ {                                     // ascending restart ordinal
    restart_ordinal: uint64
    decisions: [ (anchor, value) ]
    ending: CorrectionEnding | absent
    stop: SlotStop
  } ]
}
```

* `TraceOutcome` is the terminal outcome class of
  [Generation Outcomes And Candidate Completeness](spec-pnr.md#generation-outcomes-and-candidate-completeness)
  with its closed reason. Its class tags are `Generated` 0,
  `ProvenInfeasible` 1, `Incomplete` 2, `Interrupted` 3, and `Unsupported` 4.
  The reason is the provider termination tag for `Generated`, the
  `SpatialPnrInfeasibilityProofKind` tag for `ProvenInfeasible`, the
  incompleteness tag for `Incomplete`, all owned there, and absent for
  `Interrupted` and `Unsupported`. No other class publishes a trace. Only
  class and reason are recorded and compared; a replayed `Interrupted`
  carries its own snapshot.
* `anchor` is a one-byte discriminant, 0 for a Compute Realization and 1 for
  a Memory Realization, followed by that realization's canonical local
  reference payload in `tech_mapping`. `value` is a one-byte discriminant
  followed by local references into `fabric`: 0 then the
  `FabricFuOccurrenceRef` and then the `InstructionContextRef`, or 1 then the
  memory occurrence. Each Fabric reference is its big-endian `uint32`
  owner-local kind followed by its canonical payload, without the artifact
  root, which the trace's roots fix, as
  [Artifact Reference Framing](spec-full-stack-traceability.md#artifact-reference-framing)
  allows.
* The canonical semantic bytes are the fields in the order above: each root
  reference and digest in its Common encoding; each descriptor version as
  its length-prefixed identity string without its version suffix, for a
  dotted descriptor everything before its final `.major.minor`, then
  big-endian `uint32` major and minor, then its digest where the field has
  one; the `config` and `physical_timing_profile` view descriptors are
  encoded the same way; integers as big-endian `uint64`; lists and strings prefixed by a
  big-endian `uint64` length; `anchor` and `value` as above; every tag,
  including `ending`, `stop`, and the outcome class and reason, as one byte;
  and every optional field as a presence byte followed by its value when
  present.
* The identity is the Common `ArtifactIdentity` over those bytes, as
  [Artifact Identity Contract](spec-full-stack-traceability.md#artifact-identity-contract)
  frames it.

`policy_bundle` is provenance. Strict import checks its schema descriptor and
identity syntax but never resolves it, so replay needs no bundle. Strict
import resolves the four problem roots. Candidate references are expected
output identities, so they may be absent from the importing store.

Trace validation runs in three places:

* **Input Admission** requires exact decode and re-encode equality;
  resolvable `dataflow`, `tech_mapping`, `fabric`, and `constraints` roots
  equal to the invocation's; `config`, `physical_timing_profile`,
  `descriptors`, and `publication_cap` equal to the invocation's; unique
  ascending restart ordinals below the adopted `C`'s restart count; a slot
  `Interrupted` only when `outcome` is `Interrupted` or the completion goal
  is `FirstVerifiedCandidate`; a slot `SuffixFailed` only under
  `FirstVerifiedCandidate`; and, when `outcome` is not `Interrupted` and the
  goal is `ExhaustConfiguredWork`, either no slot or every configured
  ordinal. A trace is **interrupted** when its `outcome` is `Interrupted`.
* **After freeze,** replay requires every recorded anchor to be an anchor of
  the frozen problem and every recorded value to be in its `D_s`. A trace
  with no slots that is not interrupted requires the replay to end before
  its first restart slot. A trace with any slot requires the replay to pass
  every pre-restart check and reach restart processing.
* **After replay,** under `FirstVerifiedCandidate`, let `j` be the least
  replayed ordinal at which the canonical reducer closes the prefix, the
  same event as in inference: a publication after successful progress
  admission, or a sound whole-domain proof. A finalized Artifact that fails
  progress admission does not close it.
  Every `SuffixFailed` slot must lie beyond such a `j`, interrupted trace or
  not. When the trace is not interrupted and has a slot, every ordinal
  through `j`, or every configured ordinal when no such `j` exists, must also
  be present and `Completed`.

**Replay.** A replay invocation freezes the problem as usual. A trace with no
slots that is not interrupted must reach its recorded outcome before
executing any restart slot. A replay otherwise executes exactly the trace's
`Completed` slots, each through its complete processing and without prefix
cancellation. Each runs as usual from the start state, except that
correction takes its recorded decisions in order with no inference:

* every decision must be in the step support at its step; and
* the run must end exactly after its last decision with the recorded ending,
  or, when the ending is absent, end before correction.

Each replayed slot's candidate is decided by the same owner and rules as in
inference, with every other recorded slot in its recorded stop. The
replay's outcome and finalized candidate set must equal the recorded ones.
Because applying an action is deterministic, they, and every replayed slot's
results and work, are a deterministic function of `(D, T, F, C, K, Q)`,
independent of the inference runtime, worker count, and host.

Failures are typed, never repaired:

* A trace that fails Input Admission is `Invalid`.
* A recorded decision or ending that the replay does not reproduce, or a
  failed after-freeze or after-replay check, is `Invalid` with reason
  `CorrectionTraceMismatch`: the trace is not a record of this invocation.
* Replayed decisions and endings that all match but yield another outcome or
  candidate set are an `InternalError`, because the provider was not
  deterministic.
* An interruption of the replay by its own execution control is
  `Interrupted`, not a mismatch.

An `Interrupted` or `SuffixFailed` slot is not executed. Its stopping point
is an execution or inference fact, not a formal one, so replay does not
reproduce its consumed work. A slot absent from the trace was never executed
and is not executed. When the trace is interrupted, the replay runs its
`Completed` slots, including none, and reports the recorded `Interrupted`
outcome with the replayed candidate set. After trace and frozen-input
validation, a recorded interruption controls the replay's outcome even when
a later pre-restart check, a whole-domain freeze proof included, would reach
another class; only the replay's own
execution control can interrupt it differently.

## Transition

The decoded value is resolved and probed, with one of these outcomes:

* **Success.** The probe is committed unconditionally; there is no
  acceptance test.
* **Refusal, `IntrinsicInvalid`, or `WorkLimit`.** The exact prior state is
  kept or restored, and the step is non-advancing. This is the builtin
  annealer's treatment of the same failures. A refused step still consumes
  its correction step, so the step and no-progress limits bound repeated
  refusals.
* **`Interrupted`.** The slot ends under the builtin interruption rules.
* **Any other error.** It is propagated unchanged.

The run tracks three incumbents, over the complete states among its start
state and every committed state. Comparison uses the exact weighted-level values of
`C`'s selected total ordering, and ties keep the first state found.

* **Best feasible incumbent.** The best complete state with zero violations
  in every closed violation kind.
* **Best routed state.** The best complete state with zero
  `UnroutedObligation` violations.
* **Best complete state.** The best complete state.

The first two are fully routed, so each is retained through the owner's
fully routed snapshot. The best complete state may have unrouted
obligations, so it is retained through the owner's lossless **candidate
capture**, required under [Partial Candidate States](#partial-candidate-states).

A step is **improving** when it commits a state that is strictly better than
every earlier state of the run, comparing first the unplaced count, lower
being better, and then the weighted-level values. The
canonical candidate semantic key never decides incumbent selection or
improvement.

## Termination

A correction run ends with one of these reasons:

```text
CorrectionEnding =
    NoAnchors                // tag 0: the frozen problem has no anchor
  | StepLimitReached         // tag 1: correction step limit consumed
  | NoProgressLimitReached   // tag 2: no_progress_step_limit consecutive
                             // non-improving steps
  | FirstFeasible            // tag 3: FirstVerifiedCandidate goal and a
                             // feasible incumbent exists
```

The correction step limit is:

```text
max(step_limit_floor, steps_per_anchor * anchor_count)
```

The limit is computed with checked arithmetic. Input Admission rejects the
invocation when the limit is unrepresentable with `T`'s realization count in
place of the anchor count, which bounds it, so freeze never meets an
unrepresentable limit.

Endings are evaluated at fixed points, and the first reason that applies
ends the run:

* **At run start:** `NoAnchors`. With any anchor the start state is
  incomplete, so no other ending can apply.
* **After each step:** `FirstFeasible` (after a commit), then
  `StepLimitReached`, then `NoProgressLimitReached`.

`NoAnchors` charges no correction work and builds no observation. With no
anchors the start state is complete, so `NoAnchors` hands it off.

Under `ExhaustConfiguredWork`, a feasible state does not end the run. This
follows the global rule that quality work does not stop merely because a
legal candidate exists.

Correction has no repair-ready early handoff. Under `FirstVerifiedCandidate`
it ends only for the reasons above.

## Incumbent Handoff

The handoff to the bounded repair/global-closure loop selects the first of
these that exists:

1. the best feasible incumbent;
2. the best routed state;
3. the best complete state.

When none exists, the run never reached a complete state. The slot then ends
without a candidate, as a typed incomplete slot result `UnplacedRealizations`
carrying the unplaced count, and independent slots continue.

For the reducer of
[Generation Outcomes And Candidate Completeness](spec-pnr.md#generation-outcomes-and-candidate-completeness),
a learned slot states its two facts as follows:

* It **prepared a seed** exactly when correction handed a complete state off.
* It **reached a semantic limit** when it ended as `UnplacedRealizations`
  after a correction ending, which exhausts the configured correction work,
  or when cold initialization ends the slot with `WorkLimit`. A cold binding
  refusal or `IntrinsicInvalid` rollback reaches none. A correction ending
  followed by a handoff counts as completed configured work. The restart
  tail then reports its own limits as in the builtin.

When the handoff is the best feasible incumbent, the provider then performs
the builtin admitted local-transfer adoption of
[Edge Disposition](spec-pnr.md#edge-disposition) unchanged, with its existing
work charges.

Correction cannot publish anything directly. Every published candidate
passes the unchanged final closure, cold base verifier, and exact `K`
admission of
[Final Closure And Independent Verification](spec-pnr.md#final-closure-and-independent-verification).

## Work Units

Correction charges the `CorrectionStep` unit of the builtin
[Semantic Work Units](spec-pnr-provider-builtin.md#semantic-work-units)
catalog.

One `CorrectionStep` is planned for each decoded action. It is consumed when
that action's transition completes. Refused actions count.

Correction observes the invocation's execution control at one boundary per
step: before scoring. An interruption there ends the slot with `Interrupted`
in the correction stage, with no `CorrectionStep` planned for that step.
Scoring and decoding are not interrupted. Once a step is decoded, it is
planned. A planned step's probe then follows the builtin interruption rules:
an interrupted probe rolls back, its step stays unconsumed, and the trace does
not record it.

Worker memory admission charges the retained policy archive and loaded
module once per invocation, because workers share them read-only. The
policy runtime bounds the scoring tensors and sampling storage from the
adopted model dimensions and the frozen node, arc, anchor, and domain bounds.
The reservation also includes the builtin Action executor and restart tail,
including closure and enabled exact-repair scratch. Their reservation uses the
frozen domains and search limits. An unrepresentable reservation or an execution
grant that cannot admit one worker's full reservation is refused before any
restart work. Inference uses the full reservation to allocate workers without
running a calibration restart. Each worker's correction storage is bounded
deterministically:

* native observation buffers are sized by the frozen problem;
* each restart holds at most the step limit decisions, and inference
  admission reserves their invocation-wide retention and trace encoding
  across all configured slots; and
* the three retained incumbents are each bounded by their retained
  representation: a fully routed snapshot by frozen-problem bounds on all of
  its fields, namely its binding, attachment, and memory selections, its
  per-net and per-sink route records, the total length of its per-sink
  paths, and its tag entries; and the candidate capture by one candidate
  state.

Replay adds these native correction bounds to the builtin retained-scratch
estimate. The result of an uninterrupted replay never depends on the allocated
worker count. A replay whose restart zero is not `Completed` skips restart-zero
calibration and never executes an omitted slot to obtain an estimate.

Each slot plans and consumes one `SeedAttempt` at its slot boundary. The
start state's bindings charge only their probes' units, and
`AssignmentAttemptPerSeed` reports zero. Probes and the restart tail charge
endpoint expansions, negotiation iterations, and exact-repair units at their
existing sites. Policy scoring
has no separate unit; it is bounded by the step count and the observation
size. The builtin planned, consumed, interruption, and speculative-work rules
apply unchanged.

## Diagnostics

Correction emits events at the levels of
[Invocation Diagnostics](spec-loom-stack.md#invocation-diagnostics), in the
vocabulary of
[Mapping Invocation Diagnostics](spec-pnr.md#mapping-invocation-diagnostics):

* **Level 1:** one record per restart slot that enters correction. It
  carries:
  * the `CorrectionEnding` whenever one occurred; otherwise `Interrupted` or
    the typed correction failure;
  * the slot's typed result, which records an interruption during handoff or
    the restart tail;
  * committed and refused step counts, and the Move, Exchange, and
    Displace counts;
  * the unplaced count at the run's end;
  * the exact objective at run start; and
  * when a handoff occurred, the handoff case and the exact objective at
    handoff.
* **Level 3:** one record per step. It carries the decoded action, its
  resolution, the probe outcome, and the selected search-energy difference.

Diagnostics never affect decoding, ordering, work, or identity.

## Validation Anchors

Retained evidence must cover these semantic joints:

* A candidate reached through learned correction passes the same final
  closure and cold verifier as an annealed candidate, and is published only
  through the restart tail.
* Replaying an invocation's published trace, for any worker count and on
  another host without an inference runtime, reproduces its finalized
  candidate set, and the correction endings and work of every `Completed`
  slot. A trace with one decision changed to an unsupported action fails as
  `CorrectionTraceMismatch`.
* The applicable import rejects a missing, corrupt, or wrong-contract bundle
  before allocating state. Within DSE that is the generator boundary; for a
  direct invocation it is Input Admission.
* A refused step, with or without a probe, leaves the candidate unchanged.
* From the empty start, a run that binds every anchor reaches a complete
  state whose objective equals the cold recomputation, and a run that never
  reaches a complete state yields `UnplacedRealizations` and no candidate.
* An Exchange applies both bindings atomically or neither. This must hold on
  a real problem where the occupant sorts before the anchor.
* A choice whose room requires unbinding a fixed realization is refused
  without a probe, and every fixed realization stays bound.
* The correction step executed by the provider and the step exposed by the
  training environment are the same native operation. A scripted action
  sequence produces identical states through both paths.

A real application tuple is required. Mock bundles with handcrafted scores
may exercise decoding but do not replace that integration evidence.
