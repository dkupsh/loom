# Builtin Mapping PnR Replay Profile

This document owns the observable bounded-search behavior of Loom's in-tree
Spatial and System PnR provider. It is a versioned replay profile under the
provider-independent contract in [Place And Route](spec-pnr.md). It does not
redefine Mapping legality, Fabric semantics, constraint admission, or final
verification.

The replay identity is the exact tuple of component descriptors and digests:

```text
Spatial:
  loom.spatial_pnr.config.17.2
  loom.spatial_pnr.freeze.2.28
  loom.spatial_pnr.annealing 2.0
  loom.mapping.pnr.objective 3.5
  selected FabricPhysicalTimingProfile descriptor and digest

System:
  loom.system_pnr.config.8.7
  loom.system_pnr_search_domain.4.0
  loom.mapping.pnr.objective 3.5
  exact selected SpatialMapping references
```

Any incompatible change to finite domain construction, formal candidate order,
work consumption, PRNG use, routing cost, repair extraction, or publication
requires changing the descriptor that owns that behavior.
The Spatial annealing descriptor versions slot search behavior for the builtin
arm. Version 2.0 introduces the fixed calibration reservation ceiling. The
config and annealing descriptors in the tuple above identify the baseline.
Spatial invocations with [annealing options](#simulated-annealing) use the
pair `loom.spatial_pnr.config.17.3` and `loom.spatial_pnr.annealing 2.1`.
The two pairs are adopted and replayed by their exact descriptors. Annealing
2.1 owns the new sequential-sweep, batch, and unbinding outcome behavior;
freeze 2.28 retains its existing typed outcome vocabulary. The residual-capacity
Unreachable evidence condition is vacuous on every baseline 2.0 path.

## Spatial Slot Search

The Spatial search policy holds a closed slot-search union. A slot search
runs from the start of a Spatial restart slot until incumbent handoff.

```text
ResolvedSpatialPnrSlotSearch =
    Annealing {
      action_proposal: ResolvedPnrActionProposalPolicy
      annealing: ResolvedPnrAnnealingPolicy
    }                                                  // tag 0
  | LearnedCorrection {
      correction: ResolvedPnrCorrectionPolicy
    }                                                  // tag 1
```

The authoring kind is `slot_search.kind: annealing | learned_correction`;
each arm's record is flattened as
[Resolved Configuration](spec-config-ssot.md) states. Every builtin preset
selects `Annealing`. Learned correction is selected only
by explicit authoring.

The initializer record stays outside the union because both arms use it:
`seed_attempt_count` sets the restart count, and
`assignment_attempt_limit_per_seed` bounds relation initialization in the
`Annealing` arm and every binding probe's dependency-closure reconciliation
of attachments and logical memory bindings in both
arms. In the canonical bytes of `loom.spatial_pnr.config.17.2`, the search
policy encodes the initializer record, then the routing record with its
negotiation, then the slot-search union, then exact repair and the completion
goal. The union is its tag as a big-endian
`uint32`, then its arm: for `Annealing`, the action-proposal weights and then
the annealing record, each in its 15.x field order; for `LearnedCorrection`,
`step_limit_floor`, `steps_per_anchor`, and `no_progress_step_limit` as
big-endian `uint64`.

Config 17.3 extends tag 0 with the three typed option records below, encoded
after the existing annealing record in the order **Initial Placement**,
**Annealing Algorithm**, **Routing Options**. Each record begins with a
big-endian `uint32` tag in the order its choices are specified below, starting
at zero. The force-directed arm appends `force_iterations` as a big-endian
`uint32`. The movement and swap arms append a one-byte distance presence
flag (zero or one), followed, when present, by the big-endian `uint32`
`maximum_distance`. Swap then appends `allow_3_swap` as a one-byte Boolean
(zero or one). The unbinding arm appends `max_unbindings` as a big-endian
`uint32`. The greedy, random, PathFinder, and sequential arms carry only
their tags. All other config fields retain their 17.2 order and encoding. Config 17.3
rejects tag 1 (LearnedCorrection). The existing search_policy.routing record
remains required and validated, including its negotiation and no-progress
limits; specialized repair and lengthening retain their existing use of it.

ResolvedConfig 12.3 projects to config 17.2 and annealing 2.0; 12.4 projects
to 17.3 and 2.1. Config 17.3 adoption rejects baseline-equal records as
[Resolved Configuration](spec-config-ssot.md) defines.
The LearnedCorrection arm and its
corpus and evaluation baseline use their existing 17.2 views. In particular,
the learner's pinned annealing counterpart uses the baseline 2.0 descriptor.

The `Annealing` arm is this document's relation initialization, coupled
initial route closure, and transactional annealing. The `LearnedCorrection`
arm replaces all three with learned correction from its slot's start, as
[Learned Correction PnR Profile](spec-pnr-provider-learned-correction.md)
owns. Both arms use the same restart tail. Ordinary global routing in that
tail uses the router selected for an Annealing slot and the existing PathFinder
policy for a LearnedCorrection slot.

The System search policy of `loom.system_pnr.config.8.7` keeps its own
action-proposal and annealing records and has no slot-search union.

## Capability Matrix

| Capability | Spatial provider | System provider |
|---|---|---|
| Graph domain | Exact TechMapping input | Hierarchical immutable SpatialMappings |
| Routing selection | PathFinder for both arms, with sequential capacity-constrained routing also available for Annealing | PathFinder or DualSubgradient |
| Coupled binding and routing Actions | Yes | Yes |
| Best feasible incumbent | Yes | Yes |
| Final global routing closure | Required | Required |
| CP-SAT exact repair | Bounded supported profiles below | Disabled |
| Focused Evaluation closure | Absent | Absent |
| Online Evaluation objective | Absent | Absent |
| Flat Spatial reopening | Absent | Absent |
| Learned correction slot search | Optional; owned by [Learned Correction PnR Profile](spec-pnr-provider-learned-correction.md) | Absent |

Both providers consume the config-owned `completion_goal`. The
`exhaust_configured_work` goal executes every configured restart and annealing
slot. The `first_verified_candidate` goal follows the same canonical work
order, may stop annealing when a feasible incumbent is available, and stops
later restarts only as
[Search Policy And Determinism](spec-pnr.md#search-policy-and-determinism)
allows: after final closure, independent verification, finalization, and
publication, which returns retained candidates with `SemanticLimitReached`
as a bounded usable prefix, not an exhaustive search claim; or after a sound
whole-domain proof closes the result prefix, which reports its proof
outcome.
An earlier restart's failure to establish progress remains in that restart's
diagnostics. Once a later restart publishes an independently verified candidate,
the FirstVerified invocation reports `SemanticLimitReached`, including when
the successful restart is the final configured slot. Earlier proof debt does
not replace the achieved stopping condition with `ProofNotEstablished`.

Since objective registry 3.3, the registry separates proven closed waits,
proof debt, and exact runtime counterexamples.
`HardProgressViolation` is nonzero only for `ProvenClosedWaitSet`;
`ProgressProofDebt` is nonzero only for `ProofNotEstablished`.
`RuntimeCounterexampleViolation` is nonzero only when every literal of a
persisted runtime no-good still holds. It is a hard violation and is never in
the temporary-violation policy. `ProgressCapacityShortfall` and
`ProgressRouteAnchorCount` refine the progress ordering without becoming
legality owners. Since Spatial and System config descriptors 15.5 and 8.4,
the configs select these dimensions before ordinary QoR. Final Spatial
publication independently rebuilds the Mapping closure and admits only
`ProvenNoClosedWaitSet`; an ordinary Mapping carrying proof debt remains
importable but unpublished without identity-bound retirement evidence.

`loom.mapping_constraints 1.3` is the provider's only persistent owner for a
promoted runtime-counterexample legality rule. The feedback object itself is
invocation-local. Promotion requires replay-verified Evidence, complete
certificate-derived anchors, and an independently verified invariant under
the exact Evaluation Request. A promoted clause records durable parent
SpatialMapping, Request, Evidence, execution, and certificate lineage and
contains an exact-parent Mapping identity literal. That literal is a
conservative complete-assignment blocker, not a minimal closed-SCC core. An
explicitly authored clause has no runtime lineage. Frozen indexes and
CandidateState cache literal truth but cannot become an alternative legality
or provenance owner.

Config projection and adoption fail closed for every unsupported combination.
There is no compatibility fallback, ignored field, focused-closure field,
route-guidance field, or Evaluation binding in the current PnR config bytes.

## Frozen Domains

Spatial freeze validates exact `D/T/F/C/K`, the selected physical timing
profile, and all finite owner domains before candidate allocation. It derives
canonical compute and memory choices, attachment alternatives, RegFIFO
alternatives, residual nets, routing topology, resource contracts, packed-row
fragments, tags, compiled handshake owner models and fragments, potential
Fabric-owned Temporal-switch contention relation incidence, progress
dependencies, objective inputs, and reverse indexes.
Freeze descriptor `loom.spatial_pnr.freeze.2.28` covers those observable
domains and the typed seed closure and Action outcomes below. In a partial
candidate, a recurrence edge with an unbound endpoint has pending timing.
The selected placement of a bound endpoint must have its required timing row.
Internal storage layout is not replay state.
The frozen-model cache key is a SHA-256 over the domain
`loom.spatial_pnr.frozen_model.key.v2.28`, whose minor follows the freeze
descriptor, plus the exact `D/T/F/C/K` identities, the ResolvedConfig view
descriptor and digest, the freeze descriptor, the importer identity
`loom.spatial_pnr.importers.2.1`, the native layout tag
`loom.spatial_pnr.native_layout.2.13`, the PnR index width, and the physical
timing profile digest. The native layout tag versions only the in-memory
storage layout: changing it invalidates cached frozen models without changing
any replay identity.

System freeze validates exact `D/F/R/H/C/K`, imports and independently verifies
every SpatialMapping in `H`, and derives thread, graph, service, attachment,
route, resource, timing, and candidate-progress domains. Search-domain 4.0 has
only `SystemHierarchicalGraphBindingDomain`; a graph choice is an ordinal into
its exact compatible SpatialMapping set.

Every domain is canonicalized by its complete typed key before a local dense
ordinal is assigned. Dense ordinals are removable hot indexes and cannot cross
an invocation boundary.

After a Spatial freeze without a whole-domain proof, the builtin's
pre-restart checks run in this order, and the first that fails decides the
outcome: exact-repair capability admission, then the Dataflow progress
basis. Routing capability is not among them: config adoption, under
[Input Admission](spec-pnr.md#input-admission), already rejects every
unsupported routing kernel.

## Deterministic Streams

The selected protocol is
`Sha256SeededXoshiro256StarStar_1_0`. A stream is derived from the master seed,
restart ordinal, and one typed purpose:

```text
InitializerDiversification = 0
Calibration = 1
ActionProposal = 2
Acceptance = 3
ExactRepair = 4
CorrectionSampling = 5
```

Purposes never share state. `nextBounded` uses rejection sampling, so modulo
bias and host integer width cannot change choice order. Stochastic acceptance
uses the checked-in `ExpNegativeQ64Table_1_0` protocol. Floating-point math,
standard-library distributions, and thread-local implicit seeds are forbidden.

## Semantic Work Units

The config owns these counted units:

```text
SeedAttempt
AssignmentAttemptPerSeed
EndpointExpansion
NegotiationIteration
ConsecutiveNoProgressIteration
NoProgressTrendTransition
CalibrationProposal
TemperatureLevel
ProposalPerLevelBase
ProposalPerMovableDecision
ExactRepairRegionDecision
ExactRepairSolverCall
CorrectionStep
```

These are the config-owned budget units. The public work catalog that PnR
Candidate Generators report is owned by
[Candidate Generators](spec-dse-feedback.md#candidate-generators). Some
budget units bound work without a public row. Internal accounted work, such
as local-transfer adoption probes and final closure attempts, is never
reported there.

In Spatial PnR, only the `LearnedCorrection` stage charges `CorrectionStep`,
only the `Annealing` stage charges the calibration, temperature-level, and
proposal units, and only relation initialization charges
`AssignmentAttemptPerSeed`. An unbinding
proposal uses `assignment_attempt_limit_per_seed` as its per-probe relation
solver cap. That search is charged to the enclosing calibration or proposal
unit, like other Action reconciliation work. Each restart slot of either arm
plans and consumes one `SeedAttempt`.
System PnR never charges `CorrectionStep`. A unit that is not charged reports
zero planned and zero consumed.

Work is charged in canonical discovery order before execution. Cache hits,
deduplication, failed publication, and parallel completion do not refund it.
Wall-clock timeout, memory reservation, external cancellation, and worker count
are execution controls rather than semantic work units. An interruption returns
an incomplete result and cannot substitute a larger semantic budget. Exact
repair observes the invocation stop between two bounded solver calls as well
as between assignments, so one long canonical extraction cannot outlive the
deadline; the interrupted call reports the solver work it consumed and decides
nothing.

For Spatial PnR, `planned` counts only logical slots that the semantic owner has
actually admitted for immediate execution. It is never copied from a policy
limit or reconstructed from an after-the-fact consumed count. The owner
increments `consumed` after that atomic slot has executed. Initializer choice
attempts, A* endpoint expansions, negotiation iterations, proposal-domain
slots, and CP-SAT calls are charged at their respective execution sites. An
exact-repair region decision is charged once when it first enters the canonical
closed repair model; certificate-driven region growth charges only newly added
decisions. Final closure attempts retain the same internal planned/consumed
boundary but do not create a second public DSE work-unit catalog.

An error or cancellation before an admitted slot's owner boundary completes
preserves the live `planned > consumed` suffix in the typed outcome. A typed
negative outcome produced after that boundary completes consumes the slot. A
normal `ExhaustConfiguredWork` return consumes every configured restart and
every admitted nested slot, so every public work-summary row has
`planned == consumed`. `FirstVerifiedCandidate` selects an explicitly
incomplete canonical result prefix. Every actually executed speculative slot
also retains its complete planned and consumed work; result selection cannot
refund work. Slots never admitted by an atomic owner remain configuration
capacity rather than being fabricated as planned work.

System invocation statistics are emitted once from the checked terminal
`SystemPnrGenerationOutcome`, including model-freeze failures before search
admission. The row carries the outcome's accounting and, for proven
infeasibility, its typed proof kind. Frozen-context and frozen-problem proofs
therefore publish zero candidates and zero planned or consumed semantic work;
they still count as provider invocations in the aggregate DSE ledger.

The invocation-local `ExecutionControlView` combines the DSE journal's
graceful-stop state with its absolute dispatch deadline. Tech, Spatial, and
System providers query it only between atomic owner work units. Their typed
interruption snapshot contains the owner stage, the exact consumed frontier,
the best selected rank when one is defined, a per-violation closure residual
when it can be reconstructed, retained finalized references, active wall time,
process CPU-time delta, allocator observation, and process peak resident memory
when the host provides them. Process values can include concurrent work and
are not invocation-local attribution. Unavailable rank or residual dimensions
remain absent; they are never replaced with zero. Mapping debug output
serializes this snapshot as one nested payload, and is disabled without
constructing that payload.

## Spatial Restart Sequence

The Spatial provider allocates exactly `seed_attempt_count` isolated restart
slots. Slots may execute in parallel, but their results are reduced by original
restart ordinal. Under `ExhaustConfiguredWork`, an uncapped completed candidate passes
independent Mapping finalization and progress admission on its existing
worker before waiting for
unfinished peers. A publication cap admits only the first canonical candidate
restarts once all earlier slot outcomes are known. A finalized restart retains
its Artifact reference and compact objective/violation summary and releases its
mutable candidate; unfinished state remains available to diagnostics and
hardware feedback. An interruption retains every already admitted finalized
reference while preserving the configured work that has not completed.

Both completion goals bound parallel restart workers by the configured
candidate-worker request, restart count, active RouteGraph unit count, the
admitted CPU claim, and the admitted memory reservation. A missing or zero
resource dimension is unconstrained. The active RouteGraph unit count is the
saturated sum of active endpoints, traversals, and routing arcs, with one as
the minimum serial execution capacity. When a memory reservation is present,
canonical restart zero supplies a deterministic retained-scratch estimate for
the active problem; that already-required result is retained and is not
generated again. The shared frozen-problem projection is charged once.
Spatial annealing reserves one calibration delta per configured proposal.
Each delta is 16 bytes. The annealing scratch owner caps this reservation
at 16 MiB per worker, allowing up to 1,048,576 proposals inclusive. It returns
a typed `Annealing` owner failure above that ceiling when entering calibration.
It selects the calibration quantile in the reserved sample
storage. Worker admission includes the configured reservation for any
admissible calibration count, even if restart zero did not reach calibration.
Failure to reserve the calibration sample storage reports resource exhaustion
with the `Annealing` owner. Other allocation failures in annealing terminate
the process.
Root-complete exhaustive ranking may transfer its already constructed
ordinal-zero seed to this same owner. It must use the exact placement,
router, streams, and budgets of the selected formal Annealing restart zero;
the handoff is consumed once and its
initializer and routing work is charged once. The formal owner still performs
the normal candidate verification. A failed transferred seed retains its typed
failure and is classified by the formal restart owner without a cold retry.
Root active-problem diagnostics report both prepared and consumed handoff
counts so this transfer remains independently auditable.
`FirstVerifiedCandidate` executes bounded waves through this same worker
allocation and invocation pool. A wave contains at most the admitted worker
count; the owner joins it before admitting another wave. Isolated search may
finish out of order, but Mapping finalization, progress admission, and result
publication run only in the canonical ordinal reducer. The least ordinal whose
Mapping is published after successful progress admission closes the result
prefix after every earlier slot is terminal; a finalized Artifact that fails
progress admission does not, because candidate disposition without
established progress is not a verified result. A sound whole-domain proof
also closes the prefix. The
memory-calibration restart uses this same reducer and is never executed twice.
A positive memory grant can therefore spend its deadline in restart zero before
any parallel wave is admissible; the reservation is not relaxed to bypass that
limit.

After prefix closure, no later wave is admitted. Already started later slots
observe a composed execution query at their existing atomic boundaries; it
preserves the invocation deadline and remaining time and additionally stops
ordinals outside the selected prefix. Every submitted task is joined. Result
classification and interruption residual selection use the canonical result
prefix, while work accounting and original typed restart diagnostics include
all executed slots. Diagnostics identify whether each restart contributes to
the result. A suffix cancellation or Internal diagnostic cannot replace the
prefix result; neither is erased or rewritten as infeasibility. Accounting
failure remains globally fatal. A global infeasibility claim contradicted by
any candidate restart remains globally Internal, including speculative work.
The original invocation stop and deadline still produce a typed interruption.

A plan publication bound remains independent of exhaustive restart execution
and cannot reduce, serialize, or reclassify its configured work. The existing
publication admission count is unchanged: the cap counts canonical slots
admitted to finalization, before progress admission and reference
deduplication, so a slot that then fails progress admission still uses its
place. The same count applies in replay. Worker allocation and host-process
observations cannot change restart streams or candidate identity; scheduling
and speculative cancellation affect actual work, which is recorded in full.

Each Annealing slot executes the following stages.

```text
selected initial placement
  -> coupled initial route closure
  -> selected annealing algorithm
  -> incumbent handoff (best feasible, else best fully routed, else terminal)
  -> bounded repair/global-closure loop
  -> route lengthening
  -> candidate invariant verification
```

A failed slot is not refilled. A proven-infeasible freeze or relation proof may
terminate the invocation only when its proof covers the complete admitted
domain. Other slot failures are retained as typed incomplete results while
independent slots continue.

### Simulated Annealing

A Spatial Annealing slot selects initial placement, a realization-binding
neighborhood, and routing independently. The baseline selects Greedy,
Movement-based with no distance limit, and PathFinder. Calibration and search
use the same selected neighborhood and router.

#### Initial Placement

##### Relation Initialization

All three modes use the same hard relation solver and assignment-attempt
budget. The solver chooses the minimum current domain first, breaking ties
by canonical typed key. Placement preferences order choices within each
domain.

Spatial Annealing uses the [carried start](spec-pnr.md#in-process-invocation-controls)
when supplied. Relation initialization starts from the admitted partial
candidate and binds only its unbound remainder under the same frozen
relation. If relation initialization fails with the carried bindings held,
the slot records the carry as a rejected preference and starts cold under
the same invocation constraints and remaining work cap. An execution stop
follows the ordinary interruption rules. The ordinary route closure and
annealing then run on the completed initialization. The carried bindings are
preferences and annealing can change them within the hard domain.

1. **Greedy** uses the existing relation initialization. Restart ordinal zero uses
   canonical value order. Later restart ordinals use a without-replacement
   permutation from the restart's initializer stream. The existing soft
   preference passes apply.
2. **Force-directed** ranks compute and memory bindings by attraction
   along logical source-to-sink connections and repulsion from other
   realizations provisionally at the destination occurrence. Start with each
   realization's first binding in canonical value order on restart ordinal zero
   and in seeded permutation order on later restart ordinals. Run exactly
   `force_iterations` synchronous rounds. Each round ranks each
   realization's choices by the number of disconnected incident connections,
   then by the sum of finite incident hop distances plus the number of
   other realizations at the destination. Compute all scores against the
   previous round's provisional bindings, using the placement distance
   defined below, and break ties by canonical binding key. The first choice
   in each ranking supplies the next provisional binding. The hard
   relation solver uses the last round's ranked choices as its preferences.
3. **Random** permutes each canonical compute and memory choice list
   without replacement through the initializer stream, including on
   restart ordinal zero. Each restart generates permutations in canonical
   realization order and uses them throughout its bounded solve.

For force-directed later restart ordinals and every random restart, visit realizations
in canonical typed-key order. Permute each canonical choice list by reverse
Fisher-Yates: for indices `i = n - 1` down through one, swap entries `i`
and `nextBounded(i + 1)` using the initializer stream. Empty and singleton
lists consume no draws. This rule does not change the baseline Greedy stream.

Force-directed and random disable compute and memory value-order preferences
(topology, locality, and Temporal scheduling). Attachment port spread and RegFIFO
reuse still apply as specified below; local-transfer FU refinement is skipped. Each
force-directed round charges one `AssignmentAttemptPerSeed` before executing,
from the same per-seed budget as the hard solve; exhaustion ends initialization
incomplete. This unit is a deterministic semantic-work charge, not an
estimate of equal runtime per round and solver assignment. If force_iterations
exhausts the per-seed assignment budget, no hard solve can begin and the
restart is incomplete; resolution accepts this bounded but unproductive
configuration. Observe ExecutionControlView stops between rounds and between
solver attempts. Attraction counts one connection per logical sink obligation
whose source and sink belong to distinct compute or memory realizations; graph
boundary and attachment-only endpoints contribute no attraction. Multiplicity
is preserved. Initial permutations precede the solve and are not regenerated
by it.

Both force-directed score components have unsigned 64-bit range
`0..2^64-1`: the disconnected-obligation count and the finite-distance sum
plus destination occupancy. Check every addition against that fixed range,
regardless of the host accumulator width. Overflow reports typed InternalError and
terminates the slot without a candidate. Rounds use checked integer scores and begin
with nonempty admitted domains. Provisional choices may share resources.
The relation solver determines which complete assignment satisfies the hard
relations. Force-directed and random use one hard solve containing compute,
memory, and attachment decisions. The hard solver uses the full ranked or
permuted compute/memory lists restricted to the current domain, not merely
a preferred first choice. It visits attachments after compute and memory;
an attachment contradiction may backtrack into those earlier decisions.
At restart ordinal zero, attachment choices use canonical order. At later
restart ordinals, on each attachment solver visit, construct its choice order
lazily from the current canonical active domain: only when the solver needs
the next value, draw `nextBounded(remaining_count)` and remove that drawn
entry with order preserved, including a draw for a requested final singleton.
When the visit ends through success or backtracking, consume no draws for
unrequested remaining entries. These draws use the
initializer stream after the placement permutations.

After a complete hard assignment, fix its compute and memory choices for all
later initializer stages; no local-transfer FU refinement (substituting a
different FU on the same PE and context to enable local transfer) may move them.
The attachment-preference pass favors spreading compatible attachments
across ports and reusing compatible existing RegFIFO selections; these are
soft value-order preferences that cannot remove hard-admitted values.
Run Greedy's port-spread and RegFIFO-reuse attachment-preference re-solve with
those choices fixed, retaining the hard assignment as the fallback. Its
restart-zero tie preference is canonical; on later restart ordinals it uses
the attachment choice in that hard assignment. WorkLimit in this optional
preference re-solve adopts the hard assignment; WorkLimit in the initial
hard solve ends initialization incomplete. Neither path resets the shared
assignment-attempt budget. Then run the existing dependent memory plan,
dispatch, and exposure initialization with its Greedy restart-ordinal rule
and the remaining initializer stream, without moving the fixed placements.

The hard root model contains:

* compute resident-context disjointness;
* Spatial PE input disjointness across distinct logical nets;
* Spatial Memory operation-port disjointness;
* Temporal Memory occurrence-global weighted row capacity;
* Temporal Memory external-ingress uniqueness;
* attachment-progress compatibility;
* RegFIFO and external disposition compatibility; and
* caller-authored domain, equality, and disjoint clauses.

Topology, locality, Temporal scheduling, port spread, and RegFIFO reuse are
soft value-order preferences only. They do not delete a hard-domain value. The
root solver first closes compute and memory choices, then attachment choices,
while preserving a legal external route fallback for every optional local
transfer.

#### Annealing Algorithm

The option selects the realization-binding neighborhood used by the
existing weighted Action proposal. The transport-routing and resource-
allocation classes retain their existing proposal rules.

1. **Movement-based** proposes one realization binding at a time using
   the existing Action domain and sampling order. A configured
   `maximum_distance` filters candidate destinations before sampling.
2. **Swap-based** includes the movement proposals and exchanges of two
   distinct occupied bindings. With `allow_3_swap`, it also includes both
   directed rotations of three distinct occupied bindings. Each
   participant must admit its proposed destination and the complete
   exchange must satisfy the applicable hard relations. Compare the
   resulting binding capacity claims jointly so each participant's old
   claim is released in the same transaction. After selecting the
   realization-binding class, draw uniformly from the enabled arities
   in order (move, two-way exchange, optional three-way rotation), using
   the enclosing Calibration or ActionProposal stream. For an
   exchange, draw the first participant from the canonically ordered bound
   eligible participants. Draw each next participant from that same order
   with earlier participants and choices outside the distance bound
   removed. Each participant in draw order takes the next participant's
   binding, and the last takes the first participant's binding. Filter the
   final draw by the distance bound on the closing leg too. If a draw has
   an empty domain, or the resulting exchange fails joint binding checks,
   the proposal yields no candidate. This samples both rotation directions
   with one bounded sequence of draws per proposal.
3. **Unbinding-based** draws a count uniformly from one through the
   temperature-dependent cap below. Sample that many distinct, currently
   bound and movable realization bindings without replacement from their
   canonical order. Temporarily release those bindings and solve for new
   choices jointly, with the other realization bindings fixed. Reconcile
   dependent attachments and allocations with the existing Action closure.
   A failed or exhausted rebind, or a result identical to the current
   state, yields no candidate. A successful complete rebind is one
   proposal.

For swap and unbinding selection, an eligible participant is a currently
bound realization with at least one different statically admitted choice,
before pruning choices blocked by other current bindings. For movement,
rebuild anchors after distance filtering and drop empty anchors before drawing.
For swap and unbinding, `ProposalPerMovableDecision` counts these eligible
realization participants; for movement its realization contribution counts
the filtered move anchors. Only the realization contribution changes. Keep
the existing transport and allocation movable-decision counts unchanged,
including counting each external net once despite extra sink witness anchors.
Evaluate these counts at each temperature-level start against the current
state. Calibration uses its fixed calibration_proposal_count instead of a
movable-decision count. Apply the existing positive-weight gate to each class
before summing: a
zero-weight class contributes zero movable decisions and never enters the
weighted draw. The realization
class participates in the weighted draw whenever this participant set is
nonempty, even if there are no legal single moves. A selected empty move
arity yields no candidate. The following donor, same-kind, admission, and
closing-leg filters apply only to exchanges and rotations. A donor binding denotes its physical FU or memory
occurrence and resident context selection; translate that destination into
the recipient's own admitted choice. If multiple admitted choices match
that occurrence and context selection, choose the first in canonical value
order, including owner-local refinement keys in that order. Restrict each next-participant domain to the same realization kind and to
participants whose current binding, translated, is admitted by the previous participant;
apply admission and distance checks to the closing leg on the final draw.
For unbinding, each draw removes only previously selected participants;
compute and memory realizations may be released together, without donor,
same-kind, distance, or closing-leg filtering.
Sample participants with sequential `nextBounded(remaining_count)` draws and
order-preserving removal from the canonical list. An empty participant set
excludes the class before the weighted draw and consumes no participant draws.

Composite proposals are ActionBatches applied through the same batch probe
contract as LearnedCorrection exchange resolution, sorted by canonical anchor
key. Their inactive-action key is the ordered sequence of typed anchor and
recipient-local destination keys. A batch is an identity exactly when every
final choice equals its current choice. Use the existing probe outcome classification for the entire batch. The
inactive cache starts empty at search start, records transition failures and
semantic no-ops, and is cleared after every accepted action. Apply that
lifetime to batch keys too; failed or
identity batches consume the enclosing proposal slot without an Acceptance draw. Unbinding probes are neither looked up in nor recorded to the inactive cache,
including failed or exhausted
rebinds without final choices. No partial action is published or cached as an
accepted batch.

Unbinding uses minimum-current-domain variable order with canonical typed-key
ties and canonical value order with the current choice moved last in each
released domain, without soft preference passes or additional
random draws. The joint solve has only released realization decisions as variables.
All other decisions, including PortAttachment decisions, stay at their current
values. Evaluate exactly the caller-constraint and root-closed relations used
by the existing single-move legality check. After the solve, the existing
Action closure reconciles dependent attachments and allocations. Return the first hard-valid complete assignment; if it is the
original joint assignment, the probe terminates with no candidate. Do not
continue searching for a different completion. Use the existing relation
solver's assignment-attempt counting and the per-probe cap stated above.
Observe ExecutionControlView stops between solver attempts.

Placement vertices are typed occurrence keys: compute bindings project to
`parentPe`, memory bindings to their memory occurrence. Traversal endpoints
owned by FUs project to their parent PE; other endpoints project to their
owning occurrence. Include isolated placement vertices. Thus two FUs in one
PE have distance zero, regardless of their contexts. Force-directed repulsion
uses these same projected vertices.

Placement distance is the shortest hop count between Fabric occurrences in
the undirected graph derived lazily by annealing 2.1 from the unchanged frozen
problem, obtained by projecting all frozen physical traversal arcs before
net-specific payload compatibility filtering
to their endpoint occurrences. An inter-occurrence arc contributes one
hop, and bindings in the same occurrence have distance zero. A finite
`maximum_distance` excludes disconnected pairs and applies to every
participant's old-to-new leg of a move, exchange, or rotation. An absent
limit permits the full neighborhood. An empty realization neighborhood
uses the existing empty-class proposal rule, without broadening the search.
The distance bound is local to the proposal domain.

For Unbinding-based, let `T` be the current temperature, `T_start` the
first temperature used by the schedule, `T_min` its minimum, and `M`
the configured `max_unbindings`. When `T_start > T_min`, use the cap:

```text
1 + floor((M - 1) * (T - T_min) / (T_start - T_min))
```

Evaluate temperatures in the schedule's integer temperature representation.
Use checked wide integer arithmetic. The cap starts at `M` and reaches
one at `T_min`. A schedule that starts at `T_min` uses one. Calibration
uses `M` before the start temperature is known. In both stages, clamp
the cap to the current number of eligible bindings before drawing the
count. An empty eligible set consumes no realization choice draws. The
count and sample use the enclosing stage's Calibration or ActionProposal
stream. Proposal count, cooling, and acceptance otherwise use the
standard annealing schedule.

For swaps and unbinding, sample participants through the stage's
`nextBounded` draws with canonical typed-key source lists. The transaction
applies final choices in canonical typed-key order. A proposal that yields
no candidate still consumes its enclosing proposal slot.

##### Coupled Actions And Incumbents

Annealing interleaves realization binding, transport routing, and resource
allocation Actions with weights from config. An Action and every incident
route, capacity, tag, packed-row, timing, and progress update commit in one
transaction. For swaps and unbinding proposals, the executor applies the
complete binding change before route closure or scoring. Rejection restores
the exact prior state.

The search records the best feasible candidate by the selected weighted
levels, where only a strict improvement replaces it, independently of the
current annealing state. Under `ExhaustConfiguredWork` it continues the
configured quality work after first reaching zero violations. Under
`FirstVerifiedCandidate` it hands off immediately when the seed already has
every violation at zero, before calibration, and when an accepted proposal
first reaches zero violations, mid-level included. It also
retains the best fully routed state by the selected weighted levels, where
only a strict improvement replaces it, so ties keep the first. At restart
end, annealing hands off the first of these that exists: the best feasible
incumbent, then the best fully routed state, then the terminal current
state.

Under `FirstVerifiedCandidate` with exact repair enabled, annealing also has
a **repair-ready handoff**. After each completed temperature level, when
every Mapping violation except `CapacityOveruse` is zero, annealing stops and
hands off its current state, and the restart tail starts with the ordinary
exact-repair dispatch before global closure: atomic capacity repair when
atomic overuse is present, and transport repair otherwise. Every other completion uses the handoff
above. Whatever the handoff, publication requires the tail's successful
final closure and verification.

#### Routing Options

The Annealing slot uses its selected router for coupled seed closure,
annealing route searches, post-handoff local-transfer adoption probes and
their incident-net reroutes, and ordinary final global routing closure.
Specialized exact repair and route lengthening retain their documented
search rules. Both routers apply the zero-search global closure fast path described below,
including after exact repair. Both routers use the same frozen topology, route constraints,
multicast RouteTree representation, and independent Mapping verification.

1. **PathFinder** runs the existing negotiated router described below.
2. **Sequential capacity-constrained routing** runs one ordered sweep of the
   requested logical nets. Seed closure requests every routable logical net;
   an Action or local-transfer adoption probe uses its existing incident-net
   reroute set. Global closure, after the zero-search fast path fails,
   requests every routable net in the whole active Spatial problem. Release the old trees
   being rebuilt and account
   for the route claims that remain selected. Process nets in canonical typed-key order. Within each net reuse
   PathFinder's attachment-frontier, progress-ready multi-target RouteTree
   construction and Endpoint A* with its non-congestion costs and canonical
   ties. Non-congestion cost is the route cost owner's lower-bound arc cost plus the
   ordinary physical timing and slack costs; exclude congestion prices and
   tag-pressure cost terms. Newly required packed Temporal switch rows add
   no price and are not checked by the A* capacity filter. That filter covers
   only frozen traversal and resource-state claims. Packed-row counting uses
   the existing row projection at transaction close; packed-row overflow,
   tag-resident capacity, and tag compatibility use the scoped close checks
   below.
   Thus a selected shortest path that overflows packed rows fails at close,
   even if a longer path could have avoided that newly introduced overflow. Durable-boundary
   progress compatibility remains a hard extension/target eligibility rule,
   with no additional price. Capacity is the additional eligibility filter.
   SingleSink (rebuild one sink path) and RootedSubtree (rebuild one rooted
   subtree) transport-routing Actions release only the rebuilt portion and
   retain and account for the rest of that tree. Split t2s outputs
   are hard conflicts with no deferral. Observe ExecutionControlView stops
   between nets, never inside Endpoint A*. An interrupted sweep rolls back
   while retaining all work already consumed by completed searches.
   During A*, reject each extension whose incremental claims exceed residual
   capacity when the increment is positive (zero increment is allowed even
   on a dimension already over capacity), including claims accumulated on
   that tentative branch, using
   the shared capacity accounting. Keep searching other admissible paths;
   a blocked cheapest path alone is not failure. Labels with different
   accumulated capacity claims or claim-deduplication state remain distinct;
   cost/arrival dominance applies only within identical claim states (and
   the existing compatibility conditions). Extend canonical label ties by
   the lexicographic ordered typed resource/claim-key and count sequence,
   then the canonical traversal-key path sequence. Charge EndpointExpansion
   for each expanded label, including distinct labels at the same endpoint.
   Exhaustion of this filtered
   search reports `NonClosure` if any extension was rejected by residual
   capacity. Only a search with no such rejection may report `Unreachable`,
   subject to all fixed-constraint evidence conditions below. Include claims from
   retained trees, earlier nets, and earlier branches of the current tree
   with the existing deduplication rules. Reserve each completed tree
   before searching the next net. At transaction close use the existing
   move-close projections, checks, and outcome classifier unchanged; timing
   contributes to the objective, not a new failure condition. Additionally,
   regardless of temporary admission, reject if the sweep increases
   tag-resident resource overuse or packed-row overflow in any affected
   domain involving a swept net, measured by the existing resource and row
   projections, or
   introduces a tag conflict, unassigned tag,
   route-relation violation, or handshake cycle involving
   a swept net. Compare overuse separately per affected domain against its
   pre-sweep value; a decrease elsewhere cannot offset an increase. Compare
   the other facts to the pre-sweep state; unrelated or
   unchanged pre-existing violations do not independently reject the sweep.
   A capacity-filtered failure or failure of these close checks rolls back
   the entire sweep and reports
   `NonClosure`, subject to the existing typed interruption, work-limit,
   and internal-error handling. `Unreachable` requires the same
   fixed-constraint evidence described below and no rejected residual-capacity
   extension. Even under temporary admission, a failed sweep rolls back in
   full; it may leave the seed unrouted, which is an incomplete candidate,
   never a proof of infeasibility. Charge EndpointExpansion
   for endpoint search and zero NegotiationIteration units.

##### PathFinder Routing

PathFinder negotiates congestion using complete multicast RouteTrees.
Endpoint A* expands the frozen payload-compatible topology and accumulates:

* selected traversal claim;
* present and historical congestion;
* exact incremental resource overuse;
* newly required packed Temporal switch rows;
* tag conflict and resident-row pressure;
* durable-boundary progress compatibility;
* normalized or target physical traversal delay; and
* logical-net structural criticality and negative slack.

The selected physical timing profile, not coordinates alone, owns traversal
delay. Registered destinations terminate the current combinational arrival.
Equal-cost ties use canonical endpoint and traversal keys. A route failure
rolls back every route-derived cut and cache whose proof is not valid outside
that transaction.

Split `t2s` outputs are routing conflicts rather than prices. Every route
search, in PathFinder, exact repair, local transfer, lengthening, and learned
correction alike, excludes a boundary output that the shared Mapping stream
rule rejects against another net's current RouteTree, and every move close
applies the same rule.

The net router is the one owner that classifies a route that finds no path,
so PathFinder and its handshake trials, exact-repair probes, Action routing,
ready-sink routing, lengthening, and correction start all see the same
classification. It does not try to tell which part of a search caused the
failure. Instead, each route records cheap evidence about its failed endpoint
query. The route keeps the ordinary `Unreachable` failure, which exact repair
and Action probes treat as proof that the binding assignment is intrinsically
invalid, only when all of the following hold:

* the endpoint search found no eligible path without dropping one whose
  cost left the finite route-cost range, as described below;
* the query started from the net's empty RouteTree, not from a partial
  multicast tree whose earlier branches the same route chose greedily;
* no route relation, such as `Equal` or `Disjoint`, and no boundary stream
  selection that is evaluated against another net's current RouteTree
  removed a traversal that the Fabric and the net's own domains admit;
* no target required a buffered traversal only for external-sink progress
  prerequisites whose sinks have no route yet, which the progress verifier
  does not check in the current state, for example while a prerequisite
  sink's consumer is unbound in a partial correction state;
* no residual-capacity filter rejected an extension;
* the route carries no temporary traversal omission; and
* no boundary stream deferral of the current sweep retried or deferred the
  net.

Every other route that finds no path returns typed `NonClosure`. The
constraints that remain under a proof are fixed for the assignment: the
frozen payload-compatible Fabric topology and active routing domain, the
net's own traversal and resource-state domains, the selected terminal
attachments, the progress rules that the verifier applies in the current
state, the buffered-ingress rules, and the caller's route cut. Another net's route is never fixed under this rule, even when that net
lies outside the exact-repair region and its route belongs to the region's
fixed boundary. Treating it as changeable is only conservative: the route
reports `NonClosure` and exact repair records the assignment as unknown, so
the rule never turns a feasible assignment into an infeasibility proof. The
price is that a failure caused only by a fixed peer, by a partial tree whose
sinks have no other tree, by a buffered requirement that every completion
shares, or by retained omissions leaves the assignment unknown rather than
excluded.

When a PathFinder net's route returns `NonClosure` while the current
selections of other sweep members exclude an active split output for it, it
defers those members once in that iteration: it routes first and they
reroute around it. An `Unreachable` route holds under fixed constraints,
which no deferral changes, so it never triggers one. The trigger is a
potential blocker, not a proof that the excluded output lies in the net's
reachable topology or outside its route cut, so the deferral is a bounded
heuristic: one that does not help costs only the retry and a whole-net
reroute of each deferred member. The retry and each deferred member reroute
as whole nets, because a multicast retry may hold a RouteTree that reaches
only part of its sinks. Each net retries and is deferred at most once per
iteration. Until the retried net or a deferred member finishes, its failed
route returns `NonClosure` by the rule above.

`NonClosure` here means exactly what it means for any other bounded route
search: the failure follows choices that bounded negotiation or a greedy
multicast search made, so it does not prove the binding assignment
infeasible. Search, correction, and final closure report it as a work
limit, and a profile that admits unrouted obligations retains the
obligation. Transport exact repair receives the typed `NonClosure` directly,
not a work limit, and records the assignment as unknown before it excludes
the assignment, so enumeration never ends in
`RegionInfeasibleUnderFixedBoundary` on that failure alone.

A route relation compares whole selected sets, so every move close checks it
again after the transaction's routes are selected. Narrowing a route by an
`Equal` peer admits a subset of the peer's selection, so both searches can
succeed while the close rejects the unequal sets, and a retained
`UnroutedObligation` compares as an empty selection. An assigned tag-set
relation can also reject provisional routes during tag projection. Other
routes may satisfy either relation, so seed closure and transport exact repair
receive these violations as typed `NonClosure`, and search, correction, and
final closure report them as a work limit. Seed closure rolls back the routing
move. A policy that admits unrouted obligations may retain the verified
initializer candidate after the rollback. A local-transfer adoption probe
reroutes only the nets its adoption touches and rejects an explicit
register-FIFO selection that violates a route relation.

The Action classifier reports a violated tag-set relation as
`IntrinsicInvalid` only when the batch leaves every RouteTree untouched and
performs no automatic tag assignment or recoloring on any segment. Under
those conditions, every operand value is either explicitly selected by the
batch or retained unchanged. Any reroute, route rebuild, or binding change
that changes a RouteTree makes the violation `NonClosure`, even if the
batch pins every tag segment on the selected route. Automatic tag assignment
also makes it `NonClosure`, even if the rebuilt values match their prior
values. The Action boundary exposes `NonClosure` as `WorkLimit` outside
transport exact repair, which receives the typed `NonClosure` and records the
assignment as unknown.

A selected combinational handshake cycle detected at Action move close uses
the same batch-level rule. Touching any RouteTree or automatically rebuilding
any tag segment makes the cycle `NonClosure`. With every RouteTree untouched
and no automatic tag rebuild, the cycle is `IntrinsicInvalid`.

A cycle selected during an Action's PathFinder negotiation is a `WorkLimit`
in Search and FinalClosure. Exact repair receives the typed cycle failure and
its witness for route and tag repair.

A combinational handshake cycle selected during standalone seed routing is
typed `NonClosure`. Seed closure rolls back the selected routes and retains
the verified initializer when policy admits unrouted obligations. Otherwise,
the restart reports a semantic limit.

Every present, resident, and tag-encoding history channel accumulates the same
Q-scaled normalized overuse, so one tag conflict prices one full normalized
unit exactly like one unit of route overuse. Route costs are finite Q-scaled
values with one largest finite value. The multiplicative price schedule is
unbounded in principle. A route sums one price per selected arc and a
multicast net sums one such route per sink, so the schedule is capped with a
declared summation headroom rather than at the largest finite value. The
largest finite cost is `2^64 - 2`, since `2^64 - 1` is the A* infinity
sentinel, and the negotiated price cap is that value shifted right by 20
bits, so any sum of up to `2^20` priced terms stays finite: a
negotiation advance whose staged price would exceed that cap freezes every
pressure at its current value instead of failing, and the frozen prices then
terminate the session through the ordinary no-progress accounting.

That accounting works on **rank-eligible** iterations, whose projection has
compatible route terminals and an acyclic selected handshake graph. A
consecutive no-progress counter resets when an eligible iteration strictly
improves the best eligible selected rank, and increments otherwise,
ineligible iterations included. A trend window holds the last
`no_progress_trend_window` transitions, each improved, regressed, or equal
against the previous eligible rank, or ineligible. Negotiation stops for no
progress when the counter reaches `no_progress_iteration_limit`, the window
is full, and its improved transitions are no more than its regressed plus
ineligible ones. Each successful exact regional conflict-closure expansion
clears the counter, the window, the best and previous eligible ranks, and
the best temporary capture; the iteration budget is not reset, and
installing a retained omission clears nothing. The first eligible iteration
after a clear counts as an improvement and adds no transition; an
ineligible iteration always adds one.

The closure requirement follows the execution context: Search admits a
policy-admitted temporary projection, exact repair requires exact regional
closure, and final closure requires full closure. Under the Search
requirement PathFinder captures the best eligible projection whose
violations the temporary policy admits, replacing it only on a strict
improvement of the selected rank, so ties keep the first. At the
no-progress stop or the iteration limit it restores that capture and
returns success without closure; without a capture, the typed failure
applies. Nothing is
committed until every staged price is admitted, so a frozen advance leaves the
current prices, pressures, and cost revisions unchanged. Endpoint A* drops a label whose accumulated
distance, priority, or timing penalty would exceed the largest finite value,
and the reverse lower-bound search that builds its heuristic drops such a
candidate distance in the same way. Such a path is strictly worse than every
representable route, so dropping it changes no selected route while a
representable route exists. It is still a path: the prices, not the eligible
topology, excluded it. A search that reaches no target after dropping one,
in the forward search or in its heuristic, including a cached or composed
heuristic row that dropped one when it was built, therefore returns the
typed `CostRangeExhausted` failure rather than `Unreachable`, and the net
router reports that route as `NonClosure`. Only a search that dropped
nothing and reaches no target is `Unreachable`. For composed heuristics,
classification and cost-range evidence are independent of singleton-cache
capacity. System routing, which shares the endpoint search, treats
`CostRangeExhausted` as a semantic work limit in Actions and initialization,
never as proof that no route exists;
System config descriptor `loom.system_pnr.config.8.7` covers that outcome.

The route cost owner validates the arc cost arrays it publishes at every
write, finite lower-bound and current costs with no current cost below its
lower bound, and certifies that validation through the input revisions the
endpoint router receives. The router scans a request's cost arrays itself only
when a revision is absent, stale, or uncertified, so the validation happens
once per write instead of once per query without weakening it.

A budget failure retains its typed termination reason and may carry the
current cycle as additional evidence; exact repair retains its existing
`Unknown` outcome for exhausted route work.

An exact regional probe closes the routing dependencies of its provisional
selection before rejecting the assignment. Capacity and tag conflicts add
their active contributors; a selected handshake cycle adds the routes that
activate its witnessed fragments. For switch contention, those routes include
the complete selected crosspoint component supplied by the Fabric owner,
including members whose own traversal fragments do not intersect the cycle.
Each expansion uses the existing logical-net bound and relation closure, then
retries within the same negotiation budget. Expanding on the final iteration
returns typed `NonClosure` and consumes that completed iteration once. These
routes define repair freedom, not a proof that each member independently
causes the cycle or that every route under the assignment is illegal.

A cyclic exact regional sweep with route-capacity overuse first checks the
fixed-terminal capacity certificate. Its mandatory-use proof follows the
canonical frozen reachability graph without traversal omissions; a certified
deficit rejects those fixed terminals before any handshake reroute trial.
Changing routes alone cannot repair that certificate.

After an exact regional sweep without such a certificate, the provider closes
the witnessed routing region before choosing a traversal to omit. Each trial reroutes all current
RouteTree users of that traversal together, in frozen traversal order. It
releases the whole group before routing any member and preserves each
caller-supplied route cut. Every trial restores the same baseline before the
next group is evaluated. Complete trials with compatible terminals are ranked
by the existing Mapping objective's selected rank; equal ranks retain the
earlier frozen traversal. Only the best trial's captured routes are installed,
without rerunning endpoint search, and its traversal is added to the
invocation-local omission set. A trial need not improve the baseline rank:
several exclusions may be required before a selected cycle disappears. Every
subsequent ordinary or trial route respects this set, so later trials cannot
restore an earlier route configuration. The full provisional oracle supplies
any remaining cycle for the next negotiation iteration; only ordinary
capacity, handshake, and Mapping closure permit success.

Each trial restores the group's routes through the open move's route
savepoint, which returns every RouteTree transaction and the progress journal
to their exact pre-trial state, then reconciles the route cost owner with the
restored trees and the loop-invariant baseline tag summary. Installing the
selected capture uses the existing projection owner and checks its selected
objective and Mapping facts. The caller and route costs consume the actual
reconstructed tag summary and cycle witness, rather than saved trial
projections of those details.
Each witnessed traversal group is tried at most once per iteration;
selection introduces no additional search budget or recursive trial domain. Retained cyclic
trials still consume the ordinary iteration and no-progress budgets. All
trials consume the existing endpoint-work bounds and observe execution stops
between net routes. An ordinary route that finds no path under retained
omissions returns typed `NonClosure` by the net router's classification
above, since these temporary search restrictions do not prove the binding
assignment infeasible.

A traversal's **replication group** is the frozen fan-out domain of its
Fabric owner: all switch traversals from one input of one switch occurrence
form one group, and all legs of one transfer pattern form one group; every
other traversal has none.

A sink is **progress-ready** when its external-sink progress prerequisites
are resolved, or when it has a local progress boundary. A progress-ready
sink whose endpoint is the net's source or already lies on the retained
RouteTree is attached by reusing that path when the active cut passes and
every progress prerequisite is satisfied, with no endpoint search. Every
other sink is reached by search: each Endpoint A* search runs from the
net's **attachment frontier** toward all progress-ready unresolved sinks
together, the sink it reaches first is grafted, and the loop repeats until
every sink is attached. A sink that a sink-specific cut names gets a search
of its own. Equal-cost targets are ordered by sink obligation ordinal, then
by endpoint key. With no
retained route, the frontier is the net's source endpoint. Otherwise it is
every active endpoint of the retained RouteTree whose path does not use the
traversal of an active caller-supplied route cut, one that applies to the
whole net or to the sink being routed, in canonical endpoint order. An
endpoint that already has a child qualifies only when its outgoing
traversal belongs to a replication group, so the branch can fan out there,
and Endpoint A* expands such an endpoint only along traversals in that same
replication group; an endpoint without retained children has no such
restriction. Omitted traversals need no frontier filter, because no
retained path contains one. The found path is grafted at the last retained
endpoint it passes through, and the completed source-to-sink path must
satisfy the active cut; otherwise the route fails.

Global routing closure first projects the current routes. When their
terminals are compatible, the selected handshake graph is acyclic, and no
unrouted obligation, route or tag-resident capacity overuse, unassigned tag,
or tag conflict remains in the active region, it keeps the routes and
returns closed after zero negotiation iterations, with no endpoint search.
The enclosing closure attempt is still charged, and the remaining violation
checks and verification still run.

The negotiated router observes the invocation-local `ExecutionControlView`
between its atomic work units only: before each negotiation iteration and
between the net routes of one iteration, never inside an endpoint A* search.
An observed stop is the typed `Interrupted` closure failure: the active move
rolls back its route overlay, a negotiation iteration that was planned but not
completed stays unconsumed, and the enclosing seed construction, annealing,
exact repair, or final closure owner reports the restart as interrupted at
that stage rather than as a work-limit or rejected transition. The stop
latency is therefore bounded by one net route, and an uninterrupted run
executes the identical proposal, route, and accounting sequence.

### Exact Repair Profiles

The Spatial provider uses the required in-process `CpSat_3_0` adapter from the
pinned OR-Tools v9.15 source commit
`551ad10d94835c99e5e1e684500d3db398c0e345`.

Every canonical solve runs with presolve probing disabled and under a fixed
deterministic-time budget of 2.0. The initial mutation-count proof orders its
objective and the Boolean terms that define it before canonical physical
choices; canonical mixed-radix extraction restores typed decision-key order
after fixing the proven objective. The budget is an instruction-count clock,
so the same model, priority order, and seed exhaust it identically on every
host. The canonical protocol distinguishes solver-call exhaustion,
CP-SAT `UNKNOWN`, and `FEASIBLE` without the required optimality proof. All
three leave repair incomplete and cannot prove infeasibility. The per-call
limit bounds one solver invocation independently of the remaining solver-call
budget. These solver constants are part of the versioned config descriptors
above; changing them is a formal search-order change.

There are two actual repair profiles:

1. **Transport closure** encodes compute and memory placement, exact terminal
   attachments, graph-boundary attachments, RegFIFO versus external
   disposition, affected routes and tags, relation closure, fixed outside
   claims, and retained fixed-terminal cut certificates.
2. **Atomic capacity** encodes compute binding and its complete hard relation
   closure. It does not encode memory binding decisions.

Before Candidate state is allocated, the provider rejects statically
recognizable frozen-domain capability mismatches. Every Spatial constraint
projection is classified exhaustively by its binding, route, tag, or memory
owner.
`CpSat_3_0` is rejected as unsupported when an atomic compute relation closure
can reach a non-compute decision, or when a selectable memory operation plan,
memory dispatch, or exposure provider can contribute atomic capacity overuse.
No search begins for such a domain, and no alternate repair algorithm is
selected implicitly.

A candidate-local witness that has no complete typed encoding returns
`UnsupportedEncoding`, including a route-progress dependency violation without
a finite-buffer owner witness. This runtime result remains incomplete and
cannot prove infeasibility. Region overflow returns `RegionTooLarge`;
solver-call exhaustion or any non-proof-bearing status returns the public
`UnknownBudgetExhausted` result. That coarse result does not assert that
`max_solver_calls` was consumed. The canonical protocol preserves the distinct
typed causes `SolverCallLimitReached`, `SolverUnknown`, and
`FeasibleWithoutOptimalityProof`. Summary diagnostics record the proof phase,
physical and logical solver-call counts, the last CP-SAT status, and observed
deterministic work and solver time. The enclosing transport repair also
records its cumulative physical and logical calls. Every repair runs against
the restart's remaining logical-call budget of
[Final Spatial Closure](#final-spatial-closure) and has no call limit of its
own.
Incomplete solves include the final response's branch, conflict, and
propagation counts and solution information. These retain the work reported
by the solver before termination, including whether it performed branching.

The CP-SAT record requires a positive `max_route_expansions`. Its canonical
encoding is a big-endian `uint64` after `max_solver_calls` in the enabled arm.
The disabled arm carries only its tag. The restart charges each forward or
reverse endpoint expansion, timing-label expansion, and endpoint expanded
by a fixed-terminal reachability walk. This covers the reverse heuristic,
capacity-conflict analysis, and CP-SAT cut encoding, including work
within projected handshake-cycle route trials. A cached reverse heuristic
charges the expansion count of its original walk. A composition charges the
sum of its singleton walks and retains their cost-range pruning evidence.
Cache warmth leaves the charge and failure classification deterministic. The budget spans probes,
expanded regions, and repair invocations. Ordinary per-search limits still
apply to forward expansions, and each probe has its own negotiation limit.
One solver assignment can start a full negotiation, and one negotiation
iteration can try several traversal omissions for a projected cycle.

A route search stops before executing an expansion beyond the budget. An
open probe rolls back and reports `RouteExpansionBudgetExhausted`. Searching
for a better assignment spends the full configured credit. A retained legal
fallback can be replayed once using separate credit bounded by its original
probe's recorded expansion count. The source probes of these replays spend
disjoint portions of the search budget, so total charged work including
replays is at most twice the ceiling. A retained fallback can publish after
ordinary final verification. Summary diagnostics report charged search
and replay expansions per restart and exact-repair invocation, as well as
exact-repair wall and calling-thread CPU times. Runtime CEGAR uses the
configured ceiling for each standalone exact repair.

The result vocabulary is:

```text
Repaired
RegionInfeasibleUnderFixedBoundary
UnknownBudgetExhausted
RouteExpansionBudgetExhausted
TimedOut             // execution control stopped repair
RoutingIncomplete    // bounded assignments exhausted after a routing
                     // attempt met a selected handshake cycle
ProofNotEstablished  // a runtime-counterexample repair whose clause is not
                     // live, or whose parent has unrelated atomic overuse
RegionTooLarge
UnsupportedEncoding
InternalError
```

Only `Repaired` mutates the candidate. A local infeasibility remains
`RegionInfeasibleUnderFixedBoundary`. It cannot become invocation-level
`ProvenInfeasible` unless the exact region is independently proven to be the
complete invocation domain.

Each repair invocation consumes one word from its exact-repair stream. The low
31 bits seed a one-worker CP-SAT run. Search is fixed, randomized search and
LNS are disabled, and presolve remains enabled. Each solver call uses the
versioned deterministic-time limit above; no solver wall-time limit replaces
Loom's solver-call budget. The mutation-count optimum and each canonical
mixed-radix optimum must be proven before extraction fixes values in typed
decision-key order. Blocks split before any signed-integer safety limit.
The initial optimum's complete feasible assignment seeds canonical solves as
a solution hint. Each proven block refreshes that hint after fixing its
prefix; a feasible but unproven block may refresh the hint when it is split.
Hints preserve an incumbent across solver restarts and never fix decisions or
replace the required optimality proofs. All retries retain the same per-call
deterministic-time bound and the restart's logical-call budget.

Transport repair first tests the current exact assignment. Failed route probes
add an invocation-local search no-good over the complete observed placement,
attachment, and local versus external disposition tuple. Only an intrinsic
rejection, such as an `Unreachable` route as
[PathFinder Routing](#pathfinder-routing) classifies it, makes that no-good
a proof. A probe whose route or tag relation returns `NonClosure`, or whose
routing exhausts its work, first records the assignment as unknown. Excluding
an unknown assignment makes an exhausted enumeration return
`UnknownBudgetExhausted`. This temporary exclusion is not a promoted
runtime-counterexample clause. A fixed-terminal certificate excludes only
assignments for which its separating capacity proof remains valid.
Certificate growth is monotonic inside one invocation and
cannot become persistent Mapping state. A successful probe that realizes its
assignment, removes the primary witness, and preserves atomic capacity is legal
when its affected region closes. If unrelated transport witnesses remain, the
probe must strictly improve the global selected objective rank without adding
hard progress violations or proof debt. Repair and global closure can then
compose independent regional improvements. A complete transport closure is
legal even when its selected objective rank does not improve. Objective
preference cannot turn that complete legal assignment into a hard no-good;
the cold global closure and verifier remain the publication gates.

### Route Lengthening

Route lengthening runs once per slot, after global closure succeeds, on a
candidate whose Mapping violations are all zero. It never runs on an
incomplete or infeasible candidate.

Lengthening exists to absorb early operands, so it visits only the sink
obligations of operand edges with a positive
`OperandArrivalMismatchCycles` term whose net has a selected external
RouteTree; an edge on a register-FIFO local transfer stays in the measure but
is not lengthened. It is one pass over them, in canonical
net order and then canonical sink order, computed once at pass start.

A sink's **private branch** is the traversals of its RouteTree path that no
other sink of the same net uses. For each visited sink with at least one
non-PointConnection traversal in its private branch, the alternative is
exactly one Endpoint A* search for that sink, under the ordinary PathFinder
costs and tie order. That search omits the private branch's non-PointConnection
traversals and keeps PointConnections eligible under the ordinary routing
rules. A private branch with no such traversal needs no alternative search.
The transaction removes the entire private branch, keeps
every other sink's path, and runs the search from the
[attachment frontier](#pathfinder-routing) of the retained tree, grafting
the found path as that rule defines. No other alternative is generated.

The alternative is committed, in one transaction with exact rollback, only
when the tentative candidate has every Mapping violation at zero, every `K`
clause that reads a projection the tentative route or its dependent
selections change still holds on the transaction overlay, and the
weighted-level values of its selected total ordering strictly improve; the
semantic key does not take part. The violation check is explicit,
because a custom ordering need not rank every violation first, so
lengthening can change only efficiency and timing measures, never validity.
A sink keeps its route when the search is unreachable or the alternative
violates a route or assigned tag-set relation.

Each search charges `EndpointExpansion` at its existing site, against the
existing limit. When that limit is reached, the pass stops and keeps the
alternatives already committed. That stop is not a slot failure, and the
candidate proceeds to invariant verification.

### Final Spatial Closure

The tail partitions every Mapping violation it observes into two classes:

* **Atomic capacity overuse:** overuse of compute instruction contexts and
  of selectable memory operation plans, memory dispatch, and memory exposure
  providers.
* **Transport violation:** every other violation: unrouted obligations, route
  and tag-resident capacity overuse, unassigned and conflicting tags, hard
  progress, progress proof debt, runtime counterexamples, and a selected
  handshake cycle.

An internal error or execution-control stop in repair or global closure is
handled first, as an internal failure or an interruption; the rules below
apply only to ordinary closure success and typed search failures.

Repair and global closure alternate until global closure succeeds with no
violation left or a typed incomplete result prevents continuation. The
restart-wide solver-call limit is checked only when another repair is
required, so a repair that succeeds on the last call still proceeds to
global closure when dispatch requires no further repair. Each round of the
loop takes the first rule that applies:

1. With atomic capacity overuse, or a pending transport-repair request, exact
   repair runs, atomic capacity repair for atomic overuse and transport
   repair otherwise. Any repair run consumes a pending transport-repair
   request. With repair disabled, atomic overuse ends the restart
   incomplete. `Repaired` makes global closure due and returns to dispatch,
   where remaining atomic overuse takes priority.
2. Otherwise global closure runs with the router selected for the slot.
   When it leaves a transport violation, or fails with one present, it
   requests transport repair. If that repair is requested but disabled, the
   restart ends incomplete. When it succeeds and neither class remains, the loop ends
   and candidate verification runs.
   When it fails with no transport violation present, the restart ends
   incomplete, reaching a semantic limit exactly for a work limit.

Solver calls are counted as **logical calls**: a canonical solve that a memo
satisfies debits the same logical call as a cold solve, and physical solver
calls are reported separately as diagnostics. `max_solver_calls`, semantic
work accounting, and the guard below all use logical calls. Every repair that
returns `Repaired` has spent at least one logical call against the
restart's limit; the transport current-assignment test is itself a
fixed-assignment CP-SAT call. A `Repaired` that spent no logical call is an
`InternalError`. The restart's `max_solver_calls` therefore bounds the
successful repairs, and the closure attempts by one more.

A repair-ready handoff enters the tail with a pending transport-repair
request. The tail starts at the first applicable rule, so an ordinary
handoff without atomic overuse starts with global closure, and a
repair-ready handoff starts with repair.

An incomplete restart **reaches a semantic limit**, for the reducer of
[Generation Outcomes And Candidate Completeness](spec-pnr.md#generation-outcomes-and-candidate-completeness),
when it ends by exhausting the restart's solver calls before a required
repair, by a repair result of `UnknownBudgetExhausted`, `RoutingIncomplete`,
`RegionTooLarge`, or `RouteExpansionBudgetExhausted`, by exhaustion of
route expansions before a required repair, or by a global-closure work limit,
including a work limit met with repair disabled. It reaches none when it ends with
`RegionInfeasibleUnderFixedBoundary`, `ProofNotEstablished`, or
`UnsupportedEncoding`, when atomic overuse or a violation left by a
successful global closure meets disabled repair, or when the final check
finds a residual violation or a failed progress admission. An
invariant-check or independent-verification disagreement with the candidate
is an `InternalError`, as
[Final Closure And Independent Verification](spec-pnr.md#final-closure-and-independent-verification)
states.
An execution-control stop during the tail, `TimedOut` included, reports the
restart as interrupted.

The final candidate must have all Mapping violations at zero. Candidate
invariants are checked before materialization. The cold SpatialMapping verifier
and exact `K` admission then run during finalization. Only the resulting
Artifact reference enters the canonical candidate set.

## System Restart Sequence

The System provider uses a [carried start](spec-pnr.md#in-process-invocation-controls)
through its admitted finalized migration seed. The migration initializer
starts with its retained decisions and binds the released remainder before
the ordinary route preparation and annealing.

The System provider allocates one isolated restart slot per configured fresh
seed attempt, plus one migration slot when a migration projection is present.
As in the Spatial sequence, slots may execute in parallel under
`ExhaustConfiguredWork`, but their results are reduced by original restart
ordinal: accounting accumulation, incomplete classification, candidate
publication, and interruption reporting all follow canonical attempt order, so
scheduling cannot change candidate identity, formal work accounting, or the
first-incomplete diagnostic. Draft materialization, SystemMapping
finalization, and publication run only in the ordinal reduction. The migration
slot executes before the fresh slots because its direct-publication trial and
its annealed candidate share one state. The direct-publication trial runs
the ordinary System global closure on its initialized candidate before
verification and finalization, as every migrated candidate must; only its
successful publication closes a `FirstVerifiedCandidate` prefix. `FirstVerifiedCandidate` remains a
serial bounded-prefix execution. Worker allocation is bounded by the
configured candidate-worker request and the fresh restart count and is
diagnostic only.

A System service leg can prove an assignment contradictory only when the
failed search depends on fixed constraints. A failure from a retained or
partially built tree is `NonClosure`. So is a failure under a temporary
traversal exclusion or working capacity filter, or a multicast first-sink
failure when the initial query omits atomic replication patterns. A capacity
rejection of a concrete candidate covers its current route and resource-use
selections, so the initializer leaves the binding assignment unknown. The
initializer reports a semantic limit for routing
non-closure and System routing Actions report a work limit. The replay and
provider behavior is covered by System config `loom.system_pnr.config.8.7`.

A rooted subtree repair excludes retained endpoints outside its repair
frontier from branch attachment. A single-sink repair that reaches an atomic
fork preserves all its outputs and rebuilds the sink branch from its retained
output. A replication conflict introduced by splicing a provisional path into
a selected tree is `NonClosure`.

Each restart slot executes:

```text
hierarchical binding and service initialization
  -> coupled route preparation
  -> transactional annealing
  -> restore best feasible incumbent when one exists
  -> one strict global System routing Action
  -> candidate invariant verification
  -> cold SystemMapping base verification
  -> exact K admission and finalization
```

Initialization and every Action project the selected graph SpatialMappings,
service contexts, terminal attachments, System routes, static route occupancy,
occurrence-qualified owners, grant requesters, activation triggers, causal
releases, and capacity claims into the shared System progress model. Candidate
progress and the cold verifier therefore evaluate the same wait-for graph.

A fixed-terminal System capacity certificate remains attached to its route
probe even when temporary-violation policy admits the probe's best route set.
Its reachability check starts from the complete frozen source endpoint domain.
A leg's minimum claim contributes to the proof only if removing traversals
that claim the cell makes an entire sink endpoint domain unreachable. The
certificate names its capacity cell and canonical service legs. The Action
executor mechanically projects those legs through their service contexts to
the affected graph decisions. If at least one affected decision has an
alternative, one coupled execution-binding reopen Action releases the complete
relation closure of all affected graph decisions and invokes the existing root
solver jointly. This avoids requiring an individually illegal intermediate
binding to become a candidate.

The reopen Action consumes the next ordinary annealing proposal slot and all
of its assignment and routing work is charged normally. It receives no hidden
repair slot. Pending reopen Actions are invocation-local and are invalidated by
an accepted candidate change; a certificate produced by that accepted probe is
then projected against the new candidate. No certificate, Action, or exclusion
enters a Mapping artifact or a persistent no-good set. If no ordinary slot
remains, strict final closure reports proof not established rather than an
internal failure.

System Actions use immutable delta transactions. A probe records the changed
thread and graph decisions, service legs, service targets and ResourceUses,
together with capacity, progress and intrinsic timing values before and after
the mutation. The current candidate is never modified: discarding a
calibration probe, rejecting an annealing proposal or receiving a typed Action
failure is rollback by dropping the proposed owner.

The removable candidate cache separates selected non-route demand from System
service-route demand. A transport transaction rebuilds only its selected
service routes and their route-progress obligations while retaining the exact
non-route projection. A resource transaction rebuilds its mutable
InstructionCore and service ResourceUse prefix while retaining imported
Spatial routes, graph progress and System service routes. Execution-binding
changes rebuild their complete dependency closure because they can alter every
component. Every accepted transaction is checked against a cold projection
from immutable selections before it replaces the working state. Final closure
and independent Mapping verification repeat the cold path; a cache or delta
record is never a legality owner.

A service-target Action preserves ResourceUse selections for every other
subject. Capacity overuse from automatically selecting the affected
subject's ResourceUse patterns reports `WorkLimit`. Capacity overuse from an
explicitly selected ResourceUse pattern reports `IntrinsicInvalid` for that
concrete choice.

System exact repair is disabled. A final global Action that reaches a semantic
work limit yields an incomplete restart that **reaches a semantic limit**,
for the reducer of
[Generation Outcomes And Candidate Completeness](spec-pnr.md#generation-outcomes-and-candidate-completeness).
Residual capacity overuse, unresolved progress, and a reopen with no
remaining slot reach none. Residual capacity overuse or
unresolved progress prevents publication as a typed incomplete restart;
other restarts continue, and any verified candidate remains available to
the aggregate result. A cold-verifier or exact-`K` disagreement with an
accepted candidate, on the migration direct-publication path included, is an
`InternalError`, as
[Final Closure And Independent Verification](spec-pnr.md#final-closure-and-independent-verification)
states.

## Builtin Policies

All presets use realization:routing:resource Action weights `1:3:2`,
PathFinder multiplicative pricing with initial present pressure `1`, growth
`3/2`, and history increment `1`. They use no-progress iteration limit `8`,
trend window `4`, positive-delta quantile `3/4`, target initial acceptance
`4/5`, fallback temperature `1024`, minimum temperature `1`, cooling `19/20`,
master seed `0`, and the deterministic protocols above.

| Preset | Seeds | Assignments | Endpoint expansions | Negotiations | Calibration | Temperature levels | Level base | Per movable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `report_only` | 1 | 4096 | 16384 | 8 | 16 | 4 | 16 | 1 |
| `quick_explore` | 2 | 16384 | 65536 | 16 | 64 | 8 | 64 | 2 |
| `balanced_explore` | 4 | 65536 | 262144 | 64 | 256 | 16 | 128 | 8 |
| `performance_explore` | 8 | 262144 | 1048576 | 128 | 512 | 32 | 256 | 16 |
| `implementation` | 16 | 524288 | 2097152 | 256 | 1024 | 64 | 512 | 24 |
| `strict_implementation` | 32 | 1048576 | 4194304 | 512 | 2048 | 128 | 1024 | 32 |

`temperature_level_limit` is a semantic work bound. Cooling proceeds normally
when that schedule reaches the minimum within the bound. Otherwise each level
uses the colder of ordinary cooling and a deterministic integer envelope over
the remaining range, and the last permitted level is the unique
minimum-temperature level. Consequently, an energy weight or calibrated delta
can change acceptance probabilities but cannot silently increase the number
of proposal slots or collapse every non-final level into the same hot regime.

Spatial `report_only` disables repair. Other Spatial presets select CP-SAT
with `(max_region_decisions, max_solver_calls)` of `(64,128)`, `(256,1024)`,
`(512,4096)`, `(1024,8192)`, and `(2048,16384)` respectively. Each enabled
preset uses `max_route_expansions` of 4,000,000,000. Every System preset
disables repair while retaining its other limits.

The corrected-meter 16×16 calibration in `ceiling-calibration-16.json`
replayed four restarts on each of 32 problems. The 4B ceiling is about p94
on that cohort. Eight of 128 restarts reached it across five problems,
giving a censored tail of 6.25%. Every problem had at least one restart
below the ceiling. The p97.7 target is censored at 4B.

Before each 24×24 and 32×32 corpus tranche, measure that Fabric with its
ordinary counterpart configuration. Use about p97.7 when the 4B ceiling
leaves that rank uncensored. Report the distribution when the ceiling
censors that rank.

```sh
python -m loomml.train.calibrate_exact_repair POPULATION \
  --dimension 24 --dimension 32 --problems-per-fabric 3 --workers 2
```

The command samples each dimension in deterministic problem-digest order and
reports the number of typed budget stops and affected problems, plus p99 and
maximum charged search expansions. Interrupted problems are counted
separately if a measurement timeout is supplied. Quantiles summarize
reported restarts under the configured ceiling, so budget stops censor the
upper tail.

## Builtin Objective Closure

This section is the sole owner of the builtin weighted levels and total
orderings. The builtin catalog contains every violation and every measure of
objective registry 3.5. Every rank level gives each of its terms weight one:

| Level | Terms |
|---|---|
| handshake | `SelectedHandshakeViolation` |
| closure | every other violation except `ProgressProofDebt` |
| proof debt | `ProgressProofDebt` |
| progress capacity | `ProgressCapacityShortfall` |
| progress anchors | `ProgressRouteAnchorCount` |
| Spatial throughput | `ResourceMinimumInitiationIntervalCycles`, `TransportBitCycleDemand`, `OperandArrivalMismatchCycles` |
| System throughput | the Spatial throughput terms plus `RecurrenceMinimumInitiationIntervalCycles` |
| latency | `WorstRouteArrivalDelayQuanta`, `TotalRouteNegativeSlackQuanta` |
| schedule | `StaticSchedulePressure` |
| traversal | `TotalSelectedTraversalClaim` |
| ingress | `SharedOperandIngressPressure` |

The selected total orderings are:

```text
Spatial: handshake -> closure -> proof debt -> progress capacity
           -> progress anchors -> Spatial throughput -> latency
           -> schedule -> traversal -> ingress
System:  the same, with System throughput in place of Spatial throughput
```

The first three levels carry only violation terms and precede every level
that carries a measure. Throughput precedes latency, so a schedule that
stalls never outranks one that is only slower.

The Spatial and System search-energy levels give every violation weight
`2^48`; traversal, transport bit-cycle demand, and shared operand ingress
pressure weight `1`; and every other measure weight `2^32`. Spatial search
energy omits `RecurrenceMinimumInitiationIntervalCycles`. Checked wide
arithmetic rejects overflow. These weights guide search only; final legality
still requires zero violations.

## Publication And Replay

Spatial restart results are reduced by attempt ordinal and finalized references
are sorted by canonical ArtifactRootReference order with exact deduplication.
System attempts are traversed canonically and their finalized references receive
the same canonical set reduction. Publication does not expose restart order as
Mapping content.

Replay requires exact semantic inputs, config bytes and digest, provider-owned
descriptors, objective registry, physical timing profile and digest, pinned
solver build, owner-local work limits, and the invocation's publication cap,
when present. Worker count may change only physical
scheduling. A replay mismatch is an internal provider error; it cannot be
explained by cache state or host concurrency.

## Validation Anchors

Retained validation joints cover baseline candidate-order and work replay
across worker counts, full-occupancy exchange with no legal single move,
a three-way rotation unavailable through pairwise exchange, atomic rollback,
and sequential capacity-feasible detour versus NonClosure and order-dependent
failure. The detour includes prefixes reconverging before a constrained suffix,
requiring distinct claim-state labels. LearnedCorrection retains byte/digest
identity and trace replay against its pinned baseline counterpart.

One-time implementation verification checks permutation draw accounting,
placement-distance boundaries, unbinding alternative completions and integer
cap boundaries, and equal work for movement and swap with realization weight
zero. These do not require separate retained snapshot fixtures.
