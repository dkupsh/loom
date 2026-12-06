# Hardware Search

This specification owns the hardware search state, actions, schedule-derived
parameters, scoring, search arms, work accounting, and kind 24 generation.
Fabric and Canonical Dataflow own hardware and rewrite legality. Mapping and
Place And Route own schedule closure. Evaluation and DSE owns generator
registration and objective algebra. The learned arm consumes the [Hardware
Search Policy Contract](spec-ml-dse-policy.md), which owns its policy interface.

## Base And Inventory Bound

The **base** is one root-complete `fabric.system` with a fixed
nonempty set of Canonical Dataflow input workloads. A Module-scoped entry
uses a root-complete one-AccCore System shell derived through ordinary
Fabric authoring as the base. Generator kind 12, `fabric_template`,
may supply the base upstream.

The **design** is the unpublished, editable System of a search state.
Each surviving AccCore descends from one base AccCore. Its Module inventory
is a subset of the inventory of the Module of that base AccCore. A shared
Module may specialize into distinct roots for existing AccCores. The System
AccCore inventory remains a subset of the base's AccCore inventory.
Neither an action nor a derivation may introduce a PE, FU, switch, FIFO,
memory, boundary, AccCore, Module occurrence, or transport resource.
Every selected prototype must exist in the base. Instruction-store capacity
may grow within the owner's legal domain. FIFO depth may grow only as part
of a derivation that switches that FIFO to `PerTagVirtualChannel`.

The in-loop design retains the base's bypass capability on each surviving
FIFO. FIFO bypass changes belong to downstream [Runtime-Derived Spatial FIFO
Feedback](spec-dse-feedback.md#runtime-derived-spatial-fifo-feedback)
and require a runtime quiescent-wait witness. RTL, EDA, gem5, and simulation
evaluate or refine delivered designs downstream.

## State And Invariants

A **workload slot** is a position in the `workloads` binding's canonical
`ArtifactRootReference` order, as required for [Generate input
bindings](spec-dse-feedback.md#candidate-content-order). It holds the
current Dataflow, its **carried schedule**, and its floor anchor. The
carried schedule is the complete set of closed TechMappings and selected
SpatialMappings and its closed SystemMapping against the design. Slots
remain distinct when their current Dataflow identities coincide. With
execution conditions fixed, the search result, trace, and delivered
design are independent of how the caller enumerates the input set.

An entity is **realized** when the selected SystemMapping or a
SpatialMapping it selects names the entity in a binding, a RouteTree
traversal, an execution binding, or a `ResourceUse`. A Spatial occurrence
is realized on the AccCore on which the Mapping is selected. A
**settled projection** is the closure produced by slack derivation,
together with its rebased schedules.

The search state consists of the design, its workload slots, and the settled
projection's energy. Every occupied state satisfies these invariants.

* The design and its Modules are unpublished verified closures accepted by
  the ordinary ADG Builder and Fabric finalizers.
* The design satisfies the inventory bound.
* Every carried schedule is closed with all Mapping violations zero.
* The settled projection meets every slot's performance floor.

Mapping feasibility gates occupancy independently of energy under the
[ML extension constraints](spec-ml-boundary.md#extension-constraints).
A bounded search that runs out of work while attempting
[Mapping closure](spec-pnr.md) ends the attempt as `Inconclusive`.

The **seed state** uses the base with a cold schedule per slot under the
configured in-loop views. A base that fails to map yields a typed reset
failure. Seed construction allows no closure derivation. The cold
SystemMapping tuples gate the seed's own settled projection. The resulting
projection's tuples become the fixed floor anchors for subsequent steps,
and its energy is `E_seed`.

## Action Space

The high-level actions are Delete, Move, and Rewrite. Each action is an
`(anchor, value)` pair. The anchor ordinal selects an
observation node with a nonempty masked value set. The value ordinal selects
a value offered by that node. The two factors use native sets without padding
or a size cap. Candidate feature rows and the observation schema belong to
the [Hardware Search Policy Contract](spec-ml-dse-policy.md).

Each node's value set concatenates the applicable kinds in the following
order. Within a kind, values follow the owner's canonical order. Anchors
follow observation node order.

| Kind | Anchor | Values |
|---|---|---|
| `Delete` | AccCore-qualified Spatial occurrence or realized AccCore | One removal of the named entity |
| `SpatialMove` | Realization qualified by workload slot and rooted launch | The correction `candidate_set` in canonical frozen-domain order with the current binding masked |
| `SystemMove` | The thread's `RootThread` node | Targets in the thread's frozen `thread_target_acc_core` domain with its current target masked |
| `Rewrite` | Realization or `GraphExecution` as assigned below | The bounded canonical prefix of decisions assigned to the anchor |

The ordinals are deterministic for the current state and its rejection
memory. The typed payload identifies an action independently of its
ordinals. A `Delete` names the entity, including its AccCore for a Spatial
occurrence.
A move names the slot, exact binding subject, and target host, including the
chosen instruction context when applicable. A `Rewrite` names the slot,
exact current Dataflow, and normalized catalog decision bytes. Each
root thread offers System moves at its own anchor in canonical target order.

A Spatial occurrence offers a Delete when it is realized on at least one
AccCore that attaches its Module, even if its particular instance is
unrealized. A Delete derives a Module child and applies
`ReplaceSpatialAttachment` just to the anchor's AccCore. A pre-mask Delete
row remains in the native snapshot when the feasibility checks mask it.

A move changes bindings through invocation-local `DomainRestriction`
clauses from [MappingConstraintSet](spec-pnr.md#mappingconstraintset-artifact-family).
Each clause restricts one projection and applies only during the step's
re-solve.

* A `SpatialMove` restricts the hosting Spatial invocation's
  `compute_placement` or `memory_placement` to the selected occurrence.
  A temporal compute target also restricts `compute_instruction_context`
  as defined in [Correction Choices](spec-pnr-provider-learned-correction.md#correction-choices).
  In System PnR, the enclosing thread's
  `thread_target_acc_core` is pinned to the anchor's AccCore, and the
  rooted launch's `graph_selected_spatial_mapping` is restricted to
  candidates returned by the pinned Spatial invocation. This enforces both
  the AccCore occurrence and the pinned realization when several AccCores
  attach one Module.
* A `SystemMove` releases the thread's carried target and pins its
  `thread_target_acc_core` to the selected AccCore. Every graph launched
  by the thread follows that target under the [Execution Binding](spec-mapping-artifact.md#executionbinding)
  rule, or the re-solve fails.

The Canonical Dataflow owner applies one equivalent rewrite from the
[Canonical Dataflow Rewrite Catalog](spec-compiler-part-3-dfg.md#canonical-dataflow-rewrite-catalog).
Assign an actor-based decision to the Realization covering its lowest canonical
`ActorRef` under the graph's canonically lowest `RootedGraphLaunchRef`.
Use that launch's `GraphExecution` when there is no such Realization.
Assign a `GraphDefinitionRefactor` to the `GraphExecution` for the
lowest canonical launch of its graph, using the sole `GraphRef` for
`Split` and the lower `GraphRef` for `Merge`. Use one owner enumeration
over the anchor's actor set, graph, or their union to obtain at most
`rewrite_fan` decisions under that anchor's `rewrite_work` bound.
Under [Deterministic Work, Candidate Sets, and
Cache](spec-dse-feedback.md#deterministic-work-candidate-sets-and-cache),
the enumeration stops at its bounds without expanding all
`2^(n-1) - 1` possible splits of a graph with `n` callers.

One native implementation of the value set and mask extends correction's
`candidate_set` by value kind. It applies the checks below, then excludes
payloads in the current state's rejection memory. The policy's
[`HasAction`](spec-ml-dse-policy.md#node-blocks) column reports which nodes
retain a supported value. Every arm and the training
environment use the same implementation. Magnitudes, endpoints, modes, and
prototypes are supplied by schedule derivations. A restart has no Stop action.

### Static Feasibility Checks

After applying the Spatial candidate-set and current-target masks, the
scan applies the following closed list in order by row and stops at the
first failure for that row. A failed check proves owner refusal or absence
of a closed child. A masked row consumes no step work.

| Check | Rows | Proof | Scan charge |
|---|---|---|---|
| Delete legality | `Delete` | Check that the ordinary owner admits the atomic removal, including a complete [Delete Rewiring](#delete-rewiring) assignment where applicable. This includes the Builder's minimum FU inventory and System rules for required boundaries and attachments, such as retaining an attached memory occurrence and the last AccCore. A missing complete assignment or an exact owner prohibition proves refusal. | One unit per Delete row checked, including rewiring and owner legality. |
| Delete coverage | `Delete` passing legality | For each graph launch in every slot, test the remaining target AccCores and the capability inventories after removal. If any launch has no target covering its graph, TechMapping cannot close that launch. A Spatial removal affects only its anchor's attachment. An AccCore removal excludes that AccCore. | One unit per Delete row checked. |
| SystemMove coverage | `SystemMove` to a different target | Test each graph launched by the moved thread against the pinned AccCore's Module. If the Module lacks coverage for any graph, the pin cannot close. | One unit per SystemMove row checked. |
| Rewrite coverage | `Rewrite` | Test the result graph of each rooted launch in the rewritten slot against the launch's possible child targets. If any launch has no target covering its result graph, the rewritten slot cannot close. | One unit per Rewrite row checked. |

Coverage is a necessary condition from [TechMapping Typed Match Rows](spec-tech-mapping.md#typed-match-rows).
On a target Module, each non-memory actor's exact `OperationSchemaId`
must be enabled by an operation of some surviving concrete FU. Each
addressed memory actor or fence must be in the actor-contract schema
inventory of some surviving Memory Operation Engine port. Use the owner
projections, including when a realization could fuse several actors.
Each launch needs coverage on one AccCore because System PnR is
unpartitioned. For an unpinned launch, use the `thread_target_acc_core`
domain from the surviving AccCore inventory and the exact frozen thread
constraints that apply in the child. For this proof, include targets
whose membership depends on the rebuilt frontier. The closure derivations
can change capacities or FIFO discipline and cannot supply a missing
operation schema.

For a Rewrite, project the distinct actor schema IDs by rooted launch from
the catalog's deterministic result construction. Clone multiplicity is
irrelevant to this projection. Use exact schema IDs for inserted and
replaced actors, including vector forms and adapters, without materializing
the expanded actor body. Only exact absence from all eligible targets
fails coverage.

## Schedule-Derived Parameters

A **schedule-derived parameter** is selected by a deterministic rule from
the design, carried schedules, and typed owner witnesses. Each rule applies
ordinary kind 13, 14, or 15 decisions from
[Candidate Generators](spec-dse-feedback.md#candidate-generators) and records
them. Resolve references through the preceding decisions' exact finalizer
correspondences, including
`FabricModuleEntityCorrespondence` for Module changes and the AccCore
correspondence for a System change. The ordinary owners validate every
draft.

### Delete Rewiring

Each input of a removed occurrence frees its current source. Fabric
point-to-point transport allows one replacement use per freed source.
Rewiring must assign every surviving consumer input and Module output of
the occurrence a distinct freed source of the same type. A source on the
use's own occurrence is inadmissible. An occurrence with no transport
uses needs an empty assignment.

Among complete assignments, maximize the total number of carried
`i -> entity -> o -> c` route segments that the assigned pairs preserve.
Count support on the AccCore instance being removed, or across all
attaching AccCores for a Module-level slack deletion. Break ties
lexicographically by source ordinal in canonical use endpoint order.

Apply the assignment and erasure as one kind 13 `RemoveOccurrence` on
one draft using the atomic [ADG Builder](spec-adg-builder.md) operation,
then finalize once.
Finalizing the rewiring before erasure would leave a freed source with
multiple consumers. The draft may re-source consumers with
`replaceParallelConnections` before `eraseOccurrence`. A Module output
needs the atomic operation because `eraseOccurrence` refuses a live
output and `changeBoundaryInventory` refuses a source with a consumer.
Reattach the affected AccCore with kind 15 `ReplaceSpatialAttachment`.
An AccCore deletion applies one kind 15 `RemoveAccCore` under
[Candidate Generators](spec-dse-feedback.md#candidate-generators).

### Closure Derivations

A **closure derivation** changes the design in response to a static
witness so re-solve can continue. Only these witnesses can trigger it.

* A regenerated TechMapping can report Hall-deficient compute demand
  through `loom.mapping.tech_compute_context_hall_feedback.2.0` under
  [TechMapping Hardware Demand Feedback](spec-pnr.md#techmapping-hardware-demand-feedback).
  Apply the owner's `ResizeInstructionStores` decision. A
  `SpatialMove` uses its existing TechMapping and does not trigger
  Hall growth. A `SystemMove` to a target requiring a fresh TechMapping
  can trigger it.
* Under [Durable Progress Boundaries](spec-pnr.md#durable-progress-boundaries),
  Spatial PnR can return `fifoCapacityShortfall`, a
  `SpatialFifoCapacitySuggestion` with an exact FIFO occurrence,
  `selectedCapacity`, and `sufficientCapacity`. The rule applies
  to tagged, non-bypass-capable `StrictFifo` occurrences for which the
  required guarantee is reachable. If necessary, use `ResizeFifo`
  to set depth to the smallest legal value at least
  `min(sufficientCapacity, tag value count)`. Then apply
  `ChangeFifoQueueDiscipline` to select `PerTagVirtualChannel` using the
  decision forms in [Candidate Generators](spec-dse-feedback.md#candidate-generators).
  StrictFifo guarantees one net slot, and VC guarantees one net slot
  per reserved channel with `reserved_channels = min(depth, tag value count)`
  when VC is selected. A shortfall on an already-VC FIFO or one that the
  rule cannot address remains incomplete.

A closure derivation reattaches every AccCore attaching a changed Module.
Instruction-store capacities, FIFO depths, and VC reservations may grow
under these rules within the inventory bound.

### Settled Projection

For each applicable magnitude on a Module occurrence, its **claimed
capacity** is the maximum of the demands below over every workload slot's
selected SpatialMappings on all AccCores attaching that Module. An empty
maximum is zero. A claimed capacity is a lower bound on the size a resize
may target, not a proof of sufficiency: each try's owner verification
decides whether the carried schedules still hold at the smaller size.

| Magnitude | Demand in a selected SpatialMapping |
|---|---|
| Instruction-store capacity | One plus the highest `InstructionContextRef` ordinal among the occurrence's selected compute bindings, or zero when none is selected. The [Temporal PE context range](spec-fabric-pe-temporal.md#hardware-parameters) bounds that ordinal. |
| FIFO depth | The `sufficientCapacity` of the [reconvergent capacity obligation](spec-pnr.md#durable-progress-boundaries), rebuilt from the distinct logical nets with selected buffered traversals of the FIFO. The demand is zero without a buffered traversal. |
| Memory bytes | The largest exclusive end of a selected [`LocalRegion` binding](spec-mapping-memory.md#memorybinding) in the occurrence's Local Memory Service. Each end is the region's `address_base_bytes` plus the binding's physical byte offset within the region plus the finite extent of its logical interval. |
| Switch route-table entries | The number of exact [packed resident rows](spec-pnr.md#temporal-switch-row-packing) at the Temporal switch, derived from its selected routes and their Physical Tags. |
| Temporal PE operand-buffer entries | The largest entry demand of any selected [atomic ingress match group](spec-pnr.md#temporal-pe-ingress) on any one [allocation unit](spec-fabric-pe-temporal.md#operand-buffer-modes), with one entry per distinct logical queue in that group on the unit. An admitted group selects at most one queue per unit. |

In an occupied state, each claim is at most its current magnitude. Closed
bindings fit their context and region ranges, packed switch rows fit the
resident table, and an ingress group needs at most one entry per unit. The
closed FIFO obligation fits the reserved VC channels or the one guaranteed
StrictFifo slot, both bounded by physical depth.

Slack derivation applies the following candidate decisions to a copy of
the design and carried schedules.

* Remove each occurrence unrealized across all AccCores attaching its
  Module, using Delete rewiring, and remove each unrealized AccCore that
  the owner permits removing. Module-level slack removal replaces all
  attachments to that Module together and keeps the distinct Spatial import
  count required by `rebaseSystemMapping`.
* Shrink each magnitude with its kind 14 resize decision to the smallest
  owner-legal capacity at least its claim. A VC FIFO retains its reservation
  and has depth at least `reserved_channels`. Slack shrink preserves queue
  discipline. [Local Memory Service](spec-fabric-mem.md#local-memory-service)
  capacity continues to contain every declared region.
* Trim each FU using `ChangeFuCapability` to the smallest covering
  prototype in the current Module, across all bindings on all AccCores
  attaching the Module. Order covering trims by capability count, then
  the canonical prototype reference, within the inventory bound.

Try candidates in generator-kind and owner decision order. Repeat passes
until no decision is kept. A decision already at its target is omitted.
Keep a tried decision only if the Builder accepts it, the rebased
schedules pass full independent verification, and every slot meets its
floor on the result. Verification includes progress whenever the decision
reopens it. A failed try leaves the prior projection intact. A verifier
may batch tries only if it provably keeps exactly the decisions the serial
procedure keeps.

Each try evaluates the distinct FPA requests of the `SearchEnergyRef`
on its verified hardware closure, including a try whose schedule fails
verification or misses the floor. A Builder refusal supplies no FPA
subject. Each try carries a full logical scoring-pass charge under
[Budget, Restarts, And Delivery](#budget-restarts-and-delivery). The final
projection is scored once more for the step's energy.

Cache the projection by design identity, exact selected Mapping identities
in workload slot order, and floor anchors. The projection is used for
scoring and delivery. Search continues from the editable design, so spare
hosts stay available for later actions while scoring accounts for slack
created by the current schedule.

## Carry

**Carry** projects the parent schedules through the action and any closure
derivation into partial starts. A topology change uses its typed finalizer
correspondence. The `GlobalReopen` rule of `JointMappingMigration`
belongs to that controller.

### Spatial And TechMapping

Keep a Spatial realization binding if its host survives in the
correspondence, still covers the realization's operations, and still
offers its context. Keep a RouteTree if all of its traversals survive
with unchanged connection sources. Unbind or release the remaining
selections. A `SpatialMove` also unbinds the pinned realization and the
occupants that its target displaces under the resident-claim rules of
[Exchange Resolution](spec-pnr-provider-learned-correction.md#exchange-resolution).

A slot holds one TechMapping for each `(GraphRef, Module)` pair targeted
by a graph of its carried schedule. A fresh or regenerated pair invokes
TechMapping with the singleton graph cover. Select the first verified,
root-supply-admitted candidate in canonical `ArtifactRootReference`
order among the returned candidates. This selection applies to a finite
prefix with a successful candidate as well as to a complete result. An
empty result retains the invocation's typed disposition and witness.
If no candidate in a `Generated` result passes root-supply admission,
record that failure with the TechMapping owner-incomplete cause
`ProofNotEstablished` and retain any Hall witness the owner supplies.
Other covers from that invocation are outside the pair's Spatial re-solve.

Before building the Spatial frontier, group carried covers by the child
`(GraphRef, Module)` pairs reached through surviving AccCore attachments.
For each pair, keep the cover of an unchanged attachment if one exists.
Otherwise, select the first carried parent cover in canonical
`ArtifactRootReference` order and rebase only that cover with
`rebaseTechMapping` to the exact child Module identified by the
correspondence. If physical compute-context supply changes, the rebased
cover must also pass the ordinary root-complete provider's context-supply
admission. A failed rebase or rejected cover requires ordinary TechMapping
regeneration. A pair without a carried cover requires a fresh TechMapping.
Match old and new Spatial realizations by identical covered-operation sets.
The settled projection uses the same match rule when rebasing schedules.

One Spatial invocation per work-set pair takes its start from a selected
Mapping of one rooted launch. For the pair pinned by a `SpatialMove`,
use its pinned launch. Translate that pin through any later Module
correspondence. Each time the pinned pair's frontier is rebuilt, if its
selected cover has no realization whose covered-operation set matches the
pinned realization, the step returns `Inconclusive` with the pinned
realization unmatched cause before any further PnR call. For other pairs,
including a pair reopened by a closure derivation, use the canonically lowest launch of the pair's graph whose
AccCore attachment changed to the pair's Module. Use a cold start when
there is no matching launch.

Keep a carried SpatialMapping in the occurrence-qualified frontier only
if it verifies against the pair's selected cover. A Mapping on an
unchanged Module must already bind that exact cover. For a changed Module,
rebase the Mapping against the exact child Module and selected cover and
keep it only if independent verification succeeds. A `Rewrite` starts
its slot cold at every layer because the catalog provides no actor
correspondence.

### System And Untouched Slots

For unchanged Dataflow and an admitted correspondence, carry projects
the parent SystemMapping to the [System PnR](spec-pnr.md#system-pnr)
`loom.pnr.system_mapping_finalized_migration_seed` in the transient store.
The seed uses the action's System and Module correspondences and the exact
child frontier. Its invalidation roots are
the root threads launching graphs in the work set and the threads
released by `SystemMove` or `RemoveAccCore`. Also reopen any root
whose graph binding changed, so all bindings outside those roots refer
to SpatialMappings still in the child frontier. Removing an AccCore
releases its graphs and threads.

A specialization that maps one parent Module to two child Modules
violates the migration seed's unique-parent correspondence rule and
uses a recorded cold System start. Spatial carry is independent of
this System fallback. A profile that does not declare carried-start
use likewise starts cold and records that choice. Carried starts are
preferences. Mapping constraints apply to both carried and cold starts.

An untouched slot makes **no in-loop PnR calls** at any layer. A slot
is touched by its own move or rewrite, by new work-set pairs, or when a
hardware change invalidates a dependency of its carried schedule,
including a System-only dependency. An untouched slot keeps its closed
schedule. If the System identity changed, rebase and independently
verify its unchanged selections against the exact child System without
running a solver. A failed rebase invalidates that slot's schedule and
makes it touched. Re-solve that slot from a cold System start. The
failed rebase consumes its System carry charge for that pass.

## Re-Solve

**Re-solve** is the bounded procedure that closes carried starts. Visit
touched workload slots in canonical slot order and process work-set pairs in
canonical order. Obtain all required TechMappings, run Spatial PnR for
each work-set pair under its applicable pins, then run System PnR.
Occurrence qualification governs carry only. System PnR receives the
deduplicated surviving `SpatialMapping` roots under ordinary Module
compatibility, together with the explicit invocation-local move pins that
apply to System PnR. For a touched slot with an empty work set, System PnR
still runs over the roots from the carried frontier. If System PnR returns
several closed SystemMappings, select the first in canonical
`ArtifactRootReference` order.

For the seed, visit every workload slot. For each required graph,
enumerate one work-set pair per distinct Module reachable through the
`thread_target_acc_core` domains of the threads that launch it. Resolve
those thread domains from the base and the slot's System constraints
before building the Spatial frontier. Build that frontier from the pairs
and run System PnR over it. All seed invocations use cold starts without
pins and follow the same candidate selection rules.

For the cold seed and each child, construct the exact inputs required by
the [PnR invocation contracts](spec-pnr.md#invocation-contracts) in the
search's transient store. For each Spatial invocation, derive the timing
profile of its exact finalized `F` with
`projectNormalizedFabricPhysicalTimingProfile`, as `normalizedTimingProfiles`
does in `JointHardwareReopenExecution.cpp`. Store it through
`publishFabricPhysicalTimingProfile` in the transient store and use its exact
profile view. Derive `K` with `finalizeEmptySpatialMappingConstraintSet`
over the exact `D/T/F` tuple. For each System invocation, derive `K` with
`finalizeEmptySystemMappingConstraintSet` over the exact `D/F/R`, with `R`
the canonical root-thread-launch set of the slot's Dataflow. Use the same
normalized profile for each distinct attached Module when the System owner
consumes timing profiles. Derive the search domain through
`projectSystemPnrSearchDomain` using that `K` and the deduplicated Spatial
roots. Rebuild these inputs whenever their bound identities change. Apply
the invocation-local pins conjunctively with the corresponding finalized `K`.

The work set is the union of the following `(GraphRef, Module)` pairs.

| Event | Pairs added |
|---|---|
| Delete or derivation changes a Module | Each graph carried on an AccCore whose attachment changed, paired with its new Module. A Delete reaches only the anchor's AccCore. A closure derivation reaches every AccCore attaching the changed Module. |
| `SpatialMove` | The pinned graph and its pinned AccCore's Module. |
| `SystemMove` | Each graph launched by the moved thread, paired with the pinned AccCore's Module, when no carried Mapping exists there. |
| `RemoveAccCore` | Each graph of a released thread paired with the Module of each remaining AccCore in the thread's frozen target domain that has no carried Mapping for the graph. |
| `Rewrite` | Every graph of the rewritten slot paired with every Module reached by the graph's thread domains. These pairs are cold. |

An unpinned pair is optional frontier work. Drop a failed optional pair
and keep the independent successful results. For optional pairs, a
closure derivation may fire only when every pair for that graph failed.
Use the witness of the canonically first failing pair that supplies one.
A pair required by an invocation pin can trigger a derivation on its
own failure. System PnR determines whether the slot closes over the
surviving frontier.

After each closure derivation, invalidate slots whose schedules read the
changed Module or have another invalidated dependency. Apply the untouched-slot
System rebase and verification rule to every other retained SystemMapping,
including those belonging to slots before the current cursor. A failed rebase
makes its slot touched and requires a cold System start. Rebuild affected work
sets and carried starts against the new attachments and resume at the earliest
slot still requiring closure, including any earlier slot whose rebase failed.
Slots verified against the child System require no further solver calls for
that pass.
At most `closure_rounds` witnesses are acted on per step.
The FIFO resize and queue-discipline decisions together count as one
closure round.

The first slot that cannot close ends the step as `Inconclusive`.
Record the slot, residual violations, closure rounds used, and the
typed cause, including an owner proof, an owner incomplete result,
the closure-round limit, or an unmatched pinned realization. A System proof
covers its supplied frontier and a Spatial proof covers one exact TechMapping.
Neither is a proof about the design's full mapping space. Owner contract
failures propagate as errors.

## Step And Incumbent

A step applies one action in the following order.

1. Validate the anchor against the anchor column and the value against its
   mask. An unsupported anchor or value raises a typed unsupported-action
   error before any transition or rejection-memory update.
2. Apply the owner removal or rewrite, or form the invocation-local pins.
   Only an owner refusal produces `Refused`.
3. Carry the workload slots and re-solve the affected schedules.
4. Build the settled projection and check every slot's floor.
   A miss produces `BelowFloor`.
5. Evaluate the projection's exact energy and submit the feasible,
   floor-passing child to the arm's acceptance rule. An accepted child
   produces `Advanced` and becomes occupied. An annealing acceptance
   refusal produces `Declined`.

The outcome set is `Advanced`, `Refused`, `Inconclusive`,
`BelowFloor`, and `Declined`. A non-advancing step keeps the occupied
state. For `Refused`, `Inconclusive`, and `BelowFloor`, remember the
attempt for the remainder of the restart. The rejection key comprises
the design identity, slot-to-Dataflow association, exact carried-schedule
digest in slot order, and action's typed payload. `Advanced` and
`Declined` do not add rejection entries. A later temperature can
accept a previously declined proposal. Rejection memory is a heuristic
mask local to the restart. Step outcomes are never memoized, and a
revisited state pays its full charge.

The **incumbent** is the lowest-energy occupied state in a restart,
including the seed. When energies tie, order candidates by their canonical
projection key under [Candidate Content
Order](spec-dse-feedback.md#candidate-content-order), then compare the
final workload keys lexicographically in canonical slot order. When the
full keys agree, retain the earlier incumbent.
Derivation, objective decisions, acceptance, incumbent selection,
and work accounting use exact arithmetic. Floating point is confined
to the policy input projection, scores, and sampling decode.

## Interchangeable In-Loop PnR

The configuration supplies independent TechMapping, Spatial PnR, and
System PnR views. Each view identifies its applicable bundle and hard
per-invocation work cap. The Spatial view may select builtin
`Annealing` with any admitted placement, move, and routing options,
`LearnedCorrection` with an admitted correction bundle, or any other
admitted profile. Kind 24 admits the Spatial component view required by
the chosen profile.

The System view uses the unpartitioned binding domain, where each root
thread selects one AccCore. Partition intent names exact
`RootThreadLaunchRef` values of one Dataflow. A workload that closes
only under partition intent fails reset. Downstream System PnR can use
partition intent.

Kind 24 passes the [DSE-supplied `ExecutionControlView`](spec-dse-feedback.md#deterministic-work-candidate-sets-and-cache)
to every in-loop owner invocation, including those in seed construction
and re-solve.
Kind 24 checks the view at its own atomic work boundaries, including before
dispatching owner work. Each owner checks the view at its atomic work
boundaries under
[Generation Outcomes And Candidate Completeness](spec-pnr.md#generation-outcomes-and-candidate-completeness).
An owner `Interrupted` outcome or a stop observed by kind 24 ends
generation under the [Candidate Generators](spec-dse-feedback.md#candidate-generators)
interruption mapping.

The search consumes closed candidates or the typed proof or incomplete
disposition from the ordinary owner result, together with the optional
static witness, Mapping measures, and public work-catalog charge. Every
admitted profile must honor applicable invocation-local pin clauses and
enforce its cap on summed public work-catalog units. The in-loop calls publish no
Artifacts, including correction traces. Carried schedules use the same
Mapping forms under every view. A bundle admitted by the search-policy
contract can propose actions under any admitted in-loop view.

The [Hardware Search Environment](spec-ml-dse-environment.md) owns view
fingerprints. [Hardware Search Policy
Training](spec-ml-dse-training.md#evaluation-protocol-against-annealing) owns the comparison
campaign and downstream floor recheck. A campaign compares arms under
the same exact views and reports results and search-work fractions per
view.

## Objective And Floor

A **step-evaluable dimension** is evaluated in process on the unpublished
settled projection. Search adopts one resolved `SearchEnergyRef` using
only these sources.

* `EvaluationMetricSource` for hardware metrics from
  `EvaluationModelDescriptorRef(3.3, 13)`, such as `TotalArea`. Bind the
  same Evidence obligation template used by downstream Promote, with the
  exact descriptor, case with the System as subject, conditions, and request.
  The [FPA owner](spec-fpa-estimation.md#dse-boundary) returns the typed
  observation for the verified unpublished closure. Under [Objectives and
  Quality Gates](spec-dse-feedback.md#objectives-and-quality-gates), DSE
  applies the same dimension quantization and direction as Promote to derive
  the objective code. Calibrated FPA, simulation, gem5, and EDA are downstream
  sources.
* `MappingMeasureSource` reduced by the checked `Sum` defined in
  [Objectives and Quality Gates](spec-dse-feedback.md#objectives-and-quality-gates)
  over workload slots. Each slot contributes the raw measure
  of its exact settled `SystemMapping`, read from that verified Mapping's
  candidate state through `systemMappingMeasureValue` under Mapping's [Objective Projection](spec-pnr.md#objective-projection).
  Slots with equal Dataflow identity each contribute.

Kind 24 adoption requires every energy dimension and every dimension in
the floor's measure projection to be step-evaluable. Refuse the Generate
plan if any objective obligation cannot be instantiated and evaluated on an
unpublished closure using its exact model binding, case, conditions,
requests, and admitted inputs.
An obligation requesting hardware-only `DynamicPower` requires an exact
admitted explicit activity assumption under the
[FPA contract](spec-fpa-estimation.md#complete-low-confidence-architecture-model).

`ObjectiveUnavailable` during a projection try fails that try's
verification and preserves the prior projection. If the seed's scoring
yields `ObjectiveUnavailable`, reset fails through the typed seed failure.
If scoring a step's settled projection yields `ObjectiveUnavailable`, the
step returns `Inconclusive`, and its trace entry records an absent `failure`.

The **performance floor** projects a configured `TotalOrdering` onto its
SystemMapping measure-only levels, preserving their order. Adoption requires
each level to contain only SystemMapping measure terms or only Mapping
violation terms. It rejects mixed-source levels and an empty measure
projection. The builtin System ordering's violation-only prefix is admitted
and omitted from the floor tuple. Its three levels are zero on every verified
closure under [Builtin Objective Closure](spec-pnr-provider-builtin.md#builtin-objective-closure).
Form each floor tuple from the exact `SystemMapping` being checked using the
same System measure projection, including for the cold seed. For each slot,
the projection's exact measure-level tuple must be lexicographically no
worse than that slot's floor anchor. Floor checks use the level tuples alone.
A rewritten workload inherits its slot's anchor. Energy is the resolved
weighted objective on the projection. The floor is a per-slot gate.

The comparison objective's `TotalArea` energy uses that exact descriptor.
Its floor is the [builtin System PnR ordering](spec-pnr-provider-builtin.md#builtin-objective-closure).

## Search Arms

A search arm proposes from the common action set and decides whether
to occupy a feasible, floor-passing child.

Derive each restart's independent `ActionProposal`, `Acceptance`, and
learned policy-sampling streams under [Deterministic
Streams](spec-pnr-provider-builtin.md#deterministic-streams) using `Sha256SeededXoshiro256StarStar_1_0`
with `(master_seed, restart ordinal, purpose)`. Restart ordinals start at
zero. Use the builtin `ActionProposal` and `Acceptance` purposes and the
`CorrectionSampling` purpose for learned policy sampling. The first `uint64`
from that last stream seeds the restart's CPU generator for both factors of
the [Graph Policy Core](spec-ml-graph-policy.md) decoder.

* **Annealing and RandomProposal proposals.** Draw an available value
  kind by configured class weights, then draw uniformly among anchors
  offering that kind, then uniformly among the anchor's values of that
  kind. Both arms use the same class weights. Every offered kind has a
  positive weight. Draw from their restart's `ActionProposal` stream
  using the bounded sampling protocol in [Deterministic
  Streams](spec-pnr-provider-builtin.md#deterministic-streams).
* **Annealing calibration.** The first `calibration_steps` proposals
  from the seed are ordinary charged steps. Occupy every child that
  reaches acceptance. Use their positive child-minus-parent energy
  deltas to set the start temperature using the builtin Spatial
  calibration arithmetic, positive-delta quantile `3/4`, and target
  initial acceptance `4/5`. Use the builtin fallback temperature and
  clamp the calibrated temperature to the configured minimum.
* **Annealing acceptance and cooling.** After calibration, use
  `proposals_per_level` proposals per temperature level. Cool by
  `19/20` with integer floor and clamp to the configured minimum.
  At the minimum, continue until a restart termination condition holds.
  Apply the deterministic Metropolis acceptance of [Builtin
  Policies](spec-pnr-provider-builtin.md#builtin-policies) to the child's
  exact energy difference from the occupied state. Advance the acceptance
  stream once per proposal, including calibration, nonpositive
  deltas, and non-advancing outcomes under [Deterministic
  Streams](spec-pnr-provider-builtin.md#deterministic-streams). Use the draw
  in the acceptance test when the test requires randomness.
* **RandomProposal.** Occupy every child that reaches acceptance.
  This arm serves as a diagnostic.
* **Learned.** Sample the action through the [Hardware Search Policy
  Contract](spec-ml-dse-policy.md) and occupy every child that reaches
  acceptance.

## Budget, Restarts, And Delivery

**Search work** is the deterministic unit count that bounds each
restart. Debit the following for a step.

| Charge | Units |
|---|---|
| Attempt | One unit. |
| Rewrite expansion | Debit the selected decision's `dataflowRewriteExpansionCost` once when attempted, even if later PnR fails. |
| PnR | Sum the TechMapping, Spatial PnR, and System PnR public work-catalog charges, including closure rounds. |
| Carry | One rebase unit per Mapping rebase attempted, including a TechMapping's context-supply admission, a SpatialMapping's verification, or the slot's System seed or rebase. |
| Projection | One unit per decision try, one rebase unit per Mapping rebase and verification attempted, and one unit per distinct resolved FPA request per scoring pass. Each try includes a scoring pass. The final energy uses a separate scoring pass. |

Debit a separate scan charge equal to the owner's metered rewrite
enumeration, including attempts and proofs that produce no decisions,
plus the units for the static feasibility checks actually run. Each
anchor's enumeration has the `rewrite_work` limit. Cache hits carry
the same logical charges as misses. Policy inference consumes no search
work. Report wall-clock time separately.

Let `J` count pre-mask rewrite-eligible anchors, `X` count pre-mask
Delete rows, and `Y` bound the pre-mask SystemMove rows by the sum of the
threads' frozen target domain sizes, including current targets. These
counts are available before rewrite enumeration. With checked arithmetic,
the scan bound is `J * (rewrite_work + rewrite_fan) + 2 * X + Y`. A
Rewrite has at most one check per row and at most `rewrite_fan` rows per
eligible anchor. A Delete has at most two checks, and a SystemMove has at
most one. The existing SpatialMove, current-target and rejection-memory
masks add no new scan units.

Reserve work at two boundaries.

1. Before enumeration or static feasibility checks, require remaining
   work at least the scan bound. Then debit the metered scan charge. A
   failed reservation ends the restart without a scan (`ScanReservationCutoff`).
2. Before a proposal, require remaining work at least the maximum step
   charge from the current state and the offered values. This bound
   excludes the scan charge. A failed reservation ends the restart
   without a proposal (`StepReservationCutoff`).

Use checked arithmetic for the following bound, computed from the
current state. Let `A` be its AccCore count and `M` the count of
**distinct Modules attached across those AccCores**. For a slot let
`G_slot` be its current graph count and `L_slot` its current rooted
graph-launch count. Let `F` count the distinct resolved FPA requests in
the `SearchEnergyRef`. The `TotalArea` comparison has `F = 1`.

```text
P_slot = (G_slot + 1) * min(A, M + 1)
V = sum over slots of (L_slot + P_slot + 1)

carry_bound = (closure_rounds + 1) * V
expansion_bound = max offered dataflowRewriteExpansionCost, or 0
pnr_bound = (closure_rounds + 1) * sum over slots of
    (tech_cap * P_slot + spatial_cap * (G_slot + 1) * A + system_cap)
projection_bound = n * (n + 1) * (1 + F + V) + F

step_bound = 1 + carry_bound + expansion_bound + pnr_bound + projection_bound
```

The bounds use the following properties.

* A `Split` adds at most one graph. `P_slot` bounds the TechMapping
  pairs. An action can specialize one Module attachment while another
  AccCore keeps its parent. Each closure derivation replaces all
  attachments to the changed Module together. Converging attachments
  share one child pair, with at most one TechMapping rebase and the same
  invocation allowance as any other pair.
* In-loop System PnR is unpartitioned, so each rooted launch selects
  exactly one SpatialMapping. Catalog rewrites do not raise the rooted
  graph-launch count. `Split` partitions call sites and `Merge`
  combines the two graphs' launch sets. The `+ 1` inside `V` covers at most
  one System seed or rebase per slot for each child System identity. A pass
  charges a System seed for an invalidated slot or checks its retained
  SystemMapping by rebase. A failed rebase uses the slot's carry unit and
  falls back to a cold System call. Reserve one such pass for the action
  plus one per closure derivation, including a pass that moves the cursor
  back. The System invocation cap covers at most one call per slot per pass.
* An invocation cap is a hard upper bound in the same public work units
  charged by the step. Within a closure round, each slot makes at most
  one TechMapping and Spatial PnR call for each work-set pair and at
  most one System PnR call.
  The Spatial term uses `(G_slot + 1) * A` to reserve for every graph and
  AccCore attachment before shared-Module work is deduplicated.
* `n` counts all potential deletion, resize, and capability-trim sites
  in the current inventory, regardless of current slack eligibility.
  For each current AccCore, count one deletion site for that AccCore and
  each Spatial occurrence in its attached Module, one site per resizable
  magnitude, and one trim site per FU. This counts shared Modules once per
  attachment. Deletion can only shrink that inventory. Specialization,
  magnitude changes, and schedule changes can alter eligibility without
  adding sites. Each kept decision removes its candidate from the finite
  set by deleting the entity, setting a magnitude to its resize target, or
  setting the FU to its smallest covering prototype. Each pass that continues
  therefore shrinks the set, allowing at most `n + 1` passes with at most
  `n` tries each.

A restart terminates on reservation failure or when a completed scan and
mask evaluation establish that no anchor remains (`ExhaustedActions`).
Report its unused work fraction. Deployment has no truncation. All
arms use the same `master_seed`, `R`, restart budget, class weights, annealing
parameters, `closure_rounds`, `rewrite_fan`, and `rewrite_work`.
Run `R` restarts from the same solved seed state with the same budget.
When no restart reaches a first proposal, the seed remains the incumbent.
Seed construction is shared setup outside the restart budgets. The
**delivered design** is the settled projection of the lowest-energy
incumbent across restarts. Use the step's incumbent tie order for delivery
as well; when the full keys of incumbents from different restarts agree,
deliver the one from the lowest restart ordinal.

## Kind 24 Generation, Trace, And Replay

Kind 24, `hardware_search`, runs in process. Its descriptor, input and
output slots, bundle bindings, and public work rows are registered under
[Candidate Generators](spec-dse-feedback.md#candidate-generators). Use
canonical workload slot order throughout search and replay.

The schema descriptor bytes are the ASCII spelling of
`loom.dse.hardware_search.config.1.0` with no terminator. The view encodes
the following fields in order under the
[Component Views](spec-config-ssot.md#component-views) contract.

| Field | Canonical encoding and admission |
|---|---|
| Arm | `u32be` tag. `Annealing` is 0, `Learned` is 1, and `RandomProposal` is 2. |
| `master_seed` | `u64be`, with the full `uint64` range. |
| `R`, `restart_budget` | Two positive `u64be` values. |
| `closure_rounds`, `rewrite_fan`, `rewrite_work` | Three `u64be` values. `closure_rounds` may be zero. The rewrite limits are positive. |
| Class weights | Four positive `u64be` values in value-kind order (`Delete`, `SpatialMove`, `SystemMove`, `Rewrite`). Their checked sum must fit `uint64`. |
| Annealing parameters | Positive `u64be` values for `calibration_steps`, `proposals_per_level`, and `minimum_temperature`, in that order. Every arm encodes these fields and the class weights. |
| Objective closure | `u32be` local `SearchEnergyRef`, then `u32be` local `TotalOrdering` ordinal, then the Evidence obligation template table and objective catalogs in the same order and encoding as their fields in [Resolved Configuration View](spec-dse-feedback.md#resolved-configuration-view). |
| In-loop views and caps | One record per stage in TechMapping, Spatial PnR, System PnR order. Each record encodes the exact schema descriptor bytes with a `u32be` length, then the owner's canonical view bytes with a `u64be` length, then the 32-byte component-view digest, then the positive `u64be` invocation cap. |

Adopt the nested bytes using the exact
[TechMapping](spec-tech-mapping.md#invocation) and
[Spatial and System PnR](spec-pnr.md#invocation-contracts) component-view
contracts, with the profile and cap requirements in
[Interchangeable In-Loop PnR](#interchangeable-in-loop-pnr).

The typed view uses the [DSE objective projection](spec-dse-feedback.md#objectives-and-quality-gates)
rooted at the selected `SearchEnergyRef` and floor `TotalOrdering`.
The view contains exactly the transitive closure of those selections in
its canonical tables. The projector rewrites both selections and each
reference between projected tables to the corresponding zero-based local
ordinal.

### Path And Materialization

The **path** is the ordered sequence of materialization decisions
from the base to the delivered incumbent's design, followed by that
incumbent's kept slack decisions. An entry is an ordinary kind 13,
14, or 15 payload with its exact parent, or a normalized rewrite
payload with its workload slot and exact parent Dataflow. Resolve each
entry in the replayed closure of prior entries. Moves appear in the trace
and contribute no path entry. A move can still cause a recorded
closure or slack decision.

Replay the path through the ordinary owners starting from the exact
base and input workloads. Verify the final roots before publishing.
When the final System matches the base, retain the base input. Retain each
final workload that matches any input, including a rewrite that reaches
another input's identity. Intermediate Modules, Systems, workloads, and
carried schedules remain transient.

The generator records the association from each input workload slot
to its exact final workload identity, even when several slots converge
on one output identity. Downstream consumers use that association to
invoke ordinary Generate nodes and Promote per input workload with
the final System and its exact final workload. Those owners produce
the delivered design's Mappings and Evidence. The [Evaluation
Protocol](spec-ml-dse-training.md#evaluation-protocol-against-annealing) owns the per-input floor recheck.

### Lineage

The owner lineage payload contract `loom.dse.hardware_search_path 1.0`
carries a counted list of path entries in replay order. The exact base
and input workloads come from the lineage parents. Read the workloads in
canonical slot order. Each entry begins with a one-byte tag and has the
following fields in order.

| Tag | Entry | Fields |
|---:|---|---|
| 13 | Spatial topology decision | Exact parent Module root, kind 13 owner payload |
| 14 | Spatial microarchitecture decision | Exact parent Module root, kind 14 owner payload |
| 15 | System composition decision | Exact parent System root, kind 15 owner payload |
| 16 | Canonical Dataflow rewrite | Zero-based workload slot ordinal, exact parent Dataflow root, normalized catalog owner payload |
| 17 | Binding pin, trace only | Move kind, workload slot ordinal, and exact binding subject and target references as defined under [Action Space](#action-space) |

The materialization path admits tags 13 through 16. A binding pin is
encoded only in the trace. Root references use the Common prefix through
the `ArtifactIdentity` in [Artifact Reference Framing](spec-full-stack-traceability.md#artifact-reference-framing).
Fabric and Dataflow local references use the full Common encoding;
realization references in a move pin use the TechMapping-root encoding in
[HardwareSearchTrace](#hardwaresearchtrace). Counts,
workload ordinals, and owner payload lengths are big-endian `uint64`. Each
payload length precedes the owner's exact canonical bytes. The registered
payload schema supplies the version. Edge membership and validation follow
[Candidate Generators](spec-dse-feedback.md#candidate-generators).

### HardwareSearchTrace

Kind 24 owns the `HardwareSearchTrace` Artifact, schema
`loom.dse.hardware_search_trace 1.0`.

```text
HardwareSearchTrace {
  base: ArtifactRootReference
  binding: CandidateGeneratorBindingIdentity
  workloads: [(input: ArtifactRootReference, final: ArtifactRootReference)]
  delivered: (restart_ordinal, step_ordinal | absent)
  path: [PathEntry]
  restarts: [{
    restart_ordinal
    steps: [{
      anchor: AnchorReference
      action: TypedPayload
      decisions: [PathEntry]
      outcome: StepOutcome
      work: [consumed units in kind 24 work-row order]
      closure_rounds
      failure: (workload_slot, stage, cause, residual_violations) | absent
      starts: [(workload_slot, stage, start_kind)]
      incumbent: step_ordinal | absent
    }]
    final_scan_work
    ending: RestartEnding
  }]
}
```

Fields encode in declaration order. Workload pairs follow slot order,
restarts follow ascending restart ordinal, and steps and per-step
decisions and starts follow execution order. Step ordinals start at zero.
An absent incumbent or delivered step points to its restart's seed.
Record every sampled `Learned` action and the applied owner decisions,
including decisions on a branch that fails to advance. The work row for
`rewrite_enumeration` records enumeration and static feasibility checks
in the scan before the step. `final_scan_work`
records the charge of the scan that ends the restart, or zero if the scan
reservation fails. `binding` pins the exact resolved kind 24 generator
binding through the ordinary DSE `CandidateGeneratorBindingIdentity`.
Record the start kind per invocation. When the owner reports start
dispositions per restart slot, use the disposition from the lowest restart
ordinal that reports one.

Use the path's root, reference, list, and byte-string framing. Encode the
binding identity as its 32 digest bytes, other integers as big-endian
`uint64`, optionals as a byte (`0` absent or `1` present) followed by the
value when present, and tags as one byte. The outcome tags follow the order
in [Step And Incumbent](#step-and-incumbent), starting at zero. Restart
ending tags are `ScanReservationCutoff` (0), `StepReservationCutoff` (1),
and `ExhaustedActions` (2). Failure causes use tags for owner proof (0),
owner incomplete (1), closure-round limit (2), and pinned realization
unmatched (3). The pinned realization unmatched cause uses the Spatial
stage, appends no tag, and has an empty residual-violations list. The
TechMapping owner-proof cause ends at the cause tag, followed by the
residual-violations list. Spatial and System owner-proof causes append
the respective `SpatialPnrInfeasibilityProofKind` or
`SystemPnrInfeasibilityProofKind` tag from
[Generation Outcomes And Candidate Completeness](spec-pnr.md#generation-outcomes-and-candidate-completeness).
An owner-incomplete cause for Spatial or System appends the incomplete-reason
wire tag from [Generation Outcomes And Candidate Completeness](spec-pnr.md#generation-outcomes-and-candidate-completeness).
For TechMapping, it appends the `IncompleteTechMappingGenerationReason` tag
`ProofNotEstablished` (0) or `MemoryOccurrenceAssignmentBudgetExceeded` (1).
Cap exhaustion that yields an incomplete outcome uses the same
owner-incomplete cause and owner reason tag under
[In-Process Invocation Controls](spec-pnr.md#in-process-invocation-controls).
Residual violations are ordered `(owner violation tag, exact value)` pairs
in the failing owner's registry order. PnR stage tags are TechMapping (0),
Spatial (1), and System (2). Start tags are carried (0), no carried start
available (1), profile starts cold (2), and carry rejected by owner (3).

The closed action tag set is Delete (0), Rewrite (16), and Move (17).

Anchor tags are AccCore (0), Spatial occurrence (1), realization (2),
graph execution (3), and root thread (4). Encode a hardware anchor by its
exact AccCore reference and, for a Spatial occurrence, its exact occurrence
reference. Encode a graph execution or realization anchor by slot ordinal
and exact rooted graph launch reference, followed by the exact realization
reference for a realization anchor. Encode a root thread anchor by slot
ordinal and exact `RootThreadLaunchRef`. In a realization anchor or Spatial
pin, encode the realization as the exact TechMapping root reference
followed by the `SpatialCorrectionTrace` anchor encoding from
[Decision Trace](spec-pnr-provider-learned-correction.md#decision-trace).
A Delete action tag is followed by the full tagged anchor encoding, either
AccCore tag 0 and its reference or Spatial occurrence tag 1 and both references.
Rewrite and Move use the corresponding lineage entry encodings. In a Move,
the move kind is Spatial (0) or System (1). After the workload slot ordinal,
a Spatial pin encodes the rooted launch, realization, target AccCore, target occurrence,
and optional instruction context, in that order. A System pin encodes the
root thread launch followed by the target AccCore. These references can
name transient roots that no longer exist once the search's transient store
is discarded. The trace therefore records every reference in a step entry,
including the anchors, rewrite parents, and pin subjects and targets, as
recorded data: the typed `ArtifactIdentity` and local-reference target bytes
in Common's wire framing, with no requirement that the target resolve.
Structural trace import checks that framing and never resolves step-entry
references through Common import. Exact parent resolution applies only to
the materialization path's entries (tags 13 through 16), as replay reaches
each one.
The trace identity uses the Common [Artifact Identity Contract](spec-full-stack-traceability.md#artifact-identity-contract).

Path replay reproduces the delivered root identities without inference
or PnR. A sampling in-loop profile may vary the search trace. In-loop
Mapping-provider decisions reach only unpublished carried schedules.
Kind 24 publishes its own trace under the [ML Inference
Boundary](spec-ml-boundary.md#inference-boundary).

## Worked Example

AccCores `a0` and `a1` attach the same 3×3 mesh `M`. In canonical slot
order, workload `A` launches `gA` from root thread `tA`, and workload `B`
launches `gB`. Both graphs run on `a1`. Switch `s5` carries
`gA`'s route from `p1` to `p6`. Another output of `s5` feeds
`s8.in_n`, unused by routes. VC FIFO `f2` has depth 4, reserves two
channels, and carries two selected logical nets in `gA`. `B` uses temporal
PEs `p3` and `p7`, each initially with four instruction slots. The seed
projection removes unrealized `a0` and eligible `s8`-side hardware and
shrinks `f2` to depth 2.

| Action | Re-solve and projection |
|---|---|
| `Delete(a1/s5)` | One `RemoveOccurrence` assigns `p1.out_e` to `p6.in_w` and the lowest-ordinal remaining admissible freed source to `s8.in_n`. `ReplaceSpatialAttachment` attaches `M1` to `a1`. Both slots rebase their TechMappings and re-close on `M1`. `A` releases the route through `s5`. System starts cold because `a0` still attaches `M`. The projection keeps the prior `s8` removal and FIFO shrink, and can save `s5`'s area after the two floor checks. |
| `Delete(a1/p3)` | Remove `p3` with complete rewiring and attach `M2`. `B` releases its `p3` placements. The rebased cover fails compute-context admission and Tech regeneration returns a Hall witness. `ResizeInstructionStores` raises `p7` to five slots, invalidates `A`'s closure on `M2`, and resumes re-solve from `A`. The projection prices the reduced PE inventory and larger store. |
| `SpatialMove(r in gB, (a1/p7, ctx 4))` | Pin the selected FU and context 4 in Spatial PnR, and pin the enclosing thread to `a1` and the rooted launch to the pinned invocation's frontier in System PnR. Carry releases `r` and the context's occupant. Only `B` runs PnR, using its existing TechMapping. An eligible PE made unrealized by the move can leave the projection. |
| `SystemMove(tA -> a0)` | Release and pin `A`'s thread to `a0`. Obtain a fresh cover and cold Spatial start on `M` before System PnR. The projection now keeps `a0` and can delete hardware on `a1` that only `gA` used. `Learned` and `RandomProposal` occupy this child even if energy rises. |
| `Rewrite(A, PureComputeFanoutRefactor::Factor{...})` | Apply the catalog decision to exact input `A`. Re-solve `A'` cold and check its projection tuple against `A`'s anchor. Debit the rewrite expansion cost in addition to normal search work. |

Every row pays one step unit, its actual carry and PnR work, and its
projection work. Each state's scan has a separate charge. If the last
row supplies the winning incumbent, replay its accepted hardware and
rewrite decisions plus final slack decisions. For example, the replay
can produce a System with `a0 -> M'` and `a1 -> M2'`, return
`{M', M2'}` in `modules` and `{A', B}` in `workloads`, and
retain `B` as an input. The two new Module edges and the `A'`
edge have parents `(base, A, B)`. The System edge also names
`M'` and `M2'`. The trace edge has no parents. Downstream evaluation
uses `(System, A')` against `A`'s floor and `(System, B)` against
`B`'s floor.

## Validation Anchors

* Exercise the worked example's decision sequences on a two-AccCore
  mesh. Independently verify the settled projection schedules and
  reproduce the delivered roots by path replay on another host without
  PnR.
* Exercise a tagged StrictFifo capacity shortfall that closes after
  the VC derivation, and verify the preserved reservation when the
  projection shrinks depth.
* Reproduce the trace with the same resolved `master_seed` and configuration
  in a fixed scoring runtime under deterministic in-loop views. Exercise
  two Spatial views through the same search implementation.
* Record work by stage, including projection rebase and FPA work, and
  the unused reservation. For views declaring carried-start use,
  compare carried and cold re-solve on the same children. The
  carried-start gate requires lower median work for carried re-solve.
* Exercise each static mask under identical training and deployed scans.
  Cover a refused erasure, loss of the last capable target for a launch,
  an unsupported pinned target, and a rewrite introducing an unsupported
  schema. Keep feasible alternatives when another AccCore can cover the
  launch after re-solve. Verify the scan reservation bounds the charged
  checks and that masked rows retain their native ordinals.
