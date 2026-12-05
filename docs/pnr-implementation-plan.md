# Spatial PnR Annealing Options Implementation Plan

## Goal Description

Enable direct Spatial PnR callers to independently select Greedy,
Force-directed, or Random initial placement, Movement-based, Swap-based, or
Unbinding-based annealing, and PathFinder or sequential capacity-constrained
routing. Extended policies resolve to ResolvedConfig 12.1 and run under
Spatial config 16.1 and annealing 2.1. Existing profiles, baseline search,
LearnedCorrection, and DSE keep their exact admitted versions and replay
behavior. Every published candidate passes independent Mapping verification.

The owning contracts are [Place And Route](spec-pnr.md#spatial-pnr),
[Builtin Mapping PnR Replay Profile](spec-pnr-provider-builtin.md),
[Resolved Configuration](spec-config-ssot.md#schema-ownership),
[DSE Candidate Generators](spec-dse-feedback.md#candidate-generators), and
[Learned Correction PnR](spec-pnr-provider-learned-correction.md).

## Acceptance Criteria

- AC-1: Profile resolution, serialization, and exact adoption preserve two
  canonical ResolvedConfig and Spatial view versions.
  - Positive tests: equivalent JSON/YAML and authored baseline defaults
    produce existing 12.0/16.0 bytes and identities. Extended choices, even
    with realization weight zero, produce fully flattened 12.1 and 16.1
    values. Round-trip both with their exact versions and digests. Exercise
    canonical null distance, zero distance, and an ordinary System policy in
    a 12.1 profile. Check independent selector tags, field order, and integer
    widths against the binary layout.
  - Negative tests: reject unknown kinds or fields, missing active strict
    fields, inactive fields, invalid Boolean or presence bytes, invalid
    integer ranges, zero required positive fields, option records on System
    or LearnedCorrection, baseline-equivalent 12.1 or 16.1, 12.1 with no
    record, 12.0 carrying options, and mismatched descriptors, digests, or
    trailing bytes. Keep the existing routing policy required and validated.

- AC-2: The DSE boundary admits exact 16.0 Spatial views under registry 3.5.
  - Positive tests: existing baseline Annealing and LearnedCorrection bindings,
    ranking seeds, and replay retain their identities and outputs. Resolve,
    store, and recover a 12.1 profile through a plan that consumes unrelated
    component views, with those views and their binding identities preserved.
  - Negative tests: plan resolution, plan admission, and binding adoption
    reject an extended projection or supplied 16.1 view for registered
    Spatial consumers before freeze, ranking, or candidate work. A plan
    requiring a 16.1 projection cannot substitute a prebound 16.0 policy.
    Cover kinds 0, 7, and 8 through their shared boundary and verify that
    kind 20 stays prospective with a 16.0 nested Spatial contract.

- AC-3: Initial placement applies the selected ordering inside the hard
  relation solve and accounts for one shared per-seed budget.
  - Positive tests: Greedy preserves its current order and soft passes.
    Force-directed uses checked `uint64` scores from synchronous prior-round
    placements, preserving multiplicity of eligible internal logical sink
    obligations and using canonical binding ties. Random permutes each
    canonical compute and memory list at every ordinal. Verify exact reverse
    Fisher–Yates and later-ordinal lazy attachment draws, including a
    requested final singleton. A hard attachment contradiction can backtrack
    into compute or memory choices using the full preferred order. The
    attachment preference re-solve and dependent memory initialization keep
    the hard placements fixed and use the remaining budget and stream.
  - Negative tests: graph boundaries, attachment-only endpoints, and edges
    within one realization add no attraction. The force round budget can
    exhaust before hard solve even on a no-branch problem. A hard-solve limit
    ends the restart incomplete. A preference re-solve limit uses the hard
    assignment as fallback. An observed stop, including during the
    preference re-solve, or score overflow retains typed accounting and
    yields no completed seed.

- AC-4: Movement and swaps use the specified distances, weighted class
  domains, deterministic samples, and atomic batches.
  - Positive tests: count occurrence hops on the undirected frozen topology,
    projecting FUs to parent PEs and including isolated vertices. Distance zero
    allows different bindings on one projected occurrence, and an exact
    positive boundary is inclusive. Exchange a fully occupied legal pair and
    rotate three donors where pairwise exchange cannot succeed. Exercise both
    rotation directions, same-kind translation into the first canonical
    recipient choice, the closing leg, canonical batch keys, and joint capacity
    release. With shared donor bindings, check the exact draw domain after
    excluding any participant whose donor has already been selected. Verify
    level-start movable counts, unchanged non-realization contributions, and
    equal formal work for movement and swap with zero realization weight.
  - Negative tests: a finite limit excludes disconnected or beyond-bound
    moves, empty anchors stay out of the draw, and empty swap arities and
    incompatible exchanges yield no candidate. A failed or identity batch
    consumes the proposal slot without an Acceptance draw. Rejection restores
    the full candidate and derived state. An accepted action resets inactive
    batch keys.

- AC-5: Unbinding samples and rebinds a bounded set of currently bound
  eligible realizations in one proposal.
  - Positive tests: verify the integer cap at start, intermediate and minimum
    temperatures, the degenerate schedule, calibration at `M`, and eligible
    count clamping. Use only stage-stream ordered removal draws. Rebind a
    mixed compute and memory selection with other decisions fixed, using
    minimum current domain, canonical ties, and current choice last. Check
    the specified caller-constraint and root-closed relations before Action
    reconciliation. Commit or discard the complete result atomically.
  - Negative tests: an empty class consumes no participant draws. The first
    hard-valid assignment can be the original and yields no candidate.
    Contradiction, per-probe exhaustion, failed reconciliation, and rejected
    proposals leave the prior state intact. Unbinding bypasses the inactive
    cache and makes no `AssignmentAttemptPerSeed` charge. An interrupted
    solve retains its actual work frontier and supplies no partial proposal.

- AC-6: Sequential Endpoint A* selects capacity-feasible branches under
  exact cost, labeling, tie, and no-route rules.
  - Positive tests: search around a capacity-blocked cheaper path, including
    reconverging prefixes for which only one claim state admits the suffix.
    Count distinct expanded labels, deduplicate repeated claims with the
    existing capacity semantics, and admit zero-increment reuse even in an
    already overused dimension. Exercise canonical claim/path ties, existing
    attachment frontier and progress-ready multi-target rules, and typed
    `Unreachable` when all fixed-constraint evidence holds. Cover a retained
    tree that can be re-entered from an earlier source. The chosen branch
    must start at the actual eligible graft point and have the same claims,
    cost, and path key inside Endpoint A* and at installation.
  - Negative tests: an order-dependent or capacity-filtered exhaustion
    yields `NonClosure` at the net or sweep boundary. Cost-range exhaustion,
    partial-tree dependencies, temporary omissions, and another net's route
    can prevent `Unreachable`; the exact caller cut is a fixed constraint.
    Preserve work-limit and internal-error types. The sweep charges zero
    negotiation and no-progress units. Perturb congestion, tag-pressure and
    packed-row prices through the net router and verify the same path ranking
    and branch cost.

- AC-7: Sequential routing makes one canonical, transactional sweep with
  scoped close-time validation.
  - Positive tests: release all rebuilt portions before searching, retain
    unaffected trees or portions for SingleSink and RootedSubtree, reserve
    completed trees before later nets, and apply existing capacity, route,
    tag, row, timing, and progress owners. An unrelated or unchanged
    pre-existing violation does not independently reject the sweep.
  - Negative tests: the canonical order can fail even when another order
    routes. A new affected tag conflict, unassigned tag, route-relation
    violation or handshake cycle, or increased affected tag-resident or
    packed-row overuse in any one domain, rolls back the sweep as
    `NonClosure`, including under temporary admission. Compare each domain
    independently and reject replacement of a violation by a new one at the
    same aggregate count. Hard split `t2s` conflicts trigger no deferral.
    Stop between nets restores the prior state and preserves endpoint work
    completed before the stop. Run a valid probe after rollback.

- AC-8: The direct restart uses its selected router through seed closure,
  calibration, search, local-transfer adoption, and ordinary global closure.
  - Positive tests: drive the normal `generateSpatialMappings` entry point,
    including all three selectors extended together, restart-zero preparation,
    and both completion goals. Exercise
    local transfer's incident routing scope and the common zero-search global
    closure fast path, including after repair. Exact repair and route
    lengthening continue under their specialized rules. The restart tail
    preserves incumbent handoff, repair dispatch, verification, and exact
    constraint admission.
  - Negative tests: a failed sweep never commits a partial route set. Seed
    closure may retain the verified unrouted initializer only when policy
    admits it. Search and ordinary final closure use the existing non-proving
    transition or work-limit reporting. Sequential seed arithmetic overflow
    preserves the internal error and the unconsumed seed slot. Repair-disabled
    closure, interruption, and independent verification failure retain their
    typed outcomes and publish no invalid candidate.

- AC-9: Replay, compatibility, and resource accounting enforce exact
  invocation identities and semantic work.
  - Positive tests: record existing 16.0/2.0 replay results before changing
    code, then compare canonical candidate order, outcome, and formal work
    on cold/warm and serial/parallel runs. Replay a 16.1/2.1 invocation
    across the same axes with exact inputs, pinned solver and timing profile,
    owner work limits, and publication cap. Use a positive memory grant
    that reduces the worker count and compare exhaustive results and work,
    or the first-verified canonical prefix with actual speculative work
    reported separately. Exercise an early restart-zero exit and choose a
    grant where the new scratch reservation changes worker admission.
    Keep freeze 2.28, objective 3.5, System 8.7, and
    LearnedCorrection view bytes, digest, trace replay, and baseline 2.0
    counterpart.
  - Negative tests: the direct replay boundary returns typed `InternalError`
    for a mismatched expected invocation, descriptor pair, or replayed formal
    result. Compare input identity before search and mismatched results before
    exposing replay success. Strict config adoption independently rejects a
    malformed view. Reject a 16.1 view as the learned annealing counterpart
    even when fields outside slot search match. Warm execution caches and
    worker restrictions preserve formal draws and work. The specified inactive
    Action cache retains its semantic behavior. A replay mismatch exposes no
    publication observer callbacks. An undersized positive worker grant
    selects serial execution under the current minimum. An unrepresentable
    new scratch bound yields a typed accounting error before reserving it.
    Exact input changes invalidate the appropriate key. Config options do not
    enter the identity of equal verified Mappings.

## Path Boundaries

### Upper Bound

Extend the native Spatial provider, exact configuration and artifact adoption,
and applicable DSE admission. Keep the existing independent verification,
artifact ownership, System policy, DSE registry 3.5, learned trace and corpus
contracts, exact repair, and route-lengthening semantics. Extended search is
reachable through the existing direct Spatial PnR API. The replay expectation
is invocation-local and takes inputs from the existing persistent artifact
families.

### Lower Bound

All three selectors compose on the direct provider entry point. Both exact
schema families and replay pairs work, baseline callers retain their behavior,
and extended choices survive projection into actual restart execution. DSE
enforces the 16.0 boundary in both live and adopted plans. Retained anchors
and the one-time evidence cover the specified success and failure cases.

### Allowed Choices

Use existing typed policies, deterministic streams, placement relation and
Action owners, work ledger, Endpoint A*, and Mapping verifier. Internal
container layout, sparse claim state representation, distance memoization,
and the API shape for exact descriptor selection are implementation choices.
Keep any memoization transparent to draws, ordering, and semantic work.

## Feasibility Hints and Suggestions

- Separate strict adoption from authoring normalization. The current JSON
  body has no top-level schema field. Pass the exact Artifact root descriptor
  from the manifest reader to strict adoption and infer the schema from record
  shape only for versionless resolved text. Use the selected descriptor for
  canonical persistence, `put`, `get`, identity, and the root reference.
  Review fixed-schema uses in product build, `loom-dse`, hardware reopen,
  and the manifest. Keep the registered DSE accessor pinned to 16.0, reject
  16.1 where profile projections become DSE node bindings, and preserve exact
  byte/digest validation on stored nodes. Explicitly require 16.0/2.0 in the
  correction counterpart validator before comparing the profile outside slot
  search. [Config parser](../lib/Config/ResolvedPnrConfigParser.cpp) ·
  [PnR config](../lib/PnR/PnrConfig.cpp) ·
  [Invocation manifest](../lib/DSE/InvocationManifest.cpp) ·
  [DSE plan](../lib/DSE/Plan.cpp) ·
  [Counterpart validator](../lib/PnR/CorrectionEnvironment/CorrectionEnvironmentView.cpp)
- Let a direct caller supply an in-memory replay expectation at the
  `generateSpatialMappings` boundary. Compare the exact invocation tuple,
  descriptor pair selected from the adopted view, timing, solver build,
  semantic limits, and publication cap before freeze. Reuse the generation
  path and compare canonical results, outcome, and formal work before reporting
  replay success. Derive first-verified formal work from the per-restart
  canonical prefix before aggregating actual work, which includes speculative
  suffixes. Hold replay observer notifications until the comparison passes
  and deliver the captured telemetry in canonical order. A stop during replay
  retains its typed interrupted outcome and actual frontier. Return the
  existing typed internal outcome on a replay mismatch. Keep the current
  correction trace entry and its pinned descriptor.
  Reuse frozen-cache framing, which already includes the view descriptor and
  digest. [Direct interface](../include/PnR/SpatialPnrGenerator.h) ·
  [Spatial owner](../lib/PnR/Generator/SpatialPnrGenerator.cpp) ·
  [Frozen identity](../lib/PnR/SpatialPnrProblemIdentity.cpp)
- Extend the relation solver with explicit 2.1 value ordering and decision
  phases. Current preferred ordering elevates only one choice and Greedy
  diversification builds an eager order. Keep both for Greedy. Existing
  hard propagation may prune before placement-first branching. Factor the
  attachment-only preference and dependent memory stages. Thread execution
  control into seed construction, check before the next round or admitted
  solver attempt, and distinguish a typed stop from an ordinary WorkLimit.
  Plan a force round before scoring and consume it when the round completes.
  Preserve the solver's existing assignment-attempt accounting at branch
  boundaries and preserve completed work plus any unconsumed frontier on
  interruption. Return the ledger through the seed result even on failure.
  [Relation solver](../lib/PnR/InitializerRelationSolver.cpp) ·
  [Initializer](../lib/PnR/SpatialCandidateInitializer.cpp) ·
  [Seed owner](../lib/PnR/SpatialCanonicalSeed.cpp)
- Keep static eligible participants separate from the currently legal
  movement domain. Execute the full canonical batch in the Action
  transaction. Its overlay precheck currently follows
  partial-candidate support. Reuse a shared caller-constraint and root-closed
  predicate from single-move legality for the 2.1 rebind/overlay path. Check
  joint load deltas after releasing the batch's old claims. For unbinding,
  restrict the solver explicitly to this relation subset with attachments
  fixed until ordinary Action reconciliation. A restricted contradiction or
  cap exhaustion completes the proposal without a candidate. An observed stop
  during the solve leaves that admitted proposal unconsumed; once the proposal
  domain finishes, consume its slot before route closure as in existing
  annealing. Use the shared ledger for the restart frontier and the internal
  solver budget for nested work. [Action domain](../lib/PnR/SpatialActionDomain.cpp) ·
  [Action executor](../lib/PnR/SpatialActionExecutor.cpp)
- Extend the timing-label machinery for sequential claim
  state while keeping the baseline dominance and queue ordering intact.
  A per-arc eligibility mask or a check after returning the cheapest path
  cannot enforce cumulative capacity or retain a feasible detour. Reuse the
  frozen resource projection, per-net claim refcounts, and the net router's
  fixed-constraint evidence. Use the same unpriced cost state in A* and branch
  recomputation. Apply claim/path ties in heap order, equivalent-label
  retention, and target selection. Seed all valid retained frontier points
  with their actual arrival, cut eligibility, and replication rules. A
  retained endpoint reached through a tentative prefix is represented by
  its own admissible frontier label, so the solver ranks and charges only
  the graft suffix. Carry enough path history to rule out repeated endpoints
  when constructing an installable branch, and include path legality in
  dominance. Keep the PathFinder graft path intact. [Endpoint router](../lib/PnR/EndpointRouter.cpp) ·
  [Net router](../lib/PnR/SpatialNetRouter.cpp) ·
  [Route tree](../lib/PnR/RouteTreeState.cpp)
- Capture affected-domain facts before the sweep releases routes, including
  implicit releases by surrounding Action setters. Compare staged facts while
  the move can roll back, before fail-fast close paths discard the staged
  evidence. Derive canonical facts from the tag owner's domain and net/segment
  keys, the row projection's buffer domain keys, the admitted route constraint
  and its selected operands, and the handshake owner's participating graph
  arcs and swept net keys. Compare per-domain overuse and typed fact identity
  using those owner keys, without relying on aggregate counts or ordinal
  positions that change during a move. Preserve ordinary close classification
  after the scoped comparison. [Tag assignment](../lib/PnR/SpatialTagAssignmentSummary.cpp) ·
  [Route constraints](../lib/PnR/SpatialRouteConstraintModel.cpp) ·
  [Route resources](../lib/PnR/SpatialRouteResourceState.cpp) ·
  [Move close](../lib/PnR/SpatialMoveTransaction.cpp)
- Thread the selected router through seed, annealing, and restart closure.
  Dispatch by execution context so exact repair, lengthening, and LearnedCorrection
  retain their current routing. Count sequential A* labels and their claim
  state, predecessor paths, distance tables, and batch key memory through
  checked bounds derived from the actual frozen domains and configured work.
  Combine the checked allowance with the retained-scratch estimate for worker
  admission. Include seed-local and later allocations even after an early
  restart-zero exit. Keep restart zero as the existing serial calibration
  prefix and preserve the one-worker floor for positive grants that cover
  fewer than two workers. Surface arithmetic overflow in the bound as the
  existing typed accounting error before reserving the unrepresentable
  scratch. Keep prepared seeds bound to exact config, frozen key, and ordinal,
  and charge a handoff once. Align sequential seed typed completion with the
  restart reducer before charging the seed, including overflow and interruption.
  [Canonical seed](../lib/PnR/SpatialCanonicalSeed.cpp) ·
  [Annealing search](../lib/PnR/SpatialAnnealingSearch.cpp) ·
  [Restart dispatch](../lib/PnR/Generator/SpatialPnrRestart.cpp) ·
  [Worker allocation](../lib/PnR/Generator/SpatialPnrExecution.cpp)

## Dependencies and Sequence

1. Capture baseline fixtures and inventory exact version consumers. Add the
   two Config/Spatial codecs and enforce the DSE boundary.
2. Establish shared optional distance and 2.1 initializer order. Build moves,
   swaps, and unbinding over the existing batch executor and PathFinder.
3. Add claim-aware endpoint search, then the single transactional sweep.
   Connect the selected router throughout direct restart execution and retain
   specialized routing in its owning contexts.
4. Run the retained anchors and one-time implementation exercises, then
   compare baseline and extended replay against the exact invocation pairs.

## Task Breakdown

| Task ID | Description | Target AC | Tag | Depends On |
| --- | --- | --- | --- | --- |
| T-1 | Capture HEAD baseline config/view digests, candidates and work for existing replay joints. Inventory Config persistence, direct replay, DSE binding, and allocator callers. | AC-1, AC-2, AC-9 | analyze | none |
| T-2 | Add Spatial-only selectors, strict versioned codecs and artifact descriptor plumbing. Implement exact direct replay expectation checks and pin the learned counterpart to 16.0/2.0. | AC-1, AC-9 | coding | T-1 |
| T-3 | Pin Spatial DSE descriptor accessors to 16.0. Enforce the exact version at profile-to-node resolution, plan admission, and binding adoption. Exercise unrelated 12.1 projection and recovery. | AC-2 | coding | T-2 |
| T-4 | Add lazy occurrence-hop projection, ordered initializer solving, role-specific draws, and seed-ledger propagation for force rounds, solver attempts, and stops in all initializer phases. | AC-3, AC-4 | coding | T-2 |
| T-5 | Add filtered moves and canonical two-/three-way batches. Exclude already selected donors before each draw, share hard relation scope, check joint claim release, and preserve class counts, cache keys, and transactional acceptance. | AC-4 | coding | T-4 |
| T-6 | Add stage-aware unbinding and a bounded solve with scoped relations and fixed attachments. Reconcile final bindings in one batch and preserve the proposal work frontier when stopped. | AC-5 | coding | T-4, T-5 |
| T-7 | Add claim-state Endpoint A*, complete canonical label/target ties, identical unpriced branch recomputation, and net-router no-route evidence and expansion counts. | AC-6 | coding | T-2 |
| T-8 | Add the canonical sweep and partial-scope release/retention, capture owner-domain facts before release, compare staged deltas before commit, and roll back the whole sweep on failure. | AC-6, AC-7 | coding | T-7 |
| T-9 | Wire the router through seed, both annealing stages, local adoption, and final closure. Check fast path, typed seed and tail completion, worst-case scratch reservation even after early exit, and normal publication. | AC-7, AC-8, AC-9 | coding | T-4, T-5, T-6, T-8 |
| T-10 | Extend retained joints for config, DSE, shared donors, rollback, sequential detours, normal composition, and replay including a worker-reducing memory grant. | AC-1, AC-2, AC-4, AC-6, AC-7, AC-8, AC-9 | coding | T-3, T-9 |
| T-11 | Run the one-time draw, distance, force-budget, cap, unbinding and zero-weight checks plus targeted and full regressions. Record exact commands, outcomes, and worker/build capabilities. | AC-1, AC-2, AC-3, AC-4, AC-5, AC-6, AC-7, AC-8, AC-9 | analyze | T-10 |

## Lead-Reviewer Deliberation

Independent raw analysis confirmed the capacity-label issue, the difference
between static eligibility and legal moves, exact initializer draw and budget
behavior, and the version-sensitive artifact and replay boundaries. The plan
uses version-specific config adoption, placement-first decisions with ordinary
hard propagation, invocation-local replay checking, and a bounded net-router
sweep.
[analyze-updated-pnr-spec](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3A383f0eac-e1f2-4537-bf0a-c31e78424e7f%3Adelegate-task%3Ahmz-pnr-updated-spec-analysis)

Discussion pass 1 reviewed SHA-256
`2da0aee3372eae3cc7dc6a2e47f7e5edc73c845109cc8b3129047c24bbb54e86`.
It agreed on scope and core reuse, and requested these amendments.
[review-pnr-implementation-plan](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3A383f0eac-e1f2-4537-bf0a-c31e78424e7f%3Adelegate-task%3Ahmz-pnr-discussion-1)

- REV-01 is addressed by the explicit direct expected-replay boundary and
  typed mismatch cases in AC-9 and T-2.
- REV-02 is addressed by exact artifact schema propagation, a fixed learned
  counterpart and DSE codec, and separate profile-to-node admission checks.
- REV-03 is addressed by the initialization and proposal work boundaries,
  interruption cases, and sequential seed completion classification.
- REV-04 is addressed by the shared relation predicate, joint claim release,
  and fixed attachment choices in T-5 and T-6.
- REV-05 is addressed by exact unpriced branch recomputation, scoped
  no-route evidence, and tie ordering at all three selection points.
- REV-06 is addressed by pre-release owner-domain facts, staged comparisons,
  equal-count violation replacement, and rollback followed by a valid probe.
- REV-07 is addressed by early-exit-safe scratch bounds, worker-grant replay,
  and the distinction between warm caches and the specified inactive cache.

Added a direct run combining all three extended selectors. The user resolved
DEC-3 and the shared-donor draw case is covered in AC-4 and T-5/T-10.

Discussion pass 2 reviewed SHA-256
`0ca0f7835f9e2f2341e64614779502dc96eb980d21173ce02e00613dcc11d97d`.
It confirmed REV-02 through REV-04 and the resolved user decisions. It
requested local refinements to REV-01, REV-05, REV-06, and REV-07. The saved
plan now specifies the canonical replay prefix and observer boundary, graft
suffix path state, owner-keyed staged violation comparisons, and early-exit
worker reservation with the existing serial minimum. These refinements keep
the implementation scope and dependencies of the first review.
[recheck-pnr-implementation-plan](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3A383f0eac-e1f2-4537-bf0a-c31e78424e7f%3Adelegate-task%3Ahmz-pnr-discussion-2)

### Final Council Review

Claude Opus 5.5 returned **APPROVE** for saved plan SHA-256
`9e75af970aac0b717c6087009d3ea05956e10c885ddb044aa8629f94a05b3952`.
The reviewer verified the source appendix byte for byte, all nine criteria
and their task coverage, and the replay, routing, rollback, and worker
reservation amendments. Required findings were closed. Optional suggestions
are recorded in Implementation Notes. The hash identifies the saved candidate
before this review record and the optional notes were added.
[council-review-pnr-plan](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3A383f0eac-e1f2-4537-bf0a-c31e78424e7f%3Adelegate-task%3Ahmz-pnr-final-council-1)

### Convergence Status

`converged`. Ready for implementation. All required review findings and
all three user decisions are resolved.

## Pending User Decisions

None. The following decisions are resolved.

- DEC-1: Resolved. Spatial 16.1 is direct-only. DSE keeps its exact 16.0
  contracts under registry 3.5.
- DEC-2: Resolved. Force-directed attraction uses compute and memory
  realization connections. The revised spec defines distinct endpoints and
  multiplicity.
- DEC-3: Resolved. Exclude participants whose donor binding matches an
  already selected donor before each draw. Keep the remaining realization
  order and apply the existing empty-domain rule when filtering removes all
  choices. This fixes the bounded draw sequence for shared-memory placements.

## Implementation Notes

- Use the repository's anchor-level test approach. Extend the config and DSE
  joints in `test/pnr/PnrConfigTest.cpp`, `test/dse/ResolvedConfigViewTest.cpp`,
  and `test/dse/invocation_manifest.test`. Prefer existing Action, candidate,
  and closure fixtures for full-occupancy, rotation, rollback, and sequential
  routing. Keep one-time checks as implementation evidence without a
  separate retained fixture for each choice.
- Start with `make doctor`. Planning preflight passed with the shared
  pinned Clang 24 on `PATH`; the ambient compiler was Clang 14. Use the
  worktree's `llvm_build/bin` from `make doctor` for the pinned compiler.
  Run the focused lit cases via
  `make test LIT_OPTS='--filter=(pnr_config|resolved_config_view|invocation_manifest|initializer_relation_solver|spatial_action_proposal|partial_candidate|endpoint_router|routing_negotiation|spatial_candidate_annealing|root_complete_spatial_pnr|correction_environment|correction_policy_dse|correction_evaluation)'`.
  Add the new anchor test names to the filter when applicable. Run `make test`
  for the full regression and report any capability-dependent skips. Run the
  learned replay anchors with the repo's configured inference capability.
- Record planned/consumed vectors, exact view bytes and digests, output
  references, and canonical outcomes. Test rollback with independent candidate
  and route projection reconstruction, including caches after a subsequent
  valid probe. Preserve the 2.0 reservation ceiling and first-verified work
  semantics. Keep workflow review metadata out of product sources.
- Optional council hints H-1 and H-2 suggest checking that interrupted replay
  leaves observer notifications buffered and that the 16.0/2.0 path reserves
  zero scratch for the new sequential, distance, and batch-key state.
- Optional council hints H-3 and H-4 suggest documenting the stable identity
  of a tag conflict across segment rebuilds and deriving a checked sequential
  label bound from the source frontier, expansion limit, maximum outgoing
  arcs, and per-label claim and path storage.

## Original Design Draft

The unchanged working-copy diff below is the revised source at
`8962f29d100f2ba1823f3871906142da3b94de6d`. Its SHA-256 is
`c5046014906c53771359d8cd899b3b9fea5767d0a2b5948782ce5f92ca773fb2`.
The user resumed planning against this revision after choosing direct-only
16.1 in DSE scope and compute/memory-only force attraction. After reading
the revised draft, the user specified that duplicate donors are excluded
before each draw. See DEC-3 for the exact replay interpretation.

````diff
diff --git a/docs/spec-config-ssot.md b/docs/spec-config-ssot.md
index 9cb786464..e19a52335 100644
--- a/docs/spec-config-ssot.md
+++ b/docs/spec-config-ssot.md
@@ -196,7 +196,7 @@ compatible extension. The ResolvedConfig schema owns the canonical composition
 of component domains. Each domain owner defines its fields, types, units,
 defaults, validation rules, and semantic effect exactly once.
 
-The current schema is `loom.config.resolved 12.0`. Version 2.0 was an
+The current schema is `loom.config.resolved 12.1`. Version 2.0 was an
 incompatible replacement for the earlier provisional schema: it removed the
 authoring-only `config_id`, the free global `addr_bits`, `index_width`, and
 `mem_bus_width` knobs, the string `ranking_policy`, and the floating-point
@@ -428,6 +428,56 @@ timing level into a throughput level that precedes a latency level. The
 preset resolves to the `annealing` arm. Ordinary parsing does not accept an
 11.6 profile as current.
 
+Version 12.1 compatibly adds the optional typed Spatial
+`search_policy.slot_search.annealing_options` record. Its three selectors
+and their active fields are:
+
+| Selector | Kind | Additional fields |
+|---|---|---|
+| `initial_placement` | `greedy` | None |
+| `initial_placement` | `force_directed` | Positive `uint32` `force_iterations` |
+| `initial_placement` | `random` | None |
+| `algorithm` | `movement_based` | Optional `uint32` `maximum_distance` |
+| `algorithm` | `swap_based` | Optional `uint32` `maximum_distance`, Boolean `allow_3_swap` |
+| `algorithm` | `unbinding_based` | Positive `uint32` `max_unbindings` |
+| `routing` | `pathfinder` | None |
+| `routing` | `sequential_capacity_constrained` | None |
+
+Each selector is a record with a `kind` plus its active fields. When
+authoring a custom profile, omitted selectors resolve to `greedy`,
+`movement_based`, and `pathfinder` respectively. Omitted
+`maximum_distance` resolves to an unrestricted neighborhood and omitted
+`allow_3_swap` defaults to false. A distance of zero admits
+same-occurrence moves only. The two positive fields are required when
+their corresponding kind is selected. Fields for inactive kinds are
+invalid. `annealing_options` is valid only inside the Spatial Annealing slot
+record; reject the field inside a LearnedCorrection slot or System search
+policy. A complete profile may still contain its ordinary System policy.
+
+Baseline equivalence is syntactic: greedy, movement_based with absent or
+null distance, and pathfinder. Do not simplify using graph diameter, weights,
+or other invocation inputs. Inert options with zero realization weight remain
+valid and retain their selected identity. Authoring accepts explicit null
+distance as unrestricted. The resolver emits the least supported version
+representing the selected profile; 12.1 is the latest supported version.
+Strict adoption rejects annealing_options in 12.0 and baseline-equal option
+records in 12.1 or Spatial 16.1.
+
+An authored selection equivalent to the baseline resolves to the existing
+12.0 form, as do builtin presets and existing 12.0 profiles. Other
+selections resolve to 12.1 and flatten all three selectors and active
+fields into `annealing_options`. Canonical 12.1 JSON uses `null` for an
+unrestricted distance in an active movement or swap record. Strict
+adoption uses the exact schema indicated by the payload. The Spatial
+component projector emits the applicable 16.0 or 16.1 view as defined by
+[Spatial Slot Search](spec-pnr-provider-builtin.md#spatial-slot-search).
+[Simulated Annealing](spec-pnr-provider-builtin.md#simulated-annealing)
+owns the algorithms and work accounting.
+
+The 16.1 projection is for direct Spatial PnR invocation. A DSE plan that
+consumes the Spatial PnR policy must satisfy the 16.0 contract in
+[Candidate Generators](spec-dse-feedback.md#candidate-generators).
+
 ResolvedConfig does not promote runtime feedback or duplicate its provenance.
 Feedback remains invocation-local until the Mapping owner verifies replayed
 Evidence, complete certificate anchors, and the exact Request-scoped
@@ -771,6 +821,14 @@ licenses may determine whether an attempt completes but not its formal result.
 
 ## Validation Anchors
 
+The annealing-options config joint covers baseline authoring byte identity
+with 12.0/16.0 and canonical round-trip of both versions (including null
+unrestricted distance). It rejects inactive fields, options under
+LearnedCorrection or System, baseline-equal 12.1/16.1 payloads, omitted strict
+12.1 selectors or active fields, an absent record in 12.1, and zero
+positive-field values. A complete
+profile with Spatial options and an ordinary System policy remains valid.
+
 Stable tests cover:
 
 * a builtin or one-parent profile resolves to one flattened canonical object;
diff --git a/docs/spec-dse-feedback.md b/docs/spec-dse-feedback.md
index f6e18670e..af28eff97 100644
--- a/docs/spec-dse-feedback.md
+++ b/docs/spec-dse-feedback.md
@@ -2353,10 +2353,14 @@ The bundle is an ordinary exact Artifact plan input.
 The root-complete adapter preserves the resolved completion goal. Under
 `ExhaustConfiguredWork`, it may construct an initial routed candidate for each
 prepared `T`, rank those candidates through the selected Spatial objective,
-and traverse the resulting complete quality order. Under `LearnedCorrection`
-this is the **learned ranking path**:
-
-* the adapter builds the ordinal-zero builtin seed for each prepared `T`;
+and traverse the resulting complete quality order. For Annealing, the seed
+uses Greedy initialization and PathFinder closure with the exact streams and
+budgets of formal restart zero. A transferred seed is charged once by the
+restart owner. Under `LearnedCorrection` this is the **learned ranking path**:
+
+* the adapter builds the ordinal-zero builtin seed for each prepared `T`,
+  using Greedy initialization and PathFinder closure; a LearnedCorrection
+  config carries no annealing options;
 * it ranks the prepared `T` by that seed's selected Spatial objective;
 * it never transfers the seed, so learned restart zero starts empty; and
 * it charges the seed as executed ranking work, as for any seed it does not
@@ -3135,6 +3139,16 @@ the PnR correction-step work row. Kind 20 declares the same slot and trace
 output when it is registered. Registry references earlier than 3.5 are
 unsupported.
 
+Every DSE generator contract that consumes a Spatial PnR component view
+requires `loom.spatial_pnr.config.16.0`. This applies to kinds 0, 7, and 8
+and to the nested Spatial view of kind 20 once that kind is registered.
+Plan resolution rejects a node whose Spatial projection requires 16.1.
+Plan admission and generator binding adoption reject a supplied 16.1 view
+before ranking or candidate work. A 12.1 profile may supply other component
+views to DSE nodes that do not consume its Spatial PnR policy. The extended
+Annealing slot is available through direct
+[Spatial PnR](spec-pnr.md#spatial-pnr) invocation.
+
 Kind 0 (implementation semantic identity
 `loom.mapping.spatial_pnr.generator.v24`) and kind 7
 (`loom.mapping.root_complete_spatial_pnr.generator.v36`) declare the
@@ -5188,6 +5202,11 @@ Only these stable semantic anchors belong at this boundary:
 - Candidate Generator admission rejects a missing slot, wrong cardinality,
   incompatible contract, or unreadable Artifact/Blob closure before external
   `prepare` is entered.
+- Generator bindings and replay admit the existing Spatial 16.0 views for
+  baseline Annealing and LearnedCorrection. Plan resolution rejects a
+  Spatial-consuming node that requires 16.1, and binding adoption rejects
+  a supplied 16.1 view before candidate work. A 12.1 profile can still
+  resolve nodes that consume only other component views.
 - Equal admitted closure and local binding produce byte-identical bundles;
   `prepare`, caller execution, and `import` remain independently callable and
   expose no Job, scheduler, or process handle.
diff --git a/docs/spec-pnr-provider-builtin.md b/docs/spec-pnr-provider-builtin.md
index faa6ffa7b..44985bc93 100644
--- a/docs/spec-pnr-provider-builtin.md
+++ b/docs/spec-pnr-provider-builtin.md
@@ -27,13 +27,19 @@ Any incompatible change to finite domain construction, formal candidate order,
 work consumption, PRNG use, routing cost, repair extraction, or publication
 requires changing the descriptor that owns that behavior.
 The Spatial annealing descriptor versions slot search behavior for the builtin
-arm. Version 2.0 introduces the fixed calibration reservation ceiling.
+arm. Version 2.0 introduces the fixed calibration reservation ceiling. The
+config and annealing descriptors in the tuple above identify the baseline.
+Spatial invocations with [annealing options](#simulated-annealing) use the
+pair `loom.spatial_pnr.config.16.1` and `loom.spatial_pnr.annealing 2.1`.
+The two pairs are adopted and replayed by their exact descriptors. Annealing
+2.1 owns the new sequential-sweep, batch, and unbinding outcome behavior;
+freeze 2.28 retains its existing typed outcome vocabulary. The residual-capacity
+Unreachable evidence condition is vacuous on every baseline 2.0 path.
 
 ## Spatial Slot Search
 
-The Spatial search policy of `loom.spatial_pnr.config.16.0` holds a closed
-slot-search union. The slot search is the work a Spatial restart slot does
-from its start until the incumbent handoff:
+The Spatial search policy holds a closed slot-search union. A slot search
+runs from the start of a Spatial restart slot until incumbent handoff.
 
 ```text
 ResolvedSpatialPnrSlotSearch =
@@ -66,13 +72,36 @@ the annealing record, each in its 15.x field order; for `LearnedCorrection`,
 `step_limit_floor`, `steps_per_anchor`, and `no_progress_step_limit` as
 big-endian `uint64`.
 
+Config 16.1 extends tag 0 with the three typed option records below, encoded
+after the existing annealing record in the order **Initial Placement**,
+**Annealing Algorithm**, **Routing Options**. Each record begins with a
+big-endian `uint32` tag in the order its choices are specified below, starting
+at zero. The force-directed arm appends `force_iterations` as a big-endian
+`uint32`. The movement and swap arms append a one-byte distance presence
+flag (zero or one), followed, when present, by the big-endian `uint32`
+`maximum_distance`. Swap then appends `allow_3_swap` as a one-byte Boolean
+(zero or one). The unbinding arm appends `max_unbindings` as a big-endian
+`uint32`. The greedy, random, PathFinder, and sequential arms carry only
+their tags. All other config fields retain their 16.0 order and encoding. Config 16.1
+rejects tag 1 (LearnedCorrection). The existing search_policy.routing record
+remains required and validated, including its negotiation and no-progress
+limits; specialized repair and lengthening retain their existing use of it.
+
+ResolvedConfig 12.0 projects to config 16.0 and annealing 2.0; 12.1 projects
+to 16.1 and 2.1. Config 16.1 adoption rejects baseline-equal records as
+[Resolved Configuration](spec-config-ssot.md) defines.
+The LearnedCorrection arm and its
+corpus and evaluation baseline use their existing 16.0 views. In particular,
+the learner's pinned annealing counterpart uses the baseline 2.0 descriptor.
+
 The `Annealing` arm is this document's relation initialization, coupled
 initial route closure, and transactional annealing. The `LearnedCorrection`
 arm replaces all three: a learned policy builds the mapping from an empty
 start and corrects it, as
 [Learned Correction PnR Profile](spec-pnr-provider-learned-correction.md)
-owns. Every other Spatial stage in this document, from incumbent handoff
-through verification, applies to both arms unchanged.
+owns. Both arms use the same restart tail. Ordinary global routing in that
+tail uses the router selected for an Annealing slot and the existing PathFinder
+policy for a LearnedCorrection slot.
 
 The System search policy of `loom.system_pnr.config.8.7` keeps its own
 action-proposal and annealing records and has no slot-search union.
@@ -82,7 +111,7 @@ action-proposal and annealing records and has no slot-search union.
 | Capability | Spatial provider | System provider |
 |---|---|---|
 | Graph domain | Exact TechMapping input | Hierarchical immutable SpatialMappings |
-| Negotiated routing | PathFinder | PathFinder or DualSubgradient |
+| Routing selection | PathFinder for both arms, with sequential capacity-constrained routing also available for Annealing | PathFinder or DualSubgradient |
 | Coupled binding and routing Actions | Yes | Yes |
 | Best feasible incumbent | Yes | Yes |
 | Final global routing closure | Required | Required |
@@ -228,9 +257,12 @@ reported there.
 
 In Spatial PnR, only the `LearnedCorrection` stage charges `CorrectionStep`,
 only the `Annealing` stage charges the calibration, temperature-level, and
-proposal units, and
-only relation initialization charges `AssignmentAttemptPerSeed`. Each
-restart slot of either arm plans and consumes one `SeedAttempt`.
+proposal units, and only relation initialization charges
+`AssignmentAttemptPerSeed`. An unbinding
+proposal uses `assignment_attempt_limit_per_seed` as its per-probe relation
+solver cap. That search is charged to the enclosing calibration or proposal
+unit, like other Action reconciliation work. Each restart slot of either arm
+plans and consumes one `SeedAttempt`.
 System PnR never charges `CorrectionStep`. A unit that is not charged reports
 zero planned and zero consumed.
 
@@ -320,7 +352,9 @@ Failure to reserve the calibration sample storage reports resource exhaustion
 with the `Annealing` owner. Other allocation failures in annealing terminate
 the process.
 Root-complete exhaustive ranking may transfer its already constructed
-ordinal-zero seed to this same owner; the handoff is consumed once and its
+ordinal-zero seed to this same owner. It must use the exact placement,
+router, streams, and budgets of the selected formal Annealing restart zero;
+the handoff is consumed once and its
 initializer and routing work is charged once. The formal owner still performs
 the normal candidate verification. A failed transferred seed retains its typed
 failure and is classified by the formal restart owner without a cold retry.
@@ -363,12 +397,12 @@ place. The same count applies in replay. Worker allocation and host-process
 observations cannot change restart streams or candidate identity; scheduling
 and speculative cancellation affect actual work, which is recorded in full.
 
-Each slot executes:
+Each Annealing slot executes the following stages.
 
 ```text
-canonical relation initialization
+selected initial placement
   -> coupled initial route closure
-  -> transactional annealing
+  -> selected annealing algorithm
   -> incumbent handoff (best feasible, else best fully routed, else terminal)
   -> bounded repair/global-closure loop
   -> route lengthening
@@ -380,11 +414,102 @@ terminate the invocation only when its proof covers the complete admitted
 domain. Other slot failures are retained as typed incomplete results while
 independent slots continue.
 
-### Relation Initialization
-
-Initialization uses minimum-current-domain first and canonical typed-key
-tie-breaking. Attempt zero uses canonical value order. Later attempts use a
-without-replacement permutation from the restart's initializer stream.
+### Simulated Annealing
+
+A Spatial Annealing slot selects initial placement, a realization-binding
+neighborhood, and routing independently. The baseline selects Greedy,
+Movement-based with no distance limit, and PathFinder. Calibration and search
+use the same selected neighborhood and router.
+
+#### Initial Placement
+
+##### Relation Initialization
+
+All three modes use the same hard relation solver and assignment-attempt
+budget. The solver chooses the minimum current domain first, breaking ties
+by canonical typed key. Placement preferences order choices within each
+domain.
+
+1. **Greedy** uses the existing relation initialization. Restart ordinal zero uses
+   canonical value order. Later restart ordinals use a without-replacement
+   permutation from the restart's initializer stream. The existing soft
+   preference passes apply.
+2. **Force-directed** ranks compute and memory bindings by attraction
+   along logical source-to-sink connections and repulsion from other
+   realizations provisionally at the destination occurrence. Start with each
+   realization's first binding in canonical value order on restart ordinal zero
+   and in seeded permutation order on later restart ordinals. Run exactly
+   `force_iterations` synchronous rounds. Each round ranks each
+   realization's choices by the number of disconnected incident connections,
+   then by the sum of finite incident hop distances plus the number of
+   other realizations at the destination. Compute all scores against the
+   previous round's provisional bindings, using the placement distance
+   defined below, and break ties by canonical binding key. The first choice
+   in each ranking supplies the next provisional binding. The hard
+   relation solver uses the last round's ranked choices as its preferences.
+3. **Random** permutes each canonical compute and memory choice list
+   without replacement through the initializer stream, including on
+   restart ordinal zero. Each restart generates permutations in canonical
+   realization order and uses them throughout its bounded solve.
+
+For force-directed later restart ordinals and every random restart, visit realizations
+in canonical typed-key order. Permute each canonical choice list by reverse
+Fisher-Yates: for indices `i = n - 1` down through one, swap entries `i`
+and `nextBounded(i + 1)` using the initializer stream. Empty and singleton
+lists consume no draws. This rule does not change the baseline Greedy stream.
+
+Force-directed and random disable compute and memory value-order preferences
+(topology, locality, and Temporal scheduling). Attachment port spread and RegFIFO
+reuse still apply as specified below; local-transfer FU refinement is skipped. Each
+force-directed round charges one `AssignmentAttemptPerSeed` before executing,
+from the same per-seed budget as the hard solve; exhaustion ends initialization
+incomplete. This unit is a deterministic semantic-work charge, not an
+estimate of equal runtime per round and solver assignment. If force_iterations
+exhausts the per-seed assignment budget, no hard solve can begin and the
+restart is incomplete; resolution accepts this bounded but unproductive
+configuration. Observe ExecutionControlView stops between rounds and between
+solver attempts. Attraction counts one connection per logical sink obligation
+whose source and sink belong to distinct compute or memory realizations; graph
+boundary and attachment-only endpoints contribute no attraction. Multiplicity
+is preserved. Initial permutations precede the solve and are not regenerated
+by it.
+
+Both force-directed score components have unsigned 64-bit range
+`0..2^64-1`: the disconnected-obligation count and the finite-distance sum
+plus destination occupancy. Check every addition against that fixed range,
+regardless of the host accumulator width. Overflow reports typed InternalError and
+terminates the slot without a candidate. Rounds use checked integer scores and begin
+with nonempty admitted domains. Provisional choices may share resources.
+The relation solver determines which complete assignment satisfies the hard
+relations. Force-directed and random use one hard solve containing compute,
+memory, and attachment decisions. The hard solver uses the full ranked or
+permuted compute/memory lists restricted to the current domain, not merely
+a preferred first choice. It visits attachments after compute and memory;
+an attachment contradiction may backtrack into those earlier decisions.
+At restart ordinal zero, attachment choices use canonical order. At later
+restart ordinals, on each attachment solver visit, construct its choice order
+lazily from the current canonical active domain: only when the solver needs
+the next value, draw `nextBounded(remaining_count)` and remove that drawn
+entry with order preserved, including a draw for a requested final singleton.
+When the visit ends through success or backtracking, consume no draws for
+unrequested remaining entries. These draws use the
+initializer stream after the placement permutations.
+
+After a complete hard assignment, fix its compute and memory choices for all
+later initializer stages; no local-transfer FU refinement (substituting a
+different FU on the same PE and context to enable local transfer) may move them.
+The attachment-preference pass favors spreading compatible attachments
+across ports and reusing compatible existing RegFIFO selections; these are
+soft value-order preferences that cannot remove hard-admitted values.
+Run Greedy's port-spread and RegFIFO-reuse attachment-preference re-solve with
+those choices fixed, retaining the hard assignment as the fallback. Its
+restart-zero tie preference is canonical; on later restart ordinals it uses
+the attachment choice in that hard assignment. WorkLimit in this optional
+preference re-solve adopts the hard assignment; WorkLimit in the initial
+hard solve ends initialization incomplete. Neither path resets the shared
+assignment-attempt budget. Then run the existing dependent memory plan,
+dispatch, and exposure initialization with its Greedy restart-ordinal rule
+and the remaining initializer stream, without moving the fixed placements.
 
 The hard root model contains:
 
@@ -403,12 +528,152 @@ root solver first closes compute and memory choices, then attachment choices,
 while preserving a legal external route fallback for every optional local
 transfer.
 
-### Coupled Actions And Incumbents
+#### Annealing Algorithm
+
+The option selects the realization-binding neighborhood used by the
+existing weighted Action proposal. The transport-routing and resource-
+allocation classes retain their existing proposal rules.
+
+1. **Movement-based** proposes one realization binding at a time using
+   the existing Action domain and sampling order. A configured
+   `maximum_distance` filters candidate destinations before sampling.
+2. **Swap-based** includes the movement proposals and exchanges of two
+   distinct occupied bindings. With `allow_3_swap`, it also includes both
+   directed rotations of three distinct occupied bindings. Each
+   participant must admit its proposed destination and the complete
+   exchange must satisfy the applicable hard relations. Compare the
+   resulting binding capacity claims jointly so each participant's old
+   claim is released in the same transaction. After selecting the
+   realization-binding class, draw uniformly from the enabled arities
+   in order (move, two-way exchange, optional three-way rotation), using
+   the enclosing Calibration or ActionProposal stream. For an
+   exchange, draw the first participant from the canonically ordered bound
+   eligible participants. Draw each next participant from that same order
+   with earlier participants and choices outside the distance bound
+   removed. Each participant in draw order takes the next participant's
+   binding, and the last takes the first participant's binding. Filter the
+   final draw by the distance bound on the closing leg too. If a draw has
+   an empty domain, or the resulting exchange fails joint binding checks,
+   the proposal yields no candidate. This samples both rotation directions
+   with one bounded sequence of draws per proposal.
+3. **Unbinding-based** draws a count uniformly from one through the
+   temperature-dependent cap below. Sample that many distinct, currently
+   bound and movable realization bindings without replacement from their
+   canonical order. Temporarily release those bindings and solve for new
+   choices jointly, with the other realization bindings fixed. Reconcile
+   dependent attachments and allocations with the existing Action closure.
+   A failed or exhausted rebind, or a result identical to the current
+   state, yields no candidate. A successful complete rebind is one
+   proposal.
+
+For swap and unbinding selection, an eligible participant is a currently
+bound realization with at least one different statically admitted choice,
+before pruning choices blocked by other current bindings. For movement,
+rebuild anchors after distance filtering and drop empty anchors before drawing.
+For swap and unbinding, `ProposalPerMovableDecision` counts these eligible
+realization participants; for movement its realization contribution counts
+the filtered move anchors. Only the realization contribution changes. Keep
+the existing transport and allocation movable-decision counts unchanged,
+including counting each external net once despite extra sink witness anchors.
+Evaluate these counts at each temperature-level start against the current
+state. Calibration uses its fixed calibration_proposal_count instead of a
+movable-decision count. Apply the existing positive-weight gate to each class
+before summing: a
+zero-weight class contributes zero movable decisions and never enters the
+weighted draw. The realization
+class participates in the weighted draw whenever this participant set is
+nonempty, even if there are no legal single moves. A selected empty move
+arity yields no candidate. The following donor, same-kind, admission, and
+closing-leg filters apply only to exchanges and rotations. A donor binding denotes its physical FU or memory
+occurrence and resident context selection; translate that destination into
+the recipient's own admitted choice. If multiple admitted choices match
+that occurrence and context selection, choose the first in canonical value
+order, including owner-local refinement keys in that order. Restrict each next-participant domain to the same realization kind and to
+participants whose current binding, translated, is admitted by the previous participant;
+apply admission and distance checks to the closing leg on the final draw.
+For unbinding, each draw removes only previously selected participants;
+compute and memory realizations may be released together, without donor,
+same-kind, distance, or closing-leg filtering.
+Sample participants with sequential `nextBounded(remaining_count)` draws and
+order-preserving removal from the canonical list. An empty participant set
+excludes the class before the weighted draw and consumes no participant draws.
+
+Composite proposals are ActionBatches applied through the same batch probe
+contract as LearnedCorrection exchange resolution, sorted by canonical anchor
+key. Their inactive-action key is the ordered sequence of typed anchor and
+recipient-local destination keys. A batch is an identity exactly when every
+final choice equals its current choice. Use the existing probe outcome classification for the entire batch. The
+inactive cache starts empty at search start, records transition failures and
+semantic no-ops, and is cleared after every accepted action. Apply that
+lifetime to batch keys too; failed or
+identity batches consume the enclosing proposal slot without an Acceptance draw. Unbinding probes are neither looked up in nor recorded to the inactive cache,
+including failed or exhausted
+rebinds without final choices. No partial action is published or cached as an
+accepted batch.
+
+Unbinding uses minimum-current-domain variable order with canonical typed-key
+ties and canonical value order with the current choice moved last in each
+released domain, without soft preference passes or additional
+random draws. The joint solve has only released realization decisions as variables.
+All other decisions, including PortAttachment decisions, stay at their current
+values. Evaluate exactly the caller-constraint and root-closed relations used
+by the existing single-move legality check. After the solve, the existing
+Action closure reconciles dependent attachments and allocations. Return the first hard-valid complete assignment; if it is the
+original joint assignment, the probe terminates with no candidate. Do not
+continue searching for a different completion. Use the existing relation
+solver's assignment-attempt counting and the per-probe cap stated above.
+Observe ExecutionControlView stops between solver attempts.
+
+Placement vertices are typed occurrence keys: compute bindings project to
+`parentPe`, memory bindings to their memory occurrence. Traversal endpoints
+owned by FUs project to their parent PE; other endpoints project to their
+owning occurrence. Include isolated placement vertices. Thus two FUs in one
+PE have distance zero, regardless of their contexts. Force-directed repulsion
+uses these same projected vertices.
+
+Placement distance is the shortest hop count between Fabric occurrences in
+the undirected graph derived lazily by annealing 2.1 from the unchanged frozen
+problem, obtained by projecting all frozen physical traversal arcs before
+net-specific payload compatibility filtering
+to their endpoint occurrences. An inter-occurrence arc contributes one
+hop, and bindings in the same occurrence have distance zero. A finite
+`maximum_distance` excludes disconnected pairs and applies to every
+participant's old-to-new leg of a move, exchange, or rotation. An absent
+limit permits the full neighborhood. An empty realization neighborhood
+uses the existing empty-class proposal rule, without broadening the search.
+The distance bound is local to the proposal domain.
+
+For Unbinding-based, let `T` be the current temperature, `T_start` the
+first temperature used by the schedule, `T_min` its minimum, and `M`
+the configured `max_unbindings`. When `T_start > T_min`, use the cap:
+
+```text
+1 + floor((M - 1) * (T - T_min) / (T_start - T_min))
+```
+
+Evaluate temperatures in the schedule's integer temperature representation.
+Use checked wide integer arithmetic. The cap starts at `M` and reaches
+one at `T_min`. A schedule that starts at `T_min` uses one. Calibration
+uses `M` before the start temperature is known. In both stages, clamp
+the cap to the current number of eligible bindings before drawing the
+count. An empty eligible set consumes no realization choice draws. The
+count and sample use the enclosing stage's Calibration or ActionProposal
+stream. Proposal count, cooling, and acceptance otherwise use the
+standard annealing schedule.
+
+For swaps and unbinding, sample participants through the stage's
+`nextBounded` draws with canonical typed-key source lists. The transaction
+applies final choices in canonical typed-key order. A proposal that yields
+no candidate still consumes its enclosing proposal slot.
+
+##### Coupled Actions And Incumbents
 
 Annealing interleaves realization binding, transport routing, and resource
 allocation Actions with weights from config. An Action and every incident
 route, capacity, tag, packed-row, timing, and progress update commit in one
-transaction. Rejection restores the exact prior state.
+transaction. For swaps and unbinding proposals, the executor applies the
+complete binding change before route closure or scoring. Rejection restores
+the exact prior state.
 
 The search records the best feasible candidate by the selected weighted
 levels, where only a strict improvement replaces it, independently of the
@@ -432,9 +697,88 @@ atomic overuse is present, and transport repair otherwise. Every other completio
 above. Whatever the handoff, publication requires the tail's successful
 final closure and verification.
 
-### PathFinder Routing
-
-Spatial routing uses negotiated PathFinder with complete multicast RouteTrees.
+#### Routing Options
+
+The Annealing slot uses its selected router for coupled seed closure,
+annealing route searches, post-handoff local-transfer adoption probes and
+their incident-net reroutes, and ordinary final global routing closure.
+Specialized exact repair and route lengthening retain their documented
+search rules. Both routers apply the zero-search global closure fast path described below,
+including after exact repair. Both routers use the same frozen topology, route constraints,
+multicast RouteTree representation, and independent Mapping verification.
+
+1. **PathFinder** runs the existing negotiated router described below.
+2. **Sequential capacity-constrained routing** runs one ordered sweep of the
+   requested logical nets. Seed closure requests every routable logical net;
+   an Action or local-transfer adoption probe uses its existing incident-net
+   reroute set. Global closure, after the zero-search fast path fails,
+   requests every routable net in the whole active Spatial problem. Release the old trees
+   being rebuilt and account
+   for the route claims that remain selected. Process nets in canonical typed-key order. Within each net reuse
+   PathFinder's attachment-frontier, progress-ready multi-target RouteTree
+   construction and Endpoint A* with its non-congestion costs and canonical
+   ties. Non-congestion cost is the route cost owner's lower-bound arc cost plus the
+   ordinary physical timing and slack costs; exclude congestion prices and
+   tag-pressure cost terms. Newly required packed Temporal switch rows add
+   no price and are not checked by the A* capacity filter. That filter covers
+   only frozen traversal and resource-state claims. Packed-row counting uses
+   the existing row projection at transaction close; packed-row overflow,
+   tag-resident capacity, and tag compatibility use the scoped close checks
+   below.
+   Thus a selected shortest path that overflows packed rows fails at close,
+   even if a longer path could have avoided that newly introduced overflow. Durable-boundary
+   progress compatibility remains a hard extension/target eligibility rule,
+   with no additional price. Capacity is the additional eligibility filter.
+   SingleSink (rebuild one sink path) and RootedSubtree (rebuild one rooted
+   subtree) transport-routing Actions release only the rebuilt portion and
+   retain and account for the rest of that tree. Split t2s outputs
+   are hard conflicts with no deferral. Observe ExecutionControlView stops
+   between nets, never inside Endpoint A*. An interrupted sweep rolls back
+   while retaining all work already consumed by completed searches.
+   During A*, reject each extension whose incremental claims exceed residual
+   capacity when the increment is positive (zero increment is allowed even
+   on a dimension already over capacity), including claims accumulated on
+   that tentative branch, using
+   the shared capacity accounting. Keep searching other admissible paths;
+   a blocked cheapest path alone is not failure. Labels with different
+   accumulated capacity claims or claim-deduplication state remain distinct;
+   cost/arrival dominance applies only within identical claim states (and
+   the existing compatibility conditions). Extend canonical label ties by
+   the lexicographic ordered typed resource/claim-key and count sequence,
+   then the canonical traversal-key path sequence. Charge EndpointExpansion
+   for each expanded label, including distinct labels at the same endpoint.
+   Exhaustion of this filtered
+   search reports `NonClosure` if any extension was rejected by residual
+   capacity. Only a search with no such rejection may report `Unreachable`,
+   subject to all fixed-constraint evidence conditions below. Include claims from
+   retained trees, earlier nets, and earlier branches of the current tree
+   with the existing deduplication rules. Reserve each completed tree
+   before searching the next net. At transaction close use the existing
+   move-close projections, checks, and outcome classifier unchanged; timing
+   contributes to the objective, not a new failure condition. Additionally,
+   regardless of temporary admission, reject if the sweep increases
+   tag-resident resource overuse or packed-row overflow in any affected
+   domain involving a swept net, measured by the existing resource and row
+   projections, or
+   introduces a tag conflict, unassigned tag,
+   route-relation violation, or handshake cycle involving
+   a swept net. Compare overuse separately per affected domain against its
+   pre-sweep value; a decrease elsewhere cannot offset an increase. Compare
+   the other facts to the pre-sweep state; unrelated or
+   unchanged pre-existing violations do not independently reject the sweep.
+   A capacity-filtered failure or failure of these close checks rolls back
+   the entire sweep and reports
+   `NonClosure`, subject to the existing typed interruption, work-limit,
+   and internal-error handling. `Unreachable` requires the same
+   fixed-constraint evidence described below and no rejected residual-capacity
+   extension. Even under temporary admission, a failed sweep rolls back in
+   full; it may leave the seed unrouted, which is an incomplete candidate,
+   never a proof of infeasibility. Charge EndpointExpansion
+   for endpoint search and zero NegotiationIteration units.
+
+##### PathFinder Routing
+
+PathFinder negotiates congestion using complete multicast RouteTrees.
 Endpoint A* expands the frozen payload-compatible topology and accumulates:
 
 * selected traversal claim;
@@ -478,6 +822,7 @@ invalid, only when all of the following hold:
   prerequisites whose sinks have no route yet, which the progress verifier
   does not check in the current state, for example while a prerequisite
   sink's consumer is unbound in a partial correction state;
+* no residual-capacity filter rejected an extension;
 * the route carries no temporary traversal omission; and
 * no boundary stream deferral of the current sweep retried or deferred the
   net.
@@ -911,10 +1256,11 @@ loop takes the first rule that applies:
    request. With repair disabled, atomic overuse ends the restart
    incomplete. `Repaired` makes global closure due and returns to dispatch,
    where remaining atomic overuse takes priority.
-2. Otherwise global closure runs. When it leaves a transport violation, or
-   fails with one present, it requests transport repair; with repair
-   disabled, it ends the restart incomplete instead. When it succeeds and
-   neither class remains, the loop ends and candidate verification runs.
+2. Otherwise global closure runs with the router selected for the slot.
+   When it leaves a transport violation, or fails with one present, it
+   requests transport repair. If that repair is requested but disabled, the
+   restart ends incomplete. When it succeeds and neither class remains, the loop ends
+   and candidate verification runs.
    When it fails with no transport violation present, the restart ends
    incomplete, reaching a semantic limit exactly for a work limit.
 
@@ -1157,3 +1503,18 @@ solver build, owner-local work limits, and the invocation's publication cap,
 when present. Worker count may change only physical
 scheduling. A replay mismatch is an internal provider error; it cannot be
 explained by cache state or host concurrency.
+
+## Validation Anchors
+
+Retained validation joints cover baseline candidate-order and work replay
+across worker counts, full-occupancy exchange with no legal single move,
+a three-way rotation unavailable through pairwise exchange, atomic rollback,
+and sequential capacity-feasible detour versus NonClosure and order-dependent
+failure. The detour includes prefixes reconverging before a constrained suffix,
+requiring distinct claim-state labels. LearnedCorrection retains byte/digest
+identity and trace replay against its pinned baseline counterpart.
+
+One-time implementation verification checks permutation draw accounting,
+placement-distance boundaries, unbinding alternative completions and integer
+cap boundaries, and equal work for movement and swap with realization weight
+zero. These do not require separate retained snapshot fixtures.
diff --git a/docs/spec-pnr-provider-learned-correction.md b/docs/spec-pnr-provider-learned-correction.md
index bc4b5e12d..160bbac1c 100644
--- a/docs/spec-pnr-provider-learned-correction.md
+++ b/docs/spec-pnr-provider-learned-correction.md
@@ -44,7 +44,7 @@ ModelParameterBundle root of the selected policy, or under replay the
   SpatialCorrectionTrace that names it
 ```
 
-The builtin Spatial annealing descriptor applies when replaying the
+The baseline builtin Spatial annealing descriptor `loom.spatial_pnr.annealing 2.0` applies when replaying the
 annealing counterpart.
 
 The correction descriptor owns the following behaviors:
diff --git a/docs/spec-pnr.md b/docs/spec-pnr.md
index 28b659d8c..0edb9ffec 100644
--- a/docs/spec-pnr.md
+++ b/docs/spec-pnr.md
@@ -285,10 +285,15 @@ input as [Objective Projection](#objective-projection) requires; the tuple
 leaves it implicit. All upstream identities must
 match exactly. The empty constraint set is a real Artifact; absence is invalid.
 
-The current in-tree Spatial config descriptor is
-`loom.spatial_pnr.config.16.0`. A config digest from another domain or version
-cannot be adopted. The config is invocation input and does not enter the
-semantic identity of a published SpatialMapping.
+The in-tree provider adopts `loom.spatial_pnr.config.16.0` for baseline
+Annealing and LearnedCorrection. Direct Spatial PnR also adopts
+`loom.spatial_pnr.config.16.1` for extended Annealing. Adoption requires the
+exact descriptor and digest of an admitted view. The config is invocation
+input and does not enter the semantic identity of a published SpatialMapping.
+[Candidate Generators](spec-dse-feedback.md#candidate-generators) defines
+the DSE admission boundary.
+[Spatial Slot Search](spec-pnr-provider-builtin.md#spatial-slot-search)
+owns the config and replay descriptor pairs.
 
 When `C` selects the `LearnedCorrection` slot search, the invocation
 carries exactly one more exact input, in one of two forms:
````
