# Learned Correction: Data Generation, Environment, Policy Training, and Deployment

## Goal Description

Implement the machine-learning specifications end to end, in the order the user
asked for: synthetic data generation first, then the correction training
environment, then the policy model and its training. After those, build the
deployed `LearnedCorrection` provider that consumes the trained bundle, and
evaluate it against the builtin annealer.

The normative owners are:

* [Machine Learning Boundary](docs/spec-ml-boundary.md) and its
  [rationale](docs/rationales/machine-learning.md);
* [Synthetic Workloads](docs/spec-synthetic-workloads.md);
* [Learned Correction PnR Profile](docs/spec-pnr-provider-learned-correction.md);
* [Correction Training Environment](docs/spec-ml-correction-environment.md);
* [Correction Policy Contract](docs/spec-ml-correction-policy.md);
* [Correction Policy Training](docs/spec-ml-correction-training.md); and
* the uncommitted builtin, config, DSE, stack, and traceability edits these
  depend on: `docs/spec-pnr.md`, `docs/spec-pnr-provider-builtin.md`,
  `docs/spec-config-ssot.md`, `docs/spec-dse-feedback.md`,
  `docs/spec-loom-stack.md`, and `docs/spec-full-stack-traceability.md`.

User-visible outcome:

1. A native tool generates admitted synthetic C workloads with deterministic
   identity, oracles, topology signatures, and a canonical manifest. A corpus
   builder turns them, together with real workloads for Test, into
   split-disjoint exact correction problems.
2. A `loomml` Python package exposes a Gymnasium environment whose step is the
   same native correction step the provider executes, with admitted roots of
   all four recipe kinds and the exact reward.
3. PPO on the pinned RLlib fork trains the contract's actor with the specified
   critic, outcome heads, gradient channels, curriculum, checkpoints, and
   diagnostics, and exports an adopt-checked `ModelParameterBundle`.
4. Spatial PnR runs `LearnedCorrection` with that bundle through libtorch,
   publishes a replayable `SpatialCorrectionTrace`, is reachable from the
   drivers and DSE, and is compared against the annealing counterpart on the
   Test manifest.

## Acceptance Criteria

Committed tests follow the repository rule in Implementation Notes. Only the
Validation Anchors of the owning specs, plus the joints named below, are
retained. Everything else is verified inline once and recorded as evidence.

### Foundations

- AC-1: Spatial config `loom.spatial_pnr.config.16.0`, System config
  `loom.system_pnr.config.8.6`, objective registry 3.5, `loom.config.resolved
  12.0`, and candidate-generator registry 3.5 match the current spec text.
  The Spatial search policy carries the closed slot-search union. Objective
  3.5 adds `OperandArrivalMismatchCycles` and splits the timing level into a
  throughput level followed by a latency level.
  - Positive tests: every builtin preset resolves to the `annealing` arm, and
    its canonical bytes follow the 16.0 field order of
    [Spatial Slot Search](docs/spec-pnr-provider-builtin.md#spatial-slot-search).
    A `learned_correction` arm round-trips its three fields as big-endian
    `uint64`. The config Validation Anchors of `docs/spec-config-ssot.md`
    pass, including round-trip and closure identity. An eligible edge from a
    graph-boundary input, with `ready(e) = 0`, contributes
    `OperandArrivalMismatchCycles`. FIFO buffering counts as specified. The
    System objective aggregates over unique SpatialMappings.
  - Negative tests: an edge into a graph-boundary output, and an SCC-internal
    edge, contribute no mismatch. Ordinary parsing rejects a resolved 11.6
    profile as current, and only explicit re-resolution migrates it. An
    unknown `slot_search.kind` is rejected. A System config carrying a
    slot-search record is rejected.

- AC-2: Builtin PnR routing and repair match the revised builtin profile.
  This covers the PathFinder attachment frontier and replication groups, the
  price cap of `(2^64 - 2) >> 20`, rank-eligible no-progress accounting with
  its trend window and clears, the Search capture of the best eligible
  projection, the repair-ready handoff, and the restart's logical solver-call
  budget.
  - Positive tests: a repair memo hit and a cold solve debit the same logical
    work. Each exact regional closure expansion clears the counter, the window,
    the ranks, and the capture, but not the iteration budget. Under
    `FirstVerifiedCandidate` with exact repair, annealing hands off at the
    first completed level where only `CapacityOveruse` remains. The existing
    PnR acceptance suites and the PnR Validation Anchors of `docs/spec-pnr.md`
    pass on the real full-stack tuple.
  - Negative tests: an endpoint that already has a child is never expanded
    outside its replication group. A repair whose proof is not live returns
    `ProofNotEstablished`. A repair that exhausts its bounded assignments
    after a handshake cycle returns `RoutingIncomplete`.

- AC-3: The Spatial restart tail and result reduction match the revised
  builtin profile. Handoff selects the best feasible state, else the best
  fully routed state, else the terminal state. Admitted local-transfer
  adoption, route lengthening, and candidate invariant verification follow.
  The slot search and the restart tail are reusable stage functions.
  `CorrectionStep` exists as a semantic work unit.
  - Positive tests: route lengthening runs once per slot after global
    closure. It visits only sinks with positive
    `OperandArrivalMismatchCycles` on external RouteTrees, in canonical order,
    and commits a branch only when the result stays valid and strictly
    improves. A finalized Artifact that fails progress admission takes its
    publication-cap place but does not close the `FirstVerifiedCandidate`
    prefix, and a sound whole-domain proof does close it. An Annealing run,
    and every System run, reports `CorrectionStep` as zero planned and zero
    consumed in the correction-step work row.
  - Negative tests: route lengthening never runs on an incomplete or
    infeasible candidate. An edge on a register-FIFO local transfer is never
    lengthened. Input Admission rejects a publication cap of zero.

- AC-4: The training harness dependencies are pinned and verified on the
  final gitlinks.
  - `externals/nanobind` is a registered submodule at the pin recorded in
    `docs/spec-loom-stack.md`.
  - `externals/ray` is a registered submodule at the most up-to-date
    `dkupsh/ray` fork commit, including any patch this plan adds, with its
    upstream base tag recorded in that spec.
  - `python/loomml/requirements.lock` is the only version owner of PyTorch,
    PyTorch Geometric, Gymnasium, and W&B. It stays on a TorchScript-capable
    PyTorch release.
  - libtorch is the C++ distribution of the locked PyTorch release, with the
    same C++ ABI. It is linked only when a build enables learned correction.
    `loomml._core` links the locked wheel's own libtorch, so a Python process
    loads one copy. The scorer target compiles with exceptions and RTTI and
    exposes a no-throw typed-result interface; no PnR owner includes a torch
    header.
  - The Ray fork's patch-stack capability list in `docs/spec-loom-stack.md`
    names every capability the probe needs, including ragged
    action-distribution inputs and candidate-set columns, and gradient
    accumulation with chunked value computation if T-47 shows it is needed.
  - Positive tests: on the final Ray gitlink, a probe with CPU env runners and
    two GPU learners drives unpadded variable-length `Dict` observation
    members of distinct integer widths, ragged anchor and value logits, and
    the candidate-set columns through an env runner, connectors, a learner
    batch under `complete_episodes`, and a PPO loss with a stub distribution.
    Every width survives unchanged, including wide-integer members. In one
    process, `import torch` then `_core` adopt, and the reverse order, both
    load a scripted archive with the interface signatures and a
    `loom_contract` extra file; a Loom tool binary loads the same archive.
    A build without libtorch builds every Loom tool and passes the existing
    suites.
  - Negative tests: the installed package has no Ray import below
    `loomml.rllib` (boundary Validation Anchor). A Ray gitlink that lacks one
    of the listed patch-stack capabilities fails the probe. A torch
    exception raised inside the scorer reaches its caller as a typed error,
    never as an unwinding through `-fno-exceptions` code.

### Data Generation

- AC-5: Synthetic generation is deterministic and pinned. Identity
  `(generator version, requested composition tree, target size T, seed)`
  yields byte-identical source and `expected.txt`. The oracle profile pins
  the repository's built clang (its binary SHA-256 and complete flags) and
  the C and math library release. The generator version pins the frontend
  revision. Source text is canonical in names, formatting, and declaration
  order.
  - Positive tests: for one fixed canonical generation run, regenerating
    reproduces every source and oracle byte, and an identical manifest with
    the same digest (Validation Anchor). The manifest is canonical JSON with
    sorted keys.
  - Negative tests: a host whose oracle profile or frontend revision differs
    refuses to generate before emitting anything. A requested parameter
    outside its archetype's domain is rejected.

- AC-6: Admission runs its five checks in order and records the first
  failure's typed `SyntheticRejection`. Per-operation source-location
  provenance from ordinary lowering attributes operations to archetype
  instances before canonicalization drops it. Each witness uses only its own
  instance's operations, and no two instances share a witness operation.
  - Positive tests: every `SyntheticArchetype` is admitted with its shape
    witness recorded (Validation Anchor). A composed workload's witnesses are
    disjoint per instance. Every witness operation survives Dataflow
    finalization (`finalizeCanonicalDataflowWithTrackedEntities`) and belongs
    to its assigned instance. Enabling provenance leaves the Canonical
    Dataflow identity unchanged. `SizeOutOfRange` retries at most four times
    deterministically from the identity. A rejected row records every
    attempt; an admitted row records its realized parameters.
  - Negative tests: a motif the frontend optimizes away is rejected as
    `ShapeNotPreserved` (Validation Anchor), and the generator never disables
    an optimization. A motif whose operations finalization prunes as
    unreachable is `ShapeNotPreserved`. A workload still out of range after
    four retries is
    rejected. A later identity with an existing opcode-free topology signature
    is `DuplicateTopology`, while the first identity in canonical order is
    admitted. A workload that fails to compile is `CompileFailed`, with no
    later check run.

- AC-7: Topology signatures are computed exactly as specified, for synthetic
  and real workloads alike. That is the Dataflow semantic signature, the
  opcode-free topology signature of the disjoint union of reachable graph
  bodies, and one graph topology signature per reachable graph.
  - Positive tests: two isomorphic workloads with different operations share
    an opcode-free topology signature (Validation Anchor). Parallel arcs repeat
    an endpoint's color. Every LoomBench, CMSIS, and portfolio workload is
    enumerated through its manifest and has all three signatures.
  - Negative tests: launch-level dependencies between graphs contribute no
    arc. Permuting the vertex order of a body leaves its signature
    unchanged.

- AC-8: The corpus builder fixes splits before generation and produces each
  split's problems before any root. Of the four interconnect variants, two go
  to Train, one to Validation, and one to Test. Each lineage goes to exactly
  one split, and each real application kernel goes to Test with its whole
  application. Fabrics come from `fabric_template` over the specified axes.
  Each synthetic identity is generated for one paired Fabric that sets its
  target size from capacity. TechMapping runs once per reachable graph, and
  each generated candidate is its own problem with the empty constraint set.
  Each problem is an exact `CorrectionProblemRef` with its published
  normalized topology timing profile.
  - Positive tests: every problem's Fabric and workload share a split. Each
    real workload pairs with every Test Fabric. Cell coverage reports each
    `(archetype, size bin)` and `(combinator, size bin)` cell against its
    target. A graph-level collision excludes only that graph's problems and
    keeps unaffected sibling graphs. Workloads are selected only through
    their `SyntheticWorkloadManifest`. Each split's synthetic pool is one
    generation run over that split's lineages, so two identities from
    different cells with one opcode-free signature leave only the first in
    canonical order. Problem population runs in parallel across the host's
    CPU cores without changing any manifest byte.
  - Negative tests: no real workload or real-derived problem appears in Train
    or Validation. A synthetic workload or graph that collides with a real one
    is excluded from every split. A cross-split synthetic collision excludes
    both sides (training Validation Anchor). An upstream owner failure lands
    in `failed_pairs` with its owner and typed reason. A below-target cell is
    reported, never filled from another cell.

### Environment

- AC-9: The Spatial owner supports partial candidate states. That covers
  unbound realizations, per-sink pending obligations, start-state routing of
  ready obligations in canonical net and sink order, typed unbinding composed
  with bindings in one batch, partial objectives, and deferred relation
  checks over complete batch overlays. It also covers lossless candidate
  capture, including incomplete routing, tags, allocations, derived
  projections, and router state.
  - Positive tests: from a partially routed state, a restored capture and the
    constructed state yield identical states under one action sequence
    (environment Validation Anchor). A partial state's objective equals a cold
    recomputation over its bound realizations and non-pending obligations. An
    `Equal` clause over whole-net projections is checked only once every
    member net is fully ready.
  - Negative tests: a partial state is never an incumbent, never handed to
    repair, and never published. A pending obligation is never counted as
    `UnroutedObligation`. A retainable routing failure that `C` does not admit
    as temporary ends the start state as `UnplacedRealizations`.

- AC-10: The native correction stage implements the profile: start state,
  choices, resident resources and exchangeability, Move/Exchange/Displace/
  Refusal resolution, step support, transition, three incumbents,
  improvement, termination order, and handoff. One step operation serves
  every decision source: an external action, the libtorch sampler, or a
  recorded trace.
  - Positive tests: from the empty start, binding every anchor reaches a
    complete state whose objective equals the cold recomputation (profile
    Validation Anchor). On a real problem where the occupant sorts before the
    anchor, an Exchange applies both bindings atomically (profile Validation
    Anchor), and a failing Exchange probe restores both exactly. A
    Displacement leaves each victim unbound. On Temporal Memory, victims are
    taken in reverse canonical order. Endings follow `FirstFeasible`, then
    `StepLimitReached`, then `NoProgressLimitReached`, with the checked step
    limit `max(step_limit_floor, steps_per_anchor * anchor_count)`.
  - Negative tests: a refused step, with or without a probe, leaves the
    candidate unchanged and still consumes its step. A choice whose room
    requires unbinding a fixed realization is refused without a probe, and
    every fixed realization stays bound. A run that never completes yields
    `UnplacedRealizations` and no candidate (profile Validation Anchors).

- AC-11: Correction work accounting, interruption, diagnostics, and worker
  memory follow [Work Units](docs/spec-pnr-provider-learned-correction.md#work-units)
  and [Diagnostics](docs/spec-pnr-provider-learned-correction.md#diagnostics).
  - Positive tests: one `CorrectionStep` is planned per decoded action and
    consumed when its transition completes, refused actions included. The
    Level 1 and Level 3 records carry every listed field. Mapping identity and
    results are unchanged with diagnostics enabled or disabled. Worker
    admission charges policy parameters once per invocation and adds the
    deterministic correction storage bounds (observation and inference
    buffers, the trace, and the three incumbents) to the builtin estimate.
    Under fixed recorded decisions, so that no fresh sample decides the
    result, a reservation that changes the worker count leaves an
    uninterrupted result unchanged. Each slot plans and consumes one
    `SeedAttempt`, and `AssignmentAttemptPerSeed` reports zero.
  - Negative tests: an interruption before scoring ends the slot with no step
    planned. An interrupted probe rolls back, leaves its step unconsumed, and
    is not recorded. A replay whose restart zero is not `Completed` allocates
    workers without executing the omitted slot.

- AC-12: The native observation, static checks, candidate set, and candidate
  features follow the policy contract exactly. One native implementation
  serves training and the provider. The operation table
  `config/ml/correction-policy-operations.1.0.json` is checked in, and its
  digest is computed as specified. Static checks distinguish `OutOfCatalog`
  from `ObservationUnrepresentable` (DEC-3).
  - Positive tests: on a real problem with exchangeable and occupied values,
    the computed support equals the profile's step support exactly (policy
    Validation Anchor). Every member keeps its contract width. Candidate
    features are invariant under node relabeling. Producer and consumer
    statistics follow the fixed edge cases: unbound or unreachable endpoints,
    no endpoints, and graph boundaries. Distances use directed
    `FabricForward` paths.
  - Negative tests: a problem with an operation absent from the table is
    `OutOfCatalog`, and one whose column overflows its width is
    `ObservationUnrepresentable`. Both arise before search, and both make the
    invocation `Unsupported`.

- AC-13: The environment adopts its view and fingerprint, constructs the four
  root recipes through ordinary owners, computes and validates quality
  anchors, restores from captures, and steps through the native correction
  step. It finishes each episode with handoff and the builtin restart tail,
  and computes the exact reward.
  - Positive tests: each recipe kind constructs on a real problem to its
    recorded exact objective and quality anchor (environment Validation
    Anchor). The quality anchor is the `RestartStart` construction at the
    root's ordinal. That construction ignores the corpus work limit,
    deduplication, and run-start admission, and falls back to the root's own
    start levels only on a typed construction failure. Through the
    environment and the provider, a scripted action sequence produces
    identical states (Validation Anchor in both specs). The undiscounted
    return equals `R_T - Phi(s_0)` within one binary64 rounding on a real
    episode with committed, refused, and Exchange steps (environment
    Validation Anchor). The terminal observation and reward describe the
    post-tail candidate, or the final partial state when there is no handoff.
    Both step limits end episodes as terminations, never truncations.
  - Negative tests: a root whose descriptors, objective, or quality anchor
    differ is rejected. An unsupported action raises a typed error before
    mutation or work charge (environment Validation Anchor). A `C` that fails
    any of the four ordering conditions, or is not `ExhaustConfiguredWork`, is
    rejected at adoption. A corpus manifest, capture, curriculum, or
    checkpoint under another fingerprint or `C` digest is refused. A tail
    `InternalError` raises a typed error, and RLlib discards that episode.

- AC-14: Reset and root lifecycle follow
  [Reset](docs/spec-ml-correction-environment.md#reset).
  - Positive tests: the episode identifier is
    `(run seed, env runner index, vector index, local episode index)`, and
    root draws consume one stream keyed by it. Native restart-keyed streams
    are unchanged by the environment. Each root is constructed at most once
    per process, and every reset restores from its validated capture. A
    same-split start override advances the local episode index without
    consuming randomness. Reset `info` carries the root file SHA-256.
  - Negative tests: a start override naming a root of another split, or a
    non-admitted root, is rejected before restoration and never retried. A
    curriculum built for another fingerprint is refused.

- AC-15: `loomml._core.correction` and `loomml.env.correction` follow the
  Python boundary. Observations are zero-copy views valid until the next state
  change, and ordinary outcomes come back as data. Each failure discriminant
  raises its own typed exception: violated precondition, unsupported action,
  malformed view, fingerprint mismatch, and owner internal failure. One
  native instance is owned by one thread, and the Gymnasium `Dict`
  observation space is unpadded.
  - Positive tests: a copy of an observation stays intact after the next
    `step`. Per-step `info` carries every member the environment spec lists,
    and terminal `info` carries the quality target and its presence flag.
  - Negative tests: no witness or hidden label is reachable from the
    observation or `info`. A native instance used across `fork` is refused.
    Diagnostic text is never parsed to classify a failure.

- AC-16: Corpus roots and manifests follow
  [Root Sources](docs/spec-ml-correction-training.md#root-sources) and
  [Manifests](docs/spec-ml-correction-training.md#manifests). Every candidate
  root is constructed by the environment before admission, in source table
  order, then restart ordinal, then listing order. Witness-derived partial
  assignments use removal counts 2, 4, 8, `ceil(N/8)`, and `ceil(N/4)`,
  drawn from the `(corpus seed, witness, count)` stream. Full Assignment
  roots respect hard resident claims (DEC-2). Each split has a canonical
  `CorrectionCorpusManifest`, and the corpus digest is canonical.
  - Positive tests: roots are selected only through a manifest, and a
    relocated corpus resolves files by digest (training Validation Anchor). A
    problem whose first pre-restart check fails keeps that typed reason in
    `rejected` and stays in `problems`. Candidates are one `Empty` and one
    `RestartStart` root per builtin restart ordinal of `C`, one
    `AnnealingFailure` root per counterpart slot without a feasible
    incumbent, and `Assignment` roots at restart ordinal 0. The corpus digest
    is the SHA-256 of the raw 32-byte Train, Validation, and Test manifest
    digests, in that order. Root construction runs in parallel across the
    host's CPU cores without changing any manifest byte.
  - Negative tests: no recursive root discovery is offered. A root that fails
    construction, exceeds the per-unit construction work limit, or duplicates
    an admitted root of its problem stays in `rejected` with its reason.
    Counts at or above `N` are skipped.

### Model And Training

- AC-17: The actor module implements `CorrectionPolicyRecipe 1.0`, and the
  masked autoregressive distribution implements the contract.
  - Positive tests: the actor is a plain `nn.Module` core over a disjoint
    union of graphs with per-graph offsets. The `RLModule` owns it as a
    submodule, and the two exported methods are thin single-graph wrappers
    over the same core. The module scripts with `torch.jit.script` and
    exposes exactly the two interface signatures. On a batch of graphs of
    mixed sizes, each graph's scripted logits equal the batched core's
    logits. The distribution's `kl` and
    `entropy` are the chain-rule sums along the taken prefix, computed exactly
    over each factor's support. A taken action's log-probability is the sum of
    its factors' masked log-probabilities. `logit_scale` stays in `[1, 8]`
    throughout training.
  - Negative tests: a masked entry whose logit is not exactly negative
    infinity, or a nonfinite supported logit, is an error and never clamped.

- AC-18: The value side, PPO learner extension, and recipe follow
  [Learning Algorithm](docs/spec-ml-correction-training.md#learning-algorithm),
  through RLlib extension points only.
  - Positive tests: the scalar critic reads the encoder through a
    stop-gradient and is the only value in GAE. Outcome targets from terminal
    `info` reach every row of their episode, and an infeasible episode carries
    no quality target. Readouts start at their Train priors, and the quality
    bias is 1/2. After projection and capping, no outcome channel has a
    negative inner product with the main gradient or a higher channel on any
    encoder tensor, including nearly parallel references (training Validation
    Anchor). Per-tensor and global caps hold, and a capped tensor that still
    conflicts contributes nothing. The two parameter groups stay at 10 times
    the scheduled rate after every scheduler update, not only at
    initialization. The KL floor of 0.2 applies after RLlib's adaptation and
    leaves larger coefficients unchanged. A learner update on the largest
    Train size class fits learner memory at the recipe's batch and minibatch
    sizes. Any accumulation keeps each channel's gradient separate until its
    projection.
  - Negative tests: a recipe with `gamma != 1` is rejected before training
    starts. No offline objective, demonstration, or witness input is
    accepted.

- AC-19: Curriculum and stage gate follow
  [Curriculum](docs/spec-ml-correction-training.md#curriculum).
  - Positive tests: cell probabilities normalize over populated cells, with
    renormalization inside a size class when a source is absent (training
    Validation Anchor). Band cuts follow rank tertiles with SHA-256 tie order.
    The gate counts only eligible episodes: terminated under the current
    stage, both bands at or below the stage ordinal, and an infeasible start.
    Success means a feasible handoff before repair. The stage advances at 400
    eligible episodes with at least 85% success among the latest 400, and
    clears the window on advance.
  - Negative tests: a window with 399 eligible episodes, or 84.75% success,
    does not advance. Row counts and wall time never advance a stage. Repair
    alone never makes an episode succeed.

- AC-20: Sampling follows [Sampling](docs/spec-ml-correction-training.md#sampling).
  - Positive tests: env runners are CPU processes with accelerators hidden.
    The env-runner connector records, at contract widths, the taken anchor's
    candidate set and the behavior anchor logits and masked value logits.
    Learners read the candidate set from the batch and never recompute it.
    Learners allocate accelerators only after the corpus, curriculum, and
    fingerprint are sealed. Weights synchronize after each update. Learner
    batches hold only complete, terminated episodes, with GAE over whole
    episodes.
  - Negative tests: an episode discarded by shutdown or a tail
    `InternalError` never reaches a learner. No RLlib episode retains an
    observation buffer by reference.

- AC-21: Checkpoints, contract registration, and export follow
  [Checkpoints](docs/spec-ml-correction-training.md#checkpoints),
  [Bundle Export](docs/spec-ml-correction-training.md#bundle-export), and
  [Payload](docs/spec-ml-correction-policy.md#payload). The contract
  `("loom.pnr.correction_policy", 1.0, 0)` is registered in the
  Mapping-provider-policy form in every build. Common bundle adoption
  dispatches by form, without ground-truth target keys for this form.
  - Positive tests: resume starts a new episode in each slot at its saved
    next index, and restores the curriculum stage and window. The loaded
    module masks exactly the same entries as the training module on at least
    64 Validation states with exchangeable and occupied values, and every
    unmasked logit lies within `1e-3 * (1 + |s|)` (policy and training
    Validation Anchors). The training side of the parity check is the batched
    learner path. `encode` returns the adopted bytes unchanged. Strict import
    of an exported bundle succeeds. The architecture digest lives in a
    generated file beside the operation table and is produced by one
    generator, which scripts the module and runs the native digest. A
    committed test checks three things: the current module source hashes to
    the registered constant, different weights give the same digest, and
    scripting twice in one process gives the same digest.
  - Negative tests: a checkpoint whose corpus digest or environment
    fingerprint differs is refused before RLlib restores anything (training
    Validation Anchor). A parity failure refuses export (training Validation
    Anchor). `adopt` rejects a foreign `loom_contract`, a missing interface
    method, and a nonfinite parameter (policy Validation Anchor). It also
    rejects a wrong operation-table or architecture digest, a non-dense or
    non-contiguous tensor, an exported training-only head, `logit_scale`
    outside `[1, 8]`, and a payload above 256 MiB. A build without libtorch
    reports `Unsupported`, never an unknown contract. A warm start whose
    lineage carries another corpus digest cannot support a claim. Moving or
    renaming the module source changes the digest and fails the drift test.
    After the full run freezes the digest (DEC-10), regenerating it requires
    a new contract version.

### Deployment And Evaluation

- AC-22: Provider inference and admission. Spatial PnR under
  `LearnedCorrection` admits exactly one `P` (bundle) or `Q` (trace), scores
  through libtorch, and decodes the anchor first, then the value.
  - Positive tests: a learned candidate passes the same final closure and
    cold verifier as an annealed one, and is published only through the
    restart tail (profile Validation Anchor). The same candidate reached with
    and without a bundle has the same Mapping identity (boundary Validation
    Anchor). A learned restart zero accepts no transferred builtin seed.
    `loomml._core` exposes the ordinary Spatial PnR invocation with `P`,
    which evaluation runs in a separate CPU process.
  - Negative tests: a missing, corrupt, or wrong-contract bundle is rejected
    before allocating state (profile Validation Anchor). A
    Mapping-provider-policy bundle bound to an Evaluation model-input slot is
    rejected (boundary Validation Anchor). Supplying `P` together with `Q`, or
    neither, under `LearnedCorrection` is rejected by Input Admission. A step
    limit that is unrepresentable with the realization count is rejected
    there too.

- AC-23: `SpatialCorrectionTrace` codec and publication follow
  [Decision Trace](docs/spec-pnr-provider-learned-correction.md#decision-trace).
  - Positive tests: every inference invocation that passes Input Admission
    publishes one trace with its outcome. That includes invocations ending
    before any slot (static-check failure, whole-domain freeze proof), whose
    traces have no slots. Canonical semantic bytes follow the specified
    framing. Pre-restart checks run in the specified order in inference and
    replay alike.
    Under `FirstVerifiedCandidate`, a scoring failure in a slot beyond the
    closed result prefix records that slot as `SuffixFailed`.
  - Negative tests: the same scoring failure inside the result prefix is an
    `InternalError` and publishes no trace. An `Invalid` reached by
    frozen-input validation publishes no trace either. Strict import never
    resolves `policy_bundle`.

- AC-24: Trace replay and validation.
  - Positive tests: on another host with neither the bundle nor an inference
    runtime, replaying a real published trace for several worker counts
    reproduces the finalized candidate set and each `Completed` slot's endings
    and work (profile and boundary Validation Anchors). An interrupted trace
    replays its `Completed` slots and reports the recorded `Interrupted`,
    including a trace with no `Completed` slot whose problem a later
    pre-restart check would send to another outcome. A `SuffixFailed` slot is
    not executed on replay.
  - Negative tests: Input Admission rejects a trace with non-canonical bytes,
    mismatched roots, descriptors, or cap, unordered or out-of-range
    ordinals, or a misplaced `Interrupted` or `SuffixFailed` slot, as
    `Invalid`. A decision changed to an unsupported action fails as
    `CorrectionTraceMismatch` (profile Validation Anchor). So does a missing
    or extra decision, a wrong ending, a recorded anchor outside the frozen
    problem, and a missing `Completed` prefix slot. Matching decisions that
    yield another candidate set are an `InternalError`. Replay's own
    interruption is `Interrupted`, never a mismatch.

- AC-25: Product integration follows `docs/spec-config-ssot.md` and
  `docs/spec-dse-feedback.md`. That covers the
  `--loom-mapping-correction-policy` and `--mapping-correction-policy`
  options, the `policy_bundle: ZeroOrOne` slots of candidate-generator kinds
  0, 7, and 20, and their trace outputs. It also covers lineage validation
  and journal replay, the FU reverse-synthesis builder binding, and the
  adapter's pre-ranking checks. The adapter has a ranking and seed path that
  learned restart zero accepts.
  - Positive tests: a plan under `LearnedCorrection` records the bundle in its
    resolved plan identity. Its lineage replays from recorded traces without
    inference, including nested kind 20 invocations. The bundle is
    strict-imported once at the generator boundary and never re-imported
    inside Spatial. The adopted handle that `validateContractedInputArtifacts`
    produces reaches the descriptor callback, every Spatial invocation, and
    finalized-work publication; it is not discarded. Cold recovery
    revalidates the bundle through the same Artifact-family importer. The
    public registry version becomes 3.5 only once everything it identifies
    is in place: the slots, the trace outputs, the learned pre-ranking
    checks, trace-based replay, the driver options, and an explicit
    `policy_bundle` binding (empty under `Annealing`) in every existing plan
    builder and caller. Until then the work stays staged behind registry 3.4,
    and every existing suite passes.
  - Negative tests: the driver rejects the option when the slot search is
    `annealing`, and requires it under `learned_correction`, before any plan
    is built. A `LearnedCorrection` view with the empty binding is `Invalid`.
    `OutOfCatalog` or `ObservationUnrepresentable` in any frozen problem makes
    the adapter invocation `Unsupported` before ranking or worker
    allocation, including a failure only on a later TechMapping candidate. A
    missing, corrupt, or wrong-contract bundle is rejected at the DSE
    generator boundary (profile Validation Anchor).

- AC-26: Evaluation drivers follow
  [Evaluation Protocol](docs/spec-ml-correction-training.md#evaluation-protocol).
  - Positive tests: Validation runs in a separate CPU process on exported
    bundles. It ranks checkpoints by the learned arm's verified-Mapping rate
    on Validation problems, with ties going to the earlier checkpoint.
    Root-level diagnostics use Train-derived cut values. The Test comparison
    runs both arms on the manifest's problems under one per-problem deadline,
    with each arm's config adopted from checked canonical bytes. The verified
    rate's denominator includes timeouts, `Unsupported`, and errors. Each arm
    contributes its best verified Mapping, including ones retained at
    interruption. The selected-total-ordering objective is reported only on
    problems both arms map, with ties broken by canonical Artifact reference
    order. A problem only one arm maps counts toward that arm's verified rate
    and contributes no paired objective. The report includes each arm's wall
    time to the first verified candidate, from a rerun that changes only the
    completion goal, and each arm's semantic work accounting. Real and
    synthetic-holdout reports are separate. The claim record holds:
    * the bundle root;
    * the descriptor and checked canonical bytes of each arm's config under
      each completion goal;
    * the Test manifest digest and the deadline;
    * each problem's outcome class in every run;
    * the trace root of every learned run that publishes one; and
    * a host description.
  - Negative tests: Test outcomes never feed training, the curriculum, or
    checkpoint selection. Validation outcomes never feed training or the
    curriculum. Equal-work comparison is not claimed.

- AC-27: Run evidence. A smoke run on a reduced corpus proves the whole loop.
  The full default-target corpus run produces a bundle selected on Validation
  and one Test claim. Diagnostics are delivered to W&B through Tune's tracker
  callback, and each run writes a canonical `TrainingRunRecord`.
  - Positive tests: every required diagnostic is reported per iteration,
    broken down by source, size class, band, and stage. Delivery is confirmed
    by reading the run's history back through the W&B public API and
    matching its row count to the iterations. The run record has every listed
    field. The smoke run trains, records the gate state, exports, and ranks
    checkpoints on Validation. It also measures, and records as evidence:
    * env-runner throughput on the host's CPU cores;
    * packed-graph learner utilization on both GPUs;
    * root construction time; and
    * corpus disk and memory footprint.

    From those it projects the full run's wall-clock time, storage, and
    memory, and the full run starts only after the user accepts that
    projection. The full run's Test report meets AC-26.
  - Negative tests: with an unreachable tracker endpoint, the run fails; a
    reported finished status is not accepted as delivery evidence.
    Diagnostics never pass through `ResolvedConfig` or
    `--loom-local-config`.

## Path Boundaries

### Upper Bound

Everything the listed specs require for the learned-correction path. That
includes the builtin and config deltas in the uncommitted spec edits, the Ray
fork features the spec names, and the spec amendments of DEC-2 and DEC-3. It
excludes a learned DSE search, Evaluation-predictor changes beyond the
registry form split, new archetypes, a System-level learned search, and
hyperparameter search beyond the recipe defaults.

### Lower Bound

All twenty-seven acceptance criteria. Every Validation Anchor of the owning
specs has retained evidence. The full default-target corpus run is required
for AC-27. It may report below-target cells, as the spec allows, but may not
shrink targets.

### Allowed Choices

Fixed by the user:

* The plan covers the full stack, through the deployed provider and the Test
  comparison.
* The builtin 16.0, objective 3.5, resolved 12.0, System 8.6, and registry 3.5
  deltas are a prerequisite milestone of this plan.
* Ray is pinned to the most up-to-date commit of the `dkupsh/ray` fork.
  `docs/spec-loom-stack.md` is updated to that commit and its upstream base.
* The synthetic generator is a native C++ library and tool.
* The oracle profile pins the repository's built clang.
* Full Assignment roots are narrowed to respect hard resident claims.
* Static observation checks get a separate `ObservationUnrepresentable`
  reason.
* Training first proves itself on a smoke corpus, then on the full corpus.
* The experiment tracker is Weights & Biases.
* The 1.0 architecture digest may be regenerated only during smoke work, and
  is frozen from the start of the full training run (DEC-10).

Fixed by this plan:

* The corpus builder lives in `loomml.train.corpus` and reaches native owners
  (`lib/Synthetic`, the frontend, `fabric_template`, TechMapping, timing
  publication, and later root construction) only through `loomml._core`
  bindings over the same owner libraries as the tools. No Loom tool depends
  on `loomml`.
* Evaluation runs the ordinary Spatial PnR invocation through a `_core`
  binding in a separate CPU process, so it does not wait on the driver
  options.
* The actor is a batched core over a disjoint graph union; the exported
  methods are single-graph wrappers over that core. Encoder layers use only
  core scatter and index ops unless a PyTorch Geometric op is shown to
  script.

Open to the implementer:

* The internal C++ decomposition of the Spatial partial-state and correction
  owners, provided files stay under the size rules.
* The exact encoder equations inside the recipe's fixed structure. The
  architecture digest pins them once registered.

## Feasibility Hints and Suggestions

These are suggestions, not requirements.

* **Repository state.** The code is at `loom.spatial_pnr.config.15.11`
  (`lib/PnR/PnrConfig.cpp`), objective 3.4 (`lib/PnR/MappingObjective.cpp`),
  resolved config 11.5, and generator registry 3.4. There is no
  `LearnedCorrection`, `CorrectionStep`, slot-search union, route lengthening,
  unbinding, or lossless capture. Some revised behaviors already exist and
  need only an audit: the repair-ready handoff
  (`spatialMappingIsExactRepairReady` in `lib/PnR/SpatialAnnealingSearch.cpp`)
  and rank eligibility in `lib/PnR/SpatialPathFinderRouter.cpp`. Reusable
  owners include:
  * `freezeSpatialPnrProblem`;
  * `SpatialActionExecutorScratch::probe` and `probeBatch`;
  * `snapshotFullyRouted` and `materializeFullyRouted`;
  * `MappingObjectiveProgram::evaluate`;
  * `finalizeModelParameterBundle` and strict import
    (`lib/Evaluation/ModelParameterBundle.cpp`);
  * `generateTechMappings` (`lib/Mapping/Tech/TechMappingGenerator.cpp`);
  * `projectNormalizedFabricPhysicalTimingProfile`
    (`lib/Fabric/Identity/FabricPhysicalTiming.cpp`); and
  * the `fabric_template` generator
    (`lib/DSE/Generators/Hardware/FabricTemplateCandidateGenerator.cpp`).
* **Restart tail.** `runSpatialRestartImpl` in
  `lib/PnR/Generator/SpatialPnrGenerator.cpp` couples seed construction,
  annealing, repair, closure, and verification. Extract the slot search and
  the restart tail as stage functions. The correction stage, the
  environment's `AnnealingFailure` construction, and episode finishing then
  reuse them. The current scratch reservation derives from restart zero, and
  `resolveWorkerAllocation` (`lib/PnR/Generator/SpatialPnrExecution.cpp`)
  subtracts only shared problem bytes. AC-11 needs both extended with the
  correction bounds.
* **Partial states.** `SpatialCandidateState::create` requires a frozen
  choice for every binding, and `verify` counts unrouted obligations per net.
  Partial support adds:
  * an unbound binding value;
  * per-sink pending readiness;
  * a typed unbind mutation with dependency-closure release in the executor;
    and
  * capture of router state beside the existing fully routed snapshot.

  `lib/PnR/SpatialCandidateState.cpp` is already near 2,000 lines, so split
  the partial-state and capture responsibilities into their own modules.
* **One step, three decision sources.** The correction stage takes its next
  `(anchor, value)` from an external action (environment), the libtorch
  sampler (provider), or a recorded trace (replay). Only the decision source
  differs. Resolution, probing, accounting, and termination are one function.
* **Frontend provenance.** Source call lineages exist in
  `finalizeStructuredProgramWithTrackedEntities` and
  `cloneStructuredProgramWithSourceLocations`
  (`lib/Frontend/IR/StructuredProgramArtifact.cpp`). Dataflow finalization
  clears locations (`lib/Dataflow/IR/DataflowCanonicalArtifact.cpp`). Add an
  invocation-local, non-semantic provenance projection, returned by
  `CanonicalDataflowLowering` for admission only.
* **Witness feasibility.** `IrregularFanIn` needs a real per-operation
  in-degree spread up to 32, which a tree of binary operations cannot
  provide. Data-dependent exits and composed instances also need proof that
  their witnesses survive ordinary lowering. T-43 gates the catalog on these
  probes.
* **Synthetic layout.** Put the catalog, composition, emission, admission,
  signatures, and manifest in `lib/Synthetic`, and add
  `tools/loom-synthetic-workloads`, linked to the frontend and Dataflow
  owners. Topology signatures are a pure function over a Canonical Dataflow
  Program and also serve real workloads.
* **Bundle adoption.** `adoptCanonicalParameters` calls
  `parameterGroundTruthTargetKey` unconditionally. The Mapping-provider-policy
  form needs a form dispatch there, not only a new registry entry.
* **DSE seed path.** The root-complete Spatial adapter
  (`lib/DSE/Generators/Mapping/RootCompleteSpatialPnrCandidateGenerator.cpp`)
  freezes candidates for ranking and forwards `preparedCanonicalSeed`. Learned
  restart zero accepts no transferred seed, so the adapter needs a learned
  ranking path.
* **Ray fork.** `temp/mlpin/ray-fork` holds commit `455077546c` with a probe
  venv (`temp/mlpin/verify_pin.py`, torch 2.13.0+cpu). `externals/ray` is at
  the older `85be98c4c4`. The existing probe exercises `gymnasium.Graph`,
  which the environment spec rejects, so the ragged `Dict` capability needs
  its own probe. Fetch the fork's latest `master` and record its upstream base
  tag. Add any missing capability to the fork, not to `loomml`, and then
  repin. The lock file needs a CUDA PyTorch build for the two RTX 4090
  learners.
* **Superseded work.** Branch `dylan/ml-enhancement` holds an earlier RL
  design with offline learning and demonstrations. The new specs forbid both,
  so do not merge it.
* **libtorch.** 72 of the 74 `lib/PnR` translation units compile with
  `-fno-exceptions`, and LLVM is built with `LLVM_ENABLE_EH=OFF`, while the
  libtorch API throws `c10::Error`. Hence the scorer's own target, its
  no-throw interface, and the T-46 probe. Linking `_core` against a separately
  downloaded libtorch inside a process that imported the torch wheel would
  load two copies of `libc10`.
* **Learner memory.** RLlib's GAE connector computes values over the whole
  batch, and the Learner has no gradient accumulation. At 4096-row
  minibatches over graphs up to 32x32 Fabrics, memory needs the T-47 probe
  before the learner is built. Accumulation is not Loom-specific, so it
  belongs in the fork (T-48).
* **Native boundary.** `loomml._core` is built from Loom's CMake tree with
  nanobind. Keep the libtorch scorer in a separately linkable target, so
  scripted steps, environments, and replay build without libtorch.
* **Host.** 56 cores and two RTX 4090s: CPU env runners and two GPU learners.

## Dependencies and Sequence

1. **Foundations.** Spec amendments (T-1, T-2, T-49) and the dependency work
   (T-10 to T-12, T-46) are independent of the builtin work. The builtin work
   runs from the audit (T-3) through schema (T-4), routing and repair (T-5,
   T-6), and the tail and reduction (T-7 to T-9). The libtorch probe (T-46)
   lands here so ABI and process-coexistence risk surfaces before any model
   work.
2. **Data generation.** The provenance projection (T-13) feeds the witness
   gate (T-43), which gates the catalog (T-14). Signatures (T-15) precede
   admission (T-16), which precedes the tool and real-workload signatures
   (T-17). The corpus problem builder (T-18) needs T-4 for the `C` digest and
   T-12 for `_core`.
3. **Environment.** Partial states (T-19) depend only on T-7, so the
   `SpatialCandidateState.cpp` split and T-19 may start while data generation
   is still under way; the user's milestone order applies to what is
   delivered, not to this overlap. The correction stage (T-20), work and
   diagnostics (T-21), and the observation (T-22) follow. The environment
   core (T-23, T-24) also needs the shared pre-restart order (T-8) and work
   accounting (T-21). Then come the Python layers (T-25), then root
   admission and manifests (T-26).
4. **Model and training.** The actor and distribution (T-27), the connector
   (T-28), and the value side (T-29). The learner memory probe (T-47) and any
   fork accumulation (T-48) gate the learner (T-30). Then the curriculum
   (T-31), diagnostics (T-32), checkpoints (T-33), contract registration
   (T-34), and export (T-35).
5. **Deployment and evaluation.** Provider inference (T-36), the trace codec
   (T-37), and replay (T-38) come before the evaluation drivers (T-40), which
   come before the smoke run (T-41). Product integration (T-39, T-44, T-45)
   follows replay. The full run with the Test claim (T-42) closes the plan,
   after the user accepts the smoke run's budget projection.

## Task Breakdown

| Task ID | Description | Target AC | Tag | Depends On |
| --- | --- | --- | --- | --- |
| T-1 | Amend `docs/spec-ml-correction-training.md` and `docs/spec-ml-correction-environment.md` so full Assignment roots respect hard resident claims, and drop the "another mapper's invalid output" example (DEC-2) | AC-16 | coding | none |
| T-2 | Add `ObservationUnrepresentable { member }` beside `OutOfCatalog`, both `Unsupported` before search, in `docs/spec-ml-correction-policy.md`, the learned-correction profile, and the root-complete adapter wording of `docs/spec-dse-feedback.md` (DEC-3) | AC-12, AC-25 | coding | none |
| T-3 | Audit every uncommitted builtin, config, DSE, and traceability spec delta against code. Map each to T-4 through T-9, and map each affected Validation Anchor to existing or new evidence | AC-1, AC-2, AC-3 | analyze | none |
| T-4 | Implement objective registry 3.5, resolved config 12.0 with the flattened `slot_search` record and explicit re-resolution, Spatial config 16.0 with the slot-search union, and System config 8.6 | AC-1 | coding | T-3 |
| T-5 | Implement the PathFinder deltas: attachment frontier, replication groups, price cap, rank-eligible no-progress accounting with trend window and clears, and the Search capture | AC-2 | coding | T-4 |
| T-6 | Implement the exact-repair deltas: repair-ready handoff audit, the restart logical-call budget, equal memo and cold debits, and the `TimedOut`, `RoutingIncomplete`, and `ProofNotEstablished` reasons | AC-2 | coding | T-4 |
| T-7 | Implement the revised handoff, admitted local-transfer adoption, route lengthening, and candidate invariant verification. Extract slot search and restart tail as reusable stage functions | AC-3 | coding | T-5, T-6 |
| T-8 | Implement the reduction deltas: publication cap counting before progress admission, zero-cap rejection, prefix closure by publication or a sound whole-domain proof, and the pre-restart check order | AC-3 | coding | T-7 |
| T-9 | Add the `CorrectionStep` semantic work unit and the correction-step work row (zero for Annealing and System), staged internally; the public registry version moves to 3.5 in T-45 | AC-3 | coding | T-4 |
| T-10 | Fetch the latest `dkupsh/ray` master. Register `externals/ray` and `externals/nanobind` as submodules | AC-4 | coding | none |
| T-11 | Write the fork probe with CPU env runners and two GPU learners, covering ragged observation members, ragged action-distribution inputs, and candidate-set columns through a PPO loss with a stub distribution. Add any missing capability to the fork, repin, rerun on the final gitlink, and update the pins, upstream base, and capability list in `docs/spec-loom-stack.md` | AC-4 | coding | T-10 |
| T-12 | Create `python/loomml/requirements.lock` (TorchScript-capable CUDA PyTorch, PyG, Gymnasium, W&B), the nanobind `loomml._core` target linked against the wheel's libtorch, the four-layer package, and the Ray-import boundary check | AC-4 | coding | T-10 |
| T-13 | Add the invocation-local source-location provenance projection, captured before Dataflow finalization strips locations, without changing Canonical Dataflow identity | AC-6 | coding | none |
| T-14 | Implement the `lib/Synthetic` catalog, parameter domains, combinators, realized parameters, canonical C emission, the oracle profile with refusal, and identity and lineage | AC-5 | coding | T-43 |
| T-15 | Implement the three topology signatures over a Canonical Dataflow Program | AC-7 | coding | none |
| T-16 | Implement admission in order, with deterministic size retries, typed rejections, finalized-graph witness membership and per-instance isolation, and the canonical `SyntheticWorkloadManifest` | AC-5, AC-6 | coding | T-14, T-15 |
| T-17 | Add `tools/loom-synthetic-workloads`. Enumerate real workloads through their manifests and compute their signatures | AC-5, AC-7 | coding | T-16 |
| T-18 | Implement `loomml.train.corpus` problem population over `_core` bindings of `lib/Synthetic`, the frontend, `fabric_template`, TechMapping, and timing publication: corpus configuration, split assignment, one generation run per split, Fabric axes and pairing, capacity-derived sizing, per-graph TechMapping, collision exclusion at both levels, `failed_pairs`, cell coverage, and parallel execution across CPU cores | AC-8 | coding | T-4, T-12, T-17 |
| T-19 | Add partial candidate states to the Spatial owner, after splitting `SpatialCandidateState.cpp`: unbound bindings, per-sink pending readiness, start-state ready routing, typed unbinding in batches, partial objective, deferred relation checks, and lossless capture with router state | AC-9 | coding | T-7 |
| T-20 | Implement the correction stage, with a decision-source parameter: start state, choices, exchangeability, resolution, step support, transition, incumbents, improvement, termination, and handoff into the extracted restart tail | AC-10 | coding | T-9, T-19 |
| T-21 | Implement correction work accounting, interruption boundaries, Level 1 and Level 3 diagnostics, and the worker memory bounds in scratch reservation and worker allocation | AC-11 | coding | T-20 |
| T-22 | Generate and check in `config/ml/correction-policy-operations.1.0.json` with its digest. Implement the native observation, static checks, candidate set, and candidate features | AC-12 | coding | T-2, T-20 |
| T-23 | Implement the environment core: view adoption and fingerprint, problem cache, pre-restart checks in the shared order, the four root recipes with cold recomputation, quality anchors, captures, episode finishing, and `info` | AC-13 | coding | T-8, T-21, T-22 |
| T-24 | Implement exact rational reward with `NestedSaturation` and dyadic `Phi`, reset streams and episode identifiers, start overrides, and fingerprint refusal | AC-13, AC-14 | coding | T-23 |
| T-25 | Bind the environment through `loomml._core.correction` with zero-copy views, typed exceptions, and threading rules. Implement `loomml.env.correction` with the unpadded `Dict` space | AC-15 | coding | T-12, T-24 |
| T-26 | Implement root sources, including witness-derived assignments from the annealing counterpart, canonical admission order, the construction work limit, deduplication, `CorrectionCorpusManifest` per split, the corpus digest, and parallel construction across CPU cores. Build the smoke corpus | AC-16 | coding | T-1, T-18, T-25 |
| T-27 | Start with a scripting probe of the encoder ops. Implement the actor as a batched `nn.Module` core over a disjoint graph union, thin single-graph exported methods, the owning `RLModule`, initialization rules, the `logit_scale` range, and the masked autoregressive action distribution | AC-17 | coding | T-11, T-25, T-46 |
| T-28 | Implement the env-runner connector: observation copies, candidate sets and behavior logits at contract widths, CPU runners with hidden accelerators, and learner-side batch use without recomputation | AC-20 | coding | T-27 |
| T-29 | Implement the critic and outcome heads: pooled embedding, stop-gradient, priors, targets broadcast over complete episodes, and absent quality targets | AC-18 | coding | T-27 |
| T-30 | Implement the PPO learner subclass: outcome losses, gradient channels with NNLS-after-QR projection and caps, parameter groups reapplied after every scheduler update, the KL floor, and the recipe with `gamma = 1` enforcement | AC-18 | coding | T-29, T-48 |
| T-31 | Implement the curriculum callbacks: size class, bands, cells, stage masses, eligibility, and the stage gate | AC-19 | coding | T-26, T-28 |
| T-32 | Implement the required diagnostics with breakdowns, W&B delivery confirmed through the public API, and the `TrainingRunRecord` | AC-27 | coding | T-30, T-31 |
| T-33 | Implement the checkpointable training-state component: pre-restore refusal, resume indices, curriculum state, and warm-start lineage | AC-21 | coding | T-30, T-31 |
| T-34 | Add the Mapping-provider-policy form to the registry and to common bundle adoption. Add the generated architecture-digest file, its generator, and the drift test; register `loom.pnr.correction_policy 1.0` with libtorch `adopt`, returning `Unsupported` without libtorch | AC-21 | coding | T-27, T-46, T-49 |
| T-35 | Implement export: script, save with `loom_contract`, adopt through `_core`, the 64-state Validation panel parity check against the batched learner path, and publication through the Blob Store and ordinary authoring | AC-21 | coding | T-33, T-34 |
| T-36 | Implement provider inference: `P` and `Q` admission and cardinality, libtorch scoring and decoding through the no-throw scorer, no transferred seed at learned restart zero, and the `_core` binding of the ordinary Spatial PnR invocation | AC-22 | coding | T-8, T-21, T-34 |
| T-37 | Implement the `SpatialCorrectionTrace` schema, canonical codec, and publication rules for every outcome class, including `SuffixFailed` classification | AC-23 | coding | T-36 |
| T-38 | Implement replay: three-place validation, `Completed` slot execution with recorded decisions, reducer checks, and typed failures | AC-24 | coding | T-37 |
| T-39 | Implement the DSE descriptor and bundle plumbing: `policy_bundle` slots and trace outputs for kinds 0, 7, and 20, the adopted-handle handoff to callback, Spatial invocations, and finalized-work publication, and cold-recovery revalidation, staged behind registry 3.4 | AC-25 | coding | T-9, T-38 |
| T-40 | Implement the evaluation drivers: Validation checkpoint ranking, root-level diagnostics, the Test primary comparison, the first-candidate rerun, and the full claim record | AC-26 | coding | T-35, T-37 |
| T-41 | Run the smoke training run end to end, rank its checkpoints on Validation, record diagnostics, measure throughput, utilization, construction time, and footprint, and project the full run's budget for the user | AC-27 | analyze | T-32, T-35, T-40 |
| T-42 | After the user accepts the projection: freeze the architecture digest, build the full default-target corpus, run the full training, select a checkpoint on Validation, export the bundle, and run the Test claim once | AC-27 | analyze | T-41, T-45 |
| T-43 | Witness gate: probe every archetype through ordinary lowering at its hardest parameter corner and inside a composition, against finalized-graph membership (exit condition in Implementation Notes) | AC-6 | analyze | T-13 |
| T-44 | Implement the adapter's learned ranking path and pre-ranking checks over every TechMapping candidate, and nested-invocation lineage validation and journal replay from recorded traces | AC-25 | coding | T-39 |
| T-45 | Implement the driver options `--loom-mapping-correction-policy` and `--mapping-correction-policy`, joint-plan binding, the FU reverse-synthesis builder binding, and an explicit `policy_bundle` binding (empty under `Annealing`) in every existing plan builder and caller; then switch the public registry to 3.5 in this one change | AC-25 | coding | T-44 |
| T-46 | Implement the libtorch integration probe: a scorer target compiled with exceptions and RTTI behind a no-throw typed-result interface, CPU libtorch of the locked release and ABI for tools, both import orders in one Python process, and a tool loading the same scripted archive | AC-4 | coding | T-12 |
| T-47 | Probe learner memory on the largest Train size class at the recipe's batch and minibatch sizes. Build a few largest-class Train roots with the T-26 machinery, whatever the smoke corpus holds. Run value computation over the whole batch, then one forward pass and the five encoder backward passes (main, overuse, other, unrouted, quality), keeping the graph until the last, and decide whether accumulation is needed | AC-18 | analyze | T-26, T-29 |
| T-48 | When T-47 requires it, amend the capability list in `docs/spec-loom-stack.md`, add per-channel gradient accumulation and chunked value computation to the Ray fork, repin, and rerun the fork probe | AC-4, AC-18 | coding | T-11, T-47 |
| T-49 | Amend `docs/spec-ml-correction-policy.md` Contract Scope so the 1.0 architecture digest may be regenerated only before the full training run starts, while smoke bundles are discarded, and is frozen from the start of the full run, with the module source path pinned (DEC-10) | AC-21 | coding | none |

## Lead-Reviewer Deliberation

### First Analysis

An independent analysis ran before synthesis (Codex `gpt-6.2-sol`, high
effort,
[analyze-ml-correction-implementation](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3Aeded2504-ed0a-4e18-9a70-bbc4a01f105d%3Adelegate-task%3Ahmz-plan-ml-analysis-1)).
These findings shaped the plan:

* Root admission depends on the environment, so data generation stops at
  problems, and roots are admitted in the environment milestone.
* Validation checkpoint ranking uses exported bundles in ordinary provider
  invocations, so provider inference must land before the training runs.
* The environment needs config 16.0, objective 3.5, partial-state
  projections, `CorrectionStep`, and the restart tail through route
  lengthening. DSE slots, driver options, and trace publication are needed
  only for deployment.
* Frontend provenance exists in Structured Program finalization, but Dataflow
  finalization clears it.
* Two spec gaps: full Assignment roots with hard resident conflicts cannot be
  loaded (resolved as DEC-2), and `OutOfCatalog` doubles as a
  representability reason (resolved as DEC-3).

The analysis and the plan agree on the milestone order, on native placement of
the correction stage and observation, and on a separately linkable libtorch
scorer. The analysis also offered a Python orchestration alternative for the
generator; the user chose native C++ instead.

### Intermediate Review

Pass 1 (Codex `gpt-6.2-sol`, high effort,
[review-ml-correction-plan](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3Ae43c0665-7e2b-4cbb-a684-53e236576faf%3Adelegate-task%3Ahmz-plan-ml-review-1))
reviewed the first candidate, which had 17 ACs and 31 tasks. It agreed with
the milestone order, the shared native step and candidate set, and the
runtime-free replay design. All eleven required findings were applied:

* **R-1:** builtin deltas split into T-5 to T-9, with AC-1 to AC-3 naming
  frontier, replication, price cap, rank eligibility, logical work, the
  prefix and cap rules, route lengthening, and the objective 3.5 rules.
* **R-2:** signatures (T-15) now precede admission (T-16). AC-5 uses a fixed
  canonical generation run. AC-6 and AC-8 gained first-failure,
  retry-exhaustion, witness-isolation, variant-assignment, capacity-sizing,
  graph-level-exclusion, and manifest-only workload selection cases.
* **R-3:** AC-13 covers quality-anchor construction and validation, post-tail
  scoring, limits as terminations, and discarded tail failures.
* **R-4:** AC-14 is new and covers episode identifiers, streams, overrides,
  and single construction. AC-16 covers admission order and retained
  pre-restart failures. AC-21 covers resume indices and curriculum state.
* **R-5:** AC-10 adds the failed Exchange, Displacement, and termination
  order. AC-11 is new and covers work, interruption, diagnostics invariance,
  and worker memory. T-21 is new.
* **R-6:** trace work is split into T-36 to T-38, covered by AC-22 to AC-24,
  including second-host replay without bundle or runtime.
* **R-7:** T-2 also amends the DSE adapter wording. AC-25 and T-39 cover
  pre-ranking checks, the learned ranking path, single import, and nested
  replay.
* **R-8:** AC-12, AC-17, and AC-21 cover relabeling invariance, reachability
  edge cases, `logit_scale`, the complete `adopt` rule set, and the parity
  tolerance. T-34 changes common adoption.
* **R-9:** T-29 and T-30 are split. AC-18 and AC-19 cover the stop-gradient,
  targets, priors, caps, parameter groups, KL floor ordering, and gate
  boundaries.
* **R-10:** AC-20 is new and covers the sampling contract. T-28 owns it.
  AC-26 and AC-27 cover the tie-break, Train cuts, denominator, interruption
  retention, separate reports, and the run record.
* **R-11:** the smoke run (T-41) depends on the Validation driver (T-40).
  T-11 repins after any fork patch. T-18 uses `_core` and depends on T-12.

R-12 was unresolved: synthetic witness feasibility. It is now addressed by
T-43, an `analyze` gate with an exit condition in Implementation Notes.

Intermediate review stopped after one pass. The final council then reviewed
the revised version, and its members re-checked the R-findings.

### Final Council Review

**Pass 1, plan version `22539279af9fc350`.** All three members returned
`CHANGES`.

* Codex `gpt-6.2-sol`, high effort
  ([council-review-ml-correction-plan-sol](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3A71707fc5-b137-484a-9379-978928458e7e%3Adelegate-task%3Ahmz-plan-ml-council-sol-1)):
  seven required findings.
  * S-1: AC-1 counts graph-boundary input edges and excludes boundary-output
    and SCC-internal edges.
  * S-2: T-23 depends on T-8 and T-21, and T-40 depends on T-37.
  * S-3: the witness gate now checks finalized-graph membership, with a
    pruned-motif case and identity invariance (AC-6, T-13, T-43); retry
    attempts are recorded only on rejected rows.
  * S-4: registry 3.5 switches publicly in T-39. The DSE work is split into
    T-39, T-44, and T-45, with the adopted-handle handoff and DSE-boundary
    bundle cases in AC-25.
  * S-5: AC-23 and AC-24 add the `SuffixFailed` and prefix `InternalError`
    cases and the interrupted trace with no `Completed` slot. AC-11 compares
    worker counts under fixed decisions.
  * S-6: AC-8 requires one generation run per split. AC-16 pins root
    enumeration and the corpus digest order.
  * S-7: AC-26 adds the full report and the claim record.
* Gemini `gemini-4-hydrogen`, high thought level
  ([council-review-ml-correction-plan-gemini](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3A71707fc5-b137-484a-9379-978928458e7e%3Adelegate-task%3Ahmz-plan-ml-council-gemini-1)):
  three required and three optional findings, all applied.
  * G-1: T-8 now gates T-23 and T-36, T-37 gates T-40, and T-30 gates T-33.
  * G-2: T-46 adds the early libtorch probe.
  * G-3: T-18 and T-26 run in parallel, and T-41 measures the smoke run and
    projects a budget that the user accepts before T-42.
  * G-4: partial states may overlap data generation.
  * G-5: the fork probe runs with two learners.
  * G-6: zero-cap rejection and `AssignmentAttemptPerSeed` are covered.
* Claude `claude-opus-5-5`, high effort
  ([council-review-ml-correction-plan-opus](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3A71707fc5-b137-484a-9379-978928458e7e%3Adelegate-task%3Ahmz-plan-ml-council-opus-1)):
  six required and five optional findings, all applied.
  * O-1: the scorer target, wheel libtorch for `_core`, and the import-order
    probe (AC-4, T-46).
  * O-2: the batched actor core with single-graph exported methods, a
    scripting probe, and per-graph equality (AC-17, T-27).
  * O-3: the learner memory probe and fork accumulation (T-47, T-48).
  * O-4: ragged action-distribution inputs and candidate-set columns in the
    fork probe (T-11).
  * O-5: the generated digest file, its generator, and the drift test, with
    the user's DEC-10 (AC-21, T-34, T-49).
  * O-6: the T-37 dependency and the `_core` invocation binding (AC-22,
    T-36).
  * O-7: W&B delivery read back through the public API.
  * O-8: the 10x groups reapplied after each scheduler update.
  * O-9: a TorchScript-capable lock.
  * O-10: the `lib/Synthetic` binding, and T-13 split into T-13 and T-43.
  * O-11: the trivial signature test replaced with vertex-order
    independence.

**Pass 2, plan version `d2b7e850961915d8`.**

* Gemini
  ([council-recheck-ml-correction-plan-gemini](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3A34937b93-8ed4-499f-8f3e-f98af7922c53%3Adelegate-task%3Ahmz-plan-ml-council-gemini-2)):
  `APPROVE`. G-1 to G-6 were resolved, with no new findings.
* Claude Opus
  ([council-recheck-ml-correction-plan-opus](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3A34937b93-8ed4-499f-8f3e-f98af7922c53%3Adelegate-task%3Ahmz-plan-ml-council-opus-2)):
  `APPROVE`. O-1 to O-6 were resolved. Two optional notes were applied to
  T-47: largest-class roots built on purpose (O2-1), and the five-channel
  backward passes in the memory probe (O2-2).
* Codex Sol
  ([council-recheck-ml-correction-plan-sol](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3A34937b93-8ed4-499f-8f3e-f98af7922c53%3Adelegate-task%3Ahmz-plan-ml-council-sol-2)):
  `CHANGES`. S-1 to S-7 were resolved, and three new findings were applied.
  * S2-1: the public switch to registry 3.5 moved to T-45, together with
    builder bindings and the learned checks, and staged behind 3.4 until then
    (AC-25, T-9, T-39, T-45).
  * S2-2: T-49 and DEC-10 freeze the digest at the start of the full run.
  * S2-3: T-27 depends on T-46.

**Local re-checks by Codex Sol, the affected member.**

* Version `b9ab074a9bbaaeed`
  ([council-recheck-ml-correction-plan-sol-local](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3A34937b93-8ed4-499f-8f3e-f98af7922c53%3Adelegate-task%3Ahmz-plan-ml-council-sol-3)):
  `CHANGES`. S2-1 and S2-3 were resolved. S2-2 was still open, because
  DEC-10 still allowed regeneration until the first claim-supporting bundle.
  DEC-10 was reworded to the full-training cutoff.
* Version `dd5e2da64be1a5fd`
  ([council-recheck-ml-correction-plan-sol-dec10](t3-thread://v2/50892245-1295-45f2-ae73-26c2e0cfe2b6/thread:delegated-task:command%3Amcp%3A34937b93-8ed4-499f-8f3e-f98af7922c53%3Adelegate-task%3Ahmz-plan-ml-council-sol-4)):
  `APPROVE`. S2-2 was resolved, with no new findings.

### Convergence Status

converged. The reviewed version is the plan as of `dd5e2da64be1a5fd`; this
deliberation section was then updated to record the result.

* Gemini and Opus approved `d2b7e850961915d8`.
* Every later edit is a local correction reviewed by Codex Sol, which
  approved `dd5e2da64be1a5fd`.
* Opus's two optional T-47 notes were applied after its approval and checked
  by Sol, not by Opus.
* Intermediate review ran one pass instead of continuing until agreement.

All required findings are resolved, and no decision is `PENDING`. The plan
is ready for implementation.

## Pending User Decisions

- DEC-1: Plan scope. Decision: the full stack, through the deployed provider
  and the Test comparison.
- DEC-2: Full Assignment roots with hard resident conflicts. Decision: narrow
  the specs. Full Assignment roots may violate only temporarily admitted
  kinds, and must respect hard resident claims.
- DEC-3: Static observation reasons. Decision: add `ObservationUnrepresentable`
  beside `OutOfCatalog`.
- DEC-4: Builtin deltas. Decision: implement them as a prerequisite milestone
  in this plan.
- DEC-5: Ray fork pin. Decision: update to the most up-to-date fork commit.
- DEC-6: Synthetic generator placement. Decision: a native C++ library and
  tool.
- DEC-7: Oracle profile. Decision: the repository's built clang, fixed flags,
  and the loom environment's C and math library.
- DEC-8: Run scale. Decision: a smoke corpus first, then the full
  default-target corpus.
- DEC-9: Experiment tracker. Decision: Weights & Biases.
- DEC-10: Architecture digest bootstrap. The user chose a provisional digest;
  the plan sets the cutoff at the start of full training. Register 1.0 with a
  generated digest file and a drift test. The digest may be regenerated only
  before the full training run starts, and smoke bundles are discarded. It is
  frozen at the start of the full training run (T-42). Any change after that
  is a new contract version. The policy spec is amended to say so (T-49).

## Implementation Notes

* Specs are the source of truth. When implementation finds a spec
  contradiction, amend the owning spec first, as T-1 and T-2 do.
* **Witness gate exit condition (T-43).** Before T-14 commits the catalog,
  each archetype needs an ordinary-lowering witness:
  * at its hardest parameter corner, such as `IrregularFanIn` with maximum
    fan-in 32, `DataDependentLoop` in every form, and `Worklist` at
    capacity 64; and
  * inside at least one composition.

  Provenance is captured before Dataflow finalization strips locations, and
  a witness counts only when its operations survive finalization
  (`finalizeCanonicalDataflowWithTrackedEntities` prunes unreachable private
  symbols) and belong to the assigned instance. If a witness cannot hold under ordinary
  compilation, stop and bring that exact witness rule to the user. Do not
  weaken the rule or disable an optimization.
* Committed tests protect only Validation Anchors and the joints named in the
  ACs. Follow the existing patterns: C++ test executables with `.test` lit
  drivers under `test/pnr` and its siblings, and the `%python` lit
  substitution for package-boundary checks. Smoke and full runs are evidence
  records, not committed tests.
* No progress markers (`Step`, `Phase`, `Milestone`, `AC-N`, `T-N`) in code,
  comments, or commit messages.
* Keep files below 2,000 lines. Split `SpatialCandidateState.cpp` before
  adding partial-state support.
* Use typed enums for every closed set (`SyntheticArchetype`,
  `SyntheticRejection`, `RootRecipe`, `CorrectionEnding`, `SlotStop`, node and
  arc kinds). Strings appear only at serialization boundaries.
* Build in the `loom` conda env (`conda activate loom`, `make loom`). The
  Python harness uses its own environment, created from the lock file.
* Validation: `make loom`, then the lit suites (`test/pnr`, `test/dse`,
  `test/frontend`, `test/app`) and the new ML lit directories, then the
  package-boundary check against the installed `loomml`.
* Use `./temp` for scratch corpora and runs, never `/tmp`.
* The W&B API key is a host secret. It never enters the repository or any
  record.

## Original Design Draft

> Can you generate a plan for implementation of the ML-based specs. I would
> like to start with data generation, then the enviornment, then the ml model
> and training.

Later clarifications from the user:

* Scope: full stack (DEC-1).
* Builtin 16.0 deltas: include as a prerequisite (DEC-4).
* Ray fork: "update to the most up-to-date ray fork" (DEC-5).
* Generator: native C++ tool (DEC-6).
* Oracle: pinned LLVM clang (DEC-7).
* Full roots: narrow the spec (DEC-2).
* Static check: separate reason (DEC-3).
* Run scale: smoke then full (DEC-8).
* Tracker: Weights & Biases (DEC-9).
