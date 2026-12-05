# Correction Training Environment

This document owns the reinforcement-learning environment used to train
correction policies:

* the environment view and fingerprint;
* the observation as the environment exposes it;
* actions;
* reward;
* the step;
* termination conditions;
* reset, including correction problems, roots, construction, and capture;
  and
* the Python exposure.

The environment is a training harness over the native correction stage of the
[Learned Correction PnR Profile](spec-pnr-provider-learned-correction.md).
It replaces only the profile's sampled decoder with an externally supplied
action. The following are the profile's, executed by the same native code:

* correction choices;
* step support;
* exchange resolution;
* transition handling;
* termination; and
* incumbent handoff.

This document does not own the corpus generation policy, curriculum, or
training algorithm; those are owned by
[Correction Policy Training](spec-ml-correction-training.md). The boundary
rules every learned environment obeys are owned by
[Machine Learning Boundary](spec-ml-boundary.md).

## Nonsemantic Status

The environment publishes nothing. Episodes, rewards, roots, trajectories,
and observation buffers are process-local values or non-Artifact files. None
enters a Mapping, an Evaluation, a DSE lineage edge, or an
`InvocationManifest`.

A state the environment reaches becomes a Mapping only when the ordinary
provider reaches it under the same `C` with a bundle and the state passes
ordinary final closure and verification.

## Environment View And Fingerprint

```text
ResolvedCorrectionEnvironmentView  // loom.ml.correction_environment 2.0
{
  spatial_pnr_config_digest       // C; selects LearnedCorrection
  policy_contract: ModelParameterContractRef
}
```

Adoption rejects a `C` whose search completion goal is not
`ExhaustConfiguredWork`, so that an episode keeps improving a schedule after
it becomes feasible. Adoption also rejects a `C` whose selected total
ordering does not satisfy all four conditions:

* every level that carries a violation term carries only violation terms;
* every such level precedes every level that carries a measure term;
* every violation kind that `C` admits as temporary has a positive weight in
  some such level; and
* every violation term uses a minimizing, zero-origin, unit-quantum code
  with lower bound zero.

The builtin orderings satisfy this rule. The levels that carry violation
terms are the **violation levels**. The remaining levels are the **measure
levels**.

Under this rule, a feasible state has an all-zero violation tuple. Every
complete infeasible state has a positive value in some violation level, so
its tuple is strictly worse. A partial state's unplaced count ranks it, as
[Reward](#reward) defines.

The **environment descriptor** is `loom.ml.correction_environment 2.0`. It
versions both this view and the reward constants below. The environment
fingerprint is the digest of the view's canonical bytes, the environment
descriptor version, and the correction profile descriptor. A root
capture, curriculum, or checkpoint made under another fingerprint is refused,
and nothing is migrated.

An environment refuses a corpus manifest whose `C` digest or environment
descriptor version differs from its own. The environment, its root
construction, and the learned Test arm adopt `C` from the manifest's
canonical bytes after checking them against the digest.

The split an instance draws from is a construction argument. It is not part
of the fingerprint.

## Observation

The policy-visible observation follows the contract's
[Observation](spec-ml-correction-policy.md#observation), which owns its
exact columns, enums, and encoding. It describes the frozen problem, the
current candidate state, and the retained incumbent:

* **The mapping as one graph.** Fabric occurrences, routing links,
  realizations, and nets are typed nodes. Fabric, dataflow, placement, and
  routing relations are typed arcs, so the current placement and routing
  appear as arcs of the graph.
* **Global run state.** Fixed-width features of the episode: the current
  violation and unplaced counts, the measure values relative to the run
  start, and whether a feasible incumbent exists. The environment clock
  carries the remaining correction and no-progress budgets.
* **Domains, computed.** Per-occurrence hardware-class sets and a sparse
  exclusion list, from which each anchor's type-compatible values are
  computed exactly. With the anchor's current binding, they determine its
  choices, so the observation stores neither domain lists nor an action
  mask.

The observation has no size cap and no padding.

Every member uses the narrowest representation that holds it exactly, as the
contract's member widths fix: small enums in one byte, and indices and
counts in 32 bits. Anything the policy can compute from the observation,
such as its action mask, is computed rather than stored. Members keep those
widths through environment buffers, RLlib
episodes, and sample batches, and are widened only where a computation
requires it.

The observation space is a Gymnasium `Dict` with one member per contract
member and one environment-owned clock:

* one variable-length member per node column and per arc field, each at its
  contract width;
* `global`: a fixed-shape `Box`;
* `class_support`, a variable-length member at its contract width; and
* `domain_exclusions`, carried as three parallel variable-length members,
  the anchor ordinal (int32), the occurrence node index (int32), and the
  instruction-context ordinal (int16), as arc fields are; and
* `clock`, a dense float32 `Box` of shape `(4,)` for the training value
  heads.

The clock holds `log1p` of the number of consumed steps, the remaining
correction steps, the remaining no-progress steps, and the step of the
first retained feasible incumbent. The last column is zero until the run
retains an incumbent. The environment emits the clock at reset and after
every consumed step, including refusals and the terminal step. Native
policy decoding and scoring receive only the contract members.

Variable-length members are carried unpadded by the pinned fork's
ragged-batch support. A homogeneous Gymnasium `Graph` is not used, because it
cannot keep the columns' distinct widths.

Observations handed to RLlib are copies taken before the next `step`, every
member included. No RLlib episode retains a buffer by reference.

Observation buffers are zero-copy views and stay valid until the next `step`
or `reset`. A non-terminating refused step rewrites only the clock. A
terminating step returns the post-tail observation and the clock at the
correction ending.

## Actions

An action names one anchor and one value for it:

```text
CorrectionAction: Box(int32, shape = 2) = (anchor ordinal, value ordinal)
```

* The anchor ordinal indexes anchors in canonical order.
* The value ordinal indexes that anchor's frozen domain `D_s(a)` in canonical
  order.

An action is one environment step that carries both the software element, an
anchor realization, and the hardware element, one of that anchor's supported
values: an occurrence, together with an instruction context for a compute
anchor. The policy encodes the action autoregressively: its
[Action Distribution](spec-ml-correction-policy.md#action-distribution)
factors the joint choice into the software element and the hardware element
given that software element. Both factors are chosen within the same step;
the environment receives the completed pair.

An action asks for that anchor to be bound to that value, whether the anchor
is unbound or already bound: one action space both builds and corrects the
mapping. Whether it applies as a Move, an Exchange with the value's single
blocker, or a displacement of the value's occupants is decided by the
profile's
[Exchange Resolution](spec-pnr-provider-learned-correction.md#exchange-resolution),
not by the action. There is no Stop action and no action language beyond the
profile's binding actions.

The valid actions in a state are exactly the profile's
[Step Support](spec-pnr-provider-learned-correction.md#step-support): for
every anchor, each type-compatible value except its current binding. The
native candidate set supplies the hardware mask for the chosen anchor, so
the environment stores no mask. Occupied values are valid: placing onto one
exchanges or displaces its occupants. Which valid actions are refused or
otherwise non-advancing is the profile's
[Transition](spec-pnr-provider-learned-correction.md#transition).

An action outside the current support raises a typed error before any
mutation or work charge. It is never coerced.

## Reward

Reward is a training signal. Incumbent selection uses exact
`ObjectiveVector` integers.

* Every feasible outcome scores above every infeasible outcome.
* For the builtin Spatial ordering, the quality term gives performance
  priority over efficiency.
* A feasible outcome earns a bonus of at most 0.05 for reaching its first
  feasible incumbent earlier. Later improvements can increase the quality
  term while keeping that bonus.

Feasibility requires every realization bound and zero violations. Let `p` be
the outcome's unplaced count, `V` the exact integer values of the violation
levels, and `M` those of the measure levels, each in `C`'s order. Let `N`
be the anchor count and `s_F` the number of consumed decisions when the
run first retains a feasible incumbent. The terminal reward is

```text
feasible:   R_T =  1 + (1/2) * NestedSaturation(M) + (1/20) * f_N(s_F)
infeasible: R_T = -2 + NestedSaturation(p ++ V ++ M)
f_N(s) = (N + 1) / (s + N + 1)
```

Feasible terminal rewards lie in `(1, 1.55]` and infeasible terminal rewards
lie in `(-2, -1]` in exact arithmetic.

The environment records `s_F` once, at reset or after a consumed step.
A feasible reset gives `s_F = 0`. Refusals before the first feasible
incumbent count toward `s_F`. If the restart tail first makes the
outcome feasible, the terminal reward uses the ending decision count.
The final observation still has a false incumbent flag and a zero last
clock column. The quality target is `NestedSaturation(M)` of the post-tail
outcome.

Because `p` leads the infeasible tuple, an outcome with unplaced
realizations ranks below every complete outcome.

`NestedSaturation` maps a tuple of nonnegative integers into `(0, 1]`, with
each level anchored at a value `a`. The levels of `p` and `V` are anchored at
their episode-start values. The levels of `M` are anchored at the root's
**quality anchor**: the measure levels of the same problem's `RestartStart`
construction at the root's restart ordinal, or the root's own start measure
levels when that construction fails. It fails only with a typed
construction failure of the `RestartStart` recipe, such as relation
initialization producing no seed; the anchor construction always runs to
completion and ignores the corpus work limit, deduplication, and run-start
admission. A partial start's measures are near
zero, so anchoring `M` there would flatten the quality signal; the
`RestartStart` levels are a complete mapping's scale.

```text
f_a(v) = (a + 1) / (v + a + 1)     // f_a(0) = 1, f_a(a) is about 1/2

lo = 0; hi = 1
for (v, a) in tuple, in order:
  width = hi - lo
  hi = lo + width * f_a(v)
  lo = lo + width * f_a(v + 1)
return hi
```

For integer values, the half-open per-level intervals `(lo, hi]` are
disjoint and ordered. Nesting therefore makes the result strictly decreasing
in the tuple's lexicographic order.

Within a root, the infeasible reward follows the order of `p ++ V ++ M`
and equal tuples earn equal rewards. For feasible outcomes with equal
`s_F`, the builtin Spatial ordering gives performance strict priority
over efficiency in exact arithmetic. A difference greater than 0.05 in the
quality term wins at any speed. Smaller differences can trade against speed.
Equal feasible tuples with equal `s_F` earn equal exact rewards. With
different `s_F` they separate in exact arithmetic and can tie after
binary64 rounding. Across roots, the quality anchors can give equal
objectives different rewards.

The environment composes saturation, speed, and the shaping offset in exact
rationals, then rounds the step reward to binary64 once. Deep quality levels
can tie after rounding. Feasible terminal rewards remain above infeasible
terminal rewards after rounding. Candidate ranking uses exact weighted levels
and the canonical semantic tie-break. Incumbent retention replaces an
incumbent only when its exact weighted levels improve, keeping the first
incumbent on a tie.

Shaping is potential-based, with discount 1 and `N` the anchor count, which
is positive by root admission:

```text
Phi(s) = - 1    * p / (p + N)       // p: unplaced count
         - 9/10 * u / (u + N)       // u: UnroutedObligation count
         - 3/4  * c / (c + N)       // c: CapacityOveruse count
         - 1/10 * o / (o + N)       // o: sum of every other violation count
```

`Phi` is rounded to the nearest multiple of `2^-21`, with ties to even. Step
rewards are:

```text
step without an ending:  r = Phi(s') - Phi(s)    // 0 for a refused step
step with an ending:     r = R_T - Phi(s)        // s: the state before
                                                 // that step
```

Shaping differences are dyadic, so they are exact in binary64. The
undiscounted return of a terminated episode therefore equals
`R_T - Phi(s_0)`, up to the one rounding of the final step reward. Length
enters only through the feasible speed band.

## Step

`step(action)` executes one correction step with the profile's native code:

1. Check the action against the current support.
2. Resolve, probe, and commit or refuse the action, and charge its work,
   exactly as in the profile's
   [Transition](spec-pnr-provider-learned-correction.md#transition).
   * A committed action changes the state.
   * A refused action keeps or restores the exact prior state. A
     non-terminating refused step rewrites only the clock. A terminating
     refusal returns the post-tail observation.
3. Run the profile's after-step termination checks.
4. When a termination condition holds, finish the episode, as
   [Termination Conditions](#termination-conditions) defines.
5. Return the observation, the step reward, `terminated`, `truncated =
   false`, and `info`.

Applying an action is deterministic: the next state depends only on the
current state and the action.

`info` carries, per step:

* the probe outcome;
* the exchange resolution;
* the sign of the selected search-energy difference;
* the `CorrectionEnding` and handoff case, when one occurred;
* the terminal exact objective, and the eight exact owner-projected
  violation counts, whatever `C` selects; and
* at the episode's end, the quality target `NestedSaturation(M)` of a
  feasible outcome, anchored at the root's quality anchor, and whether it is
  present.

## Termination Conditions

An episode terminates when the profile's correction run ends. The conditions
and their evaluation order are the profile's
[Termination](spec-pnr-provider-learned-correction.md#termination):

* **`StepLimitReached`:** the correction step limit is consumed.
* **`NoProgressLimitReached`:** the no-progress limit of consecutive
  non-improving steps is reached.

`FirstFeasible` never arises, because the view requires
`ExhaustConfiguredWork`. `NoAnchors` never arises, because root admission
rejects a root whose run would end at run start. Every condition is a Gymnasium termination,
including the step and no-progress limits. The deployed provider enforces
the same limits, so the scored outcome is the one the provider's slot would
reach: the candidate state after the restart tail, or the final partial
state when there is no handoff. The
environment never truncates an episode; a fragment boundary is RLlib's and
is not an ending.

When an episode terminates, the environment finishes it as the provider
does:

* the profile's
  [Incumbent Handoff](spec-pnr-provider-learned-correction.md#incumbent-handoff);
  and
* the builtin restart tail under `C`, through route lengthening and
  candidate invariant verification. The exact-repair stream is keyed by the
  root's restart ordinal.

The episode outcome is the candidate state after the tail, whatever typed
result repair returned, and it determines the terminal reward. When the
episode never reached a complete state, there is no handoff and no tail: the
outcome is the final partial state, scored as infeasible. Mapping
finalization and publication are not run. An `InternalError` in the tail
raises a typed error, and RLlib's env-runner fault handling discards the
episode.

Training runs the environment without execution control: it observes no
deadline or cancellation, so an episode is never interrupted. Harness
shutdown discards the episodes in progress, which never reach a learner,
as [Sampling](spec-ml-correction-training.md#sampling) requires.

## Reset

`reset` starts an episode from a root. Usually the root is empty, as the
deployed provider starts, and the policy binds every realization. A root may
instead be a partial mapping to finish or a full, invalid mapping to fix, as
[Problems And Roots](#problems-and-roots) defines. Either way the policy
places and replaces elements until the episode terminates.

1. Select a root. It is either drawn from the training-owned distribution
   installed for the instance's split, or named by the `options` start
   override.
2. Restore the root's capture.
3. Initialize the correction run as the profile does.
4. Return the first observation, with the root's file SHA-256 in reset
   `info`. The digest identifies the manifest row for the training
   controller; the policy never reads it.

A start override must name an admitted root of the instance's own split.
Any other entry is rejected before restoration. A start override consumes no
random stream and is never retried. It does still advance the local episode
index.

An episode's **identifier** is the tuple
`(run seed, env runner index, vector index, local episode index)`. The local
episode index counts episodes per `(env runner index, vector index)` slot.
Each instance is constructed with its run seed, its slot indices, and its
starting local episode index. That index is zero for a fresh run, and the
checkpointed position on resume.

Root draws consume one stream keyed by that identifier. Native owners keep
their own streams, such as the restart-keyed exact-repair stream. Beyond
those, no environment operation consumes randomness.

### Problems And Roots

A correction problem is the exact tuple
`CorrectionProblemRef { dataflow, tech_mapping, fabric, constraints,
physical_timing_profile }`, with `C` taken from the view. The timing profile
is the exact profile view the Spatial invocation takes, recorded by its
owning Artifact reference and digest. Environment adoption freezes each
problem once per process through the ordinary Spatial owner and caches it
by that complete identity.

A root is an exact correction start that ordinary owners can replay:

```text
CorrectionRoot {
  problem: CorrectionProblemRef
  recipe: RootRecipe
  replay: spatial config, freeze, objective registry, physical timing
          profile, and correction descriptors
  objective: ObjectiveVector          // exact, recorded at creation
  quality_anchor: measure levels      // exact, recorded at creation
  feasibility: WitnessKnown | Unknown
}

RootRecipe =
    Empty { restart_ordinal }
  | RestartStart { restart_ordinal }
  | AnnealingFailure { restart_ordinal }
  | Assignment { assignment: [(realization key, value key)],
                 restart_ordinal }
```

An `Assignment` loads a mapping. It may be **full**, binding every
realization, or **partial**, binding a subset and leaving the rest unbound.
Keys are canonical typed keys of the realization and of a value in its
frozen domain `D_s`, and each realization appears at most once. A full
assignment must respect hard resident claims and may carry only violations
admitted by `C`'s temporary-violation policy.

Every recipe's restart ordinal keys its exact-repair stream at handoff.

#### Construction

Construction runs only ordinary owners.

* **`Empty`** is the profile's
  [start state](spec-pnr-provider-learned-correction.md#partial-candidate-states):
  every realization with a single-value domain is bound, and every anchor is
  unbound. A start state that ends the slot before correction, as the
  profile defines, rejects the root with that typed reason.
* **`RestartStart`** runs builtin relation initialization with that restart
  ordinal's initializer stream, then coupled initial route closure, under
  `C`. The result is a full mapping for the policy to fix.
* **`AnnealingFailure`** works inside a restart slot of `C`'s own frozen
  problem.
  * It runs builtin relation initialization and coupled initial route closure
    for the restart ordinal.
  * It then runs the builtin `Annealing` stage with the action-proposal and
    annealing records of the corpus manifest's `counterpart_config`, the one
    counterpart config. Construction checks that the counterpart differs from
    `C` only in its Spatial slot search, which is the `Annealing` arm.
  * The root is the state the annealing stage hands off. The restart tail is
    not run.
  * The recipe is admitted only when the annealing stage handed off without a
    feasible incumbent.
* **`Assignment`** starts from the `Empty` state, which already binds every
  fixed realization, and commits each listed anchor binding, in canonical
  realization order, as a binding action through the executor in Search
  context. Anchors it does not list stay unbound. A listed fixed realization
  must name its sole domain value and is otherwise only checked. A key that
  does not resolve, or a listed binding that is refused or whose probe rolls
  back for any reason, rejects the root with that typed reason.

Before any root of a problem is constructed, the problem must pass every
deterministic check the ordinary provider makes before its first restart, in
the profile's pre-restart order of
[Decision Trace](spec-pnr-provider-learned-correction.md#decision-trace):
freeze proofs, the observation's static checks, then the builtin's other
checks in the order of
[Frozen Domains](spec-pnr-provider-builtin.md#frozen-domains). A problem that fails one contributes no
roots, keeps the first failure's typed reason in the manifest's `rejected`
list, and stays in `problems` for provider evaluation.

Construction then cold-recomputes the objective. It requires all of the
following:

* the recorded replay descriptors equal the current ones;
* the recomputed `ObjectiveVector` and quality anchor equal the recorded
  ones exactly; and
* a correction run started at the root would not end at run start.

A root that fails any deterministic check is rejected with a typed reason
and is never repaired. An Artifact import produces `ProblemImport` only
for a missing exact object or verified invalid content, including invalid
closure dependencies. An operational Artifact Store failure during import
or publication aborts construction with `ArtifactIO`. Allocation failure
during calibration sample reservation aborts construction with
`ResourceExhausted`. Both aborts permit retrying the same recipe.
A provider change that alters construction
must change a replay descriptor, so stale roots are rejected rather than
reinterpreted: the freeze descriptor versions the frozen domains and hard
relations used to check a root's bindings, and the correction descriptor versions
root admission, the start state, transition outcomes, and work charges.
Correction 2.1 records the full `Assignment` check against `C`'s
temporary-violation policy. Correction 2.2 records partial starts with
pending recurrence timing for unbound endpoints, as defined by Spatial
freeze 2.28. Correction 2.3 records the builtin calibration scratch ceiling
for `AnnealingFailure` admission. Because the
fingerprint includes the correction descriptor, a new correction version also
refuses every capture, curriculum, and checkpoint made under the earlier one,
even for the same `C`.

`WitnessKnown` means a verified Mapping for the same problem exists in the
corpus, for example the Mapping a witness-derived assignment came from.
`Unknown` makes no feasibility claim.

#### Capture

After construction, the environment captures the constructed state through
the profile's lossless
[candidate capture](spec-pnr-provider-learned-correction.md#partial-candidate-states),
the same mechanism that retains the provider's best complete state. During
corpus construction, each problem job owns a cache that retains its freeze
and restart seeds until the job ends. It retains a prepared root only until
the job verifies or rejects it, so verifying an admitted root replays it
without constructing it again. A `RestartStart` shares its unchanged seed
capture.

A capture persists as a **start**: the capture's canonical encoding followed
by the work its construction consumed. Only construction and verification,
as [Persisted Starts](spec-ml-correction-training.md#persisted-starts)
defines, construct a root, at most once per cache, and encode its start.
Environment adoption never constructs a root. It freezes the root's problem,
decodes the start, cold-recomputes the restored state's objective, and
requires it to equal both the recorded objective and the restored run's
incremental objective. A correction run started at the restored state must
not end at run start. A start that does not decode or fails a check is
refused as `MalformedStart`. Every reset restores from the adopted capture.

## Python Exposure

The environment follows the layering in
[Python Boundary](spec-ml-boundary.md#python-boundary):

```text
loomml._core.correction    problem cache, root construction, capture and
                           its start encoding, correction stage, observation
                           buffers, candidate set, reward
loomml.env.correction      gymnasium.Env over one native instance
loomml.rllib.correction    RLlib extensions: env creator, RLModule, action
                           distribution, PPO learner, and callbacks
```

`Corpus.replay` admits roots by constructing them and serves only
verification. `Corpus.adopt` admits roots from their persisted starts. Both
take an optional `RootConstruction` cache, a construction job's, and use the
process cache otherwise. `RootConstruction.release_roots` drops the
cache's prepared roots.
`Corpus.root` returns an admitted root's facts, record, and encoded start.

`info` carries the members listed in [Step](#step).

No witness or other hidden corpus label is observable through either the
observation or `info`. The root digest in reset `info` is an identifier, not
supervision, and never reaches the policy.

## Validation Anchors

Retained evidence must cover:

* construction of each recipe kind on a real problem to its recorded exact
  objective, and rejection of a root whose descriptors or objective differ;
* losslessness of a capture: restored and constructed states yield identical
  states under the same action sequence, from a partially routed root;
* identity of the environment step and the provider step under one scripted
  action sequence;
* rejection of an unsupported action before mutation or work charge; and
* the return identity, within one binary64 rounding, on a real episode with
  committed, refused, and Exchange steps.
