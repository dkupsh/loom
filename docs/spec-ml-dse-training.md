# Hardware Search Policy Training

This document owns the hardware search corpus and splits, curriculum and
recipe, checkpoint selection, bundle export inputs, diagnostics, comparison
against annealing, and run record. Training runs over the
[Hardware Search Training Environment](spec-ml-dse-environment.md) and
produces bundles under the [Hardware Search Policy Contract](spec-ml-dse-policy.md).
The [Graph Policy Core](spec-ml-graph-policy.md) owns the shared learning and
export machinery. [Hardware Search](spec-dse-hardware-search.md) owns the
native search, objective, and deployment.

Training follows the [Training Boundary](spec-ml-boundary.md#training-boundary).
The exported `ModelParameterBundle` is its semantic output.

## Corpus And Splits

A corpus selects base Systems and canonical workload sets. Each set has
between 1 and the configured maximum `k` workloads, inclusive. Train and
evaluate one policy across workload sets of varying size. Train and
Validation use only [Synthetic Workloads](spec-synthetic-workloads.md).
Test uses only real workload sets on held-out fabric interconnect variants.
Admitted Train roots use the environment's `TemplateBase` and
`AnnealingWaypoint` sources. Evaluation cases pair an exact base with a
canonical input workload set.

Before generation, assign each fabric interconnect variant and each
synthetic lineage to a single split, using the isolation rules in
[Correction Splits](spec-ml-correction-training.md#splits). A workload
family's members stay in one split. A case pairs only a base and workloads
of the same split. Apply the correction collision exclusions at the whole
workload and graph levels using the signatures in
[Synthetic Workload Identity And Signatures](spec-synthetic-workloads.md#identity-and-signatures).
A case using an excluded workload or graph is excluded.

Each split manifest records the exact selected bases and canonical workload
sets, fabric variants, workload families and lineages, admitted roots and
their receipts where applicable, and the exclusions. Record the typed
reason for each root excluded by the policy contract's static observation
check. Selection reads only these manifests. The corpus digest binds all
three split manifests in Train, Validation, Test order using the digest convention in
[Correction Manifests](spec-ml-correction-training.md#manifests).

For the core's sampling reservation, sum the retained problem data and
prepared start sizes in the adopted Train corpus. Count shared problem
data once per exact base, canonical workload set, and view tuple, and count
each prepared root's retained data. Root admission guarantees at least one
transition, so `m = 1`. With restart budget `B`, the upper episode-length
bound `L` is the smaller of the configured step horizon and `B`, or `B`
alone when the horizon is unset. Each attempted step spends at least one
unit of `B`.

Bound observation and candidate shapes from the restored Dataflows of each
admitted root, including rewrites already present in a waypoint. For a graph,
count one unit for the graph, one for each graph-local operation, and one for
each of its operand and result positions and each graph argument. Let `S0`
be the maximum of this count over the root's graphs, or 1 for an empty set.
Let `p` be the maximum of 4 and the largest Compute operand count in those
graphs. The rewrites preserve the arity of cloned Compute actors and the
new vector extract, insert, shuffle, and constant actors have at most four
operands.

The training recipe sets a per-graph structural size threshold `S_trunc`
at least as large as the largest `S0` over admitted Train and Validation
roots. The
environment applies it under [Episode Ending](spec-ml-dse-environment.md#episode-ending).

Use `g = 16 * (p + 1)`. A non-vector rewrite increases the maximum number
of structural units per graph by at most a factor of `g`. A definition
split copies a body, a rendezvous tree grows with its input count, a
cardinality commute adds at most one adapter per Compute operand, and a
fanout replication makes at most one copy per existing consumer operand.
The other non-vector rewrites remove structure, keep it, or add one stream.
A vector rewrite adds at most `g * e` units, where `e` is its charged
`dataflowRewriteExpansionCost`. This covers one input synchronization and
the per-chunk or per-element extractions, Compute copy, and result assembly.
Thus a maximum graph size `s` remains bounded by `g * (s + e)` after a
rewrite, with `e = 0` for this calculation on non-vector rewrites. The
[Hardware Search step reservation](spec-dse-hardware-search.md#budget-restarts-and-delivery)
gives the per-step bound `expansion_bound`, the maximum offered rewrite
expansion charge. Use a uniform upper bound `e_max` on that term across
steps that pass reservation. The reservation includes the attempt unit
and the final scoring pass for `F` resolved FPA requests, giving
`max(0, B - 1 - F)` as a ceiling when a tighter uniform bound is
unavailable. The [anchored enumeration](spec-dse-feedback.md#deterministic-work-candidate-sets-and-cache)
meters the scan separately under `rewrite_work`.

The reset observation and every observation from which training takes a
step have maximum graph size at most `S_trunc`. Each step applies at most
one rewrite, so every graph in any observation has structural size
`s <= S`, where `S = g * (S_trunc + e_max)`. This includes the observation
returned on truncation or termination.

For deployment, use the same structural units, `S0`, `g`, and `e_max`
without a training truncation threshold. A budget-only upper bound for
`S` is obtained from `S0` by iterating `s := g * (s + e_max)` at most
`floor(B / (2 + F))` times. A rewrite spends at least one scan check,
one attempt unit, and the final scoring pass. Every selected row of a
TechMapping cover consumes a match-row attempt, so also bound a rewritten
graph by its preserved boundary size plus the effective
[`match_row_attempt_limit`](spec-tech-mapping.md) times the largest
actor-and-port inventory of one admissible row. Use the base
FU templates for compute rows and the base engine port and resident
capacity contracts for memory rows. Every occupied rewrite has a fresh
complete cover, and rebasing cannot add actors to it. Take the smaller of
the two bounds, keeping `S` at least `S0`. Bound calculations saturate. A
saturated value is unbounded, so the smaller of two bounds is the other
bound, and a representability check on a saturated value fails.

Convert the bound to observation and candidate sizes using the policy
schema. Use the base's AccCore count `A` and an upper bound `H` on hardware
nodes from the base inventory, including the endpoint choices available to
rewiring and the maximum traversal counts under the admitted hardware
modes and legal magnitudes. Let `W` be the number of workload slots and
`U` and `T` the total numbers of rooted graph launches and root threads in
those slots. Rewrites preserve those counts. Each slot and root thread
contributes one node. A graph launch contributes one `GraphExecution` and
at most `S` realizations and `S` nets. Use `N = H + W + T + U * (1 + 2 * S)`
for node rows and `6 * H + 4 * T + U * (2 + (10 + H) * S)` for arc rows.
The arc bound covers hardware incidences and containment, workload-to-thread
containment and thread placement, launch, realization, and net containment,
realization placement, both directions of each dataflow incidence, and at
most one `RoutedOver` arc per net and traversal node.

Let `D` bound a Spatial domain by counting every FU and instruction-context
pair and every memory occurrence in a base attachment, taking the largest
such count across attachments. A root capacity is the magnitude in the
root's occupied design: the base for a base root, or the restored design
for an `AnnealingWaypoint`. Bound each instruction store by its root
capacity when closure derivations are disabled, or the larger of that
capacity and `S`, capped by the Fabric limit, otherwise. In the Hall
relation each compatible demand can use every context of its compatible
PE. A PE with at least as many contexts as there are demands cannot
improve matching by adding another context, and the growth rule only
adds contexts that improve matching. Demand in a singleton cover is at
most `S`. FIFO growth is bounded by the larger of its root depth and `S`,
capped by the FIFO owner's depth limit. Other magnitudes are bounded by
their root values or owner limits. These bounds also apply to the inherited
correction projections, including the instruction-context arc attribute
and domain-size column.

Use `C = H + U * S * D + T * A + N * rewrite_fan` as the candidate row bound
and `Q = max(1, D + rewrite_fan, A)` as the per-anchor row bound. They include
masked rows, including Delete rows refused by a static feasibility check.
The offset arrays have at most `N + 1` and `C + 1` entries. The payload
byte bound `P` sums, over value kinds, each kind's row term in `C` times
its largest owner wire form. For a rewrite payload use at most `S` actor
references or the initial static graph-launch count for a decision's
launch set.

Admission checks `C` and `P` against signed 64-bit offset storage,
`min(B, Q)` against unsigned 32-bit rejection-count storage, `N - 1` against signed 32-bit arc endpoints, and `H - 1` against
signed 32-bit move targets. It also checks the environment's signed action
ordinals using `N - 1` and `Q - 1`. The representability check uses
exactly the bounds stated in this section. Use checked arithmetic, the
policy's declared widths, and the componentwise maxima across roots for
the core's [sampling reservation](spec-ml-graph-policy.md#sampling).
Existing owner bounds can tighten the sampling reservation.

## Curriculum And Recipe

A curriculum cell is the tuple `(mesh size, AccCore count, workload count,
root source)`. The axes describe the root's base System and input workload
set. The training controller installs a distribution over admitted Train
roots and advances cells through the [Graph Policy Core](spec-ml-graph-policy.md)
gates. The curriculum configuration records the cell distribution and gate
criteria used by the run.

The default in-loop view set uses the builtin `Annealing` Spatial view
with its default settings and the builtin System view, with the selected
TechMapping view recorded alongside them. Training with a wider set of
tuples changes the resolved environment view and fingerprint.

The recipe uses the core's online PPO with `gamma = 1`. Remaining tunable
settings start from the [Correction recipe](spec-ml-correction-training.md#learning-algorithm)
and are tuned on Validation. The consumer outcome channels are those of the
[Hardware Search Policy Contract](spec-ml-dse-policy.md). Annealing waypoints
serve as episode starts. Training collects actions online from the policy.

## Checkpoints And Bundle Export

Checkpoints bind the corpus digest, environment fingerprint, effective
recipe, and curriculum through the core's checkpoint and restore contract.
An eligible checkpoint supplies verified learner weights and the exact
hardware search policy contract to bundle export. The exporter restores the
checkpoint's admitted Validation captures for its parity panel. The panel
contains 64 distinct scorable observations with one selected anchor each.
Distinctness compares the contract members of the observation. Across its
selected anchors, the panel must include a supported row of every value
kind supported at any anchor of a scorable observation from those captures.
It must also include a masked row if any such anchor has one. Choose the
lexicographically first sequence of observation and anchor pairs meeting
these requirements, using root-digest order for observations and native
order for anchors. Coverage is insufficient when no such sequence exists,
including when fewer than 64 distinct scorable observations have anchors.
The [Graph Policy Core](spec-ml-graph-policy.md) defines the scoring
comparison, adoption, and export.

Validation runs the ordinary learned search with each eligible checkpoint's
bundle. With the baseline and comparison settings frozen, rank by lowest
geometric-mean energy ratio to Annealing using the scoring below. Ties go
to the earlier checkpoint. Record the selection, its Validation evidence,
and the exact evaluated bundle root. Test is opened once per selected
candidate bundle and its outcomes never enter checkpoint or recipe
selection.

## Diagnostics

Retain the core's diagnostic breakdowns and report the following hardware
search measurements.

* Outcome mix per value kind.
* Fraction of pre-mask candidate rows masked in each completed state scan,
  by the first failed static feasibility check, by the native move masks,
  and by rejection memory. Use the pre-mask row total for all fractions and
  report zero for a scan with no rows.
* Closure-round rates and the rates of carried and cold re-solve.
* Re-solve and projection work per step.
* A histogram of incumbent improvements.
* The share of the delivered path attributable to each value kind, from
  the attempted actions on the delivered incumbent's ancestry in the trace.
* Unused reserved work.
* Episode truncation count due to the structural size threshold.

Validation evidence includes a short PPO audit of GAE bootstrapping on
truncated fragments, advantage normalization over unmasked values,
checkpoint restore round trips, bounded observation memory, and per-head
explained variance.

Validation runs fresh searches from the same base with permutations of
the caller's enumeration of the same input workload set. Hold the search
configuration, random seeds, and scorer runtime fixed, using deterministic
in-loop PnR. Require byte-identical observations, candidate sets, traces,
and delivered designs. Verify that the policy contract has no actor input
that encodes a workload slot or root thread ordinal.

## Evaluation Protocol Against Annealing

The protocol compares the arms defined by
[Hardware Search](spec-dse-hardware-search.md) under its comparison objective
and floor. Three arms run in a campaign.

| Arm | Use |
|---|---|
| `Learned` | The selected candidate bundle through the deployed search consumer. |
| `Annealing` | The baseline with settings tuned on Validation. |
| `RandomProposal` | The diagnostic proposal baseline. |

### Validation Freeze

Before Test is opened, freeze the restart work budget, restart count `R`,
proposal class weights, annealing parameters, `closure_rounds`,
`rewrite_fan`, and `rewrite_work` on Validation. Settings and work fractions
are relative to the exact in-loop view tuple.

For a candidate budget, run fresh annealing campaigns at that budget and
twice that budget, tuning annealing parameters at each budget tested. Both
runs use the same solved seed for each case and view. The plateau
criterion is the geometric mean of the per-case ratios
`(E_2x + 1) / (E_1x + 1)` in the closed band `[0.995, 1.005]`. A ratio in
the band counts only when every 1× restart completed calibration and entered
annealing, or a completed native scan and mask evaluation established
`ExhaustedActions`. This evidence is required even for a case that appears
to offer no initial action. Double the budget regardless of the ratio when a
reservation cuts a restart off before calibration completes, including a
`ScanReservationCutoff`. Double the budget also when the geometric mean is
outside either side of the band. The qualifying 1× budget and its tuned
settings define the frozen baseline.

### Matched Campaigns And Scoring

Run every arm fresh within the same campaign over the same bases, input
workload sets, in-loop views, and configured work budget. Seed each case
and view once. All arms start from that exact solved seed and floor
anchors, including when the in-loop PnR samples. Report each view
separately.

Score each delivered design with the same ordinary downstream TechMapping,
Spatial PnR, System PnR, and Evaluation. Run a separate downstream Generate
and Promote evaluation per input workload with the delivered System and
that input's exact final workload, using the association recorded by kind
24. Check each resulting System Mapping tuple against its original input
slot's floor anchor. A downstream mapping failure or any floor miss
counts as an arm failure and
scores the entire case at the downstream-verified base energy. Each scored
case therefore requires a downstream-verified base energy.

### Results And Claim

For each view, report the following on Test's real workload sets and
held-out fabric variants.

* Per-case ratios to Annealing, `(E_arm + 1) / (E_Annealing + 1)`.
* Win, tie, and loss counts, geometric-mean ratios, and worst-case gap.
* Arm failures and breakdowns by workload family, mesh size, and AccCore
  count.
* Anytime curves from separate fresh runs at 0.25×, 0.5×, 1×, and 2× the
  frozen budget. Matched arms share the same settings at each budget.
* Wall-clock time, including uncharged policy inference.
* Calibrated FPA and EDA results for the delivered designs where available,
  alongside the analytic comparison as companion results.

Estimate uncertainty with a clustered bootstrap over workload families,
retaining matched cases across arms in each resample. Cases sharing a
family stay in the same resampling cluster, including when an input set
joins several families. At the 1× budget under the views the bundle trained
with, a learned improvement is established when the clustered 95% upper
bound of the learned arm's geometric-mean energy ratio to Annealing is
strictly below 1. Results under other views are reported as transfer.

## Training Run Record

The core's non-Artifact run record binds the environment fingerprint,
manifest and corpus digests, effective recipe, run seed, source and
dependency revisions, resources, checkpoint lineage, and exported bundle
roots. The hardware search record also identifies the curriculum cells and
root sources used and retains the diagnostics above.

Evaluation records bind the selected checkpoint and bundle, the exact
configuration and view digests, Validation budget trials and plateau
evidence, and the frozen settings used for Test. For each case and budget,
retain the manifest case identity, solved seed identity, floor-anchor
identities and exact tuples in workload slot order, each arm's outcome
and `HardwareSearchTrace` reference when published, downstream verification
and scoring results, and wall-clock time. Record the view and family
groupings and the results and uncertainty of each comparison.
