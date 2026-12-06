# Correction Policy Training

This document owns correction's corpus and splits, curriculum, effective
PPO recipe, outcome channel table, checkpoint and export bindings,
evaluation protocol, and run-specific diagnostics. It uses the
[Graph Policy Core](spec-ml-graph-policy.md) for the actor and training
architecture, including sampling, checkpoint provenance, export, and
tracking.

Training runs over the
[Correction Training Environment](spec-ml-correction-environment.md) and
produces bundles under the
[Correction Policy Contract](spec-ml-correction-policy.md) for the
[Learned Correction PnR Profile](spec-pnr-provider-learned-correction.md).
The run is subject to the
[Training Boundary](spec-ml-boundary.md#training-boundary).

## Corpus

### Problem Population

Correction problems are exact Spatial PnR tuples built only through ordinary
owners:

* **Workloads.** Two disjoint populations with fixed roles:
  * **Synthetic workloads** from
    [Synthetic Workloads](spec-synthetic-workloads.md) are the only
    workloads Train and Validation use. The corpus configuration owns how
    archetypes, compositions, element types, and target sizes are sampled;
    target sizes are set relative to the paired Fabric's capacity, but never
    below the corpus configuration's **minimum target size**, the smallest
    [compiled size](spec-synthetic-workloads.md#composition) the generator
    reaches. A pairing whose capacity-relative target is smaller takes the
    minimum target size instead. A workload's **size bin** is
    `ceil(log2(T))` of its target size `T`.
  * **Real workloads**, the kernels of [LoomBench](spec-loombench.md), the
    CMSIS suites, and the
    [Real Application Portfolio](spec-application-portfolio.md), are used
    only by Test. No real workload, and no root derived from one, ever
    enters Train or Validation, so the primary comparison measures
    transfer to workloads the policy never saw.

  The corpus never authors Dataflow IR directly.
* **Pre-generation.** The synthetic pool is generated in full, and every
  root is constructed, before training starts; a training run never
  generates a workload. Each split's synthetic pool is one generation run
  over that split's lineages, so the generator's uniqueness check stays
  within a split and cross-split collisions are judged by the rules below.
  The pool is large: the corpus configuration sets an admitted-workload
  target for each `(archetype, size bin)` and each `(combinator, size bin)`
  cell, 100 by default. A workload counts toward the cell of
  every archetype and combinator in its composition tree. A cell below its
  target is reported in the manifest, never silently filled from another
  cell.
* **Fabrics.** Fabrics are finalized through the `fabric_template` generator
  family. They vary in:
  * array size, from 2x2 to 32x32 resident sites;
  * interconnect: the four interconnect variants, `v` from one through
    four, where variant `v` sets both `spatial_mesh_lanes_per_direction` and
    `temporal_mesh_lanes_per_direction` to `v`; corpus Fabrics use only
    these equal settings;
  * capability scarcity: the fraction of sites retaining expensive
    operations; and
  * Spatial versus Temporal PEs.

  Let `N` be the total resident site count, `S` the Spatial site count,
  and `p` the configured expensive-site fraction in integer parts per
  thousand, from 0 through 1000.
  The total expensive-capability site count is `E = floor(N * p / 1000)`.
  Apportion `E` in proportion to the Spatial and Temporal site counts.
  Spatial receives `floor((E * S + floor(N / 2)) / N)` sites, which rounds
  its exact share to the nearest integer and gives exact half-site ties to
  Spatial. Temporal receives the remainder of `E`.

  The corpus configuration owns each split's Fabric list, sampled over these
  axes within the split's interconnect variants, and the pairing. Each
  synthetic identity is generated for one paired Fabric of its split, which
  sets its target size from that Fabric's capacity. Each Test Fabric carries a
  real-workload fraction `f` from the corpus configuration, one by default. The
  real workloads are ranked by the SHA-256 of their inventory identity, and
  the Fabric is paired with those ranked below `ceil(R * f)`, where `R` is the
  number of real workloads in the inventory. The population manifest records
  each Fabric's `real_workload_fraction` as an integer numerator and denominator
  pair in `(0, 1]`. All inventory rows participate in the ranking, including
  rows without signatures, so the same ranking gives nested pairings across
  Test Fabrics. Real signatures from the whole inventory remain collision
  evidence for synthetic workloads.
* **TechMapping.** Produced by the ordinary TechMapping owner under the
  TechMapping config the corpus configuration names, in one invocation per
  retained graph, each covering that graph alone. The retained graphs are
  the reachable graphs of the workload's Dataflow program that survive the
  collision exclusions below; a workload's compiled size still counts the
  actors of all of its reachable graphs. Each generated candidate of each invocation's canonical set
  is its own problem. `K` is the exact empty
  constraint set.
* **Config.** `C` is the correction environment's adopted config.
* **Timing profile.** Each problem uses its Fabric's normalized topology
  profile `loom.fabric.physical_timing.normalized_topology.1.0`, published as
  its Artifact and recorded in its `CorrectionProblemRef`. The Test arms use
  that same profile.

A tuple whose upstream owner fails is excluded. The exclusion stays in the
manifest's `failed_pairs`, with the workload, the Fabric, the failing owner,
and its typed reason.

### Root Sources

Each root source is one recipe kind of
[Problems And Roots](spec-ml-correction-environment.md#problems-and-roots).

* **`Empty`.** One root per builtin restart ordinal of `C`. This is the
  deployed start: the policy builds the whole mapping. The roots of one
  problem differ only in the restart ordinal that keys their exact-repair
  stream.
* **`RestartStart`.** One root per builtin restart ordinal of `C`: the
  builtin initializer's full mapping, which the policy fixes.
* **`AnnealingFailure`.** One root per restart slot of the annealing
  counterpart of `C` whose annealing stage handed off without a feasible
  incumbent. The corpus configuration names the builtin preset whose
  action-proposal and annealing records form the counterpart's `Annealing`
  arm. These are full mappings the builtin annealer leaves unsolved.
* **`Assignment`.** One root per assignment the corpus lists for a problem:
  * **witness-derived partial mappings:** the witnesses are the finalized
    SpatialMapping set of one invocation of the annealing counterpart of
    `C` on the same problem. For
    each witness, the removal count takes the values 2, 4, 8, `ceil(N/8)`,
    and `ceil(N/4)`, where `N` is the anchor count; counts at or above `N`
    are skipped. Each remaining count yields one root that keeps the
    witness's bindings except that many anchors, which stay unbound. The anchors are drawn from a stream keyed by
    `(corpus seed, witness, count)`.
  * **full mappings to fix,** such as a state from an earlier run. They must
    respect hard resident claims and may carry only violations admitted by
    `C`'s temporary-violation policy, as the environment requires.

  Every `Assignment` root uses restart ordinal 0. Partial and full starts
  vary which parts of a mapping the policy must build or fix, which helps it
  generalize.

A witness is hidden supervision. Its bindings for the anchors a root leaves
unbound, and the witness itself, never enter an observation, an `info`
member, a learning target, or a training metric.

The builder validates the structure of the shared counterpart config before
constructing roots. The annealing owner checks the calibration reservation
when scratch is needed, using the builtin
[worker scratch ceiling](spec-pnr-provider-builtin.md#spatial-restart-sequence).
For a deterministic witness owner failure, the manifest records the problem, the
`Assignment` source, and the typed reason with its owner. Independently
constructed candidates, including full assignments listed by the corpus,
remain eligible for construction and adoption. The builder sizes the
problem pool using available execution memory and the counterpart's
calibration reservation. Artifact Store I/O failure or calibration resource
exhaustion leaves construction incomplete and prevents publication of the
split manifests.

Every candidate root is constructed by the environment before admission, in
one order: source in the table order of the curriculum's source mix, then
restart ordinal, then listing order. A candidate is retained in the
manifest, with its reason, when it:

* fails construction, including every check of the environment's
  [Construction](spec-ml-correction-environment.md#construction), among them
  a run that would end at run start;
* exceeds the corpus configuration's construction work limit: a ceiling,
  per named builtin semantic work unit, on that unit's consumed count during
  the root's construction; or
* duplicates an admitted root of the same problem by exact start assignment
  and restart ordinal.

Ceilings use the builtin [Semantic Work Units](spec-pnr-provider-builtin.md#semantic-work-units).
Each entered annealing temperature level counts once. The respective
negotiation units count each increment of the consecutive no-progress
counter and each transition appended to the rank trend window, including
increments before a reset and transitions later evicted from the window.

Which problems contribute no roots is owned by the environment's
[Construction](spec-ml-correction-environment.md#construction) pre-restart
checks.

### Splits

Splits are assigned before any workload is generated, by the corpus
configuration:

* **Fabric interconnect variants.** Each of the four interconnect
  variants is assigned to exactly one split: two train, one validates, and
  one tests.
* **Workloads.** Each synthetic
  [lineage](spec-synthetic-workloads.md#identity-and-signatures) is assigned
  to exactly one of Train, Validation, and Test's synthetic holdout, which
  serves in-distribution diagnostics. Every real workload is assigned to
  Test, a real-application kernel together with its whole application.

A problem is generated only from a Fabric and a workload of the same split.
A problem and all of its roots therefore stay in one split.

Every workload, real or synthetic, has the Dataflow semantic signature, the
opcode-free topology signature, and the graph topology signatures that
[Identity And Signatures](spec-synthetic-workloads.md#identity-and-signatures)
defines. Problems are built per graph, so collisions are judged at two
levels: two workloads collide when a whole-program signature matches, and
two graphs collide when their graph topology signatures match. Exclusion
follows the level:

* A real workload or graph is never excluded.
* A synthetic workload that collides with any real workload, in any split,
  is excluded from every split; a synthetic graph that collides with any
  real graph has its problems excluded from every split. Neither training
  nor the synthetic-holdout report therefore sees a near-copy of a real
  kernel, and no problem has both real and synthetic workloads.
* Two synthetic workloads, or two synthetic graphs, that collide across
  splits are both excluded at their level.

### Manifests

```text
CorrectionCorpusManifest            // loom.ml.correction_corpus 1.2
{
  split: Train | Validation | Test
  config: { descriptor, digest, canonical bytes }   // C
  environment_descriptor_version
  counterpart_config: { descriptor, digest, canonical bytes }
  correction_replay_descriptor
  annealing_replay_descriptor
  synthetic_manifests: [ SyntheticWorkloadManifest digest ]
  lineages: [ lineage ]                  // the split's assigned lineages
  cell_coverage: [ { cell, target, admitted } ]
  excluded_workloads: [ { workload, graph | whole program, typed reason } ]
  failed_pairs: [ { workload, fabric, failing owner, typed reason } ]
  selection?: { fabric_dimensions: [ dimension ], population_sha256 }
  problems: [ { problem: CorrectionProblemRef,
                workloads: [ { workload identity, real | synthetic } ] } ]
                                         // every included problem of the
                                         // split, independent of roots, with
                                         // the workloads that produced it
  admitted: [ { root file SHA-256, problem, source, feasibility,
                anchor count, net count, start occupied resident
                occurrence count, resident occurrence count,
                start unplaced count,
                start violation counts } ]
  rejected: [ { candidate root or problem, optional source, typed reason } ]
  generator revision, corpus seed, minimum target size
}
```

A manifest's digest is the SHA-256 of its canonical JSON bytes: sorted keys,
no insignificant whitespace, UTF-8. The **corpus digest** is the SHA-256 of
the concatenated raw 32-byte Train, Validation, and Test manifest digests, in
that order.

Every split manifest is independent of worker count and host memory limits.
Only a complete construction publishes a canonical corpus. Files staged
during incomplete construction confer no admission.
The manifest carries the correction root construction descriptor and the builtin
Spatial annealing descriptor for its counterpart. The native corpus owner checks
both descriptors before adopting any root, including when the admitted list is
empty. A manifest with missing or stale replay descriptors is refused before it
can contribute to a corpus digest.

Data is selected only through a manifest. Recursive discovery of root files
is forbidden, because it would also find holdouts and rejected candidates. A
relocated corpus resolves each file by its recorded digest.
Verification and adoption compare each admitted row's anchor, net,
occupancy, unplaced, and violation counts with those of its start. A
mismatch or a start with zero resident occurrences is refused.

### Selected populations

Population manifests use `loom.ml.correction_problem_population 1.2`.
`select_population(directory, FabricSelection(dimensions), output)` derives
three population manifests in a new directory and hard-links the parent
artifact store, synthetic store, and generated split files. The selection
names a nonempty set of the parent's Fabric dimensions. Each split
manifest lists only problems whose Fabrics match those dimensions and
adds `selection` with the sorted dimensions and the SHA-256 of that
split's parent population manifest. Its other fields describe the parent
pool, including the Fabric descriptions, coverage and failed pairs.
The parent must be a full population. Selecting from a selected parent
raises `FabricSelectionError`. Population readers validate each recorded
real-workload fraction using the configuration's fraction rule.

Construction checks each problem against the declared Fabric dimensions
and carries `selection` into the corpus manifests. A selected corpus has
its own digest and uses the ordinary seal and sampling-source checks.
Full-pool manifests omit `selection`. An unselected 1.1 population still
produces 1.1 corpus manifests.

### Construction records

`construct_roots(directory, workers=N, records=path)` uses a pool of
per-problem records, at `directory / "construction-records"` by default.
Selections of the same population can share the parent's pool. The worker
override is further bounded by available memory.

A record is keyed by the SHA-256 of canonical JSON containing the
construction record schema, the complete problem row and split, the
correction and counterpart config byte digests, the corpus seed, both
replay descriptors, the loaded native module's SHA-256, the environment
fingerprint, the sorted construction work limits, and the problem's listed
assignment recipes in order. The construction record schema is 1.4. The
key includes `exact_repair_max_route_expansions` from the resolved Spatial
policy shared by both configurations. Disabled exact repair is represented by JSON `null`.
The key also covers the installed LoomML
Python source snapshot and executing construction entry point, the Python and
NumPy versions, and the effective native index width and Spatial verification
settings. Construction records
the process settings `LOOM_INDEX_WIDTH`, `LOOM_PNR_VERIFY_ACTION_DOMAIN`,
`LOOM_PNR_VERIFY_TAG_CONTINUITY`, `LOOM_VERBOSE_LEVEL`, `PYTHONHASHSEED`,
`GLIBC_TUNABLES`, and `LD_LIBRARY_PATH`. These settings are process-launch
inputs. Libraries in `LD_PRELOAD` and `LD_AUDIT` must have absolute
paths and readable bytes so construction can identify them by digest.
LoomML pins its source tree at import and compiles its Python modules from
those bytes. Construction checks that the installation still matches before
reusing or writing a record. Changes raise `ConstructionSourceError` and
require a new process. An installation with LoomML modules that have no
source, such as a bytecode-only package, also raises it, because their code
cannot be pinned.

A counterpart that reaches the exact-repair ceiling contributes a typed
Assignment rejection row. Its completed construction record can be reused.
Published witnesses and the other root recipes remain eligible for admission.

When a problem finishes, construction hard-links its root and verified
start files into the shared pool. It then atomically publishes the record
with its key fields, ordered admitted and rejected rows, start names, and
a digest covering those results. Reuse checks the key fields, result
digest, and every root and start file digest before linking the files
into the corpus. It first reimports the problem's exact artifact closure
through a fresh store, without freezing the problem or constructing roots.
An input import or storage error stops the build. Construction records
only deterministic outcomes. Native owner-internal diagnostics may appear
in a manifest, and jobs that report them are evaluated again on retry.
A corrupt or mismatched record raises
`ConstructionRecordError`. Concurrent jobs can publish disjoint records,
and identical concurrent publication of the same record succeeds.
Completed records survive an interrupted build. Construction and standalone
start verification stage a complete receipt set before publishing. In a
constructed corpus, both publish a generation containing all three manifests
and their receipts by atomically replacing `current-corpus`. An external
start directory, or a legacy corpus with top-level manifests, publishes its
receipt set through a separate pointer scoped to the corpus digest and replay
identity. File data and staged directory entries are synced before the
pointer changes, and the pointer's directory is synced after the change.
Publication also syncs the entries of directories it creates, and a retry
that finds its generation already current syncs the pointer's directory
before reporting success.

An identical publication keeps the current generation. A failed publisher
removes its private staging directory when it can handle the failure.
Completed generations are retained for the lifetime of the corpus or
external start directory so readers can keep using an earlier snapshot.
The pointer and receipt locations are outside the corpus digest.

### Persisted Starts

Replaying a root, above all an `AnnealingFailure`, costs far more than
restoring it, so a corpus replays each root once per native build.
Verifying a root replays it as
[Construction](spec-ml-correction-environment.md#construction) defines,
encodes its capture as a start, and restores that start. The restored start
must re-encode to the same bytes and reproduce the replayed start's facts,
its reset observation, and every transition of an eight-step fixed-action
rollout. The rollout length is fixed.

Construction verifies a new corpus itself. Each problem job verifies an
admitted root as soon as it is admitted, by replaying it from the job's own
cache, so a new corpus constructs each root once. The job's cache releases
each prepared root once it is verified or rejected, and the verified start is
written into the corpus directory at once, so neither is held until the
build completes. Construction publishes the receipts and manifests together.
`python -m loomml.train.verify_starts <corpus> --workers N`
verifies an existing corpus for a new native build, or writes its starts
outside a read-only corpus. It replays every admitted root of every split, on
`N` threads further bounded by memory as root construction is, and writes
each start as it verifies.

Verification writes under a **replay directory** named by the SHA-256 of the
canonical replay identity: the environment fingerprint, both replay
descriptors, and the SHA-256 of the loaded `loomml._core` file. The replay
directory is the only owner of the build identity. Shared libraries that
`loomml._core` loads are not hashed. The replay directory lives in the
corpus directory unless `--start-directory` names another location, as a
read-only corpus requires. Corpora whose configs differ only in their
counterpart share a replay directory, and an `AnnealingFailure` root record
does not name the counterpart, so two corpora can admit one root digest with
different starts. Each start file is therefore named under `starts/` by the
SHA-256 of the root file's 32-byte digest followed by the start bytes. Only
after every root of the corpus verifies does verification write one receipt
per manifest, named by the manifest digest:

```text
CorrectionStartReceipt             // loom.ml.correction_start_receipt 1.0
{
  manifest_digest
  starts: { root file SHA-256: start file name }  // exactly the admitted roots
}
```

Every file is written under a temporary name and renamed into place.
A start file without a receipt admits nothing. An interrupted standalone
verification leaves the previous receipt generation available to readers.
The seal and every resume require the Train and Validation receipts.

Adoption never replays a root. It reads the manifest's receipt for the
loaded build from the replay directory or the manifest's publication,
requires its roots to be exactly the
manifest's admitted roots, checks every admitted root file and each root's
start file against their SHA-256s, restores each start as
[Capture](spec-ml-correction-environment.md#capture) defines, and checks its
facts against the manifest row. Because a start file's name covers its root,
a receipt that pairs a root with another root's start fails the hash check. A
missing, mismatched, or incomplete receipt or an unreadable start file raises
`CorrectionStartReceiptError`, whose message names the verify command for
that corpus and start directory. A start that does not restore its root is
refused as `MalformedStart`. No process falls back to replay.

## Curriculum

The curriculum is a probability distribution over admitted Train roots. The
training controller installs it into every environment copy.

A root's **size class** is `ceil(log2(anchor count))`.

Two Train-only band axes describe each root:

* **Geometry:** `ln(anchors) + ln(1 + nets) + start occupancy fraction`.
  The occupancy fraction, derived from the manifest's two occurrence
  counts, is the fraction of resident occurrences, PEs and memory
  occurrences, that hold at least one realization; a PE holds one when any
  FU inside it does.
* **Burden:** `(start unplaced count + sum of the eight start violation counts) / N`.

Each axis is cut into tertiles by rank over the Train manifest. Ties are
ordered by the root file SHA-256. The root at zero-based rank `r` of `n` takes
band `floor(3r / n)`. The axis's **cut values** are the values of the first
roots of bands 1 and 2, `c1 <= c2`; the cut of an empty band is the next
band's, or positive infinity when there is none. A **cell** is the
tuple `(size class, source, geometry band, burden band)`.
Train ranking and Validation cut comparisons use the same geometry
comparison on the integer product `anchors * (1 + nets)` and rational
occupancy. Comparison refines the logarithm bounds until the order is
resolved. Equal products and equal occupancy fractions are exact ties.

A cell's probability is the product of three normalized factors:

* **Size weight.** Proportional to the median anchor count over the admitted
  roots of the size class, normalized over populated classes.
* **Source mass.** Taken within the size class from the nominal mix below,
  renormalized over the sources populated in that class. Mass never moves
  across classes.
* **Stage mass.** The product of the current stage's masses for the cell's
  two bands, normalized over the band pairs populated within that
  `(size class, source)`.

Within a cell, sampling is uniform over problems, then over roots. Every
populated cell keeps positive probability at every stage.
The sampler draws size class, source, band pair, problem, and root in that
order from the episode's native root stream. Each choice visits its support
in a fixed order: ascending size class, source table order, ascending
`(geometry band, burden band)`, canonical problem JSON order, then root
SHA-256 order.

| Source | Nominal mass |
|---|---:|
| `Empty` | 0.40 |
| `RestartStart` | 0.15 |
| `AnnealingFailure` | 0.20 |
| `Assignment` | 0.25 |

The curriculum has three stages:

| Stage | Low band | Mid band | High band |
|---|---:|---:|---:|
| foundation | 0.60 | 0.30 | 0.10 |
| expansion | 0.30 | 0.40 | 0.30 |
| hard | 0.15 | 0.25 | 0.60 |

Stage advancement is gated on the correction policy's own validity. An
episode is **eligible** when all three hold:

* it terminated with a `CorrectionEnding` while the current stage was in
  force;
* both of its band indices are at or below the current stage ordinal; and
* its root had an unplaced realization or a violation at the start, so
  feasibility it hands off is the policy's own.

An eligible episode **succeeds** when it handed off a feasible incumbent. An
episode that never reached a complete state has no handoff and fails.

The controller uses the core's
[Curriculum Gates And Cursors](spec-ml-graph-policy.md#curriculum-gates-and-cursors).
It advances when the window holds at least 400 eligible episodes and at
least 85% of the 400 most recent succeeded. Hard is the last stage.
The gate measures feasibility at handoff, before the repair tail.

## Learning Algorithm

`CorrectionTrainingRecipe` is `loom.ml.correction_training 1.0`.
It uses the [core PPO defaults](spec-ml-graph-policy.md#ppo-settings)
with `gamma = 1`, required by the
[shaping return identity](spec-ml-correction-environment.md#reward).
The recipe rejects a different discount before training. Correction
collects complete episodes under the environment's
[termination rules](spec-ml-correction-environment.md#termination-conditions).

### Training-Only Inputs And Outcomes

The core [scalar critic](spec-ml-graph-policy.md#training-only-heads)
reads all 41 globals and four clock columns. Every outcome head reads
the feasible-incumbent flag and the two logged remaining counts. The
following channel table sets priority from top to bottom. Budgets are
fractions of the clipped main gradient under the core's
[Gradient Channels](spec-ml-graph-policy.md#gradient-channels).

| Channel | Episode target | Budget |
|---|---|---:|
| overuse | terminal `CapacityOveruse` count | 15% |
| other | sum of terminal counts other than `CapacityOveruse` and `UnroutedObligation` | 3% |
| unrouted | terminal `UnroutedObligation` count | 2% |
| quality | terminal `NestedSaturation` of the measure levels, present for a feasible outcome | 1% |

Each count head predicts `v / (v + N)` with squared error and `P(v = 0)`
with binary cross-entropy on its zero-count logit. `N` is the episode's
anchor count. The quality head uses squared error. Terminal `info`
supplies the eight exact violation counts, the quality target, and its
presence bit under [Step](spec-ml-correction-environment.md#step).
The learner decodes the count ordinals with the native Mapping violation
registry. The quality target uses the post-tail outcome.

The admitted Train manifest supplies each count head's priors. Each
start row carries the exact Mapping violation registry keys. The
`v / (v + N)` readout's bias is the mean of that ratio over admitted
Train roots. The zero-count readout's bias is the logit of the mean of
the start indicator `v = 0` over those roots, clamped to
`[1/1000, 999/1000]` before taking the logit. The quality bias is `1/2`.

## Sampling

Correction uses the core's [Sampling](spec-ml-graph-policy.md#sampling)
and [Learner Group And Sampling Integrity](spec-ml-graph-policy.md#learner-group-and-sampling-integrity).
The runner memory estimate uses the largest initial observation's node
count, inspected from the first admitted root by digest of each problem,
the graph nodes summed over problems and over roots, and the lower and
upper episode-length bounds under the native correction ending rule.
The environment derives these bounds from each admitted root's anchor
count and its view's thresholds. The minimum is one step under the
first-verified goal, and otherwise the smaller of the step limit and
no-progress limit. The maximum is the resolved step limit.
The adopted Train corpus supplies the measured footprint for each
sampling source. For each frozen problem, bound the candidate-set row
count by the largest domain cardinality `|D_s(a)|` over its realizations,
using zero if none exist. Use the maximum row count across the adopted Train problems as
the leading dimension of each native candidate column, including masked
rows. At the [contract widths](spec-ml-correction-policy.md#module-interface),
each row accounts for 52 bytes across `occurrence`, `context`, the 11
`features`, `context_state`, and `supported`.

The driver seals sampling through `CorrectionPPOConfig.seal_sampling`
with the corpus directory, resolved native environment config, and
`CorrectionCurriculumBinding`. An external directory containing the
[persisted starts](#persisted-starts) is supplied when verification
wrote them there. The seal verifies the corpus digest and environment
fingerprint, checks admitted Train root files and manifest rows, and
checks the Train and Validation receipts and start files for the loaded
build. It requires the Validation parity panel defined under
[Bundle Export](#bundle-export). A panel shortfall raises
`CorrectionSamplingSealError`. The seal derives all three curriculum
distributions and the outcome priors from the admitted Train rows.

The config records the identity as a canonical hex string and both
directories as resolved absolute paths. An unset start directory resolves
to the corpus directory. The corpus directory contains the manifests,
roots, and Artifact Store. Both directories must be accessible to Tune
drivers and workers. The driver before placement, trial algorithm, and
learner verify once per seal and directory pair before allocating
devices and cache the verified curriculum. Each runner independently
adopts its Train starts at startup. All split checks read the same
manifest snapshot whose corpus digest matched the seal.

The core's reservation service assigns episode IDs and stages. The
correction callback installs the sealed Train distribution through
`SealedCorrectionEnv.install_distribution`. It reads the root digest
from reset `info`, and the ending and handoff from terminal `info`, to
apply the correction gate. The recipe reports the sampling seal under
`correction_sampling_identity` and the core's stale-episode count and
skipped-update count under `correction_stale_episodes` and
`correction_skipped_updates`.

The correction config and runner refuse RLlib evaluation. The live cursor
service is restricted to the training runner group. Validation runs in a
separate CPU process through the native kernel on bundles exported from
checkpoints. The driver verifies the export record and the evaluation
process checks the corpus digest. Test claims use the same verified
handoff and require each bundle root in their Artifact Store before a
claim reserves its directory.

## Checkpoints

Correction uses the core's
[Checkpoint Provenance](spec-ml-graph-policy.md#checkpoint-provenance).
It binds these RLlib components.

| Component | Contents |
|---|---|
| `correction_training_state` | sampling seal with the corpus digest and environment fingerprint |
| `correction_curriculum` | stage, gate window, and pending outcomes |
| `correction_episode_cursors` | next local episode index for each runner and vector slot |

The provenance manifest is `correction_checkpoint.json`.
`CorrectionPPOConfig.checkpoint_provenance(blob_store=...)` supplies the
provisioned store. A full restore requires the cursor component and the
running seal. The restore paths authenticate through
`require_correction_checkpoint`. Full resume uses `resume=True` and
rechecks the seal, logical runner slots, and sampling source, including
Validation receipts and starts. Selective restore and warm start use
`resume=False` and authenticate the checkpoint without continuing the
saved sampling source.

`CorrectionPPO.from_checkpoint` takes an explicit trusted BlobStore and
verifies the saved algorithm class before construction. The class must
be a subclass of the class the caller uses. The checkpoint constructor
must be RLlib's `Algorithm` constructor, with the saved config as its
sole positional argument and no keyword arguments. This applies to the
algorithm class wrapped by a Ray Tune actor. Resume verifies the effective
config against the registered class's defaults before construction and
loads from that verification's snapshot. The snapshot is tied to the
verified resume source and is consumed by the nested restore. A full
in-place restore checks the source before changing components.

`loomml.rllib.correction.tuner.restore_correction_tuner` resumes a Tune
experiment. The driver verifies each checkpoint to be resumed and each
distinct saved sampling source before invoking Tune. The trial actor
also verifies its checkpoint before resetting counters or restoring.
An invalid source raises `CorrectionTuneRestoreError`. A saved config
without a start directory raises `CorrectionRunFormatError`. Either
failure leaves experiment snapshot files unchanged.

## Bundle Export

`loomml.rllib.correction.bundle_export.export_correction_bundle` takes
the corpus directory, trusted checkpoint and export record BlobStores,
and the bundle's Artifact Store and BlobStore. It authenticates the
checkpoint through `require_correction_checkpoint`, compares the
corpus digest with its seal, and re-verifies the Validation receipt and
starts from the sealed start directory under the checkpoint's recorded
environment fingerprint. For a 3.0 checkpoint, the export view fingerprint
must match the seal. It restores those starts under the export view and
exports and adopts the actor using the core's
[Bundle Export](spec-ml-graph-policy.md#bundle-export) procedure.

Correction's parity panel consists of 64 distinct scorable observations
with anchors from admitted Validation starts in root-file digest order.
Distinctness compares the contract members of the observation. The
selected anchor ordinal cycles through a state's anchors by panel
position. When the first supported occupied value that commits an
Exchange is found, its anchor takes priority for that observation. If
the panel is already full, the qualifying row replaces its last row.
`CorrectionRLModule.forward_train` scores the batched side. An
insufficient panel or missing Exchange coverage refuses export.

A checkpoint trained under correction policy contract 2.0 supplies the
same actor weights for a 3.0 export. Locate the source replay identity from
the replay directory identified by the checkpoint's recorded
`start_directory`. Re-verify the sealed Validation receipt and starts from
that directory against the fingerprint in the checkpoint seal. Adopt the
3.0 view for the same `C`
and restore those verified start bytes through its normal capture checks.
The [start payload](spec-ml-correction-environment.md#environment-view-and-fingerprint)
is independent of the policy contract. The 2.0 reference export and the
3.0 re-export score the same restored panel inputs on their canonical CPU
paths. The 3.0 archive carries the 3.0 contract marker. Its bit-identity
check applies in addition to the regular export check.

After bundle authoring succeeds, the exporter publishes canonical JSON under
its SHA-256 in the trusted export record BlobStore. The record's fields are
`schema` (`loom.ml.correction_bundle_export 3.0`), `bundle_root` (the exact
Artifact root reference), `checkpoint_identity`, `sampling_identity`,
`environment_fingerprint` (64 lowercase hexadecimal digits), and
`start_directory`, copied from the checkpoint's saved config. The
fingerprint binds the 3.0 view used to restore the starts. The sampling
identity retains the checkpoint seal. Validation ranking uses the same
receipt and restoration rules and refuses exports with different start
directories. A record is at most 4,096 bytes:
the exporter refuses a larger record before publishing it, and verification
reads no more. Verification refuses a record of any other schema with
`CorrectionRunFormatError`. A run whose config records no start directory
raises the same error on resume or export and directs the caller to start
a new run.
The handoff carries that record's SHA-256, the bundle root, and the
checkpoint provenance. The claim consumer obtains both trusted store
locations independently of the handoff. `verify_correction_bundle_export`
reads the record by digest, checks the evaluated root and the head of the
supplied `CheckpointProvenance`, verifies the complete chain from the
checkpoint BlobStore, and requires every link's corpus digest to match the
claim corpus. The consumer checks the recorded fingerprint against the
3.0 view projected from the claim corpus's Validation config.

## Evaluation Protocol

### Primary Comparison

The primary claim compares the deployed provider against the builtin
provider on the Test manifest's `problems`, not on roots. Each exact problem
runs once per arm, and its recorded workloads place its result in the real
or the synthetic-holdout report. Both arms run the ordinary Spatial PnR
invocation on each problem:

* **Learned correction:** the Test manifest's `C`, the config the policy was
  trained under, with the bundle.
* **Annealing:** the annealing counterpart of that `C`, which differs only in
  its Spatial slot search, as for `AnnealingFailure` roots. It is adopted
  from the Test manifest's `counterpart_config` bytes after checking them
  against the digest.

The arms therefore share restart count, repair, route lengthening,
completion goal, and limits, and differ only in the slot search, which in the
learned arm replaces initialization, initial route closure, and annealing.
They run under one identical per-problem execution deadline, which is the
equal wall-time budget the comparison claims. The first-candidate metric
reruns both arms with only `completion_goal` changed to
`first_verified_candidate`.

The report includes:

* the verified-Mapping rate, with timeouts, `Unsupported`, and errors in the
  denominator;
* the selected-total-ordering objective on problems both arms map, each arm
  contributing its best verified Mapping under that ordering, ties broken by
  canonical Artifact reference order; a verified Mapping retained at
  interruption counts here and in the verified-Mapping rate;
* wall time to the first verified candidate under `FirstVerifiedCandidate`;
  and
* each arm's semantic work accounting.

Work units differ between arms, so equal-work comparison is not claimed.

### Diagnostics

Root-level recovery is the rate at which environment episodes run with the
exported bundle hand off a feasible incumbent. It is reported on Validation
roots by source, size class, and band. A Validation root with axis value `x` takes band 0 when
`x < c1`, band 1 when `c1 <= x < c2`, and band 2 otherwise, so equal cut
values leave band 1 empty. It is diagnostic evidence about correction alone. It is never a
substitute for the provider comparison.

### Split Use

* Validation outcomes rank checkpoints by the learned arm's verified-Mapping
  rate on Validation `problems`, ties going to the earlier checkpoint. They
  never feed training or the curriculum.
* Test is evaluated once per bundle claim. A Test outcome never feeds
  training, the curriculum, or checkpoint selection.
* The primary comparison is reported on Test's real workloads. Test's
  held-out synthetic lineages are reported separately, as in-distribution
  evidence, and never replace it.

An evaluation claim records:

* the bundle root;
* the [trusted export record](#bundle-export) and verified
  `CheckpointProvenance`. The record's checkpoint identity equals the head
  of the chain, and every link records the claim corpus digest.
* the descriptor and canonical bytes of each arm's config view under each
  completion goal, each checked against its digest, so every run's `C` can
  be adopted again;
* the Test manifest digest;
* the deadline;
* each problem's outcome class in every run, and the learned arm's
  `SpatialCorrectionTrace` root for each of its runs whenever the profile
  publishes one, so every learned result can be replayed; and
* a host description.

## Training Run Record

Correction uses the core's
[Run Record And Tracking](spec-ml-graph-policy.md#run-record-and-tracking).
`loomml.rllib.correction.tuner.fit_correction_run` runs the tracked trial
with `CorrectionWandbCallback`. The driver supplies the revision and
dependency pins from its launch environment and an explicit integer
seed. The record includes the correction seal's environment fingerprint
and all three split manifest digests. Tracker delivery failure raises
`CorrectionTrackerDeliveryError`.

### Diagnostics

The sampling and learner callbacks report under
`correction_diagnostics`. The correction breakdowns use source, size
class, geometry band, burden band, reserved stage, and each populated
curriculum cell within its stage. Episode labels come from the reserved
stage and the admitted root in reset `info`. Its real transitions
retain those labels through padding, sharding, and minibatching.

Alongside the core [Diagnostics](spec-ml-graph-policy.md#diagnostics),
correction reports:

* the paired exact native objective vectors from the admitted root and
  terminal `info`, with the pair's labels and episode multiplicity;
* the post-tail feasible outcome rate, measured by terminal quality
  presence divided by exposure; and
* native ending counts and refused and Exchange step rates, each rate
  divided by sampled transitions.

## Validation Anchors

Retained evidence must cover:

* manifest-only selection and rejection of a cross-split signature
  collision;
* a foreign correction corpus digest or environment fingerprint refused
  before any checkpoint state is restored;
* the core's validation anchors for the correction training path,
  including the correction Validation parity panel;
* curriculum normalization over populated cells, with renormalization
  inside a size class when a source is absent; and
* a run record that retains the correction corpus identity, recipe,
  revisions, resource request, checkpoint lineage, and published bundle
  references.
