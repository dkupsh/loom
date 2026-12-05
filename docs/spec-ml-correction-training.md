# Correction Policy Training

This document owns how correction policies are trained and evaluated:

* the root corpus and its splits;
* the curriculum;
* the learning algorithm and its recipe;
* sampling;
* checkpoints;
* bundle export;
* the evaluation protocol; and
* the training run record.

Training runs over the
[Correction Training Environment](spec-ml-correction-environment.md). It
produces bundles under the
[Correction Policy Contract](spec-ml-correction-policy.md) for the
[Learned Correction PnR Profile](spec-pnr-provider-learned-correction.md).

Training is outside the semantic stack, as
[Training Boundary](spec-ml-boundary.md#training-boundary) states. Nothing in
this document is an Artifact except the exported `ModelParameterBundle`.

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

The window spans training iterations within a stage. The controller orders
episodes by `(local episode index, logical runner index, vector index)`.
Runners report their terminal outcomes to the reservation service before
returning samples. The controller processes the resolved prefix of this order,
waiting at the first unfinished or unreserved ID. It skips discarded episodes
and evaluates the gate after each eligible completion in that prefix. A stage
advance clears the window. Hard is the last stage.
The terminal report closes the reservation even if the sampler's reply
arrives late. The next reservation for a slot discards any unfinished episode
in that slot.

The controller advances only when the window holds at least 400 eligible
episodes and at least 85% of the 400 most recent succeeded.

That feasibility is measured at handoff, before the repair tail, so repair
alone cannot advance a stage. Row counts and wall time never advance a
stage.

## Learning Algorithm

Training is PPO on the RLlib new API stack of the pinned Ray fork, run as one
Tune trial per run. Loom does not reimplement any part of the algorithm.
Sampling, advantage estimation, the PPO loss, KL adaptation, learning-rate
scheduling, gradient clipping, minibatching, checkpointing, and metrics
aggregation are RLlib's.

Loom supplies only RLlib extension points, each adding a feature RLlib lacks:

| Extension | RLlib extension point | Feature |
|---|---|---|
| environment | registered env creator | the correction environment |
| sampling | CPU EnvRunner, connectors, and LearnerGroup | owned observations and whole trajectories |
| policy module | Torch `RLModule` | encoder, anchor and hardware heads, critic, and outcome heads |
| action distribution | Torch action distribution | the contract's masked autoregressive distribution |
| PPO learner | subclass of the PPO Torch learner | outcome-head losses, gradient channels, parameter groups, the KL coefficient floor, and the learner memory budget |
| curriculum | callbacks | root distribution installation and the stage gate |
| diagnostics | callbacks and the metrics logger | the required diagnostics of the run record |

An extension never replaces behavior RLlib already provides. A feature that
is not specific to Loom, such as unpadded variable-length `Dict` members,
belongs in the fork rather than in `loomml.rllib`. No offline objective is
used: demonstrations, teacher trajectories, and witness supervision are not
training inputs.

```text
CorrectionTrainingRecipe            // loom.ml.correction_training 1.0
```

Recipe fields are RLlib PPO settings, except the one marked as an extension:

| RLlib setting | Default |
|---|---|
| `gamma` | 1, required: the shaping's return identity needs it, so any other value is rejected before training starts |
| `lambda_` | 0.97 |
| `clip_param` | 0.1 |
| `num_epochs` | 6 |
| `use_kl_loss` | true |
| `kl_coeff` | 0.2, adapted by RLlib |
| `kl_target` | 0.005 |
| KL coefficient floor (extension) | 0.2 |
| `entropy_coeff` | 0 |
| `vf_loss_coeff` | 3 |
| `vf_clip_param` | 16 |
| `lr` | schedule `[[0, 1e-7], [100000, 3e-5]]` over RLlib's lifetime sampled env steps |
| `grad_clip`, `grad_clip_by` | 40, `global_norm` |
| `batch_mode` | `complete_episodes` |
| `rollout_fragment_length` | 64, the minimum steps per env-runner sample |
| `sample_timeout_s` | none, required: the driver waits for every sample call, see [Sampling](#sampling) |
| `continuous_sampling` (fork) | true: each env runner keeps one sample call in flight until the batch is full, see [Sampling](#sampling) |
| `train_batch_size_per_learner` | 8192 |
| `minibatch_size` | 4096 |
| `sampling_forward` (extension) | `RUNNER`; see [Sampling](#sampling) |

The KL floor is applied after RLlib's own coefficient update, and only bounds
it from below. The recipe validates `gamma` and the online sampler input
before training. A learner update accepts sampled episodes through the
learner connector. Training reaches the learners only through the learner
group's `update`, which owns the episode checks, the stale-episode filter,
and the host-memory admission; a learner's own `update` is internal to the
group. The recipe uses RLlib's `lr` setting and rejects PyTorch
learning-rate scheduler overrides before startup.

The action distribution's `kl` is the chain-rule sum along the taken action's
prefix: the anchor factor's KL, plus the value factor's KL given the taken
anchor. Each term is computed exactly over its factor's support. Its
`entropy` follows the same convention: the anchor factor's entropy plus the
taken anchor's value-factor entropy. The curriculum reads each episode's
root digest from reset `info`.

The value side is training state and is never exported. It has two kinds
of head, and no head shares a parameter with another; they share only the
encoder:

* **Scalar critic.** It owns the value trunk and its readout, reads the
  encoder output through a stop-gradient, and is the only value that enters
  GAE. The acting forward records its value of each observation a runner
  acts on, on the runner or, under the `LEARNER` sampling forward, on the
  learner, and GAE reads those recorded values.
* **Outcome heads.** These predict the terminal outcome in the same three
  violation groups as the shaping potential, plus quality:
  * **overuse:** the `CapacityOveruse` count;
  * **other:** the sum of every other violation count;
  * **unrouted:** the `UnroutedObligation` count;
  * **quality:** `NestedSaturation` of the measure levels, defined only for
    a feasible outcome.

  Each count head predicts `v / (v + N)` with squared error, and `P(v = 0)`
  with binary cross-entropy on its zero-count logit. `N` is the episode's
  anchor count, as in the shaping potential. The quality head predicts its
  value with squared error. Count targets come from the eight exact violation
  counts, and the quality target from the quality value, that the environment
  reports in terminal `info`. The learner decodes the count ordinals using
  the native Mapping violation registry. A learner connector copies the targets
  to every row of the complete episode before batching and minibatching. The
  terminal quality-presence bit masks out the quality target for an infeasible
  episode. RLlib's loss mask excludes any artificial rows it adds for GAE.
  The count losses are averaged over valid transitions. The quality loss is
  averaged over transitions with a quality target. A minibatch with no
  quality targets across the learners leaves the quality head's optimizer
  state and weights untouched.

The raw typed pool occupies the first `encoder.pool_width` columns of the
encoder context. It pools the final normalized nodes and depends only on node
and arc inputs. Each value head normalizes the detached pool with its own
affine LayerNorm, projects it to encoder width, and adds a bias-free,
zero-initialized projection of the raw state inputs before GELU and readout.

The critic reads all 41 globals and four clock columns. The outcome heads
read the feasible-incumbent flag and the two logged remaining counts. Node
features and the flag can carry violation information to those heads. The
value heads refit to the wider clock range when training raises the budget.

Acting and `compute_values` use the same critic inputs. `Columns.EMBEDDINGS`
carries the raw pool. `compute_values` still reads the row-aligned global and
clock when PPO supplies the pool. The learner passes the same inputs to the
outcome heads.

Each outcome readout starts with zero weights and a bias set from the
target's prior. A count head's priors are the means, over the admitted Train
roots, of the start value of `v / (v + N)` and of the indicator `v = 0`; the
`v / (v + N)` readout's bias is its prior, and the `P(v = 0)` readout's bias
is the logit of its prior clamped to `[1/1000, 999/1000]`. The quality
head's bias is the fixed value `1/2`.

Training module setup requires priors computed from the admitted Train
manifest. Each start row must carry the exact Mapping violation registry keys.
Inference-only modules, which env runners hold, construct the actor and the
scalar critic without the outcome heads. The critic's initialization there
draws from an isolated random stream, because weight synchronization always
replaces it, so a seeded runner samples the same actions as without it.

### Gradient Channels

The actor, encoder, and scalar critic train through RLlib's PPO loss, the
**main channel**. Each outcome head's own parameters train only on its own
loss. The critic detaches the raw typed pool at its boundary. The outcome
heads share a detached, differentiable leaf of the pool. The training
forward exposes the original differentiable pool, so the
learner can propagate each loss's gradient on the leaf into the shared
encoder separately. This path reaches the node encoder and leaves the
actor's global projection and context LayerNorm untouched. Each **outcome
channel** has a priority and budget.
For distributed PPO, each outcome gradient is reduced across the learner
ranks before projection. Each loss is normalized by the global count of
valid transitions with a target for that head. PPO row weighting wraps
RLlib's PPO loss independently of the outcome losses.
RLlib clips the main channel before the learner adds the resulting encoder
contributions. The heads receive their own loss gradients independently of
that PPO clipping, projection, and capping.

| Channel | Budget |
|---|---:|
| overuse | 15% |
| other | 3% |
| unrouted | 2% |
| quality | 1% |

On every encoder tensor, in priority order, the learner projects a channel's
raw gradient `g` toward the nearest gradient with no negative inner product
with the clipped main gradient or any higher channel's final gradient:

```text
R        = rows: clipped main gradient, then each higher channel's final
           gradient, on this tensor
project(g) = g + R^T l,  l = argmin over l >= 0 of |g + R^T l|
```

A component that agrees with the references is kept. `l` is solved as
nonnegative least squares after a double-precision QR reduction of `R^T`,
which avoids squaring the condition number. The solver drops zero references,
checks each independent active set for primal feasibility and nonnegative
multipliers, and chooses the smallest residual in a fixed order. The numerical
projection is optimal to within `_PROJECTION_TOLERANCE`. Norm comparisons use
scaled operands at extreme magnitudes. The learner caps the projected channel
at its budget as a fraction of the clipped main gradient, per tensor and
globally over the encoder. It certifies feasibility after rounding to the
stored gradient dtype. It checks each dot product on the stored operands,
using the individual product exponents and a bound on rounding and omitted
terms.
A tensor contributes zero if any dot product is negative or its sign cannot
be certified as nonnegative.

The outcome heads' own parameters, and the actor hardware head's
compatibility terms (the anchor and context queries, key, and `PairResidual`), each form an
optimizer parameter group at 10 times the scheduled learning rate. At the
base rate they stay near their initialization. Every other parameter uses
the scheduled rate. The learner applies the multipliers when RLlib sets the
initial rate and when its schedule advances.

### Learner Memory

A recipe minibatch of the largest Train graphs does not fit a learner
device at once, so the learner declares that it accumulates gradients and
computes the minibatch in micro-batches through the fork's gradient
accumulation. The learner batch stays in host memory. Only the rows of one
pass are on the device.

The learner memory budget, `LEARNER_MEMORY`, owns the device plan. It holds
a measured linear model of the peak device bytes that one row adds to a
pass, per graph node and per graph arc, the fraction of device memory a pass
plans to use, and the fraction the learner's CUDA allocator may reserve.
Beyond that limit the allocator releases its cached segments before it
reserves more, which keeps fragmentation from growing the reserve across
passes. A pass is one micro-batch's forward pass, outcome-channel
vector-Jacobian products, and PPO backward pass. GAE needs no pass: it reads
the critic values that the env runners recorded.

What the learner holds is its allocated device memory plus the bytes of
its parameter state that do not exist yet: each trainable parameter's
gradient and Adam moments. The moments persist from their first step; a
gradient lives while a minibatch computes, and the learner releases every
gradient after the minibatch's optimizer step, before the next forward
pass. Distributed learners reduce gradients into one buffer whose views
become the parameters' gradients; the release frees it with them, even
after the outcome projection has replaced the encoder's gradients. Counting
this state before it exists, and as allocated once it does, keeps what the
learner holds from growing during the update. Before RLlib starts an
update, the learner admits every row of its episodes: a row whose modeled
bytes exceed the allocator's limit, less what the learner holds, is a
`LearnerMemoryError`, and the refused update leaves the learner unchanged,
including its weights sequence number and learning rates.
Each minibatch's partition then splits its admitted rows in order into
parts whose modeled bytes fit the planned fraction, less what the learner
holds. Small rows share a part. A row above the plan runs alone. A learner
without a CUDA device computes a minibatch at once. Correction training
refuses a minibatch size below one, which RLlib would read as one minibatch
of the whole batch: the passes, the epoch padding, and the host memory plan
all count rows per minibatch. For the same reason, an update of the learner
group or of one correction learner uses the configured minibatch size and
refuses any other.
Micro-batches hold only real transitions; padding rows contribute no loss
and are never computed, except one masked row on a rank that holds only
padding, so that its distributed gradient reduction still runs.

The learner's own steps run no collectives: the admission, the
connectors, including GAE and the epoch padding, and the micro-batch, loss,
and postprocessing hooks are rank-local. The minibatch counts, the KL, and the
outcome-channel gradients are summed by the fork's sum hooks. The learner
group sends every remote learner the same padded row count, so their
epochs hold equal numbers of minibatches.

A failed learner ends the learner group. The fork's learner group
supervises every synchronous call to its remote learners: startup and the
process-group setup, the build, the update, state and weight transfers,
module changes, and checkpoint saves and restores. On the first failure it
kills every learner, so no peer waits in a collective, and raises the
failing learner's error: a refused admission, a failed training pass, or
any other error. A runtime device out-of-memory error in a pass becomes a
`LearnerMemoryError` that names its pass and the rows, graph nodes, and
arcs it held; unlike a refused admission, it can follow the optimizer steps
of earlier minibatches. The failure is terminal for the learner
group and fails the training run. A local learner whose update fails after
an optimizer step holds a partial update, which the iteration's weight
sync never sent to the env runners; every later update of that learner,
and every read of its state, including a checkpoint save, raises a
`PartialUpdateError`. Only a full verified checkpoint restore replaces the
partial update; a warm start keeps its optimizer state and is refused
before it changes the learner. The run resumes from its last checkpoint
through `restore_correction_tuner`, as in [Checkpoints](#checkpoints); each
restored learner owns its optimizer state. The correction learner refuses
asynchronous updates and learner calls with a timeout or returning object
references, which the group does not supervise, and any call while a
learner is out of service. A learner that fails to start, in its
constructor or the process-group setup, ends the group with its original
error.

The collective timeout bounds how long a learner waits in a collective for
a peer that stalls without failing. A stall in which no learner fails and
none waits in a collective ends only through Tune's wall-clock budget,
`TuneConfig.time_budget_s`. Without it, such a stall can wait
indefinitely, so `fit_correction_run` requires the budget.

The budget bounds when Tune starts shutdown, not when `fit` returns. Tune
checks the budget once per controller step, after that step's driver work,
independent of trial results. A blocking driver callback, such as
checkpoint verification, delays the check, and the estimate below excludes
time spent in such callbacks. Once the budget expires, Tune requests a stop
for every running trial. The budget does not distinguish a stall from
healthy work that is slower than the budget; both are interrupted. Tune
then performs a blocking final sync of the experiment state and result
files to storage before it cleans up trial actors. The stop runs on the
trial actor after its current call, so a stalled iteration never reaches
it. Tune force-kills a trial actor that has not stopped 10 seconds after
the request, and waits at most that long in its final cleanup. A budget
stop does not report trial completion to callbacks, so the W&B callback
never signals its logging actor to finish. Its experiment end waits the
tracker's full `timeout` for that actor and then kills it without finishing
the W&B run. History confirmation then takes up to another `timeout`. A
budget stop therefore returns within roughly the budget, plus the final
storage sync, plus 10 seconds, plus twice the tracker timeout. A restored
experiment keeps the budget that remained when it was last saved.

The budget is only a stall safeguard. `fit_correction_run` requires
`RunConfig.stop` as a non-empty dict of metric thresholds, such as a
training iteration count, and raises `TrainingRunStopCriterionError` for a
`Stopper`, a callable, or no criterion. That criterion must end the run
before the budget expires. With Tune's dict semantics, the criterion is met
when any threshold is reached, `result[metric] >= threshold`, in the
flattened result.
`restore_correction_tuner` refuses an experiment saved with any other stop,
which Tune records as an empty criterion; start a new run instead.

Tune owns the stop decision: it decides on each result before any callback
sees it, and marks the result done when it stops the trial. Tune also
stops a trial on a result that the trainable or an RLlib callback reports
as done, whether or not the criterion is met. `fit_correction_run` places a
criterion stop capture before every other callback. When Tune stops an
attempt on a result that meets the criterion, as that result reached Tune,
the capture writes the result's training iteration to Tune's trial, so
later callbacks that rewrite the result cannot create or erase it. Tune
saves the iteration in the same experiment state as the trial status and
last result. The capture uses Tune's threshold comparison on the
available metrics. A missing metric or one reported as `None` leaves its
threshold unmet, and any other satisfied threshold still counts. The
capture sets the attribute to `None` when an attempt starts or fails, so
a retry must satisfy the criterion again. The attribute identifies a
tracked trial as soon as its first attempt starts.

The tracker receipt certifies that Tune stopped the trial's final attempt
on its criterion at the stopping iteration, that the W&B history ends
there, and that the run record includes the latest checkpoint Tune saved
by that iteration. The tracker state and the run record are saved apart
from the trial. An inconsistency raises `TrainingRunRecordError` and
prevents receipt publication. A terminated trial without a
stopping iteration, such as one stopped by the budget, by a done result
below the criterion, or skipped unfinished at restore, fails with
`TrainingRunBudgetStopError`, which names the last training iteration and
the criterion, and gets no receipt.

The budget never stops a trial on its criterion, but a budget stop that
comes after Tune's decision in the same session, for instance during the
final save, can still qualify for a receipt. On restore, only a trial saved
as terminated keeps its stopping iteration. Preflight replaces the
experiment snapshot if it contains other trials with stopping iterations,
clearing those iterations before Tune applies its resume flags or budget.
A skipped trial or one stopped before its actor starts therefore has no
stopping iteration.

Before Tune reads any resume flag or budget, `restore_correction_tuner`
treats a saved run as tracked when its saved callbacks include the run
record callback or a previously started trial carries the attribute. A
tracked run must restore the capture as the first callback and exactly
one run record callback. After a trial starts, its attribute lets
preflight detect callbacks overwritten by a run of the same name and path.

After a budget stop the tracker usually fails first with
`CorrectionTrackerDeliveryError`: W&B commits a row at the next step or at
finish, so the unfinished W&B run lacks the last reported iteration.

The host memory budget, `LEARNER_HOST_MEMORY`, guards the host memory of a
learner batch. Before any shard is serialized, the driver projects the
batch's observation bytes: once for each allocation the driver holds and,
with remote learners, twice for each shard's serialized bytes, held by the
object store and by the learner that deserializes it. Ray serializes the ragged
observation rows in-band, once per shard that holds an array and once per
distinct view of a buffer, and the projection counts them the same way. A
projection above a fixed fraction of the host memory available to the
batch, what is free plus what the driver already holds, is a
`LearnerMemoryError` with a host memory reason. The refusal comes before any
learner receives work, so every learner refuses together. Episodes store
their later observations as deltas against their first, as in
[Sampling](#sampling), so an episode's first observation counts once in each
copy and each later observation adds only its delta arrays. Each learner
also holds the rebuilt rows of one pass at a time, and the projection adds,
for each learner, the rebuilt bytes of its largest rows that one pass can
hold: one row for a CUDA learner, which rebuilds each row on the host just
before copying it to the device, and one minibatch for a learner without a
CUDA device, whose pass computes the rebuilt rows themselves. A local
learner works in the driver over the whole batch. A largest Train graph observation is about 42 MB, and its episodes average
about 3.7 transitions, so a batch drawn only from them costs about 11.5 MB
per row in each copy instead of 42 MB. A recipe batch for two learners drawn
only from them still projects above the budget of a 503 GiB host, because
the driver, the object store, and the learners each hold a copy. The
smoke curriculum's rows, about 7.5 MB each in episodes of 64 to 106
transitions, cost about 0.19 MB per row in each copy.

The learner group shards each batch by whole episodes, balancing the
modeled training bytes of their rows rather than their row counts, so the
learners reach each collective at nearly the same time. The collective
timeout of the learner process group is twice the measured time of a
minibatch drawn entirely from the largest Train graphs, the longest any
learner computes between two collectives, plus the measured time to compile
the training forward when the learner compiles it.

Accumulation leaves every quantity that enters the projection at its
undivided value, up to floating-point summation order:

* RLlib weights each micro-batch's PPO loss by its share of the rank's real
  transitions, and combines PPO's row-mean metrics, including the KL that its
  coefficient adaptation reads, with the same weights. It logs the
  minibatch's value-function explained variance from the summed value-fit
  moments of its loss rows. Other single-item metrics keep their last
  micro-batch's value.
* The learner counts the minibatch's real transitions and target rows across
  ranks once, before its first micro-batch. Each outcome loss is a
  micro-batch's share of the head's minibatch mean.
* Each outcome channel's encoder gradient is summed separately over the
  micro-batches, reduced across ranks once, and then projected and capped
  once per minibatch, as above.
* Distributed learners broadcast module buffers and reduce the summed
  parameter gradients once per minibatch, in module order.

The projection's sign certificate on a tangent encoder tensor can resolve
differently under a different summation order.

The learner process sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
before CUDA initializes, and refuses to start if CUDA already initialized
without it. One training pass over a largest Train graph leaves too little
device memory for the fragmentation of fixed-size allocator segments.

### Learner Compilation

The recipe leaves RLlib's `torch_compile_learner` unset, and each learner
resolves an unset value against its device: CUDA learners compile and CPU
learners train eagerly. An explicit `True` or `False` applies to either
device, and serialized configurations keep the value exactly, unset
included. A compiling learner compiles only the tensor computation of its
training forward: the encoder, the anchor scores, and the sampled anchors'
domain scores over a disjoint union. Sampling, GAE's value passes, export,
its parity check, and inference run eagerly. The learner refuses worker
compilation, any other compile target, a backend other than Inductor, and
any Inductor mode other than the default.

* Shapes are dynamic, since every micro-batch is a different union. A pass
  that would compile beyond Dynamo's recompile limit fails rather than
  training eagerly. Every learner module that one process builds reuses the
  same compiled graphs. Over the measured curriculum mix a CUDA learner
  process compiled two graphs, one for single-row passes and one for larger
  passes; that count is an observation, not a guarantee.
* A CPU learner's group reductions count each group's rows, an output whose
  shape depends on data, so a CPU learner that compiles splits its training
  forward into several graphs at those counts. No CUDA learner runs those
  graphs, and compiling them costs more than eager CPU training, so a CPU
  learner compiles only when its configuration asks for it.
* The compiled backward calls the backend's own embedding backward instead of
  Inductor's decomposition, which contends atomic additions into the node
  embeddings' few-row tables. On CUDA, a float32 backward without a padding
  row or frequency scaling into a table of at most 64 rows, from at least 8192
  gradient rows and with at least one column, is a grouped reduction. Each
  program reduces a contiguous run of rows into every table row at once: each
  block of rows is a float32 one-hot product, and the blocks and then the
  programs' partial sums are added in float64 in a fixed order. Infinite and
  NaN gradients combine as in IEEE summation, as ATen's do. The result is
  bitwise identical on the same device model and needs no sorted indices.
  Every other embedding backward, including every CPU one and every smaller
  one, is ATen's sorted segment reduction, which is faster below that row
  count. The training backend maps the operator to that kernel in its
  local decomposition table and pins decomposition of every operator and
  joint graph passes. Its guard refuses all raw overloads of the embedding
  backward and any node decomposed from one. Inductor's and AOTAutograd's
  caches key the training graphs by the backend's definition and the grouped
  reduction's.
* The backend refuses pass disabling, compiler bisection, Dynamo error
  suppression, and the embedding-bag fallback configuration that mutates the
  shared decomposition table. It checks these settings before handing the
  backend to `torch.compile` and again before selecting decompositions and
  consulting either cache.
* A compiling correction learner disables AOTAutograd's donated buffers,
  enables Dynamo's recompile-limit failure, and disables Dynamo's error
  suppression while it sets up or runs a compiled forward and throughout each
  update. It applies the settings in the executing thread's context and
  restores the caller's values on exit. AOTAutograd chooses donation when it
  compiles and checks it during the retained outcome-channel backward calls.
  Dynamo checks its recompile limit before it calls the backend and surfaces
  backend refusals.
* Compilation changes no parameter, state-dict entry, or dtype.

Measured against eager learning on the curriculum mix, compiled learning
agrees closely on raw encoder, channel, and applied gradients, keeps the
projection invariants, and keeps short training trajectories within the
eager repeat bounds. It does not meet the literal final-contribution gate:
after four updates the projected overuse contribution has cosine 0.208 to
eager's, below the 0.95 floor, and the median cosine is 0.953, below 0.99.
A second eager run misses the same gate against the first, at 0.195 for
overuse, so the gate does not separate compiled from eager learning. Over
six eager references, compiled learning's mean contribution cosine lies
within the range between eager runs.

On an RTX 4090 the compiled training passes run about 1.45 to 1.55 times
as many rows per second as eager ones, from 104k-node rows through the
largest Train graphs and over the curriculum mix, with no more peak device
memory. A learner process spends about one and a half minutes compiling.

### Initialization

* Every typed global-exchange update projection and the `PairResidual`
  output layer start at zero.
* Exchange gates start at one, so each branch starts silent but receives
  gradient.
* The hardware anchor query's weight and bias, the hardware context query's
  weight, and the hardware MLP's readout weight and bias start at zero. The
  key and hidden layers use their default initialization. Every supported
  hardware logit starts at exactly zero and every masked logit at negative
  infinity, giving a uniform factor over the supported values.
* The actor's raw scale parameter starts at zero, which the
  [policy's sigmoid parameterization](spec-ml-correction-policy.md#recipe)
  maps to the midpoint of `[1, 8]`.
* Value-head state projections start at zero. Outcome readouts start at
  their priors, as above.
* All other tensors use the framework's default initialization under the run
  seed.

On a two-candidate domain with distinct keys and hardware MLP hidden rows,
and nonzero anchor and normalized context rows, the chosen-action negative
log-probability gives finite, nonzero first gradients to both query weights,
the anchor query bias, and the hardware MLP readout weight. The hardware
MLP and `PairResidual` readout biases add a constant to both logits, so their
contributions cancel in exact arithmetic.

## Sampling

Sampling is RLlib's. Env runners are CPU processes with accelerator devices
hidden, and learners own the accelerators. `CorrectionEnvRunner` masks CUDA
inside each Ray actor before module construction and uses the actor's
configured CPU thread settings. The recipe gives each runner, through
`runtime_env_per_env_runner`, glibc tunables that the process reads when
it starts: glibc then serves every allocation from its heap and never
trims that heap. Each policy forward reuses the previous step's pages
instead of faulting in freshly mapped activations, and a runner keeps the
working set of its largest forward resident. The runner memory reservation
below is measured for glibc with these tunables. A runner whose malloc does
not come from glibc, such as the jemalloc that Ray preloads into workers
under `RAY_LD_PRELOAD_ON_WORKERS=1`, refuses to start with
`CorrectionRunnerAllocatorError`; jemalloc keeps freed pages only with
purging disabled and then holds about twice glibc's memory. A glibc runner
that started without the tunables logs that retention is inactive and
holds less than its reservation. Construction and recreation require
exactly one environment per runner, so the pinned sampler's
complete-episode quota cannot discard a sibling trajectory. The runner
copies every member of each reset and transition observation before RLlib
stores it in an episode.

Each runner reserves Ray `memory` for what one sample call leaves it
holding: its largest forward's retained working set, every observation of
the complete episodes the call returns, and its adopted corpus. Each
process that derives a runner reservation, such as the driver before
placement and the trial's algorithm, derives the runner footprint of its
Train corpus once per source and caches it: the largest initial
observation's node count, from one root of each problem, the first by root
digest, whose persisted start alone it restores; the fewest and most steps of any
completed episode, which the environment view derives from each admitted
root's anchor count and the thresholds that the native ending rule of a
correction run compares: one step under the first-verified goal, otherwise
the smaller of the step limit and the no-progress limit; and the graph nodes summed over its problems
and over its roots by problem. A sample adds complete episodes until it
reaches the rollout fragment length F. With episodes of at least m and at
most L steps, it returns at most (F - 1) + floor((F - 1) / m) + L + 1
observations: fewer than F steps before its last episode, one observation
more than steps per episode, then one episode of at most L steps. On the
mid corpus, exhaustive search with step limit 4 and no-progress limit 3
gives m = 3 and L = 4, so 89 observations at F = 64. `RUNNER_MEMORY` owns
the measured bytes per node of the retained forward, per node of each
held observation, and per problem node and per root node of the adopted
corpus. `CorrectionPPOConfig.memory_per_env_runner` derives the reservation
from the footprint and the first runner's fragment, which RLlib makes the
largest, whenever RLlib reads it, so placement bundles and every created,
recreated, or restored runner actor carry the same reservation; a
configured value is refused. The number of runners that one node holds is
then bounded by its Ray memory as well as by its CPUs.

A runner's rollout fragment is its default sampling quota, and one
validator refuses a fragment that is not a positive integer before anything
acts on it: in config validation, before PPO's batch-size check, which never
ends on a zero fragment; in sealing; in placement; at runner construction;
and at the runner's own worker index in every sample call without a quota,
so a runner whose live fragment is zero refuses rather than returning empty
samples. The runner meets a timestep quota with one-episode samples of the
base runner, which therefore never reads the live batch mode or fragment.
The runner fixes the observations it may hold when it is
constructed, from the fragment of the config that Ray sized it with, and
refuses an explicit quota that is not a non-negative integer, and any quota
whose bound exceeds those observations, including the default quota after a
change to its live rollout fragment. PPO passes no quota, with or without
continuous sampling, so only a caller that passes its own quota to
`foreach_env_runner`, or changes a runner's live config, meets the refusal.
That is a caller error: RLlib's fault-aware apply handles it as any other
`sample()` error and exits the runner actor, which RLlib restores when
failed runners restart.

RLlib's sampler keeps each completed episode for `get_metrics()`; at the end
of every sample call the runner logs those episodes' metrics and releases
the metrics cache's references to them, and `get_metrics()` reports the same
metrics. The env-to-module cache holds one observation between calls. After
a call that completes an episode, it is the final observation of the call's
last episode: the cache's ragged graph arrays, the observation's
variable-length members, are that episode's arrays rather than copies, and
only its fixed-length members are batched copies. A call with
`num_timesteps=0` draws nothing and leaves the cache as it was; a call with
`num_episodes=0` resets the environment and caches the reset observation
without completing an episode. A call that samples resets the environment
before it steps and only then replaces the cache, so the cached observation
coexists only with that call's reset observation, which the reservation
covers: it counts at least L + 1 >= 2 observations.

The bound counts observations, each sized by the largest initial
observation; route changes within an episode change an observation's
traversal nodes, and the fitted coefficients absorb that, not the bound.
The coefficients come from peaks of runners on the canonical CPU connector
path. There the env-to-module cache and the episode's last-observation
cache share the episode's arrays, native and Gymnasium buffers can overlap
them, and each step also retains its candidate columns and logits. Delta
transport of observations changes those lifetimes. Before the reservation
is lowered for it, the bound must add one full ragged base observation per
completed episode, up to L + 1 full observations of the episode in
progress before encoding, the delta indices, values, and encoding scratch,
and the terminal arrays that the env-to-module cache can still hold after
encoding.

Sampling owns the stored form of an episode's observations. When an episode
completes, the runner stores each later observation against the episode's
first. A ragged column equal to the first observation's column is that same
array. A column that differs is a `ColumnDelta`: its length, the positions
whose values differ within the shorter of the two lengths together with
every position past the end of the first observation's column, and the
values at those positions. Ragged observation columns hold integers, so
equality is bitwise and a materialized row is byte-identical to the copy
the runner took. The fixed-width `global` column stays whole. Consecutive
observations differ in a few node-state entries and in the placement arcs
at the end of the arc columns, so a later observation adds kilobytes
rather than a full copy. The runner also drops the episode's cache of its
last added observation, which shares no arrays with a stored delta and
would otherwise carry a full copy.

Episodes keep this form from the runner through the driver and the object
store to the learners. A row is whole only while one learner pass computes
it. The fork's `materialize_on_device` is the one place that materializes a
deferred row, on any device or on the host. The training micro-batches keep
their rows encoded until the learner copies one micro-batch to its device,
just before computing it. GAE reads the recorded critic values and
materializes no row. The learner releases each micro-batch's copy before
the next one is built, so a learner holds the rebuilt rows of at most one
pass. The fork's ragged batch carries an
encoded row as a `DeferredRow`, which batching, slicing, and tensor
conversion pass through unchanged; tensor conversion refuses a deferred row
outside a ragged batch. Row sizes for the memory plans and the
work-balanced shards come from the stored lengths without materializing a
row. The first observation's ragged arrays become read-only when the runner
encodes the episode, since its later rows read them.

Only the correction pipeline reads the encoded observations. A correction
env runner refuses `episodes_to_numpy=False`, whose episodes it would not
encode. Where every learner builds its connector, the configuration refuses
a custom learner connector. Correction trains exactly one module, the
default one, configured only by the top-level configuration. The learner
and the learner group refuse to add or remove a module. When a
configuration is validated or builds a learner or learner group, one rule
refuses a `policies_to_train` filter and another refuses
`algorithm_config_overrides_per_module`, each before anything is copied.
The learner decides from its fixed module which modules an update trains,
so a filter set on a live learner is never consulted and never reads the
delta-stored batch, and no learner state, weight synchronization, or
learner or learner group constructor arguments carry one.

Each node's declared Ray CPUs are its env runner budget. The process that
starts Ray declares them, once per node: `ray.init(num_cpus=...)` on a
single host, or `ray start --num-cpus` on each node of a cluster, after
excluding the cores other work on that host uses. The recipe gives learners
and the driver zero CPUs, as the default `RUNNER` sampling forward requires. This assumes that acting and the learner update
rarely contend for CPUs: learners and the driver mostly wait while runners
sample, and runners mostly wait for each update. A sample call that outlasts
the sample timeout keeps acting during the update and the steps after it,
and so can overlap them. The driver's and each learner's bundle instead hold
a small share of Ray's head-node resource, so the Tune trainable and the
learners run on the head node, where Tune starts and the accelerators are;
the share also keeps a learner bundle without devices from being empty,
which Ray refuses. `CorrectionPPOConfig.validate` checks the effective
driver and learner bundles: each holds the head-node share, the driver's
holds no CPUs, and each learner's holds the acting CPUs of the sampling
forward. Under `RUNNER` a learner acts for no runner and holds no CPUs.
Under `LEARNER` it holds the positive `num_cpus_per_learner` that the native
candidate queries of its concurrent acting requests run on, see
[Sampling](#sampling). A
learner or driver process with no CPU bundle still runs one intra-op thread.
Each runner's bundle requests `num_cpus_per_env_runner` CPUs, which Ray also
sets as the runner's thread count. Ray owns placement: the operator sizes
`num_env_runners` to the declared CPUs, and a run whose runners do not fit
waits in placement until its time budget ends. The configured runner count
fixes the logical slots of the run, see below.

The recipe makes no bit-reproducibility guarantee. Curriculum stage
assignment depends on the order in which slots complete episodes, so neither
one host nor a fixed thread count makes two runs identical. As an
observation: on one host, two runs of two iterations with two runners at two
threads each, one remote learner and the same seed produced the same 200
episodes and trained weights. The rollout forward's floating-point results
depend on the CPU kernel set and the thread count. Runners on hosts with
different kernel sets (for example AVX-512 and AVX2), or at another thread
count, can therefore differ in logits, so occasionally in sampled actions
and in the behaviour log-probabilities PPO trains against; the sampled
actions matched in every probe.

When acting, the env runner's RLModule scores anchors, samples one, obtains
that anchor's candidate set from `loomml._core` on the observation copy, and
samples its value, as the contract's
[Module Interface](spec-ml-correction-policy.md#module-interface) defines.
It also records, under RLlib's value-prediction column, the scalar critic's
value of the observation, read from the same encoding. The action path does
not read it.
The env-runner connector records in the episode, at contract widths, the
taken anchor's candidate set and the behavior policy's distribution inputs:
its anchor logits and the taken anchor's masked value logits. These are
RLlib's action distribution inputs, so its PPO loss computes the ratio and
both KL terms from them. The RLModule carries the taken prefix's anchor
ordinal and one copy of its candidate set with these logits. The
distribution checks the value logits against the recorded support before
normalizing them. Learners read the same candidate set from the batch to
score the taken anchor's values.

The recipe's `sampling_forward`, a `SamplingForward`, sets where that acting
forward runs. Both settings compute the same function, `act`:

* **`RUNNER`** (the default). The runner's own module computes the forward
  on the runner's CPU. The deployed policy computes this forward, so it is
  the reference for export parity and evaluation.
* **`LEARNER`**. The runner sends the observation to one remote learner,
  with a seed drawn from the runner's default Torch generator. The learner
  scores the observation with its current module on its own device. It
  draws both factors on the host with a generator seeded by the request,
  and returns the actions, the behavior log-prob, the distribution inputs,
  and its critic's value of the observation, which GAE reads as the
  recorded value.

Under `LEARNER`, the runner stays a CPU process with accelerators hidden.
Only the sampler's own action forward goes to the learner: the runner
dispatches it in the fork's `_policy_forward` hook. The module's forward
stays the canonical CPU `act`, so callbacks that call the module never
reach a learner. The learner group owns device placement. The runner with
worker index `i` is served by learner `(i - 1) mod L`. The algorithm binds
every runner after it builds the learner group, and binds each runner
again as part of restoring it. Each runner acknowledges its binding with its
id. A runner that fails or does not acknowledge within the restore timeout
is taken out of service, is not reported as restored, and is pinged and
bound again by a later restore. The driver's calls run on a runner in
order, so a late acknowledgement lands before that ping. A runner without a
binding refuses to act with `SamplingForwardError`, which takes it out of
service the same way.

A learner serves acting requests in their own Ray concurrency group, with
one slot per runner routed to it, `ceil(R / L)` for `R` runners. Each
request's native candidate query runs on the learner's host without the
GIL, so concurrent requests overlap on as many CPUs as the learner has. The
learner's other calls stay in Ray's default group and run one at a time.

Ray's concurrency groups do not exclude each other, so the learner owns
the exclusion between acting and its state. Every call the learner group
makes on a remote learner, by name or by function, arrives through its
`apply`: updates, weight and state installs, restores, module changes and
state reads. Each such call waits for the admitted acting requests to
finish, and no new request is admitted while one waits or runs. A request
therefore runs whole under one set of weights, even one whose runner died
while an update was issued. `act` is never called from inside a learner
group call: the thread that holds the learner's state fails with
`LearnerStateReentryError` if it enters again, instead of waiting on itself.
A learner call that gives up waiting for the lock withdraws and wakes the
requests queued behind it.
A late request from a dead runner runs after
the learner group call it waits behind, under one set of weights, and its
result is dropped with its caller. The group's update makes two such calls,
its weights digest read and then the update, and a late request can run
between them. Runners act only inside sample calls, and PPO updates only after
every sample call has returned, so in a healthy run the update waits for
nothing. The recipe's refusal of a sample timeout also covers `LEARNER`: a
timed-out call would keep its runner acting into the update. Each request reads the weights
under no-grad with its own generator. Requests run under the learner
allocator's limit and free what they allocate. Concurrent requests hold
their activations at once, so their summed peak must stay within the
learner memory plan. `LEARNER` requires remote learners. The config
accepts only a `SamplingForward` for `sampling_forward`. Its setter checks
it, and so does the sampling source check that validation and every
learner group and learner construction pass through, which covers a value
from a dict or saved state.

Learners allocate
accelerators only after the corpus, curriculum, and environment fingerprint
are sealed. The driver passes the corpus directory, resolved native
environment config, and typed `CorrectionCurriculumBinding` to
`CorrectionPPOConfig.seal_sampling`, with the start directory when
verification wrote the [persisted starts](#persisted-starts) outside the
corpus. The driver checks the source against the curriculum binding: the
corpus digest, the projected environment fingerprint, each admitted Train
root file against its SHA-256 and manifest row, and the Train receipt and
start files of the loaded build. The seal also checks the Validation receipt
and start files, which Validation ranking and export restore. Sealing
requires the same panel as bundle export, with 64 distinct scorable
Validation states and a supported occupied value that commits an
Exchange. A shortfall raises `CorrectionSamplingSealError`. The Test
claim checks its own problem population when requested. The seal derives all
three stage distributions
from the admitted Train rows. The recipe initializes the outcome priors from
that same Train manifest. The config carries the identity as a canonical hex
string and the corpus and start directories as resolved absolute paths; an
unset start directory is recorded as the corpus directory. The corpus
directory contains the manifests, roots, and artifact store. Both directories
must be accessible to Tune drivers and workers. A fresh driver before Tune
placement, the trial's algorithm, and its learners run that check once per
seal, corpus directory, and start directory, and cache the curriculum.
Each process that resumes a checkpoint verifies it once for resume:
`CorrectionPPO.from_checkpoint` with `require_resume` before it constructs
the algorithm, and through `require_correction_checkpoint` with
`resume=True` Tune's
in-place restore in the trial actor before Tune resets its counters, and a
full `restore_from_path` before it loads any state. A resumed Tune trial is
therefore verified twice in total, once by the `restore_correction_tuner`
driver and once by its trial actor. A fresh trial actor also reads its
Train split once when it constructs the algorithm, before Tune calls
restore; a driver's `from_checkpoint` reuses the curriculum its verification
cached and reads the source once. That call runs the seal's checks
again, the Validation receipt and start files included, even in a process
that checked the source earlier. It checks the source the restoring config
names, or the checkpoint's saved config when none is given, and always
requires the saved config to record its start directory. Every split is
checked against the one manifest snapshot whose corpus digest matched the
seal, so a corpus republished during the check cannot mix splits.
Only a resume verification can feed a resume. The verified snapshot records
the source a resume verification checked, and records none for any other
verification. Verification accepts only a checkpoint whose algorithm RLlib's
own `Algorithm` constructor built: the saved class defines no other
`__init__` and no custom `__new__`, and the checkpoint records the saved
config as the one positional argument and no keywords. `CorrectionPPO` and
any subclass that keeps that constructor satisfy it; verification refuses
any other constructor with a typed error naming this contract. A Tune
trial's checkpoint records the actor class Ray derives from the algorithm
class, wrapping every method for tracing; the contract applies to the
algorithm class that actor class wraps, and that is the class a resume
constructs.
`from_checkpoint` requires an explicit blob store, which it resolves once
and uses both to authenticate the snapshot and as the constructed
algorithm's store. It constructs the algorithm class the checkpoint was
saved by, and refuses a class that is not a subclass of the class it is
called on before constructing anything. It prepares one config, the
caller's dict or `AlgorithmConfig` or else the saved config, with the saved
class's defaults as the `Algorithm` constructor translates it, so a
deprecated alias such as `num_workers` takes effect, and merges the blob
store in. The resume verification checks the seal, the logical runner
slots and the run source against that prepared config, and the constructor
receives it; the constructor copies its state unchanged. Every other caller
keyword, including the old API stack's `policy_ids`, `policy_mapping_fn` and
`policies_to_train`, goes to the restore. Tune's
restore uses the restoring algorithm; each holds the snapshot in that algorithm's private
slot until RLlib's nested `restore_from_path` of that snapshot takes it.
That restore refuses, before it changes any state, a snapshot whose recorded
source differs from the algorithm's own, and does not verify it again. A
selective component restore and `warm_start_from_checkpoint` authenticate
the checkpoint with `resume=False`: they continue no saved run and do not
recheck the start receipts. Each env runner restores the Train starts itself
before it constructs its environment, so every sampled episode starts from a
start restored and checked in its own process. No process replays a root at
startup. A root or start file that changes after a check is refused by the
env runners that restore it. The correction learner checks the
seal during construction, before Torch selects its device. RLlib reports the
identity under `correction_sampling_identity` and synchronizes the actor and
critic weights to env runners after each update, and at startup, restore,
warm start, and runner recreation, before the runners sample again. Every
sample call runs between two synchronizations and collects only episodes
that it starts, so the recorded values come from exactly the weights that
the next update starts from. A lagged runner would record stale values.
RLlib's startup synchronization runs only while env runner states merge or
broadcast. Each synchronization is an asynchronous `set_state` request per
runner, which RLlib issues after collecting the runner's finished requests
and drops at the runner's in-flight request limit. Correction PPO refuses,
with a `CorrectionWeightSyncError`, a configuration that disables both state
merging and broadcasting, sets `max_requests_in_flight_per_env_runner`
below 1, or sets `env_runner_health_probe_timeout_s` to zero or below, which
is the window in which a runner acknowledges a training step's own weight
install. Every runner then receives each synchronization: its previous
`set_state` finished before the sample call it has since returned, and its
next sample call follows the new one in the actor's call order.

Ray can still restart a runner under the same handle after a
synchronization and before its next sample call. RLlib's actor manager has
seen no failed request, so it does not restore that runner, which acts
with its constructor weights until the next synchronization. The learners
therefore accept episodes by the content of the weights that acted them.
A runner's acting state changes only through weight installs: the
synchronizations above, the restoration sync, and the training step's own
install. Callbacks must not change module or connector state. At the start
and the end of each sample call a runner hashes its module's state; a
sample call collects only episodes that it starts. When both digests agree,
the runner stamps every episode the call collects with that digest under
the episode's `correction_acting_weights` custom data. Otherwise an install
reached the module during the call, and the runner stamps the episodes with
no digest, which matches no weights, so the learners drop them as stale.
The two digests detect an install that races a sample call. They do not
guard against arbitrary in-process mutation: a change that is made and
undone within one call leaves them equal. The digest is
`learner_weights_digest` of the module's inference-only state: the names,
dtypes, shapes, and bytes of the actor and critic tensors, in name order.
A runner's module holds exactly the learner module's inference-only state,
so both sides hash the same tensors. Under the `LEARNER` sampling forward a
learner draws the actions and records the values with its own weights, while
the runner still stamps its module's digest. Learner weights change only in
learner group calls, which PPO makes after every sample call has returned,
so a runner whose digest matches the learners' acted through exactly those
weights. A runner that missed a synchronization stamps another digest, and
the learners drop its episodes as stale. RLlib's `weights_seq_no` keeps only
its role in RLlib's own weight sync.

The learner group's `weights_digest` is the one query for the digest of
the weights that every learner holds. Before sharding a batch, the group
reads it once and keeps only the episodes stamped with it. It counts the rest under `correction_stale_episodes`; the group is
that counter's only owner. An episode thus trains only against the weights
that produced its recorded critic values, whatever changed the learners'
weights since: an update, a checkpoint restore or warm start, RLlib's
`set_weights`, `restore_from_path`, or `load_module_state`, a module
change, or a failed install that left part of a state behind. A restarted
runner's episodes are dropped, and the update's weight sync repairs the
runner. The digest costs one copy of the 2.8 MB inference-only state to
the host and about 4 ms of hashing on a CPU, once per update on each
learner and twice per sample call on each runner. Fewer current episodes
than learners, at least one with a local learner, is a shortage, whatever
its cause: dropped stale episodes, a sampled batch that was already short,
or an empty one. The group raises an `EpisodeShortageError` before any
learner starts. PPO returns without an update when no runner returns an
episode, and the training step treats a step that did not advance the
learners' weights sequence number, which every update advances, as the
same shortage.

The verified checkpoint restore and warm start install through each
learner's `install_checkpoint`, which checks the optimizer state of a full
restore and the digest of the installed weights before it clears a partial
update. A warm start refuses a learner that holds a partial update before
changing anything. A full restore adopts the checkpoint's weights sequence
number and a warm start keeps the learner's; both then install the weights
with that number on every runner and wait for it, so that RLlib's later
syncs, which install a state only above a runner's number, reach the
runners.

On a shortage the training step skips its update and counts it under
`correction_skipped_updates`. It then restores the sampling runners and
samples again, up to `SAMPLE_SHORTAGE_RETRIES` times; a shortage after the
last retry fails the step with `EpisodeShortageError`, and the run resumes
from its last checkpoint through `restore_correction_tuner`. Restoration
has three parts. First, while fewer healthy runners remain than the
learners need, at least one and no more than the configured runners, it
pings the runners out of service until enough answer, none can still
answer, or `env_runner_restore_timeout_s` passes, and marks each runner
that answers healthy. A runner is out of service while Ray restarts it, or
after it missed an earlier retry's install acknowledgement, which the
probes recover whether or not Ray restarts failed runners. Each ping waits
at most the lesser of `env_runner_health_probe_timeout_s` and the time
left. A ping to a runner that died for good fails at once, and a runner
that Ray is still restarting, which can include the
`delay_between_env_runner_restarts_s` pause of a runner whose call raised,
answers once it is back. Second, RLlib's own restoration, which also runs
before every training step, brings each runner that answered back with the
learners' state and fires the recreation callbacks. The fork's
`restore_env_runners` takes the probe timeout, and the retry passes zero,
so its restoration probes no runner again, and the wait stays within the
restore timeout. Third, the step installs the learners' weights and
sequence number on every healthy runner and waits up to
`env_runner_health_probe_timeout_s` for each runner's acknowledgement.
RLlib's own weight sync is asynchronous and drops a request behind one
still in flight, so it cannot repair a runner that Ray restarted while
RLlib still counts it healthy; the blocking install does, and the runner's
next sample call follows it. A runner that does not acknowledge the
install in time may still be installing, and a sample call would queue
behind it, so the step marks it out of service for the attempt; the next
retry's probes, or RLlib's restoration before the next step, bring it back. Too few runners left to serve the
learners is then a shortage of the resample like any other. The first
retry thus repairs a runner that Ray restarted after the last
synchronization. The second covers a runner that fails during the first
resample, or a restart that outlasts the timeout. A shortage that outlasts
both is persistent.

A skipped attempt still consumed its samples. Its sampling metrics count
once, stale rows included, so `num_env_steps_sampled_lifetime` counts
every attempt. PPO passes that count to the learners as their timesteps,
so the learning-rate warmup and the entropy schedule advance through
skipped attempts as through trained ones. Its episode identifiers stay
reserved. Each runner recorded the curriculum outcome of every eligible
episode when the episode ended, before the learner group filtered the
batch, so a stale completion can advance the stage and the episode
cursors, and a later checkpoint keeps that progress. The attempt's current
episodes are discarded and never reach a later attempt. A training step
returns only after an update, and RLlib and Tune evaluate stop criteria
only after the step returns, so a run that stops on sampled steps never
ends on a skipped attempt. It may end with more sampled than trained
steps. Sampled steps keep counting skipped attempts because they measure
consumed episodes, which the cursors and the curriculum record too;
excluding them would make the metric disagree with that state.

Continuous sampling, which keeps runner calls in flight, composes with
these rules through the learner group and the training step. At the start
of each attempt, the fork's PPO asks `continuous_sample_filter` for the
episodes that count, and `CorrectionPPO` answers with the learners' digest
from the group's `weights_digest`: an episode is current when its stamp
equals it. The sampler's row quota counts only rows of current episodes, while the sampling
metrics of every returned call count once, as above. A runner whose call
returns a stale episode receives no further calls in that attempt; the
sampler keeps issuing to the other runners and counting their current
rows. When the quota is met or no runner is left to issue to, and every
call in flight has returned or failed, it hands every returned episode,
stale ones included, to the learner group, as RLlib's synchronous sampler
returns when no runner is healthy. The group drops and counts the stale
episodes, and its shortage rule decides, so an update may train on fewer
rows than the quota, as a synchronous attempt does after dropping stale
episodes. A shortage, an empty batch included, takes the same skip,
restoration, and resample path under the same `SAMPLE_SHORTAGE_RETRIES`.
No call is in flight across a restoration's weight install.

Use `loomml.rllib.correction.tuner.restore_correction_tuner` to resume a
correction Tune experiment. This is the supported restore entry point. It
reads the latest experiment snapshot and, before invoking Tune, verifies
each checkpoint that a trial will resume. It checks each distinct source of
the saved trial configs once: within the first checkpoint verification that
names it, or afterwards when no resumed checkpoint names it. An
invalid source raises `CorrectionTuneRestoreError`, or
`CorrectionRunFormatError` for a saved config that records no start
directory, and leaves the experiment snapshot files unchanged. Restore access to the original sealed corpus, or
verify its starts for the running build, before retrying.

Learners receive only complete, terminated episodes. The recipe sets RLlib's
`batch_mode` to `complete_episodes`. The runner meets the transition quota by
collecting whole episodes, and the LearnerGroup balances transition counts
across learners without splitting episodes. The learner connector uses
RLlib's terminal flags and the fork's GAE over the recorded values of the
real transitions of each episode. A terminal transition needs no value of
the final observation.
Outcome targets are broadcast before batching. After GAE, learners pad epochs
to equal minibatch counts across ranks.
Each real transition contributes once per epoch. PPO masks padding and
weights rank-local losses by their number of valid transitions. The same
learner uses the original mask for the outcome channels, including on a rank
with an all-padding minibatch. RLlib's
trained-transition counters, including the iteration stopping threshold,
count only those valid rows.

The driver waits for every sample call. The recipe sets RLlib's
`sample_timeout_s` to none, and a finite value raises
`CorrectionSampleTimeoutError` in validation. RLlib discards the episodes
of a call that misses its timeout, although the runner still completes the
call. A call returns at least `rollout_fragment_length` steps of whole
episodes. Steps can take about a second each, so a call can outlast RLlib's
60-second default, and an iteration whose calls all miss the timeout
updates nothing. Resuming a checkpoint or Tune trial whose saved config has
a finite `sample_timeout_s` raises the same error; start a new run instead.

`fit_correction_run` is the supported training entry point. A runner that
stalls without failing ends through its required Tune wall-clock budget
and the shutdown that follows, as in [Learner Memory](#learner-memory). A
direct `CorrectionPPO.train()` call has no wall-clock bound, and a stalled
runner can block it indefinitely.

Sampling is continuous. Each healthy env runner keeps one sample call in
flight. When a call returns, the driver adds its episodes to the batch and
issues that runner's next call at once, until the batch holds the
iteration's transition quota. The driver then waits for every call still in
flight and keeps all of their episodes. Only this final drain waits for the
slowest runner; lockstep rounds would make every runner wait for the slowest
episode of each round. Discarding the episodes in flight would
under-represent long episodes. The batch is ordered by each runner's call
ordinal, then by slot, as rounds would order it. The recipe selects this
with the fork's `continuous_sampling` option of RLlib's synchronous
sampler, which requires `sample_timeout_s` to be none and
`max_requests_in_flight_per_env_runner` to be at least 1. The recipe
records `continuous_sampling`. Resuming a checkpoint or Tune trial whose
saved config lacks it, because it was saved before the recipe recorded the
sampling mode, is refused; start a new run instead. A resume whose
effective config lacks the mode or selects the other one is refused before
any state is restored, so a run keeps the mode it sampled with. Config
validation accepts only a bool `continuous_sampling`, and a tracked run
validates its config before writing its record or handing it to Tune.

Each sampling call owns its sample requests: they carry a tag unique to the
call, and the actor manager tracks each request as soon as it is submitted,
so a submission that raises leaves the earlier ones tracked. A call that
meets its quota or loses every runner has no request in flight when it
returns. A call that an exception ends waits a bounded time for its
requests in flight to return or fail and discards their results, retrying a
failed fetch within that time. A fetch retires every request it processes
and raises a driver-side failure only after processing the others, so only
the requests whose results cannot be fetched stay in flight. If a request
is still in flight when the wait ends, the call raises
`UnretiredSampleCallsError` naming the runners that the actor manager still
tracks a request for, chained to the original exception. No reply counts
toward another call's quota. The row quota counts the rows of the returned
episodes, while the sampling metrics of every returned call count once,
separately from the quota. Refilling ends when the quota is met or when no
call is in flight. A runner that fails receives no further call, so once
every runner has failed, the sampler hands over the episodes it holds,
which may be fewer rows than the quota or none. Runner exhaustion is not a
separate shortage: the learner group's rule decides whether the handed-over
batch is short. It refuses fewer episodes than learners before any learner
starts, so an update may train on fewer rows than the quota, and PPO
returns without an update when no runner returns an episode. The quota
counts only rows of episodes acted with the learners' current weights, and
a runner that returns a stale episode receives no further call in that
attempt, as the shortage rules above state. The group's shortage rule and
skip path decide the attempt; the sampler adds no retry, wait, or shortage
type of its own. Because every call has returned or failed before the
sampler returns, no call is in flight while the training step installs
weights.

Each slot's root draws form one stream keyed by its local episode index, so
the root at a given slot and index depends only on that index and the stage
reserved for it. The rest of the episode also depends on the runner's
action sampling state, which every earlier episode of the slot advances,
and on the weights acting it, which change at update boundaries that fall
at different indices in the two modes. The two modes therefore produce the
same episode at a slot and index only when the weights stay fixed and the
slot's earlier episodes match, as in a fixed-weight comparison of the two
samplers, and when the index is reserved under the same stage. The stage,
and with it the root distribution, is assigned at reservation and depends on runner timing near
a promotion, as described below. How many indices receive the previous
stage depends on how far faster runners have advanced, in continuous
sampling across calls and in lockstep sampling within a round. Neither mode makes a seeded multi-runner run reproduce its stages or
episodes independently of timing. The gate decides from the outcomes in
episode-ID order given the stages that the episodes record.

An episode that shutdown, an actor crash, or a tail `InternalError` discards
never reaches a learner. The algorithm owns a checkpointable reservation
service for the next local episode index of each runner slot. An environment
reserves its ID from that service before invoking the native reset and root
draw. A replacement uses the next unreserved ID even if a runner process
died during the previous draw. A full algorithm checkpoint saves the
service's run seed and next indices in `correction_episode_cursors`, and
training resumes from those indices. Training assigns one logical slot per
configured env runner at startup and fixes those slot identities for the run.
A vacant logical slot holds the ordering boundary until a physical runner
replaces it in the same slot. The number of available processes never
renumbers the native stream keys. Restore checks the configured logical slot
count. A full restore
requires the cursor component and checks the saved seal identity against the
running seal before restoring any component. The learner group receives an
availability check for the cursor service and calls it when accepting sampled
episodes, before dispatching an update.
Loss of the service raises `CorrectionCursorServiceError`
in the algorithm. The curriculum callback installs the sealed Train root
distribution at `on_environment_created` through
`SealedCorrectionEnv.install_distribution`. The reservation service returns
the active curriculum stage with the episode ID. A stage change takes effect
for subsequent reservations and leaves the per-slot indices intact. Which
reservations those are depends on sampling progress: until the slowest
earlier episode resolves, faster runners keep reserving under the previous
stage. The
runner records the reserved stage on the episode at reset. The driver uses
that stage, the root digest from reset info, and the ending and handoff from
terminal info to evaluate eligibility and success.

The `correction_curriculum` checkpoint component holds the active stage and
the eligible handoff window, and completed eligible outcomes waiting behind
earlier IDs. The cursor and curriculum components are saved from the same
reservation-service snapshot. Restoring checks the sampling seal and discards
unfinished reservations at the saved indices.

The correction config and runner reject RLlib evaluation. Only the training
runner group receives the live cursor handle. Validation runs in a separate
CPU process through the native kernel on bundles exported from checkpoints,
so it has its own evaluation state and devices. The caller's process
verifies the export records before that process starts, so an export from an
earlier run format raises `CorrectionRunFormatError` to the caller; the CPU
process receives only the verified handoffs, refuses a corpus whose digest
differs from the one they were verified against, and requires each bundle
root in its own Artifact Store before a Test claim reserves its directory.
Test claims share that boundary.

## Checkpoints

A checkpoint is an RLlib Algorithm checkpoint. RLlib's own components carry
module parameters, optimizer state, learner state including the KL
coefficient and learning-rate schedule position, connector state, and metrics
state.

Loom stores correction training state in three RLlib components.
`correction_training_state` records the sampling seal, which encodes the
corpus digest and environment fingerprint. `correction_curriculum` owns the
stage, window, and pending outcomes. `correction_episode_cursors` owns each
`(env runner, vector)` slot's next local episode index.

The checkpoint identity is the SHA-256 of `correction_checkpoint.json`, a
canonical JSON manifest containing the sampling seal, corpus digest, learner
weight digest, parent checkpoint identity, and the SHA-256 of each payload
file keyed by its relative path. The file index covers the constructor, the
Algorithm and learner state, optimizer and PPO controls, the learner module,
the curriculum and cursors, and any saved runner and connector state. The
learner digest covers every named tensor's original dtype, shape, and logical
bytes in name order. Checkpoint serialization preserves those dtypes.

Saves publish the manifest to Loom's BlobStore. The first checkpoint of a
cold run has no parent. Subsequent saves link to the last verified save or
restore, and a warm start establishes its source as the next save's parent.

`CorrectionPPOConfig.checkpoint_provenance(blob_store=...)` configures a
provisioned BlobStore outside the checkpoint directory. The run and claim
drivers obtain the store location independently of the checkpoint.
Filesystem write permission on that BlobStore is the training writer's
authority to publish. `CorrectionPPO.from_checkpoint` and
`restore_correction_tuner` take the trusted store location from the caller.
The Tune experiment directory is trusted, and authentication covers only
checkpoint payloads.

Full restore, selective restore, Tune resume, and warm start verify the parent
Algorithm checkpoint before loading state. Preflight verifies the JSON
manifest and every ancestry link in the trusted BlobStore, compares the seal
with the run's, and checks all payload hashes. A missing, unlisted, or
changed file causes refusal before any checkpoint payload is deserialized.
Restore reads a private snapshot of the authenticated bytes. Malformed
state and a missing learner subtree cause refusal. Full resume also
requires optimizer and PPO control state. Each learner verifies the saved
optimizer names and module ownership before loading state, then checks its
optimizer registrations and lossless optimizer state digests after loading.
The lineage is installed only after every learner acknowledges the restore
and reports the expected live tensor digest. Any learner or runner
synchronization failure prevents the algorithm from continuing until a
successful full restore.

In-progress episodes are discarded. Each resumed slot starts a new episode
at its saved next index. `CorrectionPPO.warm_start_from_checkpoint` loads the
verified learner module weights and synchronizes every runner before sampling
resumes. The target keeps its optimizer, curriculum, and cursor state. A
standalone lineage component cannot be restored.

A checkpoint is not a bundle and is never imported into the semantic stack.

## Bundle Export

Export turns a checkpoint's actor into a bundle using the
[canonical CPU worker](spec-ml-correction-policy.md#recipe).

Call `loomml.rllib.correction.bundle_export.export_correction_bundle` with
the corpus directory, trusted checkpoint BlobStore location, export record
BlobStore, and the bundle's Artifact Store and BlobStore. The exporter
authenticates the checkpoint with `require_correction_checkpoint` and uses
its verified learner weights. It checks the corpus digest and Validation
environment fingerprint against the checkpoint seal. Validation starts are
restored from the start directory of the checkpoint's saved config, the one
the run sealed; neither export nor Validation ranking takes its own.

1. Call `script_actor` with the checkpoint actor and the `loom_contract`
   contents. Its fresh worker scripts an evaluation-mode copy and saves
   the archive with that extra file. Use the returned bytes for adoption
   and publication. The architecture digest generator uses the same
   entry point and computes the architecture digest from the returned archive.
2. Run the contract's `adopt` through libtorch, exposed by `loomml._core`.
3. Check the loaded module against the training module on a panel of at
   least 64 correction states drawn from Validation problems, including
   exchangeable and occupied values. Both modules must mask exactly the same
   entries, and every unmasked logit `s` of the loaded module must lie within
   `1e-3 * (1 + |s|)` of the training module's. The exporter restores admitted
   Validation starts in root-file digest order and takes 64 distinct
   observations with anchors. It checks every anchor logit and the complete
   candidate set of one anchor per observation. The anchor ordinal cycles
   through the state's anchors by panel position. The exporter gives priority
   to a supported occupied value that commits an Exchange in the native
   environment, retaining that state's anchor in the panel even if it appears
   after the first 64 starts. The learner evaluates the panel in ragged
   batches through `CorrectionRLModule.forward_train` using the recorded
   native candidates. The exported module scores each state individually.
   An insufficient panel or missing Exchange coverage refuses export.
4. Publish the payload through the Blob Store and the
   `ModelParameterBundle` root through ordinary authoring.

The panel check guards the export, not a second implementation: both sides
run the same module. A failed check refuses export.

After bundle authoring succeeds, the exporter publishes canonical JSON under
its SHA-256 in the trusted export record BlobStore. The record's fields are
`schema` (`loom.ml.correction_bundle_export 2.0`), `bundle_root` (the exact
Artifact root reference), `checkpoint_identity`, `sampling_identity`, and
`start_directory`, copied from the checkpoint's saved config. Validation
ranking restores its starts from that directory and refuses exports whose
records name different ones. A record is at most 4,096 bytes:
the exporter refuses a larger record before publishing it, and verification
reads no more. Verification refuses a record of any other schema with
`CorrectionRunFormatError`. A run whose config records no start directory
cannot be resumed or exported either, and raises the same error. No
migration exists; that error directs the caller to start a new run.
The handoff carries that record's SHA-256, the bundle root, and the
checkpoint provenance. The claim consumer obtains both trusted store
locations independently of the handoff. `verify_correction_bundle_export`
reads the record by digest, checks the evaluated root and the head of the
supplied `CheckpointProvenance`, verifies the complete chain from the
checkpoint BlobStore, and requires every link's corpus digest to match the
claim corpus.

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

Each run writes one `TrainingRunRecord`. It is a non-Artifact canonical JSON
file containing:

* a descriptive run name and the experiment-tracker project;
* the environment fingerprint;
* the corpus manifest digests;
* the recipe;
* the run seed;
* the Loom source revision and pinned dependency revisions;
* resources;
* the checkpoint lineage; and
* the exported bundle roots.

A completed record also includes a verified tracker receipt. The receipt
names the entity and project, identifies each surviving W&B history range
by run ID and inclusive iteration bounds, and hashes the ordered iteration
receipts.

Bundles do not reference it, because a bundle's identity excludes provenance.

Use `loomml.rllib.correction.tuner.fit_correction_run` to run one tracked
trial. Its `CorrectionWandbCallback` names the W&B entity, project and
descriptive run name. Its required `time_budget_s`, a finite positive
number of seconds, sets Tune's wall-clock budget, `TuneConfig.time_budget_s`, as in [Learner Memory](#learner-memory). The driver supplies the Loom revision and pinned
dependency revisions from its launch environment and sets an explicit
integer seed in the training recipe. The record captures the effective
recipe, sampling seal's environment fingerprint, three split manifest
digests, seed, and Tune placement request.

The driver writes the pending record before training, with a null
`tracker_receipt`. Each checkpoint append retains the full, newest-first
`CheckpointProvenance` chain, together with the saved iteration and path.
Iterations increase along the surviving lineage. Each entry after the
first extends its predecessor's chain by one identity. The first entry
retains all ancestors of a warm-start checkpoint. A rollback
trims the record to the verified restore checkpoint. An append failure
fails the run, including when Tune catches the save callback's exception.
The completed record is published atomically after delivery verification.
`TrainingRunRecord.read` requires the verified receipt.

After export, the caller adds the published `ArtifactRootReference` values
to the same record and supplies the Artifact Store on write and read. The
model-parameter bundle owner verifies each reference through its root
import.

Tune's experiment-tracker callback sends each iteration to the W&B project
in the run's nonsemantic training configuration. Each trial attempt
gets a fresh W&B run ID under the same project. When Tune retries or
resumes from a checkpoint, the callback retains expectations through the
restored iteration. Uploaded rows from superseded iterations remain in the
earlier run's history. Tune saves the active W&B run ID with the callback
state. Verification scans that run's complete history, including when Tune
restores a finished trial without opening a new attempt.
After Tune flushes the log, the callback scans the surviving ranges
through the W&B public API, bypassing its history cache. It requires exactly
one row per surviving iteration and compares every diagnostic value in its
JSON wire representation, including the exact objective text.
Diagnostics never pass through `ResolvedConfig` or `--loom-local-config`. A
tracker delivery failure raises `CorrectionTrackerDeliveryError`, even when
W&B reports that the run finished.

### Diagnostics

The sampling and learner callbacks report each iteration under
`correction_diagnostics`. Episode and transition measurements include the
overall totals, each populated source, size class, geometry band, burden
band, and reserved stage, and each populated curriculum cell within its
reserved stage. The outcome breakdown uses native terminal feasibility.
An episode's labels come from the reserved stage and the admitted root named
in reset `info`. All its real transitions retain those labels through learner
padding, sharding, and minibatching.

* Exposure counts complete, sampled episodes. Sampled transitions count
  once per episode. Trained transitions count once per epoch, excluding
  artificial rows.
* Exact objectives are the paired native integer vectors from the admitted
  root file and terminal `info`. The payload carries the pair's labels and
  episode multiplicity as canonical JSON text to preserve codes wider than
  binary64's exact integer range.
* The feasible outcome rate counts episodes with a terminal quality target
  divided by exposure. This measures the outcome after the tail. The
  curriculum gate continues to use feasibility at handoff. Endings are
  counted by the native correction ending. Refused steps and Exchange
  resolutions follow the native correction run counters and each uses
  sampled transitions as its denominator.
* KL compares the recorded behavior distribution to the current policy
  using the taken-prefix factorization. Clip fraction counts real PPO rows
  whose probability ratio is outside the PPO clip interval. Both report
  means over real transitions visited by the learner.
* Anchor and taken-prefix value entropy use the current policy on real
  learner transitions. Each top-two margin is the difference of the two
  largest supported scores in that factor. A margin is undefined with fewer
  than two supported choices and is excluded from the mean. Each factor
  reports the number of transitions eligible for its margin.
* Critic prediction error is squared error against the RLlib value target.
  Outcome prediction errors use the readouts' respective loss terms,
  including the quality-presence mask. Each readout reports the count of
  targets and explained variance, computed as one minus the ratio of
  residual variance to target variance. Explained variance is undefined
  when target variance is zero and is omitted, as is prediction error when
  there are no eligible targets.
The following measurements are reported once per iteration for the whole
update workload. The source, size-class, band, and stage breakdown applies
to the per-row diagnostics above.

* For every outcome gradient channel, the iteration reports the mean raw,
  projected, and capped encoder norms, the total number of tensor
  projections changed, and the mean raw-channel cosine with the PPO-clipped
  encoder gradient over updates with both norms nonzero. Each optimizer
  update contributes once after cross-rank reduction. These statistics
  describe the complete optimizer update.
* Collection and learner times are the sums of the corresponding RLlib
  driver wall-clock timers for the iteration. Memory is the largest observed
  RSS among sampling or learner workers at the ends of their calls. For GPU
  learners the iteration also reports the largest PyTorch peak allocated
  bytes for a single learner update. These measurements span complete calls.

## Validation Anchors

Retained evidence must cover:

* manifest-only selection, and rejection of a cross-split signature collision;
* refusal of a checkpoint whose corpus digest or environment fingerprint
  differs, before RLlib restores anything;
* refusal of missing, unlisted, or changed checkpoint payloads before
  deserialization, and refusal of full resume without optimizer and PPO
  control state;
* lossless learner buffer checkpointing;
* refusal of export on a parity failure;
* after projection and capping, an outcome channel has no negative inner
  product with the main gradient or a higher channel on any encoder tensor,
  including with nearly parallel references;
* a second learner module in one process reuses the compiled training
  forward without recompiling;
* the training backend, under global Inductor settings that would skip its
  routing, calls its own embedding backward, never reuses a training graph
  that stock Inductor or another backend identity cached in either cache,
  and reuses its own with or without the AOTAutograd cache;
* the guard refuses each raw embedding backward overload and decomposed
  provenance, and accepts the backend's own embedding backward;
* the backend refuses incompatible settings before compilation, and the
  compiling learner installs its process's settings when built;
* curriculum normalization over populated cells, with renormalization inside a
  size class when a source is absent;
* complete iteration diagnostics preserve real transition counts and exact
  objective codes through Tune delivery and W&B public history readback;
* missing or unreachable history fails the run even if W&B reports it as
  finished; and
* the run record retains the sampled corpus identity, recipe, revisions,
  resource request, checkpoint lineage, and published bundle references.
