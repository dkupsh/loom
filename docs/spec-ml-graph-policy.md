# Graph Policy Core

This specification owns the model and training architecture shared by
[learned correction](spec-ml-correction-policy.md) and
[learned hardware search](spec-ml-dse-policy.md). It defines the observation
schema record, graph encoder, anchored pointer distribution, training-only
heads, gradient channels, export, adoption, inference, and shared PPO stack.
The consumers own their schema contents, native action support, candidate
features, training targets, roots, and evaluation protocols. The
[Machine Learning Boundary](spec-ml-boundary.md) governs what crosses into
the semantic stack. The shared Python implementation lives in
`loomml.rllib.graph_policy` under its [Python Boundary](spec-ml-boundary.md#python-boundary).

## Observation Schema

An **observation schema** is the closed record that describes the input and
candidate tensors an actor accepts. Each consumer parameter contract
instantiates one record of this shape. The identifiers below are the exact
JSON object keys. Brackets denote ordered arrays.

```text
ObservationSchema {
  node_blocks: [{name: string, kinds: [integer]}]
  node_columns: [{tensor: TensorField, actor: boolean}]
  arc_columns: [TensorField]
  global: TensorField
  global_features: [{name: string, absence: integer | null}]
  candidate_columns: [{tensor: TensorField, role: CandidateRole}]
  anchor_column: string
  candidate_target: string
}

CandidateRole = target | categorical | numeric | support | native

TensorField {
  key: string
  dtype: string
  trailing_shape: [positive integer]
  vocabulary: [string] | null
  absence: integer | null
}
```

The `key` is the exact dictionary key, such as `node.Kind` or
`arc.source`. `anchor_column` and `candidate_target` name keys in the
node and candidate tables respectively. `dtype` uses the spellings `bool`,
`int8`, `int16`, `int32`, `int64`, `uint8`, `uint32`, `uint64`, and
`binary32`. The `trailing_shape` excludes the leading node, arc, or
candidate count. It is
empty for a scalar per row. For `global` it is the full fixed tensor shape,
with one ordered `global_features` entry per scalar. A vocabulary lists the
exact value names by zero-based ordinal. `node_blocks.kinds` lists the
ordinals from `node.Kind` in each block's order. In particular, the arc-kind
vocabulary belongs to `arc.kind`.

`null` denotes no vocabulary or no reserved absence value. An integer
absence is the exact scalar sentinel represented in the field's dtype,
including `-1` represented as `binary32`. An absence sentinel occupies no
vocabulary ordinal. For globals, the individual `global_features` entries
declare their absence values and the tensor-level `absence` is `null`.
A `null` absence in the target field requires a target for every candidate.

Exactly one candidate column has role `target`, and its key is
`candidate_target`. Zero or more `categorical` columns supply vocabulary
ordinals. Exactly one `numeric` column supplies a `binary32` feature vector
per row, and exactly one scalar `bool` column with role `support` supplies
the native mask. The actor receives those four roles. A `native` column is
available to the consumer and never enters the actor. Candidate keys are
resolved by the declared roles.

A consumer defines the meanings and applicability of its columns, kinds,
and arc attributes. Within its schema an arc kind may have several
meanings, distinguished by the kinds of its source and destination
nodes. Those cases use the same arc-kind ordinal. Model-visible columns
carry their declared absence representation. Auxiliary native observation
members reach the candidate builder only where the consumer declares them.

The schema digest is SHA-256 over the complete registered record. Its bytes
are UTF-8 JSON with object keys sorted lexicographically and no whitespace
outside strings. Encode Unicode directly. Escape quotation marks,
backslashes, and control characters, using the short JSON escapes where
defined and lowercase hexadecimal for other control characters. Encode
integers in decimal without leading zeros. Array order is significant and
all declared fields are present. The consumer
contract pins that digest along with its operation-table and architecture
digests. The native scorer uses the registered schema to validate the
interface and project tensor keys, types, shapes, and the anchor column.

The consumer's native implementation constructs observations and enumerates
candidate values and their support. Both training and deployment call it.
Variable-length graph and candidate arrays stay at their contract widths
until computation requires widening. Graphs and factors have no
model-imposed size cap or padding. The consumer checks native
representability and the worker checks resource admission before scoring.

## Encoder And Scoring Heads

The same PyTorch actor serves training and export. Its source owns the exact
equations, activation functions, embedding and MLP shapes, and arc
attribute, pooling, and scale computations. The architecture digest pins
that source's scripted computation and declared architecture.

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
  context = typed pool ++ projection(global features, schema width -> 64)

heads:
  c_norm = row-wise LayerNorm(context), owned by the actor core
  anchor: MLP(anchor embedding ++ c_norm) -> scalar per anchor
  value:  MLP(value embedding)
          + (dot(query, key) / sqrt(64)
             + PairResidual(query, key, candidate numeric features))
          -> scalar per supported value
  query = W_q h_a + W_c c_norm with the W_q bias included in the anchor term
  key = projection(value embedding)
  value embedding = target embedding + candidate categorical embeddings
  PairResidual = MLP width 128 over [q, k, q*k, q-k, candidate numeric features]
  logit_scale in [1, 8] multiplies anchor and value scores
```

The typed pool has one 130-column segment per block, holding its 64-wide
mean and maximum and its scalar log-count and presence. An absent block
contributes zeros. The encoder returns the raw context so the training-only
heads can read the typed pool.

The numeric projection applies `sign(x) * log1p(abs(x))` to present node
values and supplies zero for absent values, then appends the absence
indicators. Convert unsigned numeric columns directly to the floating
compute type without signed reinterpretation. Boolean numeric columns
enter this projection as 0 or 1. Node categorical embeddings are added
in schema order before adding the numeric projection.

A value's target is the encoded target node when present. When the schema
allows a target to be absent, a learned absence embedding supplies the
target term for an absent row. A schema that requires a target has no
target absence parameter. Each declared candidate categorical column
adds its embedding to the value embedding in schema order. Its vocabulary
includes an absence row only if the schema uses one. `PairResidual` reads
the `numeric` feature vector directly. Value scoring uses the `support`
column as its mask. The operation embedding takes its size from the
consumer's pinned operation table.

The actor encodes an unpadded disjoint graph union. Node, arc, anchor, and
candidate indices use their own graph offsets. Attention normalizes over
incoming arcs at each destination and head. Typed exchange reduces only
within one graph and node block. The exported methods are single-graph
calls into this actor core.

Each scoring method normalizes its context row through the actor's
LayerNorm. The anchor head and the bias-free value context projection
`W_c` read that normalized row. Value scoring projects context once per
graph and gathers the anchor and context query terms separately to
candidate rows before adding them.

The effective `logit_scale` is `1 + 7 * sigmoid(raw)`. The actor stores
`core.logit_scale_unconstrained`, and the scripted `score_scale` method
computes the effective scale.

### Canonical CPU Scoring

At the same dtype, the scripted single-graph methods and batched core
produce identical logit bits on the canonical CPU path. Each projection
uses 64-row GEMM panels. A partial panel is padded internally, and the
projection returns only the original rows.
Scalar readouts reduce each row, and `segment_reduce` reduces segments
in original local arc or node order.

Canonical workers start in fresh interpreters with `MKL_CBWR=COMPATIBLE`,
one intra-op thread, ATen CPU dispatch pinned to `default`, CUDA masked,
oneDNN disabled, and deterministic algorithms enabled. The launch
environment inherits only `PATH`, `LD_LIBRARY_PATH`, `TMPDIR`, and
`PYTHONHASHSEED`. Workers use the caller's Python executable and explicit
package paths for imports. Exact parity tests run in these workers.

Every eager CPU forward uses the canonical kernels by default. The
env runner's sampler may enter `rollout_kernels` for the RLModule
action forward through the fork's `_policy_forward` hook. That path
projects each layer with one `F.linear` and reduces the same ordered
segments with `index_add_` and `scatter_reduce`. Episode callbacks run
outside that forward and keep the canonical path, as do export parity and
eager CPU learner and value forwards. Compiled forwards never opt into
rollout kernels. The CUDA learner uses `F.linear`, `index_add_`, and
`scatter_reduce`. These kernels compute the same function of the same
weights, with floating-point summation order determined by the implementation.
Other CPU settings and cross-device comparisons use the export tolerance
defined under [Bundle Export](#bundle-export).

## Anchored Pointer Distribution

An **anchored pointer distribution** factors one action into a pointer to
an anchor in the graph and a pointer to one value offered by that anchor.
The anchor column is 1 or true exactly on nodes with a nonempty supported
value set. Anchors are indexed in observation node order. The consumer orders
each anchor's candidate rows, and the value ordinal is the row index in
that order. The native candidate builder supplies the selected anchor's
rows and support bits.

```text
P(anchor)         = softmax(anchor logits over the anchor nodes)
P(value | anchor) = softmax(value logits over the selected anchor's rows,
                           masked to its supported values)
```

Each anchor row is supported. A masked value's logit is exactly negative
infinity and its probability exactly zero. Every supported logit is finite.
An empty anchor set yields no action. The core obtains candidates only for
the anchor it scores. The consumer owns refusal or any other outcome after
an action is applied.

The log-probability of an action is the anchor log-probability plus the
value log-probability conditional on the taken anchor. The PPO distribution's
`entropy` is the anchor entropy plus the value entropy at that anchor.
Its `kl` is the anchor KL plus the value KL at that anchor. Each term
reduces over the full support of its factor. The latter two quantities
use the taken prefix without summing over the untaken anchors.

## Module Interface

The actor's two pure scoring exports have these signatures.

```text
anchor_logits(input: Dict[str, Tensor]) -> Tensor
value_logits(input: Dict[str, Tensor], anchor: int,
             candidates: Dict[str, Tensor]) -> Tensor
```

The selected schema supplies each dictionary's exact actor-visible tensors.
`anchor_logits` returns one float32 score per anchor. `value_logits` returns one float32 score per
candidate row, including the negative-infinity entries required by the mask.

## Inference

The consumer runs the exported actor in its own process through libtorch
using `ScriptedPolicy`. The native scorer takes the CPU observation
columns at their declared widths, calls `anchor_logits` in inference
mode, samples the anchor, and projects only that anchor's native candidate
set for `value_logits`. Both exports must return a one-dimensional CPU
float32 tensor of the exact factor length.

The scorer validates all logits and samples in decoding order through
`CategoricalFactor`. Each factor uses Gumbel-max, selecting the largest
`logit - log(-log(u))` over supported rows. Each `u` is a float64 uniform
draw strictly inside `(0, 1)` from the restart's CPU generator. Masked rows
consume no draws. A nonfinite supported score or a masked score other than
negative infinity is a typed scoring failure. Native runtime exceptions
also cross the boundary as typed failures.

The scorer computes a checked worker reservation from the graph shape, the
maximum candidate-set shape, and the adopted layer dimensions. The shared
reservation includes the archive, tensor storage, and model metadata.

Thread count, instruction-set dispatch, and the runtime's random source
can change scores and samples. The consumer's recorded decisions establish
reproducibility under the
[Inference Boundary](spec-ml-boundary.md#inference-boundary).
The scores only choose actions. The consumer owns exact objectives,
incumbent selection, legality, and any replay rules.

## Payload And Adoption

The payload is an actor-only TorchScript archive produced by
`torch.jit.save` with the consumer's `loom_contract` extra file. Each
contract registers the load-records and architecture digests computed by
the native digest implementation from the trusted reference export.
Changes to the reference source path or pinned toolchain can change code
records and require a new architecture pin. Each contract freezes these
digests under its versioning rule.

### Architecture Digest

The **architecture digest** is the SHA-256 of three parts, each as a
big-endian `uint64` length followed by its bytes:

1. the exported archive's TorchScript code records, the `code/` entries
   excluding debug records, in archive-path order, each length-prefixed the
   same way;
2. the scripted module's attribute tree, encoded below;
3. the code's tensor constants, in the archive's constants-table order, each
   encoded as a tensor value below.

The attribute tree is encoded depth-first. A module is its attribute count
followed by its attributes, submodules included, sorted by UTF-8 name bytes.
Each attribute includes its length-prefixed UTF-8 name, a one-byte type
tag, and the corresponding value from this table.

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

An attribute of any other type fails `adopt`. Tensor constants use the
same dtype, shape, and byte digest as other tensors. Lengths and counts
are big-endian `uint64`. Layer widths, head counts, and other sizes are
attributes and tensor shapes, so the digest pins them. Parameter values
are free. Scoring cost is a function of observation size for a fixed
architecture.

### Load Records And Adoption

`adopt` checks the ZIP layout and its read bounds for stored and expanded
data before opening the archive. It accepts only the layout `torch.jit.save`
writes: one end record at the end of the archive, no archive or entry
comments, no central-directory extra fields, and a central directory
followed either by nothing or by exactly the zip64 end record and locator
that name it. Without that trailer, a zip64 locator signature in the 20
bytes before the end record is refused, because the reader would take its
directory from the zip64 record instead. The directory checked for bounds
is therefore the one the reader uses. `adopt` then compares the
consumer's `loom_contract` bytes and verifies the load-records digest by
reading ZIP records without running the JIT.
That digest begins with the same framed code part as the architecture
digest. It appends records in archive-path order, each with its
length-prefixed path. Code record paths bind the already hashed code to
the loader's lookups. For tensor-storage records the path is followed by
the length, and for other records it is followed by the length and bytes.
The contract file, serialization identifier, and debug records are omitted
from this digest. TorchScript module state and constants metadata are
included, so a changed pickle cannot introduce different deserialization
behavior. Parameter values remain free within the pinned storage layout.
A load-records mismatch reports `LoadRecordsMismatch` before loading.
A digest mismatch in the loaded module reports `ArchitectureMismatch`.

After the passive checks, `adopt` loads the pinned actor through libtorch
with debug loading disabled. Acceptance requires a successful load, a
matching architecture digest, dense and contiguous tensors, the exact
registered interface signatures, finite parameters, and a logit scale
within its range.

The architecture comparison rejects additional exported code and attributes,
including training-only heads. After the digest matches, adoption reads the
actor's effective scale from its scripted `score_scale` method. An accepted
archive yields an opaque CPU scorer and the original archive bytes.

Every build registers each consumer contract. In a build without
libtorch, `adopt` reports `Unsupported`.
The native runtime uses the pinned CPU libtorch distribution. The Python
extension uses the matching PyTorch wheel runtime. The runtime translates
libtorch exceptions into typed failures at its boundary.
The Python interface check uses the same adoption path. On Linux, the
extension exports its Python initialization symbol and exactly the type-ID
data it defines and shares with the pinned MLIR library. Its link derives
that list from the type IDs the linked extension defines, so the version
script never names an undefined symbol.

The consumer's `encode` returns the adopted archive bytes unchanged.
The bundle's exact contract reference and exported bytes determine its
identity under [Model Parameters and Training](spec-dse-feedback.md#model-parameters-and-training).
The consumer contract supplies its maximum payload size and exact
`loom_contract` marker.

## Bundle Export

The consumer authenticates a checkpoint and uses its verified learner
weights. Its training contract defines how to select and restore the
Validation parity panel, as well as export provenance and ranking.

The generator and exporter pass the actor and exact contract marker to
`script_actor`. Both use the returned archive bytes. The digest
generator computes the registered digests from those bytes.

Each call scripts and saves an evaluation-mode copy in a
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

The exporter adopts the archive through the native libtorch entry point
exposed by `loomml._core`. It scores every panel state's anchors and the
complete candidate set at the panel's selected anchor. The learner uses
the batched training forward with the same native candidates. The adopted
module scores each state individually. The comparison requires equal
shapes, identical masks, and finite supported scores on both sides. For
each supported adopted score `s`, the absolute difference from the
training score must be at most `1e-3 * (1 + |s|)`. Export refuses a failed
comparison or insufficient panel coverage. After parity passes, the
exporter publishes the payload through the Blob Store and authors the
`ModelParameterBundle` root through the ordinary owner.

## Shared Training Architecture

Training uses PPO on the pinned Ray fork's RLlib new API stack, with one
Tune trial per run. RLlib owns sampling, advantage estimation, PPO loss,
KL adaptation, scheduling, clipping, minibatching, checkpointing, and
metric aggregation. The core provides these extensions.

| Extension | RLlib extension point | Responsibility |
|---|---|---|
| Environment | registered env creator | consumer's native environment |
| Sampling | CPU EnvRunner, connectors, and LearnerGroup | owned observations and whole trajectories |
| Policy | Torch `RLModule` | graph actor, critic, and outcome heads |
| Distribution | Torch action distribution | masked anchored pointer distribution |
| Learner | subclass of the PPO Torch learner | outcome losses, gradient channels, parameter groups, KL floor, and learner memory budget |
| Curriculum | callbacks and episode reservation service | root distribution installation and the advancement gate |
| Diagnostics | callbacks and metrics logger | common measurements and consumer breakdowns |

Consumers supply their root sources, curriculum cells and advancement
criteria, outcome channel table, and diagnostic breakdowns. Training uses
sampled online episodes. Demonstrations, teacher trajectories, and witness
supervision are excluded.

### PPO Settings

The core supplies these defaults. The consumer pins its effective recipe
and discount. Required settings are enforced before sampling or training.

| RLlib setting | Core default |
|---|---|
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
| `batch_mode` | `complete_episodes`, required |
| `rollout_fragment_length` | 64, the minimum steps per env-runner sample |
| `sample_timeout_s` | none, required |
| `continuous_sampling` (fork) | true |
| `train_batch_size_per_learner` | 8192 |
| `minibatch_size` | 4096 |
| `sampling_forward` (extension) | `RUNNER` |

The learner applies the KL floor after RLlib's update. It uses RLlib's
learning-rate schedule and refuses PyTorch scheduler overrides. Learners
accept sampled episodes through the learner group's `update`. The group
checks and admits episodes before calling a learner's internal update.

### Training-Only Heads

The scalar critic and outcome heads have independent parameters. They use
the typed pool of the final normalized nodes, the first
`encoder.pool_width` columns of the raw encoder context. Each head applies
its own affine LayerNorm to the detached pool, projects it to encoder width,
and adds a bias-free projection of its declared raw state inputs before
GELU and readout. The state projection starts at zero.

The scalar critic owns the value trunk and scalar readout. Its detached
input keeps critic gradients out of the encoder. Acting records its value
of each observation at the runner or learner that scores the action.
Those recorded values feed GAE. Acting and `compute_values` read the
same critic inputs. `Columns.EMBEDDINGS` carries the raw pool when PPO
supplies it to `compute_values`, with row-aligned state inputs.

An outcome channel declaration specifies the target source, scope, presence
rule, head inputs, readouts, loss, initialization prior, priority, and
gradient budget. An episode-scoped target is copied to its real
transitions. A step-scoped target belongs to the transition whose action
produced the reported outcome. Outcome readouts start with zero weights
and biases set by their declared priors. The learner reduces each loss over
valid transitions with its target. RLlib's mask excludes artificial GAE
and minibatch padding rows. A minibatch with no targets for a head across
the learners leaves that head's weights and optimizer state untouched.

Runner modules construct the actor and scalar critic. Their critic
initialization uses an isolated random stream, and synchronization replaces
the critic weights before sampling. The actor alone enters the exported
archive.

### Gradient Channels

The actor, encoder, and scalar critic train through RLlib's PPO loss, the
**main channel**. An outcome head's parameters train only on its own loss.
The outcome heads share a detached, differentiable leaf of the pool. The
training forward also exposes the original differentiable pool. The
learner propagates each head's gradient on that leaf into the node encoder
as a separate **outcome channel**. This path bypasses the actor's global
projection and context LayerNorm.

For distributed PPO, the learners reduce each outcome gradient across
ranks before projection. They normalize each loss by the global count of
valid transitions with a target for that head. PPO row weighting wraps
RLlib's PPO loss independently. RLlib clips the main channel before the
learner adds the projected and capped encoder contributions. The head
parameters receive their own loss gradients independently of PPO clipping,
projection, and capping.

On every encoder tensor, in the declared priority order, the learner
projects a channel's raw gradient `g` toward the nearest gradient with
nonnegative inner product with the clipped main gradient and with each
higher channel's final gradient.

```text
R          = rows: clipped main gradient, then each higher channel's final
             gradient, on this tensor
project(g) = g + R^T l,  l = argmin over l >= 0 of |g + R^T l|
```

The solver uses nonnegative least squares after a double-precision QR
reduction of `R^T`. It drops zero references, checks each independent
active set for primal feasibility and nonnegative multipliers, and
chooses the smallest residual in a fixed order. Its numerical result is
optimal within `_PROJECTION_TOLERANCE`. Norm comparisons use scaled
operands at extreme magnitudes. The learner caps the projected channel
at its budget as a fraction of the clipped main gradient, per tensor and
globally over the encoder. It certifies feasibility after rounding to
the stored gradient dtype, using individual product exponents and a bound
on rounding and omitted terms. A tensor contributes zero if any dot
product is negative or its sign cannot be certified as nonnegative.

The outcome heads' parameters and the value head's compatibility terms
(the anchor and context queries, key, and `PairResidual`) use optimizer
parameter groups at ten times the scheduled learning rate. Every other
parameter uses the scheduled rate. The learner applies these multipliers
when RLlib sets the initial rate and when the schedule advances.

### Initialization

Typed global-exchange update projections and the `PairResidual` output
layer start at zero. Exchange gates start at one. The value head's
anchor query weights and bias, the value context query weights, and the
value MLP readout weights and bias start at zero. Supported values thus
start with exactly zero logits and equal probabilities. The raw actor
scale starts at zero, giving the midpoint of `[1, 8]`. Training-only
head state projections and outcome prior readouts initialize as defined
under [Training-Only Heads](#training-only-heads). Every other tensor
uses the framework's default initialization under the run seed.

### Learner Memory

The learner uses the fork's gradient accumulation to compute a
minibatch in micro-batches when its rows exceed the device budget. The
learner batch stays in host memory. Only the rows of one pass are on the
device.

`LEARNER_MEMORY` supplies the learner's device memory budget. It holds
a measured linear model of the peak device bytes that one row adds to a
pass, per graph node, per graph arc, and per candidate row of the row's
selected anchor, masked rows included, the fraction of device memory a pass
plans to use, and the fraction the learner's CUDA allocator may reserve.
Beyond that limit the allocator releases its cached segments before it
reserves more, which keeps fragmentation from growing the reserve across
passes. A pass is one micro-batch's forward pass, outcome-channel
vector-Jacobian products, and PPO backward pass. GAE needs no pass: it reads
the critic values that the env runners recorded.

What the learner holds is its allocated device memory plus the bytes of
its parameter state that do not exist yet: each trainable parameter's
gradient and Adam moments. The moments persist from their first step. A
gradient lives while a minibatch computes, and the learner releases every
gradient after the minibatch's optimizer step, before the next forward
pass. Distributed learners reduce gradients into one buffer whose views
become the parameters' gradients. Releasing gradients frees the buffer
even after the outcome projection replaces the encoder's gradients. Counting
this state before it exists, and as allocated once it does, keeps what the
learner holds from growing during the update. Before RLlib starts an
update, the learner admits every row of its episodes: a row whose modeled
bytes exceed the allocator's limit, less what the learner holds, is a
`LearnerMemoryError`, and the refused update leaves the learner unchanged,
including its weights sequence number and learning rates.
Each minibatch's partition then splits its admitted rows in order into
parts whose modeled bytes fit the planned fraction, less what the learner
holds. Small rows share a part. A row above the planned fraction runs
alone. A learner
without a CUDA device computes a minibatch at once. The core
refuses a minibatch size below one, which RLlib would read as one minibatch
of the whole batch. Passes, epoch padding, and host memory admission
all count rows per minibatch. For the same reason, an update of the learner
group or of one learner uses the configured minibatch size and
refuses any other.
Micro-batches compute real transitions. A rank that holds only padding
computes one masked row so that its distributed gradient reduction runs.
The masked row contributes no loss.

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
arcs it held. A runtime failure can follow optimizer steps of earlier
minibatches. The failure is terminal for the learner
group and fails the training run. A local learner whose update fails after
an optimizer step holds a partial update, which the iteration's weight
sync never sent to the env runners. Every later update of that learner
and every read of its state, including a checkpoint save, raises a
`PartialUpdateError`. Only a full verified checkpoint restore replaces the
partial update. A warm start on a partially updated learner is refused
before mutating state. The consumer can resume from its last verified
checkpoint. Each restored learner owns its optimizer state. The learner refuses
asynchronous updates and learner calls with a timeout or returning object
references, which the group does not supervise, and any call while a
learner is out of service. A learner that fails to start, in its
constructor or the process-group setup, ends the group with its original
error.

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
learner works in the driver over the whole batch.

The learner group shards each batch by whole episodes, balancing the
modeled training bytes of their rows, so peers reach each collective
at nearly the same time. The collective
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
value scores over a disjoint union. Sampling, GAE's value passes, export,
its parity check, and inference run eagerly. The learner refuses worker
compilation, any other compile target, a backend other than Inductor, and
any Inductor mode other than the default.

* Shapes are dynamic, since every micro-batch is a different union. A pass
  that would exceed Dynamo's recompile limit fails. Every learner module
  that one process builds reuses the same compiled graphs.
* A CPU learner's group reductions count each group's rows, an output whose
  shape depends on data, so a CPU learner that compiles splits its training
  forward into several graphs at those counts. No CUDA learner runs those
  graphs, and compiling them costs more than eager CPU training, so a CPU
  learner compiles only when its configuration asks for it.
* The compiled backward calls the backend's own embedding backward. On
  CUDA, a float32 backward without a padding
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
* A compiling learner disables AOTAutograd's donated buffers,
  enables Dynamo's recompile-limit failure, and disables Dynamo's error
  suppression while it sets up or runs a compiled forward and throughout each
  update. It applies the settings in the executing thread's context and
  restores the caller's values on exit. AOTAutograd chooses donation when it
  compiles and checks it during the retained outcome-channel backward calls.
  Dynamo checks its recompile limit before it calls the backend and surfaces
  backend refusals.
* Compilation changes no parameter, state-dict entry, or dtype.

### Sampling

Sampling is RLlib's. Env runners are CPU processes with accelerator devices
hidden, and learners own the accelerators. The runner masks CUDA
inside each Ray actor before module construction and uses the actor's
configured CPU thread settings. The recipe gives each runner, through
`runtime_env_per_env_runner`, glibc tunables that the process reads when
it starts: glibc then serves every allocation from its heap and never
trims that heap. Each policy forward reuses the previous step's pages, and a runner
keeps the working set of its largest forward resident. The runner memory reservation
below is measured for glibc with these tunables. A runner whose malloc comes
from another allocator, such as the jemalloc that Ray preloads into workers
under `RAY_LD_PRELOAD_ON_WORKERS=1`, raises `CorrectionRunnerAllocatorError`
at startup. A glibc runner that started without the tunables logs that
retention is inactive and holds less than its reservation. Construction and
recreation require exactly one environment per runner, so the pinned sampler's
complete-episode quota cannot discard a sibling trajectory. The runner
copies every member of each reset and transition observation before RLlib
stores it in an episode.

Each runner reserves Ray `memory` for the retained forward working set,
owned observations, and adopted corpus. The consumer supplies the corpus
footprint, bounds on the number of transitions per episode, and upper
bounds on observation shape and bytes and on candidate-set shape and bytes
over the reachable episode states, including terminal observations. These
bounds cover native observation members and every candidate column retained
by sampling. The reservation uses them for both the retained forward
working set and the stored trajectory.
`RUNNER_MEMORY` supplies measured coefficients for the forward working
set, observations, and retained problem and root state. A configured
reservation override is refused. Placement and every created, recreated,
or restored runner use the same derived reservation and the largest runner
fragment. With a transition quota `F`, and episode lengths between `m`
and `L` inclusive, a sample call can return at most
`(F - 1) + floor((F - 1) / m) + L + 1` observations.

A runner's rollout fragment is its default sampling quota. The same
validator enforces a positive integer before PPO's batch-size check and
during sealing, placement, construction, and any sample call that uses
its default. To meet a timestep quota, it calls the base runner for one
episode at a time. At construction, it fixes its observation bound from
the fragment Ray sized it with. It refuses an explicit quota outside the
nonnegative integers and any quota whose bound exceeds its reservation.
RLlib handles a refusal through its ordinary runner fault handling.

RLlib's sampler keeps each completed episode for `get_metrics()`; at the end
of every sample call the runner logs those episodes' metrics and releases
the metrics cache's references to them, and `get_metrics()` reports the same
metrics. The env-to-module cache holds one observation between calls. After
a call that completes an episode, it is the final observation of the call's
last episode: the cache's ragged graph arrays, the observation's
variable-length members, share that episode's arrays. Its fixed-length
members are batched copies. A call with
`num_timesteps=0` draws nothing and leaves the cache as it was. A call
with `num_episodes=0` resets the environment and caches the reset observation
without completing an episode. A call that samples resets the environment
before it steps and only then replaces the cache, so the cached observation
coexists only with that call's reset observation, which the reservation
covers: it counts at least L + 1 >= 2 observations.

The reservation covers the cached terminal observation, candidate columns,
and logits. If delta storage is used to lower the reservation, it must
also cover each completed episode's full base, the live episode's up to
`L + 1` full observations before encoding, delta arrays and encoding
scratch, and terminal arrays still held by the env-to-module cache.

Sampling owns the stored form of an episode's observations. When an episode
completes, the runner stores each later observation against the episode's
first. For a ragged column, compare the native bits of each complete row,
including every element of its trailing shape. If the leading lengths and
all row bits match, reuse the first observation's array. Otherwise store a
`ColumnDelta` with the later leading length, the ascending positions whose
row bits differ in the shared prefix or extend beyond the base, and the
complete replacement rows at those positions. The base and replacement rows
retain the captured dtype and trailing shape.

To materialize, allocate the later length with that dtype and trailing
shape, copy the shared prefix from the base, then copy the replacement bits
at their positions without casts or numeric conversion. This reproduces the
captured bytes exactly, including `binary32` bit patterns. Size accounting
uses the byte width of a complete row. Fixed-width state columns stay whole.
The runner also drops the episode's cache of its last added observation,
which shares no arrays with a stored delta and would otherwise carry a full
copy.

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
conversion pass through unchanged. Tensor conversion refuses a deferred
row outside a ragged batch. Row sizes for the memory plans and the
work-balanced shards come from the stored lengths without materializing a
row. The first observation's ragged arrays become read-only when the runner
encodes the episode, since its later rows read them.

An env runner refuses `episodes_to_numpy=False`, whose episodes it would not
encode. Where every learner builds its connector, the configuration refuses
a custom learner connector. The core trains exactly one module, the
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
and the driver zero CPUs under the default `RUNNER` forward. Acting and
the learner update
rarely contend for CPUs: learners and the driver mostly wait while runners
sample, and runners mostly wait for each update. A sample call that outlasts
the sample timeout keeps acting during the update and the steps after it,
and so can overlap them. The driver's and each learner's bundle instead hold
a small share of Ray's head-node resource, so the Tune trainable and the
learners run on the head node, where Tune starts and the accelerators are;
the share also keeps a learner bundle without devices from being empty,
which Ray refuses. Configuration validation checks the effective
driver and learner bundles: each holds the head-node share, the driver's
holds no CPUs, and each learner's holds the acting CPUs of the sampling
forward. Under `RUNNER` a learner acts for no runner and holds no CPUs.
Under `LEARNER` it holds the positive `num_cpus_per_learner` that the native
candidate queries of its concurrent acting requests run on, as defined below. A
learner or driver process with no CPU bundle still runs one intra-op thread.
Each runner's bundle requests `num_cpus_per_env_runner` CPUs, which Ray also
sets as the runner's thread count. Ray owns placement: the operator sizes
`num_env_runners` to the declared CPUs, and a run whose runners do not fit
waits in placement until its time budget ends. The configured runner count
fixes the logical slots of the run, see below.

When acting, the RLModule scores anchors, samples one, obtains that
anchor's candidate set from the consumer's native candidate builder on the
observation copy, and samples its value under the
[Module Interface](#module-interface). The copy carries all consumer-declared
inputs required to recover the exact ordered values and support from that
observation alone, including when the forward runs on a remote learner.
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
  on the runner's CPU. The canonical CPU path is the reference for export parity and evaluation.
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
worker index `i` is served by learner `(i - 1) mod N_learner`, where
`N_learner` is the learner count. The algorithm binds every runner after it
builds the learner group and rebinds each runner during restore. Each
runner acknowledges its binding with its id. A runner that fails or does not acknowledge within the restore timeout
is taken out of service, is not reported as restored, and is pinged and
bound again by a later restore. The driver's calls run on a runner in
order, so a late acknowledgement lands before that ping. A runner without a
binding refuses to act with `SamplingForwardError`, which takes it out of
service the same way.

A learner serves acting requests in their own Ray concurrency group, with
one slot per runner routed to it, `ceil(R / N_learner)` for `R` runners. Each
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
group call: the thread that holds the learner's state raises `LearnerStateReentryError` if it enters
again.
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
learner memory budget. `LEARNER` requires remote learners. The config
accepts only a `SamplingForward` for `sampling_forward`. Its setter checks
it, and so does the sampling source check that validation and every
learner group and learner construction pass through, which covers a value
from a dict or saved state.

### Learner Group And Sampling Integrity

The consumer seals the sampling source before learners allocate devices.
A seal binds the exact corpus, environment fingerprint, curriculum, and
persisted-start receipts required by that consumer. Every runner verifies
and adopts its own starts. The algorithm synchronizes actor and critic
weights before sampling after startup, each update, restore, warm start,
and runner recreation.

Each sample call collects only episodes it starts. A healthy runner's
recorded values come from the weights that the next update starts from.
RLlib's startup synchronization runs only while env runner states merge or
broadcast. Each synchronization is an asynchronous `set_state` request per
runner, which RLlib issues after collecting the runner's finished requests
and drops at the runner's in-flight request limit. The core raises
`CorrectionWeightSyncError` if the configuration disables both state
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
and the end of each sample call a runner hashes its module's state. When both digests agree,
the runner stamps every episode the call collects with that digest under
the episode's acting-weights custom data. Otherwise an install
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
reads it once and keeps only the episodes stamped with it. The learner
group alone counts the discarded episodes as stale. An episode therefore
trains against the weights that produced its recorded critic values, whatever changed the learners'
weights since: an update, a checkpoint restore or warm start, RLlib's
`set_weights`, `restore_from_path`, or `load_module_state`, a module
change, or a failed install that left part of a state behind. A restarted
runner's episodes are dropped, and the update's weight sync repairs the
runner. Fewer current episodes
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
number and a warm start keeps the learner's. Both install the weights
with that number on every runner and wait for it, so that RLlib's later
syncs, which install a state only above a runner's number, reach the
runners.

The training step counts a shortage as a skipped update, restores the
sampling runners, and samples again up to `SAMPLE_SHORTAGE_RETRIES`
times. A shortage after the last retry fails with `EpisodeShortageError`.
The consumer can resume from its last verified checkpoint. Restoration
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
RLlib still counts it healthy. The blocking install repairs that runner
before its next sample call. A runner that does not acknowledge the
install in time may still be installing, and a sample call would queue
behind it. The training step marks it out of service until the next retry
probes it or RLlib restores it before a later step. If too few runners
remain, the resample is short. The first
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
episodes that count, and the algorithm answers with the learners' digest
from the group's `weights_digest`: an episode is current when its stamp
equals it. The sampler's row quota counts only rows of current episodes, while the sampling
metrics of every returned call count once, as above. A runner whose call
returns a stale episode receives no further calls in that attempt. The
sampler keeps issuing to the other runners and counting current rows. When the quota is met or no runner is left to issue to, and every
call in flight has returned or failed, it hands every returned episode,
stale ones included, to the learner group, as RLlib's synchronous sampler
returns when no runner is healthy. The group drops and counts the stale
episodes, and its shortage rule decides, so an update may train on fewer
rows than the quota, as a synchronous attempt does after dropping stale
episodes. A shortage, an empty batch included, takes the same skip,
restoration, and resample path under the same `SAMPLE_SHORTAGE_RETRIES`.
No call is in flight across a restoration's weight install.

The learner group receives whole completed episodes, including any episode
whose environment ended by truncation. A runner shutdown, actor crash,
or environment internal failure discards the episode in progress.
A true termination contributes no final-state bootstrap. For a truncation
or an RLlib fragment boundary, the critic supplies the value of the
last observation for GAE. The learner connector computes GAE with the
recorded critic values and RLlib's terminal flags. Before advantage
normalization, it excludes all artificial rows. Before batching it
attaches the consumer's outcome targets. After GAE the learners pad
epochs to equal minibatch counts across ranks. Each real transition
contributes once per epoch. PPO losses weight rank-local rows by their
valid counts. Trained-transition counters exclude artificial rows.

The driver waits for every sample call. A finite `sample_timeout_s`
raises `CorrectionSampleTimeoutError` in validation and on resume.

Sampling is continuous. Each healthy env runner keeps one sample call in
flight. When a call returns, the driver adds its episodes to the batch and
issues that runner's next call at once, until the batch holds the
iteration's transition quota. The driver then waits for every call still in
flight and keeps all of their episodes. The batch is ordered by each
runner's call ordinal, then by slot. The recipe selects continuous sampling
with the fork's `continuous_sampling` option of RLlib's synchronous
sampler, which requires `sample_timeout_s` to be none and
`max_requests_in_flight_per_env_runner` to be at least 1. The recipe
records `continuous_sampling`. Resuming a checkpoint or Tune trial whose
saved config lacks it, because it was saved before the recipe recorded the
sampling mode, is refused. A resume whose
effective config lacks the mode or selects the other one is refused before
any state is restored, so a run keeps the mode it sampled with. Config
validation accepts only a bool `continuous_sampling`. A tracked run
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
which may be fewer rows than the quota or none. The learner group's
shortage rule applies to that batch. It refuses fewer episodes than
learners before any learner starts, so an update may train on fewer rows than the quota, and PPO
returns without an update when no runner returns an episode. The quota
counts only rows of episodes acted with the learners' current weights, and
a runner that returns a stale episode receives no further call in that
attempt. The learner group and training step own shortage detection and
retries. Because every call has returned or failed before the sampler
returns, no call is in flight while the training step installs weights.

### Curriculum Gates And Cursors

A consumer installs its sealed root distribution into each training
environment. Before reset, the environment reserves its episode ID and the
active curriculum stage from a checkpointable service. The native root
draw is keyed by the run seed, logical runner slot, vector slot, and
local episode index. Logical slots stay fixed for a run. A replacement
runner uses the next unreserved index of its slot.

Runners report terminal outcomes before returning samples. A terminal
report resolves the reservation even if the sampling reply is late. A
slot's next reservation discards any preceding unfinished episode in
that slot. The controller processes resolved reservations by local
episode index, logical runner index, then vector index. It waits at the
first unfinished or unreserved ID and skips discarded reservations. It
updates the window and tests the consumer's gate after each eligible
completion in that prefix. Advancement clears the window and takes
effect on subsequent reservations. The reservation stage labels the
episode even if the gate advances during its execution. Sampling timing
can change which stage a reservation receives.

A checkpoint captures the cursor service's run seed and next indices,
the current stage and gate window, and completed outcomes waiting for an
earlier ID. It saves these from the same snapshot. Resume checks the
seal and logical slots, then discards unfinished reservations at the
saved indices. The learner group checks reservation-service availability
before dispatching an update. An unavailable service raises
`CorrectionCursorServiceError`.

### Checkpoint Provenance

The checkpoint is an RLlib Algorithm checkpoint. RLlib carries module
parameters, optimizer state, learner state including the KL coefficient
and learning-rate position, connector state, and metrics state. The
consumer declares components for the sampling seal, curriculum state, and
episode cursors.

The checkpoint identity is the SHA-256 of its canonical JSON manifest.
The manifest records the sampling seal, corpus digest, learner tensor
digest, verified parent identity, and a SHA-256 index of the payload
files by relative path. The learner digest covers every named tensor's
original dtype, shape, and logical bytes in name order. Serialization
preserves those dtypes.

The provenance manifest is published to a provisioned BlobStore outside
the checkpoint directory. The run, resume, and claim drivers obtain
that trusted location independently of the checkpoint. The first cold
save has no parent. Later saves link to the last verified save or restore.
A warm start makes its source the next save's parent.

Full restore, selective restore, Tune resume, and warm start authenticate
the parent Algorithm checkpoint before loading state. Preflight verifies
the manifest and every ancestry link in the trusted BlobStore, compares
the seal, and checks the exact payload index. Missing, unlisted, or changed
files cause refusal before any payload is deserialized. State loads from a
private verified snapshot. A malformed snapshot or missing learner
subtree is refused. A full resume also requires optimizer and PPO control
state and verifies the current sampling source and logical slot count.

Each learner verifies saved optimizer names and module ownership for a
full restore, then checks optimizer registrations and lossless optimizer
state digests after loading. All learners must acknowledge the restore
and report the expected live tensor digest before the algorithm installs
provenance. Full resume restores curriculum, cursors, and optimizer state.
Warm start installs verified learner weights and keeps the target
optimizer, curriculum, and cursor state. Both synchronize every runner
before sampling. A learner or runner synchronization failure stops the
algorithm until a successful full restore. A standalone lineage
component cannot be restored.

### Run Record And Tracking

Each run writes one non-Artifact canonical JSON `TrainingRunRecord`.
It records the run name, experiment-tracker project, environment
fingerprint, corpus manifest digests, effective recipe, run seed, Loom
revision, pinned dependency revisions, placement and resources,
checkpoint lineage, and exported bundle roots. The bundle identity
excludes run provenance.

The run specifies a finite positive `TuneConfig.time_budget_s` and a
nonempty `RunConfig.stop` dictionary of metric thresholds. An invalid
criterion, including a callable, `Stopper`, or missing criterion, raises
`TrainingRunStopCriterionError`. Tune owns the stop decision.
Any threshold met by the flattened result is sufficient. A missing or
`None` metric leaves its own threshold unmet. The first callback captures
the iteration of a criterion stop before other callbacks can rewrite the
result. Tune saves that iteration with the trial status and last result.
A new or failed attempt clears its stop iteration. Restore clears the
iteration for trials saved without a terminated state before applying
resume flags or the budget. Restore of a tracked run requires the capture
callback first and exactly one run record callback. A run is tracked if its
saved callbacks include the run record callback or its trial carries the
stop capture attribute.

The collective timeout bounds a learner's wait for a peer inside a
collective. A stall with neither a failure nor a waiting collective is
bounded by Tune's time budget. Tune checks it after each controller step's
driver work, so a blocking callback delays this check. On expiry Tune
requests stops and synchronizes its experiment state and result files to
storage. The final actor cleanup waits at most 10 seconds and force-kills
trial actors that did not stop. Without a trial completion callback, the
tracker's experiment end can spend its timeout waiting for its logging
actor and history confirmation can spend another timeout. Restore keeps
the budget remaining in the saved experiment state.

A terminated trial without a captured criterion stop raises
`TrainingRunBudgetStopError` and receives no receipt. If Tune captured a
criterion stop before the budget expired, the trial qualifies when its
history and checkpoint meet the receipt requirements. A disagreement
between the captured stop, tracker state, or run record raises
`TrainingRunRecordError`.

A pending record has a null tracker receipt. Each checkpoint entry records
the complete newest-first chain, save iteration, and path. Append extends
the surviving chain by one identity. A warm-start run's initial entry
also records that source's ancestry. Rollback trims the record to the
verified restored checkpoint. A failed append fails the run.

The run logs each iteration to its configured W&B project. Each trial
attempt has its own run ID. On retry or resume, expectations are
truncated through the restored iteration. Tune saves the active W&B
run ID in callback state. After delivery, verification bypasses the
history cache and checks that each surviving iteration has exactly one
matching row, including exact objective text. Missing history or a
delivery mismatch fails the run even if the tracker marks it finished.
The completed record has a verified receipt naming the entity, project,
each surviving history range by run ID and inclusive iteration bounds,
and a digest of the ordered iteration receipts. The receipt requires
that history end at the stopping iteration and that the record includes
the latest checkpoint Tune saved by then. The completed record is
published atomically. Readers require its receipt.

A consumer attaches exported bundle roots to that record after export.
The bundle owner verifies each reference through ordinary root import.

### Diagnostics

Every iteration reports exposure by completed episode, sampled transitions
counted once per episode, and trained transitions counted once per epoch.
Padding rows contribute to none of these counts. The consumer supplies
the episode and transition labels used for breakdowns and any exact
objective vectors. Exact codes that cannot round-trip through binary64
are carried as canonical JSON text.

* KL compares the recorded behavior distribution with the current policy
  at the taken prefix. Clip fraction counts PPO rows outside its clip
  interval. Both use real-transition means.
* Anchor and taken-prefix value entropy use the current policy. Each
  factor's top-two margin is the difference of its two largest supported
  scores. The mean excludes transitions with fewer than two supported
  values and reports the eligible count.
* The critic reports squared error against the RLlib target. Outcome
  readouts report their declared prediction losses, counts of valid
  targets, and explained variance. Explained variance is one minus
  residual variance divided by target variance. A zero target variance
  leaves it undefined. Readouts without targets omit error and explained
  variance.
* Each outcome channel reports its mean raw, projected, and capped
  encoder norm, the count of tensor projections changed, and the mean
  cosine with the clipped PPO encoder gradient where both are nonzero.
  Each optimizer update contributes once after cross-rank reduction.
* Each iteration reports collection and learner time, largest worker RSS
  at completed call boundaries, and, for GPU learners, peak allocated
  bytes for a learner update.

## Validation Anchors

Retained evidence must cover:

* exact single-graph and batched logit parity on the canonical CPU path;
* adoption refusal for invalid archive structure, foreign contract,
  incompatible interface, or invalid parameters, and export refusal on
  parity failure;
* truncated-fragment GAE bootstrap, masked advantage normalization,
  checkpoint save and restore, bounded observation memory, and
  per-head explained variance in a short PPO run;
* lossless learner-buffer checkpointing and refusal before deserialization
  of missing, unlisted, or altered checkpoint payloads;
* nonnegative inner products after projection and capping, even with
  nearly parallel reference gradients;
* reuse of the compiled training forward across learner modules in one
  process, rejection of incompatible compiler settings and raw or
  decomposed embedding backward operations, and isolation from other
  backends' cached training graphs
* preservation of real transition counts and exact objective codes through
  Tune delivery and W&B history readback, with receipt refusal on missing
  or unreachable history.
