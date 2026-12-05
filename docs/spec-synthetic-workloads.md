# Synthetic Workloads

This document owns Loom's synthetic workload generator: the archetype
catalog, how archetypes compose into one workload, the source each workload
becomes, its identity and signatures, the rules that admit or reject it, and
the manifest that records a generation run.

Synthetic workloads supplement the repository's real workloads,
[LoomBench](spec-loombench.md) and the
[Real Application Portfolio](spec-application-portfolio.md). They cover
structure, size, and difficulty that real workloads leave sparse, under
explicit control. Their first consumer is
[Correction Policy Training](spec-ml-correction-training.md), which owns how
workloads are sampled, split, and paired with Fabrics. Any other consumer
uses the same generator and manifests.

This document does not own:

* sampling distributions over archetypes, parameters, or sizes, or Fabric
  pairing, which each consumer owns;
* compilation, which the ordinary frontend owns from
  [Source Integration](spec-compiler-part-1-source.md) onward; or
* Fabric generation, which the `fabric_template` generator owns.

## Boundary

A synthetic workload is ordinary source. The generator emits C programs that
satisfy the LoomBench [Case Contract](spec-loombench.md#case-contract): all
sources, a deterministic entry point and input, and an expected-output
oracle. Each program is compiled only through the ordinary frontend. The
generator never authors LLVM IR, SCF, or Dataflow IR, and never edits a
compiled artifact.

Generated sources, oracles, and manifests are non-Artifact files. A workload
enters the semantic stack only as the Canonical Dataflow Program that
ordinary compilation produces from its source. Synthetic workloads are never
LoomBench members and never appear in `test/app/manifest.json`.

## Archetype Catalog

`SyntheticArchetype` is a closed enum. Each archetype is a structural motif
with a parameter domain, a source pattern, and a **shape witness**: the
structural property its compiled Dataflow graph must show. Parameter domains
are the legal ranges; consumers choose values within them.

### Compute Structure

| Archetype | Motif | Parameters | Shape witness |
|---|---|---|---|
| `SerialChain` | `c1 -> c2 -> ... -> ck`, a fresh operation per link | depth `k` in 2-256 | a path of `k` dependent operations |
| `SimdBand` | `W` independent lanes of one operation | lanes `W` in 2-256 | `W` same-operation Dataflow operations with no edge between them |
| `ReductionTree` | a balanced tree over `W` lanes | `W` in 2-64; kind `Sum, Max, Min, ArgMax` | a reduction of fan-in `W` |
| `Accumulate` | a multiply-accumulate into a loop-carried accumulator | lanes in 1-64; trip count in 4-1024 | a retained initialized feedback edge into an accumulator |
| `Broadcast` | one value feeding `F` consumers | fan-out `F` in 2-256 | one value with `F` consumers |
| `Reconvergent` | a split that rejoins over paths of unequal depth | depths `d1 < d2` in 1-128 | a join whose operand paths differ in depth by `d2 - d1` |
| `IrregularFanIn` | operations with highly uneven fan-in | fan-in profile: a list of 2-64 fan-ins, each 1-32, whose maximum is 2-32 and exceeds its minimum | an in-degree spread, over the motif's operations, of at least the profile's maximum minus its minimum |
| `StencilWindow` | a sliding window over 1-3 dimensions | dimensions 1-3; radius 1-5; boundary `None, Clamp, Predicated` | overlapping reads feeding one operation per window |
| `LoopCarried` | a recurrence, including scans | distance 1-8; body depth 1-64 | a retained chain of `d` unit-distance carries for distance `d` |
| `Butterfly` | log-stage butterflies with a twiddle recurrence | points 4-64, a power of two | `log2(points)` butterfly stages |
| `Systolic` | a 2D grid of multiply-accumulates, as in a matmul tile | rows and columns 2-32 | a grid of accumulators with row and column reuse |
| `SortNetwork` | compare-exchange stages | width 4-32, a power of two; network `Bitonic, OddEven` | compare-select pairs per stage |
| `RandomDag` | a random DAG with a controlled operation mix | logical nodes 4-128; edge density 1-1000 per mille of the possible forward edges | none beyond admission |

Sort networks compare complete elements. Integer modular comparisons use
unsigned order. Integer arithmetic and compare-and-select use signed order
for integer elements, and fixed-point values use signed order. Floating-point
networks compare numeric values. The finalized witness still requires
compare-select pairs for each stage.

For `RandomDag` with `V` logical nodes, there are `Emax = V * (V - 1) / 2`
possible forward edges. At integer density `d` per mille, the generator
selects the nearest whole number of edges, with half-edge ties rounded up.
The count is `floor((Emax * d + 500) / 1000)`, evaluated with exact integer
arithmetic. Each realized attempt records the achieved count as `dag_edges`
in its per-instance emission metadata.

Each logical node evaluates one family operation. Every selected forward
edge supplies a predecessor value to its destination. A node with multiple
predecessors uses additional primitive reductions in increasing predecessor
order before evaluating its family operation. A node without a predecessor
takes a seeded input. The logical node count permits all forward edges,
including all 8128 at 128 nodes and density 1000. The reductions contribute
to compiled size when they survive lowering.

### Control

| Archetype | Motif | Parameters | Shape witness |
|---|---|---|---|
| `Predicated` | conditional computation in a loop body | branch count 1-32; form `Select, IfElse` | a select or mux on the computed path |
| `DataDependentLoop` | a loop whose trip count or exit depends on data | form `While, EarlyExit, VariableBound`; lanes | a loop without a static trip count |
| `BitSerial` | a short fixed inner loop with per-bit predication | bits 8-32; lanes | an inner loop over bits with a select |

### Memory Access

| Archetype | Motif | Parameters | Shape witness |
|---|---|---|---|
| `Strided` | strided or array-of-structures access, including transpose | stride 2-8; lanes | a non-unit-stride access stream |
| `Gather` | indirect loads `a[idx[i]]` | index pattern `Permutation, Random, Csr`; lanes | a load whose address depends on a loaded value |
| `ScatterUpdate` | read-modify-write through an index, as in histograms | bins 4-256; exact conflict rate 0-1000 per mille, subject to joint feasibility below; lanes | a store whose address depends on a loaded value, after a load of the same address |
| `Compaction` | writes at a data-dependent output index | keep rate 1-999 per mille of elements kept; lanes | a store index carried by a predicated increment |
| `TableLookup` | reads from a constant table | table size 16-256; lanes | a load from a constant array indexed by a computed value |
| `MemoryCarried` | in-place read-after-write across iterations, including backward sweeps and DP lookback | distance 1-8; direction `Forward, Backward`; lanes | a memory dependence between iterations |
| `Worklist` | an explicit queue or stack | form `Queue, Stack`; capacity 4-64; lanes | a data-dependent loop over a pointer-indexed buffer |

**Lanes.** The loop motifs of the Control and Memory Access tables, except
`Predicated`, take `lanes` in 1-32, the number of independent copies of the
motif's per-element work. Lanes are their compiled-size dimension; their other
parameters change what the motif computes, not how much. `lanes` 1 is the
motif alone. Lane `l` owns payload region `l` of every buffer of its leaf:
elements `[l R, (l + 1) R)`, where `R` is one input buffer's length, so the
leaf's buffers hold `lanes R` elements. A lane reads, indexes and writes only
its own region, with its own state variables, so no two lanes share a load or
a store. Each region receives the leaf's input: the leaf's own initialized
data, or a copy of the upstream channel when the leaf consumes one, and
every region's index buffer is initialized with the motif's own index
structure. Lanes share only the control the motif requires:

* `DataDependentLoop`, `BitSerial`, `Strided`, `Gather`, `ScatterUpdate`,
  `Compaction`, `TableLookup` and `MemoryCarried` lanes share the motif's
  loop. A `DataDependentLoop` exit follows the first lane's state or control,
  a `Csr` `Gather` follows the first lane's row extents, and `TableLookup`
  lanes read the one constant table.
* Each `Worklist` lane traverses its own queue or stack, held in its own
  region, in its own loop.

A `ScatterUpdate` lane replays the measured sequence into its own bins, so
every lane realizes the requested rate, and the recorded update and conflict
counts sum over the lanes.

For `ScatterUpdate`, initialization and the measured update sequence are
distinct phases. Initialization writes are excluded from the conflict-rate
denominator. Every update in the measured sequence is counted, and is a
conflict exactly when its bin was written during initialization or by an
earlier measured update. Merely allocating or zero-filling the output array
does not count as a scatter update. The emitted workload identifies the
initialization updates and measured sequence explicitly. Thus an empty
initialization followed by distinct-bin updates realizes 0 per mille, while
initializing a bin and then updating only that bin realizes 1000 per mille.

For integer rate `r` per mille, the smallest exact measured sequence needs
`(1000 - r) / gcd(1000, r)` fresh bins. Every exact positive-length sequence
uses a multiple of that many fresh bins. Within the stated ranges, a
request is feasible exactly when the required number is at most the
requested bin count. Both endpoints are feasible throughout the bin range.
An impossible pair returns the typed request rejection `InvalidDomain`
before generation and file creation, including when the pair occurs inside a
composition.

### Operations And Types

Every archetype also takes two cross-cutting parameters:

* **Element type:** `I8, I16, I32, I64, F16, F32`, and fixed point
  `Q7, Q15, Q31` with saturating arithmetic and requantization.
* **Operation family:** integer arithmetic; float arithmetic; division and
  square root; transcendental functions (`exp`, `log`, `sin`, `cos`,
  `rsqrt`); bitwise and shift; compare and select; modular arithmetic.

A **mixed-width** workload combines components of different element types.
It is a composition, not a separate archetype. Only types and operations the
frontend supports at the generator's version are admitted. A type/family
request incompatible with the motif's required operation has an explicit
unsupported request outcome. Legal requests go through the ordinary
compilation and shape checks. Address and control integers can accompany
floating-point and fixed-point payloads. Integer arithmetic uses wrapping bit
representations. Fixed-point add and subtract saturate, and multiply
requantizes with rounding to nearest and ties toward positive infinity,
then saturates.

## Composition

One workload is a tree of archetype instances combined by four
combinators:

| Combinator | Meaning | Parameters |
|---|---|---|
| `Sequence` | stages connected through arrays, each consuming the last | 2-8 stages |
| `Nest` | an archetype inside a loop nest | depth 1-6; bounds `Rectangular, Triangular, Tiled`; perfect or imperfect |
| `ForkJoin` | parallel branches whose results combine | 2-8 branches |
| `MultiPass` | dependent passes over the same data, such as max, then exp-sum, then normalize | 2-4 passes |

A workload has at most one composition tree. A consumer requests a
composition tree and a target size `T`. The compiled **size** is the number
of actors in the finalized Canonical Dataflow Program, as its
[closed entity catalog](spec-compiler-part-3-dfg.md#closed-entity-catalog)
identifies them: the operations in the body of every catalog `Graph`, that
is, every reachable graph definition. Each such graph carries a
[graph topology signature](#identity-and-signatures). Size counts every
catalog graph, including graphs a consumer later excludes; a consumer that
maps the workload invokes TechMapping only on the graphs it retains. A graph
definition itself, its structural terminator and boundary arguments, thread
definitions and launches, the LLVM functions that launch them, the host
harness (`main`, input initialization, and the checksum and print), globals,
and module attributes are not actors and do not count. The generator derives **realized parameters** as
a deterministic function of the request and the seed.
Failed size checks may rescale dimensions within their legal domains.
The requested tree remains the identity source.

## Source Form

Each workload is one C translation unit in LoomBench case form:

* one kernel function, marked `noinline`, implementing the composition;
* fixed-size arrays and loop bounds, with inputs initialized
  deterministically from constants derived from the workload's seed, except
  the data-dependent trip counts and exits that an archetype's shape witness
  requires, as for `DataDependentLoop` and `Worklist`, which stay bounded by
  their arrays by construction;
* no undefined behavior: integer arithmetic that could overflow uses
  unsigned or wrapping forms, and indices stay in bounds by construction;
* a `main` that runs the kernel and prints a checksum of every output; and
* an `expected.txt` oracle, produced by compiling and running the program
  under the generator version's **oracle profile**: one exact host compiler
  release, its complete flags, and the C and math library release. A host
  whose profile differs refuses to generate.

Source text is a deterministic function of the workload's identity. Names,
formatting, and declaration order are canonical.

## Identity And Signatures

A workload's **identity** is the tuple:

```text
(generator version, requested composition tree, target size T, seed)
```

The current generator identity is `loom.synthetic_workload.generator 1.0-pre.22`.
Manifests retain the generator identity under which they were produced.
Every generator version must satisfy the domain, witness, and real-workload
coverage requirements.

The release contract is `loom.synthetic_workload.generator 1.0`. During
implementation, each provisional generator uses a distinct `1.0-pre.N`
identity. Once frontend and corpus release validation is complete, assign the
release identity consistently and regenerate its deterministic generation and
admission evidence.

Each generator version fixes
the oracle profile and the compiler and frontend revisions that admission
and size retries compile with, so the same identity always produces
byte-identical source and oracle. A host whose revisions differ refuses to
generate, as for the oracle profile. A change that
alters emitted source for some identity is a new generator version.

The native profile records the LLVM source revision, the linked LLVM and
Clang library hashes, and the built Clang executable SHA-256. Generation
also checks the resolved C and math library bytes before producing files.
Compiler arguments in the profile omit only invocation-specific file names.
The target frontend uses ordinary optimized Clang source compilation, the
standard raising and ownership boundaries, and mechanical canonical
Dataflow lowering. Ownership materialization receives the builtin Small
Fabric. Exact special-math accuracy, when required, is selected through the
frontend's typed accuracy domain.

The build embeds an observed frontend content revision in the in-process
generator and the source compiler driver. Its preimage includes repository
source owners, including the TableGen emitter and Fabric address choices,
the generated dialect and registry files, the effective build and compiler
options, and the toolchain headers and component archives. The generator
version records the supported revision independently and checks the native
and driver processes' loaded libraries and the driver's pass providers. The
source compiler maps generated source locations to the same logical path in
every output directory.

A workload's **lineage** is `(generator version, requested composition
tree)`, its identity without the target size and seed. It is known before
generation, so consumers that split data assign whole lineages before any
workload is generated, and every size and seed of one tree stays in one
split.

Three kinds of signature are defined for every workload, synthetic or real:

* its **Dataflow semantic signature** is its exact Canonical Dataflow root
  identity;
* its **opcode-free topology signature** is the topology signature of the
  disjoint union of every reachable graph's body; and
* its **graph topology signatures** are the topology signature of each
  reachable graph's body alone, one per graph.

The **topology signature** of a graph body is computed on its projection to
an unlabeled directed multigraph: one vertex per operation, and one arc per
value use from producer to consumer inside the body. Launch-level
dependencies between graphs are not arcs. All integers below are
little-endian `uint64`:

* A vertex's initial color is the SHA-256 of its in-degree followed by its
  out-degree.
* Each round recolors a vertex with the SHA-256 of its previous color, its
  predecessor count, its predecessors' colors in ascending byte order, its
  successor count, and its successors' colors in ascending byte order. Each
  arc contributes one entry, so a parallel arc repeats its endpoint's
  color.
* Rounds repeat until a round leaves the number of distinct colors
  unchanged. That round's colors are final.
* The signature is the SHA-256 of the vertex count followed by the final
  colors in ascending byte order.

Isomorphic topologies always share a signature. A rare false collision only
excludes more data.

## Admission

A generated workload is admitted only when every check passes, in order:

1. **Compiles.** The ordinary frontend produces a Canonical Dataflow
   Program.
2. **Runs.** The host build reproduces `expected.txt`.
3. **Shape preserved.** For every archetype instance, its shape witness
   holds in the compiled graph. Admission attributes compiled operations to
   instances through the frontend's source-location provenance, before
   canonicalization drops it; each witness uses only its own instance's
   operations, and no two instances share a witness operation. An
   optimization that removed the motif rejects the workload; the generator
   never disables an optimization to keep it.
4. **Size in range.** The compiled size lies within the window
   `[ceil(4 T / 5), floor(6 T / 5)]`, that is within `[0.8 T, 1.2 T]`.
5. **Unique.** No admitted workload of the same run shares its opcode-free
   topology signature. Workloads are checked in canonical identity order, so the
   first identity with a signature is the one admitted. For a single
   generator version, the order compares canonical requested tree JSON
   bytes, then the numeric target size, then the numeric seed.

Admission uses no Fabric. Whether a workload is trivial on a Fabric, for
example because no realization has more than one hardware value, depends on
the consumer's Fabric pairing, so the consumer judges it.

A failed check records one typed reason:

```text
SyntheticRejection =
    CompileFailed | HostRunFailed | ShapeNotPreserved
  | SizeOutOfRange | DuplicateTopology | ValidationBudgetExceeded
```

When the frontend exhausts the retirement-close validation budget, admission
records `ValidationBudgetExceeded` and the diagnostic `validation budget exceeded`.

**Size retry.** On `SizeOutOfRange`, the generator derives the next attempt
from the attempts so far and retries, for at most five attempts in all. The
retry sequence is a deterministic function of the identity and the observed
sizes, so it is part of the identity's deterministic output, and replay
validation recomputes it, including where it stops. A workload still out of
range is rejected. Every other rejection is final; no workload is repaired.

A retry resizes every archetype instance of the tree, including every
combinator's children. It aims at the nearest edge of the window: its lowest
size `L` when the last attempt fell short, its highest size `H` when it
overshot. Compiled size is modeled as affine in each size parameter `v`
raised to its degree `k`, the number of factors it contributes to a product,
so a fixed infrastructure floor plus a power law is fitted exactly. With
`u = v^k`, every parameter follows one line through the last attempt
`(u, O)` and a second point `(u', O')`, which predicts the goal `G` at

```text
u_goal = (u (G - O') - u' (G - O)) / (O - O')
```

The second point is the attempt before the last when the size moved the way
the parameters did, toward the window that attempt missed: the secant.
Otherwise, and before the second attempt, it is the empty workload
(`u' = 0`, `O' = 0`), the proportional step `u G / O`. A secant step moves a
parameter at most 4 times as far as the proportional step would: beyond that,
`u_goal` is the proportional step scaled by 4. The parameter then moves to
the value predicted to just reach the window, the smallest `v` with
`v^k >= u_goal` when growing and the largest with `v^k <= u_goal` when
shrinking, within its domain; a power-of-two parameter rounds further, up when
growing and down when shrinking. All of this is exact integer arithmetic.

A tree already attempted is never compiled again; its observed size is reused.
While it still falls short of the window on the last attempt's side, the
candidate moves one grid step further, every parameter by one unit or one power
of two toward the window. Once it is past the window, the candidate moves one
grid step back toward the last attempt's parameters. The first candidate not
yet attempted is the next attempt. When the candidate instead returns to the
last attempt or to a candidate already considered, parameters move one at a
time: the last attempt with one parameter moved one grid step toward the
window, trying the parameters in tree order (each node's parameters in the
order of the table below, then its children in order), and keeping the others
within the bounds the moved one sets. The first of these not yet attempted is
the next attempt; this finds a mixed tree when moving every branch of a
combinator together steps over the window. The retries stop early, rejecting
the workload, when none remains, so every attempt compiles a new tree. Each
archetype's size parameters and degrees are:

| Archetype | Rescaled parameters (degree) |
|---|---|
| `SerialChain` | depth (1) |
| `SimdBand`, `ReductionTree`, `Accumulate` | lanes (1) |
| `Broadcast` | fan-out (1) |
| `Reconvergent` | short depth, then long depth above it (1) |
| `IrregularFanIn` | profile length (1), by cyclic repetition or truncation; fan-ins are unchanged, and a truncation missing the profile's maximum or minimum replaces its last, respectively first (second when the first is the only maximum), fan-in with it, so the maximum and spread are kept |
| `StencilWindow` | radius (dimensions) |
| `LoopCarried` | body depth (1) |
| `Butterfly`, `SortNetwork` | points or width (1), on the powers of two |
| `Systolic` | rows (2), columns (2) |
| `RandomDag` | logical nodes (1) |
| `Predicated` | branch count (1) |
| loop motifs with `lanes` | lanes (1) |

Validation and the size retry read the same domain bounds. Operation choice,
element type, rates, forms, policies, and the tree's combinators and their
parameters are never resized.

## Manifest

Each generation run writes one canonical JSON `SyntheticWorkloadManifest`:

```text
SyntheticWorkloadManifest {
  generator_version
  frontend: pinned compiler and frontend revisions
  oracle_profile: compiler release and executable SHA-256, flags, and C and
                  math library releases
  workloads: [ {
    name                        // derived from the identity
    identity                    // requested tree, target size, seed
    lineage
    outcome: Admitted { attempts, realized_parameters, source_digest, oracle_digest,
                        dataflow_signature, opcode_free_topology_signature,
                        graph_topology_signatures, size,
                        archetype witnesses }
           | Rejected { reason,
                        attempts: [ { realized_parameters,
                                      digests of the files produced } ] }
  } ]
}
```

Its digest is the SHA-256 of its canonical bytes: sorted keys, no
insignificant whitespace, and integers as JSON numbers. Rejected workloads
stay in the manifest with their reasons, so coverage gaps are visible.
Every attempt records its realized tree, emitted files and their digests,
and any failed check. The admitted outcome also records the successful
source and oracle digests, the exclusive surviving witnesses, and the
finalized graph signatures. Attempt file paths are relative to the manifest
directory. Consumers select workloads only through this manifest. The native
generation API decodes the exact canonical manifest and can recompile a
selected admitted record. Recompilation verifies file digests, the exact
Dataflow root, the recorded size and signatures, and the surviving exclusive
witnesses.

## Tooling

`loom-synthetic-workloads generate REQUESTS OUT CLANG LOOM_CC WORKERS`
takes a JSON array of requested identities. Each identity has `tree`,
`target_size`, and `seed`. An archetype node names its `archetype`, `element`,
`operations`, and `parameters` object. A composition node has a
`combinator` and ordered `children`. A `Nest` additionally names its
`depth`, `bounds`, and `perfect` policy. The tool prints the canonical
manifest digest.
An optional trailing `ARTIFACT_STORE` names an existing store in which to
publish successful attempts' finalized Dataflow. Select the applicable
Dataflow roots from the admitted rows of the resulting manifest.

`loom-synthetic-workloads inventory OUT --jobs N` derives the real workload
inventory through the compiler corpus and application manifest owners. It
uses their linked-source compilation and verifies emitted Canonical
Dataflow through the artifact owner before computing signatures. Every
real workload must have all three signatures. The tool preserves failed
rows and returns a failure when coverage is incomplete. Each signed row
carries its exact selected Dataflow root reference and an ArtifactStore
path relative to the inventory document. The inventory records the
generator revision that signed it. That revision versions the size measure
and signatures of every signed row, so a consumer refuses an inventory
signed under any other revision as a whole. `--corpus-report`
resumes from a complete ordinary `d0` gate report whose source selection,
ordered effective operator protocol, input and compiler runtime provenance,
and selected artifacts match the current authoritative inventory.

Portfolio selections with a product execution ABI use the product source
invocation, exact oracle, and selected pre-Mapping root export under the
inventory's per-invocation deadline. The cooperative limit starts when the
product CLI starts, leaving time for typed diagnostics before the subprocess
deadline. The signature owner re-imports that root from its ArtifactStore.
Portfolio selections with a nullary entry use the ordinary pre-Mapping
invocation.

The corpus owner uses the same explicit environment for compilation,
provider builds, and provenance queries. It preserves tool discovery,
temporary-storage paths, and the attested loader inputs; locale, timezone,
and source-date settings are fixed. Ambient compiler overrides, implicit
include paths, and build flags do not amend manifest-selected options.
Clang's default configuration files are disabled. Manifest compiler and
linker options must be explicit: config-file and response-file indirection
is rejected until those inputs have a provenance owner. Resume checks the
effective environment policy as well as the recorded flags and dependencies.
For staged CMSIS-NN Unity cases this check binds the generated harness,
effective build recipes, and recorded compiler and linker input bytes.

## Coverage

The catalog covers the patterns of Loom's real workloads. Each pattern maps
to an archetype or a combinator:

| Pattern in real workloads | Synthetic coverage |
|---|---|
| elementwise bands | `SimdBand` |
| sum, max, min, and arg reductions | `ReductionTree`, `Accumulate` |
| dot products and MACs | `Accumulate`, `Systolic` |
| matrix multiply and convolution | `Systolic` or `Accumulate` in `Nest`; `StencilWindow` |
| broadcast of a scalar or row | `Broadcast` |
| loop-carried recurrences and scans | `LoopCarried` |
| stencils, sliding windows, padding | `StencilWindow` with a boundary policy |
| FFT butterflies and bit reversal | `Butterfly`, `Gather` with `Permutation` |
| sort networks and merge | `SortNetwork` |
| conditional and predicated select | `Predicated` |
| data-dependent while loops, early exit, CSR bounds | `DataDependentLoop` |
| bit-serial loops, as in CRC | `BitSerial` |
| strided and transposed access | `Strided` |
| indirect gather | `Gather` |
| histograms and scatter-add | `ScatterUpdate` |
| stream compaction and RLE | `Compaction` |
| table lookup | `TableLookup` |
| in-place sweeps and DP lookback | `MemoryCarried` |
| queues and stacks | `Worklist` |
| reconvergent multi-pass phases | `Reconvergent`, `MultiPass` |
| irregular fan-in, as in CSR rows | `IrregularFanIn`, `Gather` with `Csr` |
| multi-kernel pipelines and fork-join | `Sequence`, `ForkJoin` |
| nested, triangular, tiled, and imperfect loops | `Nest` |
| mixed widths, fixed point, saturation | element types and mixed-width composition |
| division, square root, transcendentals | operation families |
| 64-bit modular arithmetic | `I64` with the modular family |

Multicast channels between AccCores are System-level structure and are out
of scope for this generator.

## Validation Anchors

Retained evidence must cover:

* byte-identical source and oracle regenerated from one identity;
* admission of every archetype, with its shape witness;
* rejection with `ShapeNotPreserved` of a motif the frontend optimizes away;
  and
* equal topology signatures for two isomorphic workloads with different
  operations.
