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
| `SerialChain` | `c1 -> c2 -> ... -> ck`, a fresh operation per link | depth `k` in 2-64 | a path of `k` dependent operations |
| `SimdBand` | `W` independent lanes of one operation | lanes `W` in 2-64 | `W` same-operation Dataflow operations with no edge between them |
| `ReductionTree` | a balanced tree over `W` lanes | `W` in 2-64; kind `Sum, Max, Min, ArgMax` | a reduction of fan-in `W` |
| `Accumulate` | a multiply-accumulate into a loop-carried accumulator | lanes in 1-16; trip count in 4-1024 | a retained initialized feedback edge into an accumulator |
| `Broadcast` | one value feeding `F` consumers | fan-out `F` in 2-64 | one value with `F` consumers |
| `Reconvergent` | a split that rejoins over paths of unequal depth | depths `d1 < d2` in 1-32 | a join whose operand paths differ in depth by `d2 - d1` |
| `IrregularFanIn` | operations with highly uneven fan-in | fan-in profile: a list of 2-64 fan-ins, each 1-32, whose maximum is 2-32 and exceeds its minimum | an in-degree spread, over the motif's operations, of at least the profile's maximum minus its minimum |
| `StencilWindow` | a sliding window over 1-3 dimensions | dimensions 1-3; radius 1-3; boundary `None, Clamp, Predicated` | overlapping reads feeding one operation per window |
| `LoopCarried` | a recurrence, including scans | distance 1-8; body depth 1-16 | a retained chain of `d` unit-distance carries for distance `d` |
| `Butterfly` | log-stage butterflies with a twiddle recurrence | points 4-64, a power of two | `log2(points)` butterfly stages |
| `Systolic` | a 2D grid of multiply-accumulates, as in a matmul tile | rows and columns 2-16 | a grid of accumulators with row and column reuse |
| `SortNetwork` | compare-exchange stages | width 4-32, a power of two; network `Bitonic, OddEven` | compare-select pairs per stage |
| `RandomDag` | a random DAG with a controlled operation mix | nodes 4-128; edge density 1-1000 per mille of the possible forward edges | none beyond admission |

### Control

| Archetype | Motif | Parameters | Shape witness |
|---|---|---|---|
| `Predicated` | conditional computation in a loop body | branch count 1-4; form `Select, IfElse` | a select or mux on the computed path |
| `DataDependentLoop` | a loop whose trip count or exit depends on data | form `While, EarlyExit, VariableBound` | a loop without a static trip count |
| `BitSerial` | a short fixed inner loop with per-bit predication | bits 8-32 | an inner loop over bits with a select |

### Memory Access

| Archetype | Motif | Parameters | Shape witness |
|---|---|---|---|
| `Strided` | strided or array-of-structures access, including transpose | stride 2-8 | a non-unit-stride access stream |
| `Gather` | indirect loads `a[idx[i]]` | index pattern `Permutation, Random, Csr` | a load whose address depends on a loaded value |
| `ScatterUpdate` | read-modify-write through an index, as in histograms | bins 4-256; conflict rate 0-1000 per mille of updates hitting an already updated bin | a store whose address depends on a loaded value, after a load of the same address |
| `Compaction` | writes at a data-dependent output index | keep rate 1-999 per mille of elements kept | a store index carried by a predicated increment |
| `TableLookup` | reads from a constant table | table size 16-256 | a load from a constant array indexed by a computed value |
| `MemoryCarried` | in-place read-after-write across iterations, including backward sweeps and DP lookback | distance 1-8; direction `Forward, Backward` | a memory dependence between iterations |
| `Worklist` | an explicit queue or stack | form `Queue, Stack`; capacity 4-64 | a data-dependent loop over a pointer-indexed buffer |

For `ScatterUpdate`, initialization and the measured update sequence are
distinct phases. Initialization writes are excluded from the conflict-rate
denominator. Every update in the measured sequence is counted, and is a
conflict exactly when its bin was written during initialization or by an
earlier measured update. Merely allocating or zero-filling the output array
does not count as a scatter update. The emitted workload identifies the
initialization updates and measured sequence explicitly. Thus an empty
initialization followed by distinct-bin updates realizes 0 per mille, while
initializing a bin and then updating only that bin realizes 1000 per mille.

### Operations And Types

Every archetype also takes two cross-cutting parameters:

* **Element type:** `I8, I16, I32, I64, F16, F32`, and fixed point
  `Q7, Q15, Q31` with saturating arithmetic and requantization.
* **Operation family:** integer arithmetic; float arithmetic; division and
  square root; transcendental functions (`exp`, `log`, `sin`, `cos`,
  `rsqrt`); bitwise and shift; compare and select; modular arithmetic.

A **mixed-width** workload combines components of different element types.
It is a composition, not a separate archetype. Only types and operations the
frontend supports at the generator's version are admitted.

## Composition

One workload is a tree of archetype instances combined by four
combinators:

| Combinator | Meaning | Parameters |
|---|---|---|
| `Sequence` | stages connected through arrays, each consuming the last | 2-8 stages |
| `Nest` | an archetype inside a loop nest | depth 1-6; bounds `Rectangular, Triangular, Tiled`; perfect or imperfect |
| `ForkJoin` | parallel branches whose results combine | 2-8 branches |
| `MultiPass` | dependent passes over the same data, such as max, then exp-sum, then normalize | 2-4 passes |

A workload has at most one composition tree. Its **size** is the number of
operations in its compiled Canonical Dataflow Program. A consumer requests a
composition tree and a target size `T`. The generator derives the
**realized parameters** that meet `T` as a deterministic function of the
request and the seed.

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

The generator version is `loom.synthetic_workload.generator 1.0`. It fixes
the oracle profile and the compiler and frontend revisions that admission
and size retries compile with, so the same identity always produces
byte-identical source and oracle. A host whose revisions differ refuses to
generate, as for the oracle profile. A change that
alters emitted source for some identity is a new generator version.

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
4. **Size in range.** The compiled size lies within `[0.8 T, 1.2 T]`.
5. **Unique.** No admitted workload of the same run shares its opcode-free
   topology signature. Workloads are checked in canonical identity order, so the
   first identity with a signature is the one admitted.

Admission uses no Fabric. Whether a workload is trivial on a Fabric, for
example because no realization has more than one hardware value, depends on
the consumer's Fabric pairing, so the consumer judges it.

A failed check records one typed reason:

```text
SyntheticRejection =
    CompileFailed | HostRunFailed | ShapeNotPreserved
  | SizeOutOfRange | DuplicateTopology
```

**Size retry.** On `SizeOutOfRange`, the generator rescales the realized
size parameters deterministically toward `T` and retries, at most four
times, each retry derived from the identity, so the retry sequence and its
result are part of the identity's deterministic output. A workload still out of range is
rejected. Every other rejection is final; no workload is repaired.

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
    outcome: Admitted { realized_parameters, source_digest, oracle_digest,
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
Consumers select workloads only through a manifest, never by scanning a
directory.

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
