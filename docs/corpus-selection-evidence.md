# Real corpus selection evidence

These records describe the non-callback selection changes observed on retained
real-corpus inputs. Runtime estimates are the pre-Mapping analytic estimates
in picoseconds. The comparisons use the same LLVM IR and operator protocol
for each row. The original and replacement roots in the following table both
pass source-backed replay and native re-import.

## Accepted replacements

| Row | Original estimate | Replacement estimate | First changed boundary and selection |
| --- | ---: | ---: | --- |
| `arm-biquad-cascade-df1-fast-q15` (`56f7fda4976b506a`) | 3,448,315 | 3,447,189 | Exact root-relative address projection refused two width-64 attempts at scope 436. That freed Ownership publication slots and admitted the already materialized second variant at scope 253. Both candidates reached functional promotion. The lower estimate won. |
| `arm-conv-partial-opt-q7` (`c4271e9903e8cc1e`) | 2,015,441 | 1,633,189 | Exact root-relative address projection refused width-64 attempts at scope 403 and the first variant at scope 418. The already materialized second variant at scope 418 gained an Ownership publication slot. Both candidates reached functional promotion. The lower estimate won. |
| `arm-nn-lstm-calculate-gate-s8-s16` (`b939faf0ee5791d5`) | 9,507,630 | 9,506,567 | The new proof refused root-relative width-32 attempts at scopes 608, 602 and 335. The previously unpublished width-64 candidate at scope 626 fit the eight-output Ownership grant. Both candidates reached functional promotion. The lower estimate won. |
| `arm-biquad-cascade-df2t-f64` (`28fc1a75ec32fb5c`) | 14,430,142 | 13,915,512 | Exact address-projection refusals reduced Ownership output from eight to five. Both contenders were already published at Ownership. The eventual winner had been omitted from the baseline Shape output. It now passed Shape and functional promotion and won on the lower estimate. |

## Accepted bounded-grant replacements

The original candidates in these three rows remain equivalent on exact
replay. The sound address refinements changed the inputs to the bounded
eight-output Execution Shape grant. Both alternate orders also displaced
signed roots that the repair had restored. Parent breadth displaced both
Cosine Distance roots, Householder F32, and FIR Decimate F32 and F64.
Prioritizing unchanged parents displaced Householder F32 and both FIR
Decimate roots. The accepted results use canonical Shape order.

| Row | Original estimate | Replacement estimate | Increase | Canonical Shape result | One variant per parent first | Unchanged parents first |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `arm-fir-f64` (`1480f4adc69b7d94`) | 478,473,946 | 487,231,946 | 1.83% | The original published at Ownership in both runs. The current Shape grant omitted it. | Restored the original at 478,473,946 ps. | Restored the original at 478,473,946 ps. |
| `arm-mat-qr-f32` (`ce2fc751c3f62951`) | 4,024,630 | 4,026,693 | 0.05% | The original published at Ownership in both runs. The current Shape grant omitted it. | Restored the original at 4,024,630 ps. | Restored the original at 4,024,630 ps. |
| `arm-lms-f32` (`d0305b217bd85bec`) | 49,997,112 | 50,592,819 | 1.19% | The exact original first appeared as a baseline Shape output. The current Shape grant omitted that identity. | Selected a third root at 32,645,016 ps. | Selected the canonical replacement at 50,592,819 ps. |

## DTW Init Window Q7

The retained row `aff004c91f107637` invokes the DTW distance operator as
part of its protocol. The changed scope is the nested initialization of its
`f32` matrix in `arm_dtw_distance_f32`. The input LLVM IR SHA-256 is
`453984405fc070ca198a7f28fe12542a1f7cfd76752f99729e660b4d834c48f3`.

Ownership is the first changed boundary. Scope 556, address projection 2
(root-relative with a 64-bit index), publishes the same Structured artifact
`c7d01b3af56d1039c2d5085e3a2bbbf13ab8380fe916dcda3f2a68bf72aca651`
in both runs. Scope 557 with that projection publishes
`7e3c48c779335183323d3d301edd116e73906510bb5941b2fac519bb46e5c54a`
on the baseline and
`8a0c5f4d0d7a35d135d08a541c38295118cfe4e07f98b6fd0e2e8aa0c84267a9`
with the graph-memory repair. Both scopes survive Shape, Schedule, Memory
Communication, Special Math and analytic promotion in each run.

The baseline forms the inner store through a pointer carried by the outer
loop. The outer backedge advances that pointer by the completed inner
loop's element count. The baseline DFG keeps one memory service for the
initial pointer and indexes it with zero plus the inner index. At the first
column of the second row with a nonempty first row, the baseline DFG stores
to element zero. The source stores to the first row's element count. The
baseline scope 557 root
`2b064589a0af3a484971ed0c594ba7fa9ecfbe278504a30fb9e5d9163cafc78f`
failed functional promotion with a replay mismatch.

The inbounds advance proof introduced by `67adc4250` recognizes the
loop-dependent GEP rooted at the same allocation. It requires a proved
element offset at the native index width and inbounds GEPs on the advance.
The new outer loop carries an `i64` element offset, initially zero. Its
feedback adds the completed inner count to that offset. The DFG uses the
sum of the saved outer offset and inner index for the same store. The
repaired scope 557 and the original scope 556 both pass functional
promotion. Scope 557 wins at 2,629,630 ps over 2,634,701 ps.

Disabling only the loop-dependent inbounds advance proof in the repair
build makes Ownership refuse scope 557 for lack of an exact root-relative
projection. The original scope 556 again wins and re-imports with its
original signatures.

## FIR Interpolate Q31

The retained row is `8d49fc3ebc6d76f9`. The input LLVM IR SHA-256 is
`6b9d2d688af90f86921ab269a346cd0f5342a15de6a7f20d31cab4ea67174dc7`.

Ownership is the first changed boundary. Scope 635, address projection 2
(root-relative with a 64-bit index), publishes the same Structured artifact
`9a1b9e03db6af2d87debff3d741748bc6ddf291f9299a77361cdbf99ce0ad294`
in both runs. The baseline refuses scope 642 at the same projection because
one or more of its live-out pointers would need caller-owned result
storage. That storage boundary rejects pointer and memory capability types.

Scope 642 encloses the unrolled source and state copies with the inner
interpolation loop. Its live-outs are the state cursor, state base cursor,
source cursor, and destination cursor. The first three advance by four
32-bit elements. The destination advance combines the executed inner
loop's output count and an exactly scaled byte displacement. The inbounds
advance proof preserves the native-width displacement and the original
base for each recurrence. The selected Spatial region now yields four
`i64` offsets. After the thread wait the host loads the four scalars and
reconstructs each pointer with a GEP from the corresponding original base.
The pointer-result storage restriction still applies.

Scope 642 now publishes Structured artifact
`9446db3aae30cfed604d55dfe9f16542f237b9863add8373dfd73fa764d5c2de`.
It and the original scope 635 both survive Shape, Schedule, Memory
Communication, Special Math, analytic promotion and functional promotion.
Scope 642 wins at 167,171,262 ps over 172,181,310 ps.

Disabling the same proof leaves scope 642 with a pointer live-out. The
caller-owned result storage check again refuses it. The original scope
635 wins and re-imports with its original signatures.

## Replay and native signatures

The baseline probe uses `44c1a87d9`. The repair probe uses the protected
`988326a09` build with the selection, provenance and continuation repairs
through `7af5ef0e8`. Both probes record candidates at the outputs of the
normal pre-Mapping search. The four selected roots passed source-backed
functional replay and native re-import. Each root has one graph. Its graph
topology and opcode-free topology signatures coincide.

Exact replay on the repair build also reproduced both original Dataflow
digests from the archived Structured candidates. The DTW original
compared 32 memory bytes at one activation. The FIR original compared
308,680 memory bytes across 48 activations. Both were equivalent.

| Row and selected scope | Canonical Dataflow root and native Dataflow signature | Native topology signatures |
| --- | --- | --- |
| DTW original, 556 | `3110ea7ef60f579dae11ff2cb63494cc31079ed0dbb5577cbade18e07b574d29` | `b68c227388613eaead0883d22b0d00abb414f02afdbb3b3f6a9c56620d367fc2` |
| DTW replacement, 557 | `d4a2438bc1b66c92d3c9e95328ce1ec263298f34db1b052c89b4b7f3fd380377` | `2326504aaf1661b2caa7d6ed0ef69e3e34832e39e575f1c7867b1199ed7be8f5` |
| FIR original, 635 | `e50e9e002e35071739db5ef4ca45850a8ed49bac6731bbf81453fc7a7e77eea2` | `24104ba35729056376050b29e91f10a136a1c77cc04629d3d83b856c47f4a88a` |
| FIR replacement, 642 | `b5afbf8c8b6c7f04ca83fe149f4144eee97f293598cfd17fd4b33c14c4a3e928` | `faa9dbd745740aa72dfca29a5fcfbff384130a0b7c539de846782c51c201cc35` |
