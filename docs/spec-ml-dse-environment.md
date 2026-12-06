# Hardware Search Training Environment

This document owns the resolved environment view and fingerprint, persisted
episode roots, reset, reward, and Python exposure for learned hardware search.
It exposes the native `Learned` arm of [Hardware Search](spec-dse-hardware-search.md).
The [Hardware Search Policy Contract](spec-ml-dse-policy.md) defines the
observation and candidate features. [Hardware Search Policy Training](spec-ml-dse-training.md)
defines corpus selection, curriculum, and evaluation.

The environment publishes no Artifacts. Roots, observations, and episodes
are training data under the [Machine Learning Boundary](spec-ml-boundary.md).

## Environment View And Fingerprint

The resolved view binds the exact `Learned` search configuration, a
nonempty set of admitted in-loop view tuples, and the observation-schema
digest of the Hardware Search Policy Contract. Each tuple identifies the
TechMapping, Spatial PnR, and System PnR views and the exact identity of
each bundle they consume. A root selects one tuple from this set for the
entire episode.

The environment fingerprint is the digest of the canonical encoding of
the resolved view, including the search configuration, configured view set
and bundle identities, and schema digest. Set members use canonical order
in that encoding. The native environment refuses a root, prepared cache,
curriculum, or checkpoint whose fingerprint differs. A root whose tuple
is outside the view set also fails admission.

## Roots And Reset

A root identity binds the exact base System, canonical input workload set,
restart ordinal, selected view tuple, source kind, and SHA-256 of the
captured start bytes. The workload set uses Hardware Search's canonical
slot order. An `AnnealingWaypoint` also binds the zero-based ordinal of
the step after which it was captured. A `TemplateBase` identifies the cold
seed of its named restart.

| Source | Captured start |
|---|---|
| `TemplateBase` | A fabric-template System with its cold seed state and the floor anchors and `E_seed` established by Hardware Search. The seed is the initial incumbent. |
| `AnnealingWaypoint` | An occupied mid-run annealing state, including its carried schedules, that may have been reached uphill. It carries the source run's seed floor anchors and `E_seed` and its incumbent at the waypoint. The incumbent and the current occupied state may differ. |

Starts are constructed offline through native search and persisted with
receipts, following the persisted-start pattern of the
[Correction corpus](spec-ml-correction-training.md#persisted-starts).
A receipt binds the root identity, start digest, and environment
fingerprint. A start preserves the state and objective information needed
to restore both the current state and initial incumbent. For a waypoint,
it preserves the source run's floor anchors even when a workload has
already been rewritten. Reset restores the capture into a new `Learned`
restart with that root's restart ordinal and fresh restart accounting and
rejection memory.

Before admitting a capture to a training manifest, apply the policy
contract's static observation check, then use the native search to check
whether the restored start with fresh accounting can reach its
first proposal. Admission requires the initial scan reservation, a nonempty
anchor column after enumeration and masking, and the first proposal's step
reservation after the scan charge. Exclude a start that would terminate
before proposing and record its typed ending reason in the manifest. Check
admission without sampling or executing a proposal and leave the capture's
fresh accounting intact.

The environment selects a root from its manifest's admitted roots, using
the training-owned distribution or an explicit override within the same
split. It verifies the receipt and start digest and validates the restored
state, schedules, floor anchors, and exact energies through the native
owners before exposing the initial observation. Missing or mismatched
receipts, invalid captures, starts that fail root admission, and base
mapping failures are typed reset failures. Reset restores valid captures
without reconstructing or repairing them. The reset information identifies
the root by digest for the training controller. Reset repeats the policy
contract's static observation check before exposing the observation.

## Actions And Step

The environment action is `Box(int32, 2)`. Its coordinates are the anchor
ordinal and the value ordinal in the native ordering for the observation.
The selected pair replaces the arm's sampled pair. The environment invokes
the same native transition and support checks as deployed Hardware Search,
as [Environment Obligations](spec-ml-boundary.md#environment-obligations)
requires.

`step` returns the observation, reward, termination and truncation flags,
and step information. Step information exposes the native outcome, value
kind, work and re-solve diagnostics, and incumbent energy needed for the
outcome channels and run record. On termination it supplies the episode's
normalized return as the final-quality target. The actor reads only the
policy contract's observation and candidate features.

## Reward

Reward uses the signed difference of the incumbent's one `WeightedLevel`
energy under [Objectives and Quality Gates](spec-dse-feedback.md#objectives-and-quality-gates).
The environment applies the training-only normalization below with
`gamma = 1`.

```text
r_t     = (E_inc(t-1) - E_inc(t)) / (E_seed + 1)
return  = (E_inc(0) - E_inc(final)) / (E_seed + 1)
```

`E_inc(0)` is the episode's initial incumbent energy. It equals `E_seed`
for a `TemplateBase` root. The nonnegative `WeightedLevel` energies
bound its exact return to `[0, 1)`. For an `AnnealingWaypoint`, it is the
inherited incumbent energy, so return counts only improvement earned during
the episode. Subtraction uses the exact objective codes. The floating-point
reward is a training signal.

Only an improvement in incumbent energy pays. Uphill and non-advancing
steps spend their native search work and earn zero reward. The return has
no terminal term.

## Episode Ending

One episode is one restart. Hardware Search owns the ending conditions.
After reset, reservation cutoffs and exhausted actions are Gymnasium
terminations.
If the restart has not terminated, the environment truncates at the
optional positive step horizon or after the first transition whose
observation contains a graph with structural size greater than the
training recipe's `S_trunc`. [Corpus And Splits](spec-ml-dse-training.md#corpus-and-splits)
defines structural size and the threshold. Both limits apply only to
training. A truncation returns the full observation and bootstraps
through the [Graph Policy Core](spec-ml-graph-policy.md).

## Python Exposure

The environment follows [Python Boundary](spec-ml-boundary.md#python-boundary).

| Module | Exposure |
|---|---|
| `loomml._core.hardware_search` | Native resolved view, root capture and restore, observation buffers, candidate set, step, and reward. |
| `loomml.env.hardware_search` | `gymnasium.Env` over one native instance. |
| `loomml.rllib.hardware_search` | Environment registration and consumer configuration for `loomml.rllib.graph_policy`. |
| `loomml.train.hardware_search` | Corpus, curriculum, training, export, and evaluation entry points. |

Observation arrays follow the native buffer lifetime in the Python
boundary. Ordinary search outcomes are returned as data. Unsupported
actions, invalid roots, fingerprint mismatches, and owner internal failures
cross the boundary as typed exceptions. Hidden root metadata is omitted
from the observation and step information.

## Validation Anchors

Retained evidence covers restoration of both root sources from receipts,
refusal of a foreign fingerprint, reset cost per root source, and identity
of the environment and deployed transition under the same admitted start,
action, and native streams. Evidence also checks the episode return
identity, including a waypoint whose initial incumbent differs from the
occupied state.
