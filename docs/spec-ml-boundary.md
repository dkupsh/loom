# Machine Learning Boundary

This document owns the boundary between learned components and Loom's
semantic stack:

* what a learned parameter set is;
* where inference runs;
* what training is allowed to be;
* the Python package layering; and
* the obligations that every learned environment and every later learned
  search must preserve.

It does not own any particular environment, observation, network, or
training recipe.

The words **must**, **must not**, **required**, **shall**, **shall not**,
**should**, **should not**, **may**, and **optional** are normative.

## Semantic Owners

| Fact | Semantic owner |
|---|---|
| Parameter identity, bundle schema, authoring, and import | [Model Parameters and Training](spec-dse-feedback.md#model-parameters-and-training) |
| Correction stage semantics: domain, support, decoding, termination, work | [Learned Correction PnR Profile](spec-pnr-provider-learned-correction.md) |
| Correction observation, candidate features, payload | [Correction Policy Contract](spec-ml-correction-policy.md) |
| Correction roots, reset, reward, environment view | [Correction Training Environment](spec-ml-correction-environment.md) |
| Correction corpus, curriculum, PPO recipe, outcome channels, evaluation, run record | [Correction Policy Training](spec-ml-correction-training.md) |
| Shared graph schema, network, distribution, export, inference, and training architecture | [Graph Policy Core](spec-ml-graph-policy.md) |
| Hardware search actions, search and work semantics, delivery, and trace | [Hardware Search](spec-dse-hardware-search.md) |
| Hardware search observation, candidate features, outcome channels, payload | [Hardware Search Policy Contract](spec-ml-dse-policy.md) |
| Hardware search environment view, fingerprint, roots, reset, and reward | [Hardware Search Training Environment](spec-ml-dse-environment.md) |
| Hardware search corpus, curriculum, recipe, diagnostics, and evaluation | [Hardware Search Policy Training](spec-ml-dse-training.md) |
| Synthetic workload generation | [Synthetic Workloads](spec-synthetic-workloads.md) |
| Mapping legality and verification | [Place And Route](spec-pnr.md) |
| Python, Ray, PyTorch, and nanobind pins | [External Dependency Pinning](spec-loom-stack.md#external-dependency-pinning) |

## Semantic Boundary

Learned facts cross into the semantic stack in exactly two forms:

* **Parameters,** as a `ModelParameterBundle` whose contract is registered in
  the one parameter-contract registry. A bundle enters only as an exact input
  of a provider, model, or candidate generator invocation.
* **Decisions,** as the consuming owner's own trace Artifact, which records
  the learned decisions that owner acted on, as
  [Inference Boundary](#inference-boundary) requires. The learned correction
  trace is the `SpatialCorrectionTrace` owned by
  [Decision Trace](spec-pnr-provider-learned-correction.md#decision-trace).
  The hardware search trace is the `HardwareSearchTrace` owned by
  [Hardware Search](spec-dse-hardware-search.md).
  A trace records decisions, never parameters or training facts.

Everything else is a removable, non-Artifact projection:

* environments, episodes, observations, rewards, and trajectories;
* roots, corpora, and curricula;
* checkpoints, training runs, and experiment-tracker logs.

None of these enters a Fabric, Mapping, Evaluation, DSE lineage edge, or
`InvocationManifest`, and none is consumed by selection, promotion, or
conformance.

A learned component never legalizes anything. Every Mapping produced with a
learned policy passes the same final closure and cold verifier as any other.
Every prediction is subject to its contract's support rule. A learned
estimate may rank, order, or stop a search. It cannot reject a legal
candidate or prove infeasibility.

## Learned Parameters

Learned parameters use the shared `loom.model_parameter_bundle 1.0` schema:
an exact contract reference plus a payload digest. A contract has one of three
consumer forms:

* An **Evaluation-predictor** contract is consumed by an Evaluation model. It
  owns feature projection and inference against Evaluation cases.
* A **Mapping-provider-policy** contract is consumed by a PnR provider
  profile. That profile owns how the policy's output drives search.
* A **Search-policy** contract is consumed by a candidate generator.
  The generator's owner defines how the policy's output drives search.

All forms share authoring, the adopt and re-encode check, strict import, and
identity convergence. A bundle carries no dataset, trainer, seed, metric, or
provenance.

## Inference Boundary

A Mapping-provider or search policy runs inside the consuming owner's process
through libtorch, on the module its bundle exports. Training runs the same
module in PyTorch, so the network has one implementation.

Inference need not be deterministic, and a policy may sample. Determinism
comes from recorded decisions instead:

* Every learned decision a consumer acts on is recorded in the consumer's
  own trace Artifact, which the consumer publishes for every outcome its
  trace rules name. In-process Mapping-provider invocations in
  [Hardware Search](spec-dse-hardware-search.md) are exempt from trace
  publication. Their decisions reach only unpublished carried schedules,
  and the published `HardwareSearchTrace` and path determine the delivered
  result.
* Applying a decision is deterministic. For a Mapping-provider policy the
  next state depends only on the current state and the decision. For a
  search policy this requirement applies to materialization of the recorded
  path entries through their owners. A search transition may depend on
  sampling by in-loop PnR.
* Replaying the recorded decisions of the parts the owner marks replayable
  reproduces their results without inference. For a search policy,
  materialization replays the path from the exact search inputs without
  running inference or PnR.

Within a learned stage, floating point appears only in the policy's input
projection, its scores, and the decoding that samples from them, all of
which only choose decisions. It is never admitted in that stage's stream
generation, acceptance, objective comparison, incumbent selection, or the
application of a decision. Owners outside the learned stage keep their own
pinned protocols, such as the exact-repair solver's deterministic-time
budget.

Any evaluation that supports a claim about a bundle runs the bundle through
the ordinary consumer.

## Training Boundary

This section governs Mapping-provider-policy and search-policy contracts.
Evaluation-predictor contracts keep their in-plan training owned by
[Model Parameters and Training](spec-dse-feedback.md#model-parameters-and-training).

A Mapping-provider or search policy is trained by an external program.
It is not a DSE `Generate` node, a Loom tool invocation, or an
`ExternalToolInvocationBundle`.
Its only semantic output is a bundle, admitted through the ordinary authoring
path of its contract. A plan consumes such a bundle as an ordinary exact
Artifact input.

Training may therefore use:

* asynchronous collection;
* accelerators;
* nondeterministic reduction; and
* wall-clock control.

None of these is admitted inside the semantic stack. The bundle's identity
is its contract and payload alone, so a training run's nondeterminism cannot
reach replay. Inference consumes the bundle. Replay consumes the owner's
recorded decisions and the exact inputs required by its replay contract.
Neither requires the run that produced the bundle.

The run's provenance is the training owner's non-Artifact run record.

Training algorithms are those of the pinned RLlib fork. A training owner
configures them and supplies RLlib extension points for features RLlib lacks;
it never reimplements sampling, advantage estimation, a loss RLlib provides,
optimization, or checkpointing. A feature that is not specific to Loom is
added to the fork.

## Python Boundary

Learned training reaches Loom through one Python package with four layers.
Each layer depends only on the layers below it:

```text
loomml.train   RLlib run configuration, curricula, export, evaluation drivers
loomml.rllib   RLlib extensions: environments, modules, distributions,
               learners, connectors, and callbacks
loomml.env     gymnasium.Env surfaces
loomml._core   nanobind extension over Loom native owners
```

Layer rules:

* `loomml._core` and `loomml.env` must not import Ray. Episode semantics and
  the native boundary are independent of the training framework.
* `loomml.env` holds no state that `loomml._core` does not own.
* Each environment occupies one module in each layer, named for itself.
  The only module shared among environments is `loomml.rllib.graph_policy`,
  owned by [Graph Policy Core](spec-ml-graph-policy.md).
* `loomml._core` is built from Loom's own CMake tree and links the same
  native owner libraries as the Loom tools. It does not reimplement a native
  owner.

Interaction rules:

* **Observation arrays** are zero-copy buffer views over environment-owned
  memory. They stay valid until the next call that changes the observed
  state. A consumer that retains an array copies it.
* **Ordinary outcomes,** non-advancing or terminal, are returned as data.
* **Failures** raise distinct typed exceptions carrying the exact reason
  discriminant: a violated precondition, an unsupported action, a malformed
  view, a fingerprint mismatch, or an owner internal failure. Diagnostic text
  is never parsed.
* **Threading.** One native instance is owned by one thread. Instances share
  no mutable state, arrays, or streams. Immutable process-wide caches may be
  shared, such as an environment's frozen problems and root captures. Each
  instance keeps its own restored episode state, observation buffers, and
  random streams. An instance is never inherited across `fork`.

No Loom tool, deployed artifact, or semantic owner depends on `loomml`.

## Environment Obligations

Every learned environment must satisfy all of the following:

* Its actions are owner-typed decisions or high-level actions defined by
  the consuming owner's specification. They take effect only through
  ordinary owner decisions or
  [MappingConstraintSet](spec-pnr.md#mappingconstraintset-artifact-family)
  clauses, with legality decided by those owners.
* Every comparison that ranks states uses the owner's exact objective
  integers. A reward is a training signal derived from them.
* Termination and truncation are distinct. A limit that the deployed consumer
  also enforces is a termination.
* An episode starts from an exact restorable state that is validated on
  restoration. A state that fails validation is rejected and never repaired.
* An environment refuses any checkpoint, prepared cache, or curriculum made
  under another environment fingerprint.
* Hidden supervision is never observable.
* Holdout splits are fixed before data generation, and data is selected only
  through manifests.
* The step a learner trains on and the step the deployed consumer executes
  are the same native operation.

## Extension Constraints

The contracts in this document constrain any learned search added beside
learned correction. Such a search preserves every rule above. A learned
Fabric-design (DSE) search must additionally:

* Select only `Delete`, binding pins, and catalog rewrites, as
  [Hardware Search](spec-dse-hardware-search.md) defines. Derive all hardware
  parameters through ordinary owner decisions. The base bounds the hardware
  inventory per AccCore.
* Materialize a discovered design by replaying its path through the ordinary
  owners inside the search's own `Generate` node. Mappings and Evidence
  come from ordinary downstream `Generate` and `Promote` nodes. Training
  episodes publish nothing.
* Establish workload feasibility through ordinary PnR invocations. Those
  invocations may consume a correction bundle as their `P` input. Feasibility
  is a gate, never a reward trade, and budget exhaustion is never
  infeasibility.
* Derive reward from the central resolved DSE policy's objective algebra,
  which remains the only owner that combines Mapping and Evaluation costs.
* Register its exact search-policy parameter contract in the shared model
  parameter registry.

Episode accounting, observation encoding, and root construction are owned
by each environment's own document. This document defines no shared
environment record.

## Validation Anchors

Retained evidence must cover:

* strict import of a Mapping-provider-policy bundle, and rejection when it is
  bound to an Evaluation model-input slot or to a provider expecting another
  contract;
* an unchanged finalized Mapping identity when the same candidate is reached
  with and without a policy bundle;
* a replayed trace reproducing its recorded results on another host, with
  no inference runtime and no policy bundle; and
* absence of Ray imports below `loomml.rllib`, checked against the installed
  package.
