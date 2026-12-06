# Machine Learning Rationale

Normative contracts are owned by
[Machine Learning Boundary](../spec-ml-boundary.md),
[Learned Correction PnR Profile](../spec-pnr-provider-learned-correction.md),
[Correction Policy Contract](../spec-ml-correction-policy.md),
[Correction Training Environment](../spec-ml-correction-environment.md),
[Correction Policy Training](../spec-ml-correction-training.md),
[Graph Policy Core](../spec-ml-graph-policy.md),
[Hardware Search](../spec-dse-hardware-search.md),
[Hardware Search Policy Contract](../spec-ml-dse-policy.md),
[Hardware Search Training Environment](../spec-ml-dse-environment.md), and
[Hardware Search Policy Training](../spec-ml-dse-training.md).

## Learned Error Correction

Producing a correct mapping in one pass is hard. A one-shot decision commits
before its consequences are visible, so early errors compound, and it gets no
second chance on a problem it has never seen. Correcting a complete state is
easier to learn: the policy sees every violation and proposes the edit it
expects to help, and a wrong edit is only another state to correct. What it
learns is local, so it generalizes to fabrics and workloads beyond its
training.

Construction is learned in the same loop rather than as a separate stage.
Binding an unplaced element and moving a placed one are the same action, so
one policy builds the mapping from an empty start and keeps correcting it,
and a construction mistake is simply the next thing to correct. A separate
constructor would need its own action space, training signal, and handoff,
while its mistakes would still have to be corrected by the same loop. Every
result still passes the same deterministic verifier.

## Structural Representation

The policy learns the structure of the mapping itself, as one graph of
fabric, workload, and current placement and routing. Renumbering graph
nodes or reordering a workload describes the same problem and must not change
what the policy prefers. Graph size is not built into the environment: there
is no size cap, no padding, and no fixed action axis, so one policy applies to
problems of any size.

## Reproducibility

Reproducibility comes from the recorded path, not from the model. Learned
inference is not deterministic: thread counts, instruction sets, and sampling
can change a score or a choice between runs, and forcing them to agree would
cost speed and a second, hand-written implementation of the network. What
must be reproducible is the result. Every learned decision a published
result depends on is recorded, and applying a decision is deterministic, so
replaying the recorded decisions reproduces the result exactly, on any host,
without running the model. Work cut short by a deadline or a failure is
recorded as such rather than replayed. One
trained module then serves both training and deployment unchanged.

## Reward

The reward should favor better-performing and more efficient schedules, but
never at the cost of validity. A policy optimizes exactly what it is
rewarded for, so any exchange rate between quality and validity would
eventually be exploited into invalid schedules that look fast. Validity
therefore strictly dominates: every valid schedule outranks every invalid
one, and quality ranks schedules only among those of equal validity. Once a
valid schedule exists, the search keeps it and can only improve on it, so
pursuing quality never puts validity at risk. Efficiency work that cannot
change validity, such as route lengthening, runs once on the final valid
mapping instead of being an action, and the reward scores its result.

## Masking

The policy chooses only among valid actions. An invalid action teaches
nothing about the task, and a policy that must learn to avoid invalid
actions spends capacity and samples on that instead of on search. Masking
makes every step a real choice between moves that could change the mapping,
which improves both how fast the policy learns and how well it searches.

A mask should be computed, not stored, and as aggressive as the observation
allows. The structural part of validity, that a value is type-compatible with
the element and is not where the element already is, follows cheaply from
the observation, so the mask is computed natively for the element the policy
chose and no per-element mask or domain list occupies memory. Occupancy is not masked:
placing onto an occupied resource is still a legal move, an exchange or a
displacement whose occupant is placed again later. Masks narrow one step's
choices and never remove a legal value from a domain.

## Auxiliary Heads

Predicting other aspects of the task improves the task itself. Heads that
predict the terminal outcome, such as how many violations of each kind remain
and how good a feasible result will be, give the encoder dense, informative
targets that the sparse reward alone does not. The shared representation then
learns features that matter for the final mapping, and the main policy and
critic benefit.

Auxiliary learning must not interfere with the main task or with each other.
Each head owns its parameters and shares only the encoder. On the encoder,
each head's gradient keeps only what does not oppose the policy or a more
important head, and is bounded so it cannot overpower them. A helpful signal
passes; a conflicting one is removed rather than averaged in. Auxiliary heads
serve only training and are never part of the deployed policy.

## Monitoring

Training is an experiment whose results inform the next run. Logging the
statistics that explain learning, not only the final score, shows whether a
run is learning, where it is failing, and what to change next time.

* **Per head.** Every value and auxiliary head reports its explained variance
  and prediction error, and every actor factor reports its entropy. These
  show which part of the model is learning, which has stalled, and which has
  collapsed.
* **What helps learning.** Statistics that bear on the learning signal are
  logged with it: KL, clipping, gradient norms, exposure by data source and
  difficulty, and episode outcomes. They expose problems such as an
  unbalanced curriculum or an update that is too large while there is still
  time to act on them.
* **Broken down.** Statistics are reported by source, size, and curriculum
  stage, because an aggregate can hide a regression in one population.

## Performance

Training efficiency decides how much a policy can learn in a given budget.

* **Measure new episodes.** Per-episode work, such as building a starting
  state, is paid on every episode, so it is measured whenever episodes
  change.
* **Keep representations narrow.** Observation size, not model size, bounds
  how many episodes fit in memory. Static structure is shared rather than
  copied, and every representation uses the narrowest form that holds it
  exactly.
* **Use as much of the accelerator as possible.** Environments run on CPU
  env runners and learners own the accelerators. The training batch size is
  fixed by the recipe, so utilization comes from how the learner executes it:
  many graphs are packed into one batched graph per forward pass, and learner
  code is optimized so the accelerator spends its time on useful work rather
  than waiting on data movement or overhead.
* **Benchmark improvements.** A change is an improvement only when it yields
  more or better verified Mappings than the baseline in the same time.

### Correction Context Normalization

The context LayerNorm standardizes each row before applying learned affine
parameters. On the 8×8 to 32×32 fixtures, the four standardized log-count
columns range from 4.4 to 7.0 and carry 39–55% of the normalized row's norm.
On synthetic 427k-node log-count variants they reach 8.5 and 68%. Before the
affine transform, the magnitude of any standardized column is at most
√583, about 24.1. A real typed pool reached 16.3. The learned affine
parameters can exceed that bound. The global segment carries 14–40% of the
anchor input on the 8×8 to 32×32 fixtures and 12–33% on the synthetic
427k-node variants, compared with 4–15% on the fixtures before context
normalization. The shaping potential remains linearly recoverable from the
global segment with R² at least 0.989, compared with 0.907 under
per-segment normalization.

## Data

A policy is only as good as the data it trains on. Training data should be
representative of the evaluation data, covering the same kinds of fabrics,
workloads, sizes, and difficulty, but never the same problems, so evaluation
measures generalization rather than memorization.

Synthetic generation provides that data. It can produce as many high-quality
problems as training needs, in a controlled mix, so the pool is generated in
bulk before training rather than on demand. Training uses only synthetic
workloads, and real workloads are kept for evaluation alone. A result on real
workloads is then a fair measure of transfer, not of what the policy already
saw, and no near-copy of a real kernel is allowed into training.

## High-Level Hardware Search Actions

Deleting hardware, moving a binding, and rewriting a workload give the policy
choices with distinct consequences for the design. The resulting schedule
supplies the evidence needed for rewiring, resizing, and trimming capabilities.
Making each of those parameters a choice would multiply the action space and
make the policy rediscover decisions the hardware and Mapping owners can
derive from exact facts.

## Workload Membership In Hardware Search

Workload and root thread nodes carry membership through graph arcs. A
workload node holds its own floor margins, and its thread nodes anchor
System moves. The same features and relations apply at every workload
count, and caller enumeration has no effect on the policy inputs. An ordinal
would not transfer: its meaning shifts with the size of the workload set
and with how a caller enumerates it, while membership arcs and per-workload
node state mean the same thing at every count.

## Scoring The Settled Projection

A spare host can give a later move somewhere to land. Keeping it in the
editable design preserves that option. Scoring the verified settled
projection credits slack when the schedule creates it. This also avoids a
large improvement awarded only at termination when an unpriced prune
finally takes effect.

## Incumbent Reward

A move that worsens the current design can open a path to a better result.
Annealing's winning paths in the prior experiments often included such moves.
Reward based on the incumbent credits improvements to the design that could
actually be delivered. Detours spend work while leaving earned improvement
intact, and a terminal bonus is unnecessary.

## Shared Search Transition

All arms face the same action domain, closure procedure, derived parameters,
and scoring. This makes the equal-work comparison sensitive to how the
arms propose and accept actions. Giving an arm extra cleanup or different
work accounting would make its final result reflect those advantages as well.

## Hardware Search Feasibility Masks

Training and deployed search use the same native checks and pay the same
scan charges. Proving an owner refusal or a missing capability during a
scan saves transition work and concentrates proposals on choices that can
still close. A heuristic feasibility mask could hide the route to the
best feasible design. The checks do not count capability classes because
realization counts change when TechMapping selects a different cover, and
compute contexts and memory rows are shared across alternatives.

## Hardware Search Termination

In earlier experiments, the policy failed to learn when to stop when Stop
shared the distribution over ordinary actions. A separate Stop head ended
almost every training episode and was masked at evaluation. The work reservation and
available actions give training and deployment the same termination rules.

## Hardware Search Risks And Open Questions

* **System-scope work.** Affected workloads each need System PnR, and a
  shared Module change can require earlier closures to be repeated. Per-stage
  accounting and the carried-start comparison expose this cost. A curriculum
  that starts with one AccCore can reduce the initial training expense.
* **Projection cost.** Verifying each attempted slack decision can dominate a
  transition. A cache and equivalent batch verification with a serial
  fallback can reduce elapsed time. Projection work counts for every arm.
* **Analytic area.** The comparison optimizes a low-confidence area estimate.
  Reporting calibrated FPA and EDA results alongside it can expose
  improvements that depend on the analytic model's coefficients.
* **PnR view sensitivity.** Different PnR profiles leave different carried
  schedules. Transfer results show whether training across multiple views
  would help.
