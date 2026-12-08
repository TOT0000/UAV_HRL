# Manifest-driven comparison experiments

The additive `td3_dinkelbach_llm_explorer`, independent
`td3_dinkelbach_llm_explorer_wo_c10_penalty`, and isolated compact/annealed
`td3_dinkelbach_llm_explorer_v3` comparison methods and their live,
resume, evaluation, and offline-smoke commands are documented in
`docs/llm_explorer.md`.

`run_experiment.py METHOD` runs exactly one controlled trajectory method per
process. The registry keys are `td3_dinkelbach`, `ddpg_dinkelbach`,
`td3_ratio`, `ddpg_ratio`, `random_action`,
`td3_dinkelbach_no_task_potential`,
`ddpg_dinkelbach_no_task_potential`, `td3_dinkelbach_wo_ta`,
`td3_dinkelbach_dqn`, `td3_dinkelbach_ddqn`, `td3_dinkelbach_llm`,
`kkm_random_action_random_routing`,
`km_td3_dinkelbach`, `random_assignment_td3_dinkelbach`,
`km_ddpg_dinkelbach`, `ddpg_dinkelbach_wo_ta`,
`td3_dinkelbach_random_routing`, `td3_dinkelbach_dqn_wo_ta`, and the isolated
`td3_dinkelbach_rnd_collect` exploration collector. The RND method and its
checkpoint-driven, zero-noise trajectory collection workflow are documented in
`docs/rnd_collection.md`. Existing controlled methods do not allocate RND
networks or statistics. All other methods share
16 UAVs, the common Simulator and synchronous movement flow,
energy/delivery accounting, evaluation, and logging.

The added baselines are orthogonal configurations of that shared flow. The
`wo_ta` method keeps the 619-D/143-D layouts but zeros named task-assignment
observation fields. The controlled DQN method replaces safe-DDQN with a masked
standard DQN. `td3_dinkelbach_ddqn` keeps that method's full configuration but
uses masked online-network action selection with target-network evaluation for
its routing TD target. The combined random baseline uses K-KM, the common projected
continuous movement domain, and uniform random routing over each slot's current
effective mask. The assignment baselines use one FOV/COM KM round and two seeded
random FOV/COM rounds, respectively.

All assignment solvers exclude Search and Hovering. Below 0.99 coverage UAVs
0 and 15 are reserved for Search, while the other UAVs solve only discovered FOV
and COM service tasks; unassigned UAVs fall back to Search. UAV 0 is permanently
excluded from service assignment: it is Search plus GS gateway below the release
threshold and Hovering plus GS gateway after release. UAV 15 keeps the ordinary
reserved-Search lifecycle and may enter service matching at a subsequent new-RoI boundary after release. FOV raw utility
and COM raw capacity are each divided by the maximum feasible candidate of
their own task type in that matching call. Masked, dummy, completed, inactive,
and infeasible pairs do not enter either maximum. COM assignment uses the
canonical S2U reference capacity at the candidate's actual 3-D geometry when
the 3-D UAV-SR distance is at most 400 m and zero otherwise. The zero-capacity
out-of-range pair remains feasible and can be selected if no better real pair
exists. The capacity is
computed with `10 MHz / 24` from the sampled one-second A2G LoS/NLoS state and
the corresponding deterministic Rician/Rayleigh expected capacity. The fixed
reference remains available to non-assignment observation/channel paths but is
not used for assignment. A separate feasibility mask and
explicit dummy choices keep rows unmatched when no service task is available;
solver-only infinities never enter the domain utility matrix. K-KM builds one
complete normalized problem, then runs FOV, non-direct-SR COM, and direct-SR
COM rounds in that order. Both COM rounds reuse the same normalized matrix and
share one COM quota, so a UAV may hold at most one FOV plus one COM task. KM runs one combined FOV/COM round
and assigns at most one service task per UAV;
the former target-distance compatibility gate is disabled.

FOV assignment uses `visual_sensing.vs_geometry` through
`centralized_movement.fov_task_geometry`. Its raw utility is
`0.8 * coverage * min(I, 1) + 0.2 * G`, with
`G = min(1, b1 * relative_altitude / (horizontal_distance + epsilon))`.
Assignment eligibility is independent of current sensing validity: UAVs outside
the oblique range can accept a task and approach it. Existing target, altitude,
role and task-count checks still apply. Equal positive maxima normalize to 1.
The seeded random-assignment baseline uses `env.assignment_rng` and runs a
feasibility-only FOV round followed, when requested, by a COM round. It does not
build FOV/COM utility matrices; a first-round FOV UAV remains eligible for one
COM task. Equal dummy candidates are reported
as `dummy_1`, `dummy_2`, ... in deterministic row/ID order.

```powershell
python -X utf8 run_experiment.py td3_dinkelbach
python -X utf8 run_experiment.py ddpg_ratio --smoke
python -X utf8 run_experiment.py td3_dinkelbach_wo_ta --smoke
python -X utf8 run_experiment.py td3_dinkelbach_dqn --smoke
python -X utf8 run_experiment.py td3_dinkelbach_ddqn --smoke
python -X utf8 run_experiment.py kkm_random_action_random_routing --smoke
python -X utf8 run_experiment.py km_td3_dinkelbach --smoke
python -X utf8 run_experiment.py random_assignment_td3_dinkelbach --smoke
```

Each invocation creates a new leaf such as
`results/td3_dinkelbach/run-seed20260817-e354dbd-<unique-id>/`.
The scenario manifest, resolved config, per-episode CSV/JSONL history, metadata,
and checkpoints stay below that leaf. Existing run leaves are never reused.

The same simple runner infers method, seed, reward, agent, task-potential flag,
manifest, and formal configuration from an existing run:

```powershell
python -X utf8 run_experiment.py resume results/<method>/<run-id>
python -X utf8 run_experiment.py resume results/<method>/<run-id> --target-episodes 3000
python -X utf8 run_experiment.py evaluate results/<method>/<run-id>
```

Without `--target-episodes`, resume retains its exact existing horizon and
behavior. The option is the only supported horizon-extension entry point: its
value must exceed both the current planned horizon and the latest completed
full-resume checkpoint. The registry-selected method, seed, hyperparameters,
warmup, fixed exploration-decay contract, optimizer/replay state, Dinkelbach
state, safe-DDQN constraint state, RNG state, counters, and training-history
prefix are restored unchanged. The new horizon does not rescale either
exploration schedule.

An extension deterministically generates a new immutable training manifest
under `<run>/scenario_manifests/`. Before activation, its first N scenarios
must reproduce the previous N-entry manifest and canonical prefix hash exactly.
`resolved_config.json` switches to that manifest atomically and records the old
and new horizons, both manifest hashes, preserved prefix length, checkpoint,
and timestamp. The original manifest remains untouched. Existing model
checkpoints and evaluation outputs are never rewritten; periodic checkpointing
continues at the configured cadence and always includes the new target episode.

Evaluation defaults to the formal `ep_1500` checkpoint. Each invocation creates
`<run>/evaluation/ep_1500/<unique-eval-id>/`; results, metadata, its evaluation
manifest, and plots never overwrite a prior evaluation. `--smoke` explicitly
marks a non-formal evaluation and may be combined with
`--checkpoint-episode N` for lifecycle checks.

## Approved LLM state/reward comparison

The optional two-model offline comparison (`run_llm_review_design.py`) uses a
proposer, complete fixed-sample program validation, and an independent model
review without running the Lipschitz evaluator. Its limits, resume behavior,
and PowerShell examples are documented in
[`docs/llm_review_design.md`](docs/llm_review_design.md).

`td3_dinkelbach_llm` is an independent method and requires an explicit approved
artifact produced by `run_llm_design.py` or `run_llm_review_design.py`. It
copies the complete artifact into
the new run, records its content hash and beta, appends the artifact-defined
features to the unchanged 619-dimensional state, and stores the current-only
extra reward separately in replay. The existing reward is reconstructed at the
current Dinkelbach lambda and `beta * r_extra` is added exactly once for TD3
learning. Task metrics and the Dinkelbach update do not include this extra
reward. Baseline methods neither load an artifact nor start the candidate
worker.

The offline design command uses an unstructured OpenAI-compatible streaming
request (`stream=true`) for both Qwen and Gemma. It never sends
`response_format`; the prompt still contains the complete JSON contract and all
responses pass strict local parsing, staged validation, isolated execution and
fixed-pair scoring. `--connect-timeout` limits TCP/TLS establishment only
(default 30 s). After that succeeds, sending the request and waiting for
response headers use the backward-compatible `--timeout` inactivity limit;
the same limit applies between SSE bytes (default 600 s). `--total-timeout`
limits the entire request across connection, headers and stream receipt
(default 1800 s). `--worker-timeout` remains
an independent candidate-code limit. Generation transport failures are saved
and stop the run rather than being presented to the model as design feedback.

Each attempt writes the exact request before connecting, appends completed SSE
events to `stream_events.jsonl`, and flushes accumulated content and reasoning
to separate partial files. `stream_status.json` records completion signals,
finish reason, elapsed time, counts, cancellation or transport failure. A
stream is eligible for parsing only after a terminal `finish_reason` and
`[DONE]`; `length`, tool calls, blank content, interruption and timeout cannot
produce an approved artifact. Parsed candidates receive a machine-readable
staged report. Independent schema/static or runtime findings are deduplicated
and returned together in the next prompt with only the immediately preceding
candidate; checks whose prerequisites failed are explicitly marked not run.
The complete report stays on disk. If full feedback exceeds the context
budget, deterministic summaries retain distinct error codes, exception types,
candidate locations and representative cases, and record included/omitted
counts. Candidate JSON/code is never truncated; if it cannot fit with minimum
feedback, the run stops with `context_budget_exceeded`.

```powershell
python -X utf8 run_llm_design.py --fixed-sample results/llm_baselines/baseline-20260927T130708Z-ba4bf287 --base-url http://127.0.0.1:1234/v1 --model qwen/qwen3.5-9b --context-length 40000 --max-output-tokens 4096 --temperature 0.3 --seed 20260927 --max-attempts 5 --beta 1 --batch-size 128 --connect-timeout 30 --timeout 600 --total-timeout 1800 --worker-timeout 120
python -X utf8 run_llm_design.py --fixed-sample results/llm_baselines/baseline-20260927T130708Z-ba4bf287 --base-url http://127.0.0.1:1234/v1 --model google/gemma-4-e4b --context-length 40000 --max-output-tokens 4096 --temperature 0.3 --seed 20260927 --max-attempts 5 --beta 1 --batch-size 128 --connect-timeout 30 --timeout 600 --total-timeout 1800 --worker-timeout 120
```

```powershell
python -X utf8 run_experiment.py td3_dinkelbach_llm --llm-artifact <approved-artifact-directory>
python -X utf8 run_experiment.py resume results/td3_dinkelbach_llm/<run-id>
python -X utf8 run_experiment.py evaluate results/td3_dinkelbach_llm/<run-id> --checkpoint-episode 1500
python -X utf8 run_paper_evaluation.py td3_dinkelbach_llm --run-dir results/td3_dinkelbach_llm/<run-id> --suite fixed_roi --roi-counts 2 4 8
python -X utf8 run_paper_evaluation.py td3_dinkelbach_llm --run-dir results/td3_dinkelbach_llm/<run-id> --suite environment_size --environment-sizes-m 750 1000 1500 --roi-count 8
```

Resume and evaluation use the validated copy under `<run>/llm_artifact`, so the
original offline-design directory may be moved after training starts. Every
model-only and full-resume checkpoint also embeds the artifact. A changed hash,
different design (even with the same feature count), incompatible interface, or
missing approved status is rejected. The worker is persistent for the run; a
runtime candidate error writes the current input and error metadata under
`llm_runtime_failures/` and stops instead of clipping or falling back.

`comparison_experiment.py` remains available for manifest-driven evaluation,
design-dataset collection, aggregation, and exact-resume workflows.

## Service-only task assignment contract

The environment creates only Search, FOV, COM and Hovering task roles. It does
not reserve UAVs for connectivity, create virtual communication targets, or
alter assignment to repair a predicted topology. Packet forwarding remains a
generic multi-hop routing function available to every UAV under the unchanged
safe-DDQN, standard-DQN, vanilla-DDQN and random-routing contracts.

K-KM solves exactly three service stages at each assignment boundary: FOV,
COM for SRs currently outside the inclusive 100 m S2G boundary, then COM for
SRs inside it. The COM stages use one shared full utility normalization and one
COM quota. A UAV can therefore carry one FOV and one COM task, while each
service target is assigned at most once. KM solves one combined FOV/COM
matching and assigns at most one service task per UAV. Random assignment keeps
its seeded feasible-pair behavior. Search-to-Hover release does not introduce a
new service assignment boundary.

Assignment metadata records the service-only contract and role changes. It does
not contain task-role connectivity plans or target histories. Evaluation keeps
neutral routing and connectivity diagnostics and does not write a dedicated
Relay diagnostics artifact.
## Formal protocol

- 1,500 training episodes for the centrally configured seed `20260817`
- inclusive RoI count range 2 through 8
- 500 seconds per episode
- one projected movement command held across four synchronous 0.25-second
  movement/channel/routing substeps per one-second movement interval; each
  routing slot contains exactly fifty 5 ms fading blocks
- physical and effective routing masks recomputed in every routing slot for
  safe-DDQN, controlled DQN, controlled DDQN, and random routing
- safe-DDQN system-DVP target probability `0.05`, initial `lambda_cost=0`, and
  `eta_c=0.05`; every episode uses one frozen multiplier for both executed and
  target actions, then updates it once with
  `max(0, lambda_cost + eta_c * (system_violations / system_eligible_packets - 0.05))`.
  Both counts are unique packet counts and include pre-routing and routing-stage
  outcomes. If the system denominator is zero, the update is skipped and
  diagnosed. A pre-routing failure with no routing decision creates no cost
  transition but still affects system DVP and the multiplier
- all routing methods use the same shared slot reward:
  `timely_useful_bits_delivered_to_GS_in_slot / 10000`. The authoritative
  numerator is the same completed-packet quantity used by formal EE: full COM
  bits and generation-time coverage-weighted FOV bits. It is counted only on a
  timely GS completion, is neither clipped nor averaged, and is assigned to all
  16 routing reward transitions for that slot. Episode-level routing reward is
  the sum of the global slot values, not the sum of those 16 replay copies.
  Capacity, queue delay, deadline, and soft GS progress remain routing-state
  features and completed-hop diagnostics but no longer contribute separate formal reward terms. The soft GS
  progress is still
  `clip((d_3D(sender,GS) - d_3D(receiver,GS)) / 400 m, -1, 1)`; a direct GS
  action uses receiver distance zero and wait is exactly zero. Progress is
  diagnostic only. The action mask separately requires every physical edge
  to strictly approach the GS and lead through the current HOL-lock-constrained
  graph to the GS. Packet-path terminal cost attribution and
  the episode-level multiplier update are unchanged
- production FOV/COM deadlines `0.015 s`/`0.010 s`; completion at the exact deadline
  is timely
- production packet injection cutoff `499.985 s`, derived as the 500-second horizon
  minus the maximum production deadline
- every assigned FOV source has a deterministic fixed-interval generation clock
  only while canonical `fov_task_geometry` reports `sensing_valid_now=True`.
  Geometry, packet size, and capture coverage are evaluated at the actual
  generation event. Invalid intervals create no packets and reset that
  assignment clock; removal, ROI/task reassignment, rate change, and episode
  reset also discard old timing credit. Valid partial or zero coverage has no
  separate generation gate. Every generated FOV packet freezes
  physical size, raw image quantity, ROI/task identity and the authoritative
  overlap ratio as `capture_coverage_ratio`, clipped to `[0,1]`. The full physical
  `size_bits` remains the queue, service, and partial-hop load.
  Timely FOV useful bits are `size_bits * capture_coverage_ratio`; timely COM
  useful bits are the full `size_bits`. Training still drops unfinished packets
  at the target delay. Formal evaluation instead allows unchanged service after
  the target delay and counts a late complete delivery only in the all-delivery
  useful-bit numerator
- Search coverage is sampled and committed at every 0.25-second routing
  subslot. Search, COM-only, and Hovering UAVs are nadir Search coverage
  contributors; FOV and FOV+COM UAVs use the VS camera and contribute no Search
  footprint. Each subslot's unvisited, frontier, overlap, and `map_changed` use
  its immutable pre-commit bitmap. The frozen all-UAV samples update EMA once
  per one-second movement interval after coverage commit and before
  Search-to-Hover conversion, assignment, or state construction. No post-commit
  bitmap fallback is permitted. Routing state
  getters are pure reads. Full checkpoints persist EMA values, initialization,
  previous footprints, footprint/EMA markers, and EMA update count.
  SRs start 80 m from GS on a reproducible equiangular quarter arc and use a
  default speed of 1.5 m/s. SR routes omit the duplicated start point, include
  the exact target, and mark
  arrival on the update that consumes the final waypoint. The only mutable SR
  lifecycle fields are `assigned_gt_id` and `arrived`. A COM session activates
  at the immutable SR mission-assignment time, without requiring a COM UAV or
  connectivity. Packet generation continues at fixed 20 ms intervals
  (50 packets/s); the first packet is one full effective-rate interval after
  assignment. Load factors and rate overrides change the interval without
  catch-up credit. Each generated
  COM packet is immediately `qos_eligible=True` at SR generation, while
  `routing_eligible=False` until S2U completes. S2U completion changes only
  routing eligibility and never increments the QoS denominator again. SR
  timeout or terminal settlement is one formal E2E violation measured from
  generation time; without a routing transition ID it increments the explicit
  unattributed diagnostic and never writes safe-DDQN replay. These lifecycle
  fields, deterministic generation clocks, packet queues, partial-hop state,
  routing attribution state, and channel RNG lifecycle are represented in the
  full-resume contract. Checkpoints remain episode-boundary terminal snapshots;
  mid-episode checkpointing is explicitly unsupported.
- 100 evaluation episodes
- formal model checkpoint `ep_1500`
- TD3 noise, DDQN epsilon, and DDQN logits noise disabled in evaluation
- no network, optimizer, target-network, replay, or Dinkelbach update in evaluation
- direct-ratio methods store zero objective reward on every non-terminal
  movement transition and the single episode value
  `sum(timely useful Mbit) / sum(all-UAV mobility energy J)` on the terminal
  transition; movement constraint penalties remain transition-local
- Dinkelbach lambda starts at `0.0` and is fixed within each non-overlapping
  50-episode outer block
- after every complete block, lambda becomes
  `sum(timely useful Mbit) / sum(all-UAV mobility energy J)`; no scaling,
  clipping, or moving average is applied (1,500 episodes contain 30 complete
  block updates)
- propulsion energy uses the fixed `canonical-3d-quadrotor-v1` vector-power
  model and actual boundary-projected displacement; communication energy is not
  part of the EE denominator
- model-only checkpoint every 50 episodes, including exactly one final checkpoint
- full-resume checkpoint every 50 episodes, retaining only the latest two

### Optional routing-training diagnostics

Safe-DDQN training commands may add `--routing-training-diagnostics`. This does
not change action selection, replay insertion, optimizer scheduling, or random
number consumption. It writes one bounded JSON object per completed episode to
`routing_training_diagnostics.jsonl` in the run directory. Each row records the
global slot goodput/reward distribution and conservation check, replay and
optimizer update counts, TD3 warmup/update status, the episode multiplier, legal
`Q_r`, `Q_c`, `lambda*Q_c`, and safe-score distributions, argmax changes and
pairwise gaps, Bellman/TD-error/loss summaries, out-of-range cost-Q rates, and a
small deterministic set of representative cases. Missing observations are kept
distinct from measured zero. Resume truncates this append-only artifact to the
checkpoint episode before continuing, matching the other training logs.
The `*_transition_count` fields report rows currently retained in the circular
buffers. The `*_transitions_added` fields use the replay buffers' checkpointed
cumulative successful-write counters, so they remain per-episode write counts
after capacity is reached and old rows are overwritten.

For example, a 50-episode Windows diagnostic run using the formal seed and
unmodified warmup thresholds is:

```powershell
& "C:\Users\user\anaconda3\envs\LLM_HRL\python.exe" .\run_experiment.py td3_dinkelbach --episodes 50 --seed 20260817 --output-root C:\uav_llm_runs --routing-training-diagnostics
```

The diagnostic file is created below the printed run directory. At 50 episodes
the routing learner can have crossed its 1,000-transition threshold, while TD3
has not yet crossed its 10,000-joint-transition threshold; the recorded update
counts, rather than an episode-number assumption, are authoritative.

## Movement constraint-reward contract

Every method whose existing `task_potential_enabled` flag is true uses the
post-action immediate reward `r_base - P_C9 - P_COM`. C9 and COM both have
weight one. Both are averaged over the currently assigned pairs of their own task
type, and are not divided by 60 or by a dynamic movement-step count. C10
geometry, observations, feasibility checks, and diagnostics remain available,
but its movement-reward weight is zero for every comparison method. The
`no_task_potential` methods apply none of these penalties. Dinkelbach and ratio
methods retain their distinct base objectives.

The Search potential remains the global `mean(visited_bitmap)`, but its shaping
coefficient is zero. Search movement is owned by the shared deterministic
region/frontier Search Path Manager, not TD3 or DDPG. It emits one command per
one-second movement interval, holds it for all four routing slots, targets
120 m altitude, and uses normalized distance/direction criteria for frontier
ranking.

The shared image plane is 0.0156 m wide by 0.0235 m long. Search and VS use
explicit task-mode camera configurations. `SEARCH_CAMERA` has focal length
0.0175 m and produces a nadir rectangle at the UAV's actual altitude. Search,
COM-only, and Hovering UAVs update `visited_bitmap`. Discovery uses one current
footprint only: the analytic intersection of that map-clipped footprint with
the complete circular RoI, divided by the complete circular RoI area. The
inclusive threshold is 10%; there is no temporal accumulation. Empty or
invalid effective geometry fails closed.

`VS_CAMERA` retains focal length 0.035 m. `vs_geometry` aims at the assigned ROI
center and projects all four sensor rays onto its ground plane. FOV and FOV+COM
use VS mode and perform no Search sensing; COM-only and Hovering UAVs use the
nadir Search camera. UAV 0 uses
Search sensing while its task is Search and remains excluded from FOV/COM
assignment. Camera mode is derived from the current task types and has no
independent per-step state transition. Sensor width follows the tilt plane and
sensor height is cross-track; the polygon rotates with bearing (nadir
deterministically uses +x).
Continuous analytical circle/polygon intersection gives partial coverage.
ROI radius comes from the target object, defaulting to 80 m. Raw `I` is ROI
area divided by this same polygon area and can exceed one. Neither camera mode
has a minimum-resolution feasibility threshold.

VS assignment retains `0.8 * coverage * min(I,1) + 0.2 * G`.
`G = min(1, b1*z_relative/(d_horizontal+epsilon))`, where `b1=2*f/width`.
Outside `d_horizontal <= b1*z_relative`, or with invalid/singular rays,
`I=coverage=Q=0`. The exact inclusive range boundary has a horizontal corner
ray, so it is model-range-valid but sensing-invalid; G remains one. There is
no coverage threshold. The C9 penalty is `mean(1-G)` over assigned FOV pairs.
C10 is evaluated only for C9-valid pairs with finite `d_L,d_R`, as
`mean(1-clip(min(d_L,d_R)/(r_ROI+epsilon),0,1))`, where
`d_L=(h^2+d^2)/(b1*h+d)`,
`d_R=(h^2+d^2)/sqrt(b2^2*h^2+(1+b2^2)*d^2)`, and
`b2=2*f/image_length`; it remains a soft movement
constraint and does not change partial-coverage packet generation.

The independent traffic-model maximum is exactly 31,600 bits. Assigned VS uses
a 5 packets/s deterministic fixed-interval clock only during valid sensing,
retaining the injection cutoff. Invalid intervals do not generate or accrue
deferred credit. Each packet freezes `size_bits = 31600 * min(I,1)`,
`capture_coverage_ratio`, `capture_image_quantity`, `capture_roi_id` and
`capture_task_id`. Valid geometry must yield positive finite physical bits;
inconsistent geometry raises an error before credit or counters change. Timely
useful VS bits are physical bits times frozen coverage. COM generation starts
from the immutable SR mission-assignment time at 50 packets/s, whether or not a
COM UAV or usable first hop exists; the VS QoS denominator includes only
captures generated during valid sensing.

Enriched movement replay fields and the checkpoint-driven, no-training sampling
mode are specified in `docs/replay_sampling_contract.md`. The auxiliary fields
remain non-learning diagnostics; the authoritative actor/critic observation now
separately includes the fixed SR blocks described below.

For every assigned COM UAV-SR pair, the range penalty is
`max(0,(d_3D-380 m)/250 m)`; its mean is subtracted once with unit weight in
online and replay reward and remains linear above 380 m. The physical S2U range remains the separate inclusive
400 m boundary. A direct-S2G SR retains its assigned UAV COM task and therefore
still enters this readiness population. No duplicate C8
penalty is applied to routing links already governed by their action masks.

Each episode publishes `movement_reward_decomposition` with the delivered
Mbit, movement energy, Dinkelbach energy term, base objective, raw and applied
C9/C10/COM terms, final reward, COM pair samples, and out-of-range COM samples.
The applied episode penalty is the sum of the weighted per-step means; the
separate pooled-pair diagnostic is not multiplied by the step count. The
optional `--record-reward-steps` JSONL stream exposes the same
raw-versus-applied distinction during either training or evaluation without
changing simulation RNG or learning. Reward-step schema v3 keeps
`llm_extra_reward` as the raw approved-design value and records both the
runtime `llm_reward_beta` and `llm_extra_reward_weighted`; therefore
`final_training_reward` is exactly reconstructable as movement reward after
constraints plus weighted LLM reward, potential shaping and weighted RND bonus.

The movement auxiliary-reward contract is
`post-action-vs-com-mean-constraint-penalties-v17-com-linear380-250-weight1`. TD3 and DDPG
consume the same constraint definitions, random-movement methods publish the
same environment/reward contract, and `*_no_task_potential` methods set all
C9/C10/COM penalty weights to zero. In addition to UAV task/capacity fields, the
movement observation contains eight stable SR-ID slots. Each discovered mission
exposes current and known-target position, direct/support/waiting mode and
normalized SR FIFO backlog; dormant undiscovered SRs and padding remain all
zero. The movement state and joint action dimensions are 619 and 48; routing
state remains 143-D with the 17 action-wise GS-progress features in
UAV-0-through-UAV-15-then-GS order.

## Stochastic channel contract

Every registered method uses the same `Simulator`-owned channel lifecycle.
Equation (13), with `a=11.95`, `b=0.136`, elevation in degrees, and the 2 GHz
A2G carrier, supplies the Bernoulli LoS probability. At episode reset the state
is initialized before task assignment; it is then updated only at explicit
one-second movement boundaries. The sampled state selects conditional
`FSPL + 2 dB` LoS or `FSPL + 20 dB` NLoS loss. Equation (14)'s expected path
loss is retained only as a deterministic reference/diagnostic and is not used
after a state has been sampled. This is a one-second large-scale block-state
Monte Carlo approximation, not a claim that buildings physically change every
second.

S2G is selected when SR-to-GS 3-D distance is at most 100 m. It uses the ground
path-loss contract `38.46 + 40 log10(max(d, 1 m) / 1 m)` dB, the SR's 23 dBm
transmit power, and an independent mean-one exponential Rayleigh power gain
that is held for each 5 ms fading block. Outside that boundary the SR retains
its assigned COM UAV and attempts S2U only within the 400 m S2U range. When an
indirect SR remains more than 400 m from that UAV for one continuous second,
the method's complete assignment is trialled at the next movement boundary and
committed only if all service tasks remain assigned, at least one threshold SR
is reconnected, and every previously connected indirect SR stays connected.
The continuity timer is refreshed after every 0.25-second UAV movement and
again after each one-second SR movement. Random-assignment trials use their own
seed-derived stream; rejected trials consume that trial draw sequence without
advancing or rewinding the ordinary assignment stream.
An incomplete first hop
restarts from the full packet if its link type or receiver changes, while
retaining packet identity, deadline, FIFO order, and already-counted violation
status.

U2U links retain the directed sender-absolute-AGL, 3-D-distance, 2.4 GHz paper
path-loss model and are always LoS. U2U and sampled A2G LoS links use normalized
Rician fading with linear `K=10` (`10 dB`); sampled A2G NLoS links use normalized
Rayleigh fading. S2G uses its independent hard, inclusive 100 m Euclidean 3-D
range; S2U, U2G, and U2U retain the hard, inclusive 400 m range. Out-of-range
links have zero observable and service capacity, are absent from the physical
mask, and consume no FDMA bandwidth. Potential-link fading profiles are drawn
from their named streams before service filtering, preserving
policy-independent RNG draw counts. No `C_min`, outage/PER, HARQ, shadowing, or
retransmission model is added.

The range decision is frozen at the start of each 0.25 s routing slot and is
shared by all fifty 5 ms service blocks in that slot. Every registered method
uses this same channel, range mask, COM activation, packet-service, and
evaluation contract. `FOV_COM_PAIR_MAX_DISTANCE_M = 200 m` remains unchanged:
it is a horizontal task-target compatibility rule for pairing FOV and COM, not
a radio range.

Routing decisions remain every 0.25 seconds. Every UAV selects one physically
legal next hop, including UAVs whose queue is empty, and that action is held for
the entire slot. Empty observations keep HOL fields absent/zero rather than
inventing a packet. Before each decision the private
channel lifecycle vectorizes fifty 5 ms gains for every potential directed U2U,
U2G, and S2U link in fixed type/sender/receiver order, whether or not the link
will be selected. Separate named training/evaluation channel RNG streams make
these common random numbers independent of policy action counts. The routing
agent, task assignment, and movement observation never receive those future
samples: their CSI is the deterministic distributional expectation
`B E_G[log2(1 + mean_snr*G)]`, evaluated with cached order-64 Gauss-Laguerre
quadrature and normalized by link-type physical LoS-Rician reference capacity.

S2G draws no random channel values and therefore does not alter those streams.

After all routing actions are chosen, only S2G/S2U/U2U/U2G links with an actual
serviceable HOL packet share the common 10 MHz pool by equal FDMA. Empty
preselections reserve no bandwidth. Generation, full-hop completion, queue
emptying, and exact deadline crossing are event boundaries; after each such
change, bandwidth and capacity are recomputed only for future time while
reusing the current 5 ms block's cached gains. Full-band capacity is never
linearly scaled and no resource event draws new fading. A packet can complete
at any positive sub-block time. Complete-packet store-and-forward immediately
enqueues it at the receiver, whose already-held action may transmit it again in
the same slot. FIFO, partial-hop receiver locking, Wait, hop limits, and the
communication-energy model remain in force. Crossing the absolute 10/15 ms
deadline records the packet's late status without removing or reprioritizing
it. A GS completion at exactly the deadline is processed first and is timely;
later complete delivery remains eligible for movement goodput and EE.

Within one routing slot, the allocator also reuses an already computed
50-block capacity profile when link type, directed endpoints, exact allocated
bandwidth, path loss, and transmit power are unchanged. Average capacity and
slot service bits are cached with the profile. Returned arrays are isolated
copies. The bounded cache is cleared on a new slot, geometry/channel refresh,
episode reset, scenario reload, and checkpoint channel-state load; it is not
part of the checkpoint or experiment fingerprint. A reproducible short
benchmark, including an uncached test reference, is available as:

```powershell
python benchmarks/benchmark_active_link_capacity_cache.py --episode-seconds 5 --roi-count 8 --seed 20260817 --profile
python benchmarks/benchmark_active_link_capacity_cache.py --episode-seconds 5 --roi-count 8 --seed 20260817 --profile --disable-cache
```

Packet deadlines are indexed by absolute deadline within each episode. Packet
creation inserts one heap entry; delivery or terminal settlement invalidates it, and stale
entries are removed lazily with bounded compaction. Event-time deadline checks
use the heap minimum and run the historical UAV/SR/detached queue traversal
only when a deadline is due or deferred queue cleanup is pending. The index is
cleared on episode reset and is reconstructed from authoritative live packets
when requested; it is runtime-only and does not change the episode-boundary
checkpoint schema. The exact linear reference path remains available only as
a test/benchmark hook:

```powershell
python benchmarks/benchmark_packet_deadline_index.py --episode-seconds 5 --roi-count 8 --seed 20260817 --profile
python benchmarks/benchmark_packet_deadline_index.py --episode-seconds 5 --roi-count 8 --seed 20260817 --profile --disable-index
```

The 5 ms duration follows Ghazikor et al., *IEEE Transactions on
Communications* (2026), DOI `10.1109/TCOMM.2025.3650376`, for block-duration
scale only; its interference, queue, threshold, bandwidth, and K-factor models
are not adopted. Five milliseconds is a fixed block-fading approximation, not
an asserted exact coherence time for every link.

Episode initialization and every non-terminal one-second boundary use one
authoritative ordering. Episode objects and geometry are created first; the
canonical slot-0 SR movement then completes before interval-0 A2G state is
sampled exactly once and initial task assignment runs. At a later boundary, the
fourth routing slot and packet service finish, boundary UAV/SR geometry is made
current, and the next interval's complete A2G state is sampled once. The expired
slot profile is cleared by that state transition. Boundary task assignment and
movement `next_state` are then built from the new geometry/state. Constraint
penalties use the post-action geometry at that boundary. The next loop
iteration reuses the prepared state and projection mask.

Every all-UAV slot action receives one global monotonic transition ID. Reward
replay is written once per sender action and bootstraps to that sender's next
slot observation; only episode termination cuts bootstrap. Whenever a real
packet becomes HOL, including after a mid-slot S2U or U2U arrival, its use of
the held Send or Wait action attaches that transition ID to the packet path.
One action may therefore affect several packets and one packet may use several
UAV actions in the same slot. Independent packet-path cost rows prevent those
closures from overwriting one another. Earlier path rows have cost zero; timely
delivery closes the final row with terminal cost zero and a violation closes it
once with terminal cost one. The existing cost critic discount and masked
Double-DQN backup propagate that terminal cost through the path. An empty
action that affects no packet creates no cost row and cannot dilute packet DVP.
Packets with no routing decision still contribute to system QoS and the dual
update without fabricated replay credit.
Formal routing replay is one-step. Episode-terminal packet outcomes and costs
are settled before the ledger is drained.

Run one method and the configured training seed per training/evaluation job.
Evaluation episodes are averaged within the seed; additional explicitly run
seeds may be aggregated as independent trained-policy seed means
independent policies. The cross-seed report uses sample standard deviation and
the Student-t 95% interval `mean +/- t(0.975, n-1) * s / sqrt(n)`. For five
seeds, the critical value is approximately `2.776`.

## Scenario manifests

The `uav-hrl-scenario-v8` JSON schema records the split, manifest seed, episode
count, generation profile, generator/config fingerprint, content hash, permanent
gateway contract, and one entry per scenario. Schemas v1-v7 are obsolete and
must be regenerated. Each
entry contains its profile-aware ID and seed, GT/RoI data, UAV initial state,
SR initial state and deterministic motion primitive, and traffic/load
primitives.

The ground station is fixed at `(0, 0, 0)`. Canonical UAVs 0-15 start on the
fixed 4x4 Cartesian product of `x,y in {100,300,500,700}` in row-major order.
Every UAV still consumes exactly one deterministic
`z ~ Uniform(80,120)` draw and starts with 10,000 J. This is only an initial
geometry contract. UAV 0 is the permanent GS gateway. The single common movement
proposal/execution path applies a continuous, hard-only 3-D GS projection to
every movement method in training and evaluation. Every airspace-legal proposed
position at distance `<= 400 m` is retained exactly, including the full
`360-400 m` band. Only points beyond 400 m are projected to the inclusive hard
boundary. Feasible UAV altitude is retained and the horizontal component is
shortened to at most `sqrt(400^2 - dz^2)`, avoiding naïve radial scaling below
minimum altitude; the final point must also obey environment XY bounds. The
legacy 360 m soft radius remains metadata-only with
`gs_gateway_soft_radius_operational=false`. UAV 15 is not projected.
Replay records the executed net movement, state/channel/task geometry observes
the projected position, and propulsion energy uses the executed displacement.
The fixed movement warm-up remains 10,000 joint transitions.

Every manifest entry and formal preflight validates the finite 3-D initial
range graph using the common inclusive 400 m Euclidean 3-D boundary for U2G and
U2U.
At least one UAV must have a U2G edge and the GS connected component must
contain at least two UAVs. Validation uses range geometry, never positive
capacity, and runs before run-directory creation or learned-weight loading.
Failure reports the scenario ID, nearest U2G distance, U2G range, and the UAV
IDs in the GS component. The manifest generator and Simulator fallback share
the same canonical XY layout. Training, validation, test, and all 16 methods
therefore receive identical initial-geometry rules, although later movement
may disconnect the component.

Manifest generation uses local `random.Random` and
`numpy.random.Generator` instances. It does not consume global RNG state.
Train, validation, and test IDs/seeds are disjoint when generated with their
respective split names. Mixed and fixed-`num_GT` profiles also derive distinct
scenario IDs/seeds when the split and manifest seed are identical. JSON load
validates both the canonical content hash and the current environment
fingerprint.

Without `--num-gt`, a mixed manifest draws `num_GT` in the inclusive range
2–8. With `--num-gt N`, every episode uses the same supported value. Use one
fixed manifest across every compared method and trained seed for a Figure whose
x-axis is RoI/GT count.

The randomness audit separates:

- Exogenous scenario inputs: GT count/placement, UAV initial altitude/state, SR
  initial state/motion primitive, and traffic/load primitives.
- Agent/training randomness: network initialization, exploration, replay
  sampling/minibatch order, target-policy smoothing, and PyTorch/CUDA RNG.
- Channel randomness: one-second A2G state and 5 ms small-scale fading, with
  independent named training/evaluation streams and fixed potential-link draws.
- Policy-dependent outcomes, which are never stored in a manifest: task
  assignment, actions, coverage, discovery, FOV validity, sources, packets,
  routing decisions, and delivered bits.

FOV packet creation remains gated by policy-dependent UAV task assignment and
canonical sensing validity. COM packet creation is instead gated only by the
persistent SR mission assignment and continues through direct/support changes.
The manifest stores only the underlying demand primitive and no policy-dependent
coverage snapshot.

## Commands

Generate separate manifests (runtime artifacts should remain outside Git):

```powershell
python -X utf8 comparison_experiment.py generate-manifest --split train --manifest-seed 101 --episodes 1500 --manifest runs/comparison/manifests/train.json
python -X utf8 comparison_experiment.py generate-manifest --split validation --manifest-seed 202 --episodes 100 --manifest runs/comparison/manifests/validation.json
python -X utf8 comparison_experiment.py generate-manifest --split test --manifest-seed 303 --episodes 100 --manifest runs/comparison/manifests/test.json
python -X utf8 comparison_experiment.py generate-manifest --split test --manifest-seed 303 --episodes 100 --num-gt 4 --manifest runs/comparison/manifests/test-num-gt-4.json
```

Run the production-horizon (500-second) manifest smoke:

```powershell
python -X utf8 comparison_experiment.py smoke --training-seed 1 --output-dir runs/comparison/smoke
```

Collect deterministic centralized joint transitions for offline LLM design
analysis with the explicit, evaluation-only collector. This command currently
supports only `td3_dinkelbach`; every other controlled method is rejected during
preflight before checkpoint loading, Simulator construction, or output creation:

```powershell
python -X utf8 comparison_experiment.py collect-design-dataset --method td3_dinkelbach --split validation --manifest runs/comparison/manifests/validation.json --training-seed 20260817 --episodes 100 --checkpoint runs/comparison/td3_dinkelbach/train/<train-hash-8>/seed-20260817/checkpoints/models/ep_1500 --output-dir runs/design --reference-per-episode runs/comparison/td3_dinkelbach/evaluate/validation/<validation-hash-8>/seed-20260817/per_episode.csv
```

The collector writes to an isolated
`<root>/<method>/design/<split>/<manifest-hash-8>/seed-<seed>/` directory. It
uses the ordinary deterministic evaluation dataflow with no exploration or
action perturbation and never updates learning or Dinkelbach state. Its atomic
artifacts are `design_transitions.npz`, `design_dataset_metadata.json`, and a
design-local `per_episode.csv`/`per_episode.jsonl`. The NPZ stores each complete
619-D state, projected 48-D raw actor action, 619-D next state, terminal flags,
delivery/energy and potential reward components, checkpoint lambda, and
episode/step/scenario identity. Metadata records the authoritative state/action
schema from `centralized_movement.py`; it deliberately does not select
Lipschitz hyperparameters or compute a Lipschitz constant.

`--output-dir` is an output root. Train/evaluate commands derive collision-safe
run directories from method, manifest, split, and seed:

```text
<root>/<method>/train/<training-manifest-hash-8>/seed-<seed>/
<root>/<method>/evaluate/<split>/<evaluation-manifest-hash-8>/seed-<seed>/
```

An existing non-empty run directory is never overwritten. Training may reuse it
only with `--resume` pointing to a compatible checkpoint inside that exact run.
Evaluation reruns must use a different identity/root or explicitly archive the
old runtime output first.

Train and evaluate commands complete a read-only preflight before creating the
canonical run directory. The preflight validates the method, manifest
schema/hash/split/count, requested episode count, formal configuration, fixed
COM reference-capacity metadata, canonical identity, and applicable checkpoint
metadata. Evaluation
checks the model-only checkpoint metadata before loading weights. A failed
preflight creates no run directory, identity marker, history, or checkpoint and
does not initialize the simulator.

After preflight, `run_status.json` records atomic lifecycle transitions. Fresh
runs move through `PREPARING`, `RUNNING`, and `COMPLETED`. An execution exception
records `FAILED` with concise exception metadata; a fresh rerun remains blocked.
A matching exact resume of an interrupted/failed training run records
`RESUMING`, then `RUNNING` and `COMPLETED`. Completed evaluation directories
remain collision protected.

Train the formal seed and evaluate its episode-1500 model-only checkpoint:

```powershell
python -X utf8 comparison_experiment.py train --manifest runs/comparison/manifests/train.json --training-seed 20260817 --episodes 1500 --output-dir runs/comparison
python -X utf8 comparison_experiment.py evaluate --split test --manifest runs/comparison/manifests/test.json --training-seed 20260817 --episodes 100 --checkpoint runs/comparison/<method>/train/<train-hash-8>/seed-20260817/checkpoints/models/ep_1500 --output-dir runs/comparison
```

Resume uses a retained full checkpoint from the same canonical run:

```powershell
python -X utf8 comparison_experiment.py train --manifest runs/comparison/manifests/train.json --training-seed 20260817 --episodes 1500 --resume runs/comparison/<method>/train/<train-hash-8>/seed-20260817/checkpoints/full/ep_1450 --output-dir runs/comparison
```

Exact resume must select the latest valid full-resume checkpoint in the
canonical run. Requesting an older checkpoint is rejected if a newer valid full
checkpoint exists. If no newer valid full checkpoint exists, valid model-only
directories newer than the resume boundary can be artifacts of a previously
interrupted full save. They are moved, never deleted, to
`recovery/resume-from-ep_NNNN-<transaction-id>/models/`; the accompanying
`recovery_manifest.json` records source/destination paths, checkpoint metadata,
resume provenance, timestamp, and transaction ID. Reconciliation scans only
direct canonical `checkpoints/models/ep_N` children. Hidden, temporary,
incomplete, invalid, other-run, other-seed, history, and full-resume artifacts
are not quarantined.

Aggregate all seed directories below an evaluation root:

```powershell
python -X utf8 comparison_experiment.py aggregate --input-dir runs/comparison/evaluation --output-dir runs/comparison/aggregate
```

Exact-resume checkpoints validate the method fingerprint, training-manifest
relationship, training seed, the complete Dinkelbach block state, and its configuration.
Checkpoint schema v39 carries the service-only 619-D SR-aware contract and requires the
deterministic external region/frontier Search controller, zero Search shaping,
single-footprint complete-RoI inclusive-10% discovery, passive COM-only/Hover
coverage contribution, typed feasibility-only Random rounds, packet-path cost
linkage, direct 5% system-DVP dual updates, post-action movement constraints,
and task-type maximum-normalized assignment. Schema v38 and older are rejected
before weights or replay are loaded. Schema v29 removed the explicit
Relay task, its movement observation fields, potential, replay fields,
checkpoint metadata and diagnostics. The current schema requires
valid-sensing VS generation and assignment-local
rate credit in the canonical visual-sensing contract, alongside the 16-UAV action-wise-GS-progress,
continuous-hard-only-gateway,
independent 100 m S2G / 400 m S2U-U2G-U2U communication, permanent-gateway, coverage-weighted useful
goodput, boundary-aligned stochastic-channel,
movement/routing replay, utility/QoS, routing-ID causality/credit,
post-action VS/COM constraints plus soft-GS-progress
reward, GS-reachable initial topology, immediate VS/COM constraint penalties,
hard-range/COM-session, atomic-FOV, seed-ratio
aggregation, propulsion, and four-slot/fifty-block movement-channel contract.
Schema v38 and every older schema is rejected before weights or replay state are
restored and must be retrained; v29 receives an explicit retired-Relay-schema
error and no legacy checkpoint migration is attempted.
Model-only evaluation checkpoints also validate the visual version and complete
camera/coverage/packet/weight/validity configuration. Training and evaluation
metadata record the same configuration. Scenario manifests, seeds, CRN and
evaluation pairing are unchanged. `Simulator_KM` and `Simulator_Rand` remain
aliases of `Simulator`; all 16 registered methods share the same sensing APIs.
`Fov_model_phase.FovModel` remains a delegating compatibility facade used for
movement footprint dimensions, with no independent camera or VS formula.
The current schema
stores the 619/48/143 dimensions and service-only movement feature schema,
direct-ratio bit/J
objective, shared gateway/channel/packet contracts, active FOV capture-coverage
snapshots, raw/useful counters, inject buffers, adaptive routing lifecycle, and
FOV-EMA state. Canonical and environment-size scenario schemas are v13 and v14.
Schema-19 checkpoints use the
discontinuous 360-400 m soft
compression and must be retrained under the hard-only projection dynamics.
Schema-18 checkpoints use the previous split 200 m A2G / 400 m
A2A environment and older COM range-gap semantics, so they must be retrained.
Schema-17 checkpoints predate the permanent UAV 0 gateway,
assigned-source FOV generation, and useful-goodput numerator and must be
retrained. Schema-16 checkpoints use the prior sensing-only VS and capacity-only COM
reward semantics and must be retrained. Scenario v3 and schema-15 checkpoints
also remain incompatible with the current canonical initial-topology contract;
none are silently migrated. A partial
Dinkelbach block is persisted
exactly and resumes with
the same lambda, completed-episode count, numerator sum, denominator sum, block
index, input-validity status, and successful-update count. An incomplete final
block never triggers a forced update. Full-resume logging schema v2 separately
persists `lambda_used_log` and `lambda_after_episode_log`; a legacy ambiguous
single-lambda log is rejected for exact resume without changing model-only
checkpoint compatibility. Formal evaluation validates model-only type, schema,
619/48/143 dimensions, movement-agent/DDQN gamma, COM normalization, method/seed,
the formal core configuration before loading weights. The checkpoint's own
planned horizon may be smaller than the current run horizon only when
`total_episodes` is the sole formal-config difference, the checkpoint episode is
within both horizons, and its training-manifest hash equals the canonical prefix
of the current training manifest at the old planned horizon. All non-horizon
method, seed, model, optimizer, warmup, exploration, reward, QoS, energy,
channel, routing, and task contracts remain strict. A distinct validation/test manifest is expected; output
metadata records both training/evaluation manifest hashes and checkpoint
provenance, including the fixed Dinkelbach configuration and state. Evaluation
does not mutate that state.

Checkpoint directories are written through a same-parent temporary directory
and atomically renamed only after every file succeeds. A 1,500-episode run has
30 model-only checkpoints (`ep_0050` through `ep_1500`). Full-resume saves use
the same 50-episode schedule but retain only the latest two directories. If a
custom run ends off schedule—for example at episode 75—it saves episodes 50 and
75 exactly once. Retention never removes model-only checkpoints or files outside
that run's `checkpoints/full` directory. Formal evaluation always uses
`ep_1500`; test performance is not used to select a checkpoint.

## Metrics and artifacts

Every evaluation episode writes method/seed/scenario identity plus:

- canonical timely useful goodput and raw final-hop throughput in Mbit
- total mobility energy and `total_timely_useful_mbits / mobility_energy_j`
- FOV/COM timely deliveries and deadline violations
- FOV generated raw bits, timely delivered raw bits, timely useful bits, mean
  capture coverage, zero-coverage packet count, timely COM bits, and total timely
  useful bits
- canonical system-QoS eligible count, violation count/probability, isolated
  non-formal SR admission diagnostics, coverage, and found-GT ratio
- routing Waits, partial transmissions, and slot-budget violations

Zero or invalid per-episode energy produces an episode diagnostic EE value of
`0.0`, never NaN or infinity. Canonical aggregation treats a zero pooled
denominator as missing.
Each evaluation directory contains `per_episode.csv`, `per_episode.jsonl`,
`per_training_seed_summary.csv`, `per_training_seed_summary.json`,
and `run_metadata.json`. No explicit task-role diagnostics artifact is emitted;
neutral routing and connectivity diagnostics remain in their existing outputs.
Formal aggregation defaults to exactly five seeds and 100
rows per seed, requires identical scenario sets and compatible identities, and
rejects duplicate reruns or non-finite values. For smaller deterministic tests,
override `--expected-seed-count` and `--expected-episodes-per-seed` explicitly.
Canonical within-seed aggregation uses numerator/denominator sums for EE,
FOV/COM/ALL violation probability, and FOV/COM delay. Valid seed ratios receive
equal weight across seeds with sample SD and Student-t 95% CI; zero-denominator
seeds are missing. `canonical_aggregation()` in
`evaluation_aggregation.py` is the only statistical implementation. Generic
CSV/JSON canonical rows and paper JSON serialize or adapt the same returned
rows; writers do not recompute means, sample SD, valid-seed counts, or
Student-t intervals. The canonical JSON artifacts contain only those six
formal metrics, including their per-seed numerators, denominators, units,
schema, valid/missing seed counts, and CI provenance. The paper path consumes
only these canonical rows.

Generic `cross_seed_summary.csv` and `.json` use the independent
`uav-hrl-generic-cross-seed-aggregate-v4` artifact schema. They combine the six
`canonical_ratio` rows with 32 `descriptive_seed_mean` diagnostics. Descriptive
statistics first take the episode arithmetic mean within each training seed,
then give each valid seed equal weight with seed-level sample SD and Student-t
95% CI; missing seed values are excluded rather than replaced with zero. The
legacy `delay_violation_probability` row is a `canonical_alias` that directly
copies the canonical `(violation_probability, ALL)` result and records
`alias_of_metric`/`alias_of_task_type`; it is not independently calculated.
Consequently, the current 26-column episode metric registry produces 31 generic
rows per identity: six canonical, 24 descriptive, and one alias. CSV uses the
stable union of all row fields and JSON-serializes list/dict provenance. Method,
split, manifest, training seeds, and per-seed checkpoint fingerprints remain in
both generic formats. `aggregation_metadata.json` records the separate rules.
Existing `per_episode.csv` files can therefore be re-aggregated without
retraining.

Formal training uses `packet_outcome_artifact_mode=disabled` and
`collect_packet_outcomes=false`. It never retains a cross-episode list of raw
packet dictionaries; episode-local outcomes are released after the existing
QoS, timely-goodput, task diagnostic, reward, energy, and training-history
aggregates have been computed. `run_metadata.json` and the resolved config
record the mode, the in-memory collection flag, and the bounded collection
limit. Full-resume and model checkpoints contain no raw packet-outcome list.
The `bounded_memory` mode exists only as an explicit test/debug facility,
requires `collect_packet_outcomes=true`, and accepts at most 16 episodes. It is
rejected for formal or resumed training.

Every canonical training run writes canonical `training_history.jsonl`, its
derived tabular projection `training_history.csv`, and
`training_history_commit.json`. They contain one identical row per completed
episode with method/seed/training-manifest identity, finite reward, timely
goodput, mobility energy, and per-episode EE. Dinkelbach methods also record the
finite lambda used during that episode, the lambda after the episode, whether
an update occurred, update status, block index/position, and the block
numerator/denominator sums so far. Direct-ratio methods store those inapplicable
Dinkelbach fields as null rather than a fake lambda of zero. Boundary rows
record the completed block's sums and resulting lambda; the following episode
uses that new value. Invalid or non-finite block input, or a non-positive
denominator, records an explicit status and preserves the old finite lambda
while still completing the block. The commit file records identity, row count,
last episode, both SHA-256 hashes, and a transaction ID. JSONL and CSV are
replaced from one normalized row set, and
the commit marker is replaced last; readers reject partial or hash-inconsistent
transactions. The full checkpoint embeds the canonical rows. Exact resume can
repair an interrupted dual-format transaction from those checkpoint rows,
validates any committed prefix, truncates to the checkpoint boundary, and then
continues without duplicate episodes. A fresh run never silently accepts
partial history. `run_metadata.json` records the history files, canonical
format, row count, last episode, and identity.

The legacy `HRL_task_aware.py --mode smoke` and explicit
`--mode train --episodes N` interfaces remain available. Its optional legacy
training CSV names the corresponding columns `lambda_used` and
`lambda_after_episode`; it no longer emits an ambiguous `lambda` column.

## Semantic paper evaluation and figure build

The single-run paper CLI remains one method per invocation and never trains or
resumes a model. Learned methods use the completed formal `ep_1500` checkpoint by
default; explicit diagnostic selectors may use an existing intermediate
checkpoint from a longer completed run. The pure
random `kkm_random_action_random_routing` baseline must omit `--run-dir`; it
loads no model, creates no fake `models.pt`, and records
`checkpoint_required=false`.

Each production paper sweep point streams its raw packet diagnostics directly
to `packet_outcomes.jsonl`, flushing one complete episode before starting the
next. The in-memory all-episode artifact field remains disabled. Every JSONL
record contains `scenario_id`, the episode packet summary, the original raw
`packet_outcomes`, and
`artifact_schema_version=uav-hrl-packet-outcomes-jsonl-v7`. The collection
mode, artifact schema, output path, and written episode count are recorded in
metadata. Writer/open/serialization errors fail the evaluation, and the stream
is closed on both successful and exceptional exits.

Training and formal evaluation use
`packet_deadline_policy=continue_until_episode_end_v1` for every method.
The target delay still classifies a complete GS delivery as on-time or late,
and a late delivery counts as one delay violation, but the packet keeps its
  normal FIFO position and may continue over S2G/S2U/U2U/U2G links until delivery or
episode-end settlement. Queue capacity, hop limits, and other non-time limits
remain active. The primary movement goodput, replay reward, Dinkelbach
numerator, training/evaluation EE, and paper EE plots use all completely
delivered useful bits (on-time plus late) divided by UAV movement energy.
Safe-DDQN routing reward uses shared timely-plus-late complete GS delivery;
late delivery still produces the independent deadline-violation cost, and
sender-local signed GS-distance progress for completed U2U/U2G hops remains
diagnostic. Per-episode outputs retain
`timely_energy_efficiency_mbit_per_j`, `total_timely_useful_bits`,
`total_late_useful_bits`, and `total_all_useful_bits`; fields containing
`timely` never include late delivery. FOV useful bits in both classes use the
coverage snapshot frozen at packet capture, while partial final-hop traffic is
excluded from both EE numerators.
`routing_wait_seconds` records actual held-Wait time through the end of each
routing slot, including time after the target delay under the formal continued-
delivery policy. A late complete delivery increments the eligible delay-
violation count once but does not increment `deadline_drops`.

Per-episode rows and run metadata persist both `packet_deadline_policy` and
`primary_energy_efficiency_definition_id`. Aggregation rejects unknown or mixed
policy/EE identities and verifies, with floating-point tolerance, that complete
useful bits equal timely plus late useful bits. Historical CSVs without the new
complete-delivery columns remain identified as deadline-drop/timely-EE data;
compatibility backfills do not relabel them. Current paper plotting accepts only
the v6 continued-delivery/complete-EE format. Historical v5 paper results must
be redrawn with the corresponding legacy plotting code.

First-generation LLM-Explorer training uses global, one-based episode numbers
for its full analysis-plus-guidance schedule. After the existing warmup and
previous-feedback checks, every training episode performs both the analysis and
numerical-guidance requests. There is no later 1/2/4 episode thinning and no
reuse of prior movement bias or routing weights as a substitute for a fresh
request. The separately versioned v3, TD3-only, and state-rule Explorer methods
retain their own existing schedule contracts. Evaluation never calls the LLM.

Movement replay action v11 is the independent final normalized policy command
after exploration noise, LLM bias, canonical projection, and movement masking,
captured before environment execution. Search-controlled UAV blocks remain the
neutral hover action. Actual displacement and its inverse-normalized action are
diagnostics only; next state, reward, complete delivery, energy, and constraint
values still come from physical execution. Full-resume checkpoints containing
the pre-v11 inverse-displacement replay action are rejected for exact resume;
otherwise-compatible model-only checkpoints remain usable for evaluation.

The canonical evaluation suites are `training_ee_vs_episode`,
`uav_trajectory_snapshots`, `task_type_delay_vs_arrival_rate`,
`task_type_delay_violation_vs_target_delay`, and `fixed_roi`. Deprecated
`fig*` aliases are accepted only by internal Python compatibility boundaries;
they do not appear in CLI help, output paths, or metadata.

```powershell
python -X utf8 run_paper_evaluation.py td3_dinkelbach --run-dir results/td3_dinkelbach/<run-id> --suite uav_trajectory_snapshots --manifest runs/comparison/manifests/trajectory-test.json --target-uav-id 0
python -X utf8 run_paper_evaluation.py td3_dinkelbach_random_routing --run-dir results/td3_dinkelbach_random_routing/<run-id> --suite task_type_delay_vs_arrival_rate --manifest runs/comparison/manifests/test.json
python -X utf8 run_paper_evaluation.py td3_dinkelbach --run-dir results/td3_dinkelbach/<run-id> --suite task_type_delay_violation_vs_target_delay --manifest runs/comparison/manifests/test.json
python -X utf8 run_paper_evaluation.py td3_dinkelbach --run-dir results/td3_dinkelbach/<run-id> --suite fixed_roi
python -X utf8 run_paper_evaluation.py kkm_random_action_random_routing --suite fixed_roi --manifest-seed 20260817
```

`uav_trajectory_snapshots` also accepts the registered checkpoint-free
`kkm_random_action_random_routing` baseline.  It uses the same K-KM assignment,
projected random movement, random routing, manifest, routing mode, and task
reassignment lifecycle as ordinary evaluation; do not pass `--run-dir` or a
checkpoint selector for this method.  `--roi-count`, `--episodes`,
`--episode-seconds`, `--task-reassignment-trigger-mode`,
`--task-reassignment-interval-seconds`, and `--routing-mode` are available to
both learned and pure-random trajectory runs.

The optional `--collect-delay-diagnostics` observer writes
`delay_diagnostic_summary.json`, `hol_blocking_events.csv`, and
`violated_packet_context.csv` beside the ordinary trajectory and packet
artifacts.  The observer records physical reachability, routing-mode
reachability, actual legal next hops, first deadline-violation context, and
deadline-clipped exposure behind a blocked HOL packet.  These are
observational associations, not causal labels; the switch is off by default
and neither changes actions nor samples randomness.

Diagnostic schema v2 clips route-loss, recovery and before-first-service flags
to the earlier of the packet deadline and its first violation. A recovery must
follow a loss in the same UAV queue segment; an initially disconnected packet
that gains a route is not itself a recovered mid-queue loss. A downstream
violation counts only if the packet joined the blocked queue before its first
violation, with positive exposure before its deadline. Deadline-time packet and
HOL partial-transmission fields include service up to that instant. Connectivity
is initialized at queue entry and refreshed only for nodes whose reachability
changes; blocked-queue arrivals update membership without rescanning the backlog.
The summary also separates physical disconnection, mode-excluded physical paths,
and existing mode-compatible paths at the first violation. The recorded next-hop
list is the sender's held slot-selection mask, which can belong to an earlier
HOL after a mid-slot turnover, and is not a fresh per-packet route decision.

The environment-size sweep evaluates the same frozen policy and task/routing
contracts on square maps of 750, 1000, 1250, 1500, 1750, and 2000 metres. It
uses one fixed RoI count (8 by default) and never forms a map-size/RoI Cartesian
product:

```powershell
python -X utf8 run_paper_evaluation.py td3_dinkelbach `
  --run-dir results/td3_dinkelbach/<run-id> `
  --suite environment_size

python -X utf8 run_paper_evaluation.py kkm_random_action_random_routing `
  --suite environment_size `
  --environment-sizes-m 750 1000 2000 `
  --episode-horizons-s 60 120 240 `
  --roi-count 8
```

`--environment-size-m` and `--environment-sizes-m` are mutually exclusive;
duplicates in the plural form are removed while preserving order. The suite
accepts `--roi-count` only. It rejects `--roi-counts`, so each run has exactly
one RoI count across all selected map sizes.

`--episode-horizon-s` and `--episode-horizons-s` are mutually exclusive and
apply only to this suite. Values are positive integer seconds greater than the
maximum 15 ms packet deadline. The runner evaluates the full map-size by horizon
Cartesian product and prints the point and episode count before execution. A
60-second point keeps the historical `map_<size>m` ID; other horizons append
`_t<horizon>s`.

The frozen checkpoint was trained with a 60-second horizon. Evaluating another
horizon is recorded as a zero-shot `episode_horizon` shift and does not relax
checkpoint architecture, method, or provenance validation. The movement loop,
terminal finalization, trajectory bounds, and four routing slots per second use
the point horizon. Packet injection ends at `horizon - 0.015 s`, and the
movement-state remaining-time scalar is `(horizon - elapsed) / horizon`.
Horizons for a common map reuse the same scenario manifest, scenario IDs, and
initial conditions; their evaluation configuration fingerprints remain
distinct.

Search timing diagnostics are an opt-in extension of this same suite:

```powershell
python -X utf8 run_paper_evaluation.py kkm_random_action_random_routing `
  --suite environment_size `
  --environment-size-m 1500 `
  --episode-horizon-s 3 `
  --episodes 1 `
  --collect-search-diagnostics
```

Each point then streams one `uav-hrl-search-diagnostics-v2` JSON object per
one-second movement interval to `search_diagnostics.jsonl`. Episode and
interval indices are zero-based; `time_seconds` is the actual post-commit time,
so the first row is 1.0 seconds. The row uses the canonical frozen pre-commit
visited bitmap and the same clipped `FovCoverageTransition` footprints that are
committed by the simulator. It records coverage and discovery before/after,
actual Search coverage contributors, their post-movement position and executed
3-D displacement, and per-UAV footprint-sample/new-cell counts. The legacy
field name `search_uav_ids` means all Search coverage contributor IDs (Search,
COM-only, and Hover), never FOV or FOV+COM IDs.

For subslot footprints `F_(u,k)` and the interval-start visited set `V`, each
subslot has `gross_k = sum_u |F_(u,k)|` and
`overlap_k = gross_k - |union_u F_(u,k)|`. Interval gross and simultaneous
overlap are the sums across the four subslots, so cross-subslot revisits are not
simultaneous multi-UAV overlap. Interval union is the unique union across every
contributor and subslot; new union is its unique portion outside `V`, and
historical revisit is `(union - new_union) / union`. Per-UAV
`footprint_cell_count` is the four-subslot cell-sample total while
`new_cell_count` is unique relative to `V`. A zero denominator yields zero. The
artifact does not contain bitmaps or heatmaps. Collection is
evaluation-only and disabled by default. Enabling it adds only the streaming
artifact and diagnostic metadata; canonical per-episode metrics and aggregates
remain unchanged.

The checkpoint training domain remains 1000 m by 1000 m. In the
`environment_size` suite, the GS remains at the origin and the canonical UAV
IDs, 4-by-4 grid structure, and sampled altitudes remain unchanged. Horizontal
UAV coordinates use `min(map_size_m / 1000, 1.9)` times the canonical
`{100, 300, 500, 700}` metre coordinates. The 1.9 cap gives a 380 m horizontal
grid spacing at 2000 m, and each generated episode must pass the existing
inclusive 400 m three-dimensional graph validation with all 16 UAVs connected
to the GS component. SR teams start at the selected map's boundary midpoints,
and radius-80 m RoIs use paired latent layouts. For each manifest seed,
episode, RoI count, and RoI ID, schema v10 retains the v9 exogenous RNG stream
and first generates the layout in
the legal `[80, 670]` area of the canonical 750 m reference map. It maps each
coordinate to a legal target-map coordinate with
`80 + ((x_750 - 80) / (750 - 160)) * (L - 160)`. The latent RNG seed is
independent of `L`; map size remains part of the scenario ID, manifest hash,
configuration fingerprint, and provenance. Thus sizes compare the same
normalized layout while remaining distinct scenarios.
The visited bitmap and explorer map resize with the environment. Policy input
dimensions remain unchanged because the aggregate coverage grid keeps its
fixed shape and coordinates are normalized by the current environment width
and height. The map size is not appended to the policy observation.

Environment-size manifests use scenario schema `uav-hrl-scenario-v10` and
reject the old v9 fixed-coordinate deployment instead of reinterpreting it.
The deployment strategy, scale, episode positions, connectivity result, and
gateway distance participate in manifest identity, fingerprint, hash, and
evaluation provenance. Existing fixed-RoI and training manifests remain
byte-compatible v8 artifacts. Suite metadata uses
`environment_size_sweep_evaluation` and reports whether it
contains any zero-shot point. Each point is authoritative: only 1000 m at 60 s
is the in-distribution baseline. Other sizes record `map_size`, other horizons
record `episode_horizon`, and a point can record both shift types. Metadata also records the 1000 m training
environment, selected evaluation size, `new_training_started=false`, and
`environment_size_observed_by_policy=false`. Checkpoint schema and training
configuration are unchanged, so existing compatible 1000 m checkpoints load
without being treated as newly trained models.

Fixed-RoI evaluation remains backward compatible: without checkpoint or RoI
selectors it loads `FORMAL_CHECKPOINT_EPISODE` and evaluates RoI 2 through 8.
Explicit selectors enable diagnostic checkpoint-progress evaluation without
changing simulator, frozen-policy, packet, energy, or aggregation semantics:

```powershell
python -X utf8 run_paper_evaluation.py td3_dinkelbach --run-dir results/td3_dinkelbach/<run-id> --suite fixed_roi --checkpoint-episode 500 --roi-count 4
python -X utf8 run_paper_evaluation.py td3_dinkelbach --run-dir results/td3_dinkelbach/<run-id> --suite fixed_roi --checkpoint-episodes 500 1000 1500 --roi-counts 2 4 8
```

The singular and plural forms are mutually exclusive. Selected checkpoints
must exist below `checkpoints/models/ep_NNNN`, match their metadata episode and
method/model contracts, and satisfy checkpoint episode <= checkpoint planned
horizon <= current run horizon. An older planned horizon additionally requires
canonical training-manifest prefix compatibility.
Evaluation and sweep metadata expose the checkpoint/current planned totals,
whether the monotonic extension policy was used, its allowed field list, both
training-manifest hashes, and the prefix-compatibility result.
Only `N == FORMAL_CHECKPOINT_EPISODE` is marked formal; earlier checkpoints are
labelled `diagnostic_checkpoint_progress_evaluation` and still use frozen
weights, disabled exploration, and no replay or optimizer updates.

Use the generic batch CLI for multiple training runs. It infers every method
from each run's resolved config and builds the full dynamic Cartesian product:

```powershell
python -X utf8 run_checkpoint_roi_sweep.py `
  --run-dir results/td3_dinkelbach/<run-id> `
  --run-dir results/ddpg_dinkelbach/<run-id> `
  --checkpoint-episodes 500 1000 1500 `
  --roi-counts 2 4 8 `
  --episodes 100 `
  --episode-seconds 60 `
  --manifest-seed 20260817 `
  --output-root results/checkpoint_roi_sweeps
```

The runner validates all runs, checkpoints, fingerprints, RoIs, and output
paths before starting the first simulation, prints the complete plan and total
point count, then executes sequentially. It generates exactly one canonical
test manifest per selected RoI and reuses that manifest hash and scenario-ID
set across every method and checkpoint at that RoI. Different RoIs intentionally
have different manifests. Each batch directory contains
`checkpoint_roi_sweep_metadata.json`, `checkpoint_roi_sweep_summary.csv`, and
`checkpoint_roi_sweep_summary.json`; point paths include method, training-run
ID, checkpoint episode, and RoI. A failed point is marked failed, later points
remain pending, and already completed point outputs are preserved.

The trajectory manifest contains exactly the requested evaluation episode
count (one by default). Its artifact records all 16 UAVs and paths, explicit
target UAV and phase, RoIs/detection, SR paths, GS, actual selected U2U/U2G
links, sensing footprint geometry, requested/actual times, scenario identity,
method configuration, checkpoint provenance, and Git SHA.

Checkpoint provenance is deliberately split into three fields. The existing
`checkpoint_metadata_fingerprint` remains the SHA-256 of the canonical
checkpoint metadata and retains its previous schema and meaning.
`checkpoint_models_sha256` is a streaming SHA-256 of the exact `models.pt`
bytes after the file has passed a structural PyTorch-ZIP integrity check.
`checkpoint_artifact_fingerprint` is the SHA-256 of this canonical JSON object
(serialized with sorted keys and compact separators):

```json
{
  "schema": "uav-hrl-checkpoint-artifact-v1",
  "checkpoint_metadata_fingerprint": "<metadata sha256>",
  "checkpoint_models_sha256": "<models.pt sha256>"
}
```

The hash path never calls `torch.load()` and reads `models.pt` in bounded
chunks. Missing, empty, corrupt, truncated, or replaced payloads fail closed.
Learned paper evaluations persist all three fields in top-level metadata, each
evaluation point, each point's `run_metadata.json`, and every trajectory
artifact. The figure builder recomputes all three from the selected checkpoint
and requires exact agreement in those layers, the resolved specification, the
method-to-checkpoint map, and final figure metadata. Pure-random methods require
the checkpoint path and all three fields to be null. For schema-v10
checkpoints, evaluation derives the payload and combined hashes from the actual
`models.pt`; schema-v9 checkpoints are rejected under the causality/QoS
contract above. Newly generated paper artifacts without the complete
provenance triplet are intentionally rejected.

Each sweep point writes per-episode data plus `aggregated_plot_data.csv/json`.
Its metadata also persists the actual manifest path and canonical hash,
scenario IDs, evaluation count/horizon/seed, 16-UAV count, and fully resolved
traffic-rate/deadline/cutoff overrides. The deadline-violation (Fig. 6) sweep
uses a scoped `497.0 s` packet-injection cutoff so its maximum `3.0 s` deadline
can resolve within the 500-second horizon; other training and evaluation suites
retain the production `499.985 s` cutoff, while environment-size points use
their selected horizon minus the maximum 15 ms deadline.
Within each training seed, delay is total delivered E2E delay divided by total
delivered packet count. FOV and COM violation rows remain diagnostics. The
formal `ALL` seed row pools the two raw violation counts over the two raw
eligible counts, and Fig. 6 reads only `ALL` while labeling the task whose
deadline is swept. Across seeds, valid seed ratios are equally weighted with a
Student-t interval. A delay with no
delivered packets, or violation probability with no eligible packets, is
`null` with `missing=true`. EE
comparison points use each seed's summed complete useful Mbit (timely plus late
complete delivery) divided by summed mobility joules, followed by the same
equal-weight cross-seed rule. Timely EE remains available separately in the
per-episode and seed-summary artifacts.

Every non-trajectory point retains the following six canonical aggregate rows,
keyed by `(method_id, point_id, metric, task_type)`:

```text
energy_efficiency_mbit_per_j / null
average_e2e_delay_seconds   / FOV
average_e2e_delay_seconds   / COM
violation_probability       / FOV
violation_probability       / COM
violation_probability       / ALL
```

Environment-size points use the versioned
`uav-hrl-environment-size-aggregate-v2` extension and append five rows, for
eleven rows total. Readers continue to accept historical v1 ten-row artifacts:

```text
timely_throughput_kbit_per_s / null  (kbit/s)
mobility_energy_j_per_episode / null (J/episode)
roi_discovery_ratio         / null   (ratio)
terminal_coverage_ratio     / null   (ratio)
all_rois_discovered_probability / null (probability)
```

Within a seed, timely throughput is summed `total_timely_useful_bits` divided
by 1000 and by summed actual episode horizon seconds. Mobility energy is summed
`total_mobility_energy_j` divided by episode count. Discovery and coverage are
the arithmetic means of the terminal `found_GT_ratio` and terminal global
visited-bitmap `coverage`. The `all_rois_discovered_probability` row is the
fraction of episodes in which all
RoIs were found. Per-episode diagnostics also record the discovered count,
final discovery ratio, all-discovered flag/time, and deterministic first
discovery time by RoI. The resulting seed values receive equal weight, the
same sample standard deviation, and the same Student-t 95% interval as the six
canonical rows. Missing fields, non-finite values, non-positive horizons, and
ratios outside `[0,1]` fail validation. Historical six-row artifacts and all
fixed-RoI outputs retain their existing contract.

The shared canonical formulas live in `evaluation_aggregation.py`;
`paper_metrics.py` adapts and validates these rows. Before figure-specific
filtering, the builder rejects missing,
duplicate, extra, or semantically invalid rows (including rows unused by the
requested figure). It then requires exact canonical agreement among the
top-level `aggregated_plot_data.json`, the union of all point-level aggregate
files, and a fresh recomputation from every point's `per_episode.jsonl`.
Numerator, denominator, value, unit, and missing status are all checked. Delay
with no delivered packets and violation probability with no eligible packets
remain missing rather than becoming fake zeros; violation numerators may not
exceed their denominators.

The figure spec explicitly maps training and evaluation directories:

```json
{
  "target_uav_id": 0,
  "training_runs": {
    "td3_dinkelbach": {"run_dir": "results/td3_dinkelbach/<run-id>"}
  },
  "evaluation_runs": {
    "uav_trajectory_snapshots": {
      "td3_dinkelbach": {"evaluation_dir": "results/paper_evaluations/uav_trajectory_snapshots/td3_dinkelbach/<evaluation-id>"}
    },
    "fixed_roi": {
      "td3_dinkelbach": {"evaluation_dir": "results/paper_evaluations/fixed_roi/td3_dinkelbach/<evaluation-id>"}
    }
  }
}
```

For `--figure all`, include every required method mapping listed in
`paper_figure_registry.py`. The builder validates exact methods, formal
checkpoint/no-checkpoint provenance, sweep values, units, and common scenario
manifest hashes before rendering. It reloads every manifest and inspects the
actual `ep_1500/metadata.json` plus `models.pt` without loading weights, then
recomputes and compares the canonical checkpoint fingerprint. It never starts
training.

```powershell
python -X utf8 build_paper_figures.py --spec paper_runs.json --figure all
python -X utf8 build_paper_figures.py --spec paper_runs.json --figure training_ee_vs_episode
```

All twelve semantic figures produce PNG, PDF, source CSV, source JSON, and a
resolved semantic specification in a collision-safe
`results/paper_figures/<timestamp>_<git-sha>/` directory. Every formal output
contains exactly one axes. The four trajectory times, three EE comparisons,
and two arrival-task charts are standalone files; deprecated family aliases
expand to those files and never emit a composite. See
`docs/legacy_figure_inventory.md` for Drive file IDs, content fingerprints,
screenshot references, visual contracts, and intentional changes.

Each standalone trajectory JSON uses schema
`uav-hrl-standalone-trajectory-v1` and contains the complete scene needed for
an independent redraw: requested/actual time and phase, scenario/manifest and
checkpoint provenance, Git SHA, GS and ground targets, all 16 UAV snapshots and
their assignments, every UAV path truncated at the selected actual time, SR
snapshots and truncated paths, active links, sensing coverage, camera, axes,
labels, and registry style. Its long-form CSV uses `record_type` values
`uav_path`, `uav_snapshot`, `sr_path`, `sr_snapshot`, `ground_target`,
`ground_station`, `active_link`, and `sensing_coverage`. Rendering that JSON
does not reopen the evaluation artifact; titles use the actual time and phase,
and FOV assignments keep the legacy display label `VS`.
