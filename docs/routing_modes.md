# Routing modes

Select the routing reward and next-hop candidate contract independently of
task reassignment with `--routing-mode` when starting a new training run.

| Mode | Routing reward | Candidate forwarding links |
| --- | --- | --- |
| `gs_reachable` (default) | Shared timely plus late complete useful bits delivered to GS / 10000 | Physical links, strictly closer to GS, with a lock-compatible path to GS; existing mutual-hop guard defaults to on |
| `range_progress` | Shared complete-delivery reward plus sender-local completed-hop GS progress, coefficient 1 | Finite positive-capacity links within the inclusive 400 m 3-D range; no GS-direction, reachability or mutual-hop gate |

Both modes preserve the partial-packet receiver lock, forwarding-only action
selection (WAIT when no forwarding candidate is available), queue/service
semantics and the existing Safe-DDQN delay cost. TD3 delay cost and task
reassignment keep their independently configured settings.

For each completed U2U/U2G hop, progress reward is
`packet_useful_bits * (sender_distance_to_GS - receiver_distance_to_GS) / 400 / 10000`.
Positions are sampled at hop completion. Credit goes once to the transmitting
UAV's transition in the completion slot, including cross-slot transmissions.
FOV useful bits use the packet's capture-time coverage. S2U/S2G are excluded;
late U2U/U2G completions retain progress credit. Distance differences are signed
and not clipped: approaching GS is positive, moving away is negative. The
shared delivery reward counts timely plus late complete delivery; late packets
remain violations under the separate Safe-DDQN cost. The episode
total counts the shared delivery term once per slot, plus all sender progress.

```powershell
python .\run_experiment.py td3_dinkelbach --episodes 1500 --routing-mode range_progress
python .\run_experiment.py td3_dinkelbach --episodes 1500 --routing-mode gs_reachable
```

For `range_progress`, omission of `--mutual-next-hop-guard` resolves to off;
explicit `--mutual-next-hop-guard on` is rejected because it adds another
candidate constraint. The mode permits cyclic paths; GS progress is a reward
preference rather than an acyclicity guarantee. The existing packet max-hop
and deadline policies remain in force.

Resolved configuration, model/full checkpoints and episode metrics record the
mode and reward contract. Exact resume restores the saved mode and rejects a
different `--routing-mode`; it cannot mix replay from different contracts.
Older runs lacking the option resolve to `gs_reachable`. `run_experiment.py
evaluate` and paper evaluation inherit the source run's mode. The former also
accepts an explicit evaluation override, recorded separately from the source
checkpoint's training contract. Paper evaluation cache identity includes the
new mode so results cannot be reused across these contracts.
