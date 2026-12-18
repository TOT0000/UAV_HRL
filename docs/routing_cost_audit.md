# Routing cost accounting

The optional routing cost audit observes existing packet and ledger events. It
does not assign a cost to a queued packet, change masks, add replay samples, or
alter the reward. Packet rows distinguish association with a decision, generated
cost links, links written to replay, actual sampler draws, and draws followed by
a cost optimizer step. Intermediate path links and terminal links are counted
separately. Raw stored cost amounts are separate from packet and row counts;
Bellman targets include bootstrapping and the recorded gamma and are not packet
counts. Sampling the same row repeatedly is expected and is not duplicate cost
attribution.

The summary directly reports routing-first violations with no generated cost
rows and with no replay cost rows. A positive terminal-cost deficit alone does
not establish either quantity: a packet can have intermediate zero-cost links.
Packets with only zero-cost links, retained rows that were never sampled, and
sampled rows never followed by an optimizer step are separate cases. Conditional
breakdowns use the explicitly named no-cost-row subgroup as their denominator.
Sampling coverage is through the end of the observing episode. Later draws of
older packets are reported by origin episode and packet ID in subsequent
summaries; replay-origin side metadata is retained across checkpoint/resume.

Queue position and first-stage observations come from the unchanged service
event intervals. Completion exactly at the deadline retains the existing timely
boundary. Legal forwarding counts and the HOL lock describe available actions;
they do not establish that another action could have saved the packet. Assigning
a queued packet's loss to its HOL decision might be a useful future proxy when
that decision actually delayed a feasible alternative path during the relevant
deadline window. It could mischarge a forced action, a queue with no alternative,
a packet already overdue upstream, an infeasible capacity/deadline combination,
or an action fixed earlier in the same slot. Joint bandwidth competition and
unobserved counterfactual service also prevent a causal conclusion. This audit
therefore keeps the ability to change the outcome as `unknown` and implements
no queue-cost proxy.

`run_routing_cost_audit.py CHECKPOINT_DIRECTORY --output FILE` can reconcile
legacy checkpoint aggregates. Without historical observations, first-stage,
queue position, upstream expiration, legal choices, and actual optimizer sampling
coverage remain `unknown`. Retained replay rows are not evidence of training
coverage or of queue position at the first violation.

Evaluation runs intentionally do not construct the training cost ledger or
update replay. Their audit summaries mark `learning_costs_observed=false` and
`operation=evaluation_without_training_cost_ledger`. Zero generated or sampled
cost rows there are not evidence of missing training credit. Use training-run
audit rows for learner-coverage conclusions.
