"""Merge bounded reference census outputs; preserve missing-hook uncertainty."""
from __future__ import annotations
from collections import Counter
import argparse
import json
import csv
from pathlib import Path

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def summarize(directory,output):
    directory=Path(directory);output=Path(output);sources=[];total=Counter();complete=True
    for group in ('A','D'):
        for scene in (0,3,6):
            pair=f'{group}_scene{scene:03d}_m0050';base=directory/pair
            choices=[directory.parent/'census_repairs'/pair/'reference/census_summary.json',base/'reference_census/census_summary.json',base/'reference/census_summary.json']
            path=next((p for p in choices if p.exists()),None)
            if path is None:
                complete=False;sources.append(dict(group=group,scene=scene,status='MISSING'));continue
            row=read(path);counts=Counter(row['counts']);total.update(counts)
            # These raw counters overlap: the original unknown-without-witness
            # includes cases ruled out by an optimistic lower bound. Expose an
            # explicit partition instead of calling such cases unknown again.
            fresh=counts['not_overdue_hol_decisions'];witness=counts['not_overdue_boundary_hol_actual_timely_witness']
            impossible=counts['not_overdue_hol_physical_lb_impossible']
            partition=dict(not_overdue=fresh,actual_timely_witness=witness,
                optimistic_physical_impossible=impossible,
                unknown_not_witness_not_ruled_out=max(0,fresh-witness-impossible),
                partition_assumption='actual witness and optimistic impossible are disjoint; a conflict requires probe correction')
            source=dict(group=group,scene=scene,path=str(path),status='FOUND',scope=row['scope'],counts=dict(counts),partition=partition,
                held_packet_hook_observed=bool(counts.get('held_packet_uses',0)),
                proportions=row['proportions'],candidate_path=str(path.parent/'candidates.json'))
            if not source['held_packet_hook_observed']:
                source['held_packet_hook_status']='UNOBSERVED_OR_NO_USES; do not interpret missing count as proof of no later-packet opportunity'
            sources.append(source)
    def ratio(a,b):return total[a]/total[b] if total[b] else None
    data=dict(schema='routing-opportunity-census-summary-v1',status='COMPLETE' if complete else 'INCOMPLETE',sources=sources,
        pooled_decision_counts=dict(total),pooled_decision_proportions=dict(
            nonempty_hol=ratio('hol_decisions','sender_decisions'),
            not_overdue_among_hol=ratio('not_overdue_hol_decisions','hol_decisions'),
            overdue_among_hol=ratio('overdue_hol_decisions','hol_decisions'),
            two_mask_legal_among_hol=ratio('at_least_two_mask_legal_forward_hol','hol_decisions'),
            two_positive_capacity_among_hol=ratio('at_least_two_positive_capacity_legal_hol','hol_decisions'),
            physical_bound_not_ruled_out_among_fresh=ratio('not_overdue_hol_physical_lb_not_ruled_out','not_overdue_hol_decisions'),
            held_bound_not_ruled_out_among_fresh=ratio('not_overdue_hol_held_lb_not_ruled_out','not_overdue_hol_decisions'),
            measured_timely_witness_among_fresh=ratio('not_overdue_boundary_hol_actual_timely_witness','not_overdue_hol_decisions'),
            held_lb_straddle_among_hol=ratio('high_sensitivity_held_bound_straddles_deadline','hol_decisions')),
        denominator_notes=['Pooled sender decisions over six A/D source windows [50,500), not all original TRAIN episodes.',
            'Theoretical positive-capacity alternatives use original masks/locks and sampled-channel upper envelope, not per-alternative measured allocations.',
            'Optimistic feasible bound is necessary, not sufficient. Actual GS completion is a separate witness.',
            'Held packet uses are per(sender,packet) per slot, so one packet can appear at several forwarders.',
            'No causal effect on later packets is inferred from opportunity counts; paired branches are required.'])
    ratios=['hol_per_sender_decision','not_overdue_per_hol','two_mask_legal_per_hol','two_positive_capacity_legal_per_hol',
            'optimistic_physical_not_ruled_out_per_not_overdue','optimistic_held_not_ruled_out_per_not_overdue','actual_timely_witness_per_not_overdue']
    data['source_equal_mean_proportions']={k:sum(s['proportions'][k] for s in sources if s.get('proportions',{}).get(k) is not None)/sum(s.get('proportions',{}).get(k) is not None for s in sources) for k in ratios}
    data['fresh_hol_partition']=dict(total=total['not_overdue_hol_decisions'],actual_timely_witness=total['not_overdue_boundary_hol_actual_timely_witness'],
        physical_bound_impossible=total['not_overdue_hol_physical_lb_impossible'],
        unknown=max(0,total['not_overdue_hol_decisions']-total['not_overdue_boundary_hol_actual_timely_witness']-total['not_overdue_hol_physical_lb_impossible']))
    data['empty_boundary_positive_service_lower_bound']=dict(
        count=max(0,total['selected_sender_links_with_positive_bits']-total['hol_decisions']),
        denominator_positive_sender_slots=total['selected_sender_links_with_positive_bits'],
        fraction=max(0,total['selected_sender_links_with_positive_bits']-total['hol_decisions'])/total['selected_sender_links_with_positive_bits'],
        proof='For sets E=positive-service sender-slots and H=nonempty-boundary-HOL sender-slots, |E\\H| >= |E|-|H|. This is a lower bound, not the measured intersection.')
    observed=[s for s in sources if s.get('held_packet_hook_observed')]
    observed_counts=Counter()
    for s in observed:observed_counts.update(s['counts'])
    h=observed_counts['held_packet_uses'];overflow=observed_counts['held_packet_use_identity_overflow']
    def interval(key):
        value=observed_counts[key]
        return dict(observed_count=value,possible_unrecorded=overflow,lower=value/h if h else None,upper=min(h,value+overflow)/h if h else None)
    data['held_use_opportunities']=dict(observed_sources=[f"{s['group']}{s['scene']}" for s in observed],
        unobserved_sources=[f"{s['group']}{s['scene']}" for s in sources if s.get('status')=='FOUND' and not s.get('held_packet_hook_observed')],
        total_sender_packet_uses=h,capacity_limited_identity_uses=overflow,
        non_boundary_hol_uses_fraction=interval('held_action_used_for_non_boundary_hol_packet'),
        fresh_non_boundary_hol_uses_fraction=interval('later_packet_not_overdue_at_held_action_use'),
        measured_timely_later_uses_count_lower_bound=observed_counts['actual_timely_later_packet_under_held_action'],
        unit='one sender/packet encounter per slot, not unique packets; actual callback may precede physical transmission')
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    keys=sorted({k for s in sources if s.get('status')=='FOUND' for k in s['counts']})
    with (output.parent/'by_source.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,['group','source_scene','held_hook_observed',*ratios,*keys]);writer.writeheader()
        for s in sources:
            if s.get('status')=='FOUND':writer.writerow(dict(group=s['group'],source_scene=s['scene'],held_hook_observed=s['held_packet_hook_observed'],**{k:s['proportions'].get(k) for k in ratios},**{k:s['counts'].get(k,0) for k in keys}))
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--existing-pairs',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();r=summarize(args.existing_pairs,args.output);print(json.dumps(dict(status=r['status'],counts=r['pooled_decision_counts'])))
