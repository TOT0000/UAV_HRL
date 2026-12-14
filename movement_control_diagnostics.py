"""Fixed-size per-episode summaries for the opt-in height controller."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


class HeightControlEpisodeSummary:
    def __init__(self, logit_limit, command_seconds=1.0):
        self.limit=float(logit_limit);self.dt=float(command_seconds)
        self.counts=dict(movement_intervals=0,mapping_calls=0,active_uav_intervals=0,
            actor_intervals=0,random_intervals=0,actor_active_vertical_samples=0,
            actor_raw_vertical_saturated=0,actor_vertical_logits_over_limit=0,
            behavior_active_vertical_samples=0,behavior_parameter_vertical_saturated=0,
            active_at_upper_boundary=0,active_at_lower_boundary=0,
            feasible_vertical_outward_at_boundary=0,active_vertical_execution_truncated=0,
            actor_updates=0)
        self.sums=dict(commanded_abs_vertical_mps=0.,actual_abs_vertical_mps=0.)
        self.losses={name:[0.,0,None] for name in (
            'actor_q_loss','actor_saturation_loss','actor_saturation_weighted_loss',
            'actor_loss','actor_gradient_norm_before_clip')}
        self.update_active_count=0.;self.update_logit_exceed_count=0.;self.update_raw_sat_count=0.
        self.previous=None

    def observe_command(self, *, policy_parameter, feasible_command, movement_mask,
                        heights, lower_bounds, upper_bounds, action_source, actor_diagnostics=None):
        mask=np.asarray(movement_mask,dtype=bool)
        raw=np.asarray(policy_parameter).reshape(-1,3);command=np.asarray(feasible_command).reshape(-1,3)
        z=np.asarray(heights,dtype=np.float64);lo=np.asarray(lower_bounds);hi=np.asarray(upper_bounds)
        c=self.counts;c['movement_intervals']+=1;c['mapping_calls']+=1
        n=int(mask.sum());c['active_uav_intervals']+=n;c['behavior_active_vertical_samples']+=n
        c['behavior_parameter_vertical_saturated']+=int(np.count_nonzero(mask & (np.abs(raw[:,2])>.99)))
        upper=mask & (np.abs(z-hi)<=1e-5);lower=mask & (np.abs(z-lo)<=1e-5)
        vz=2.*command[:,2]
        c['active_at_upper_boundary']+=int(upper.sum());c['active_at_lower_boundary']+=int(lower.sum())
        c['feasible_vertical_outward_at_boundary']+=int(np.count_nonzero((upper & (vz>1e-6)) | (lower & (vz< -1e-6))))
        self.sums['commanded_abs_vertical_mps']+=float(np.abs(vz[mask]).sum())
        if action_source=='warmup_random':c['random_intervals']+=1
        else:c['actor_intervals']+=1
        if actor_diagnostics is not None and 'actor_logits' in actor_diagnostics:
            a=np.asarray(actor_diagnostics['actor_action']).reshape(-1,3)
            logits=np.asarray(actor_diagnostics['actor_logits']).reshape(-1,3)
            c['actor_active_vertical_samples']+=n
            c['actor_raw_vertical_saturated']+=int(np.count_nonzero(mask & (np.abs(a[:,2])>.99)))
            c['actor_vertical_logits_over_limit']+=int(np.count_nonzero(mask & (np.abs(logits[:,2])>self.limit)))
        self.previous=(z.copy(),vz.copy(),mask.copy())

    def observe_execution(self, heights):
        z,vz,mask=self.previous
        actual=(np.asarray(heights,dtype=np.float64)-z)/self.dt
        self.sums['actual_abs_vertical_mps']+=float(np.abs(actual[mask]).sum())
        self.counts['active_vertical_execution_truncated']+=int(np.count_nonzero(mask & (np.abs(actual-vz)>1e-5)))
        self.previous=None

    def observe_update(self, metrics):
        if not metrics or not metrics.get('actor_updated',False):return
        self.counts['actor_updates']+=1
        for name,stats in self.losses.items():
            value=metrics.get(name)
            if value is None:continue
            value=float(value)
            if not math.isfinite(value):raise ValueError(f'nonfinite movement control summary {name}')
            stats[0]+=value;stats[1]+=1;stats[2]=value if stats[2] is None else max(stats[2],value)
        n=float(metrics.get('active_vertical_count') or 0)
        self.update_active_count+=n
        self.update_logit_exceed_count+=n*float(metrics.get('active_vertical_logit_exceed_fraction') or 0)
        self.update_raw_sat_count+=n*float(metrics.get('active_vertical_raw_saturation_fraction') or 0)

    def finish(self):
        c=self.counts
        def ratio(a,b):return a/b if b else None
        return dict(schema='height-feasible-antisat-episode-summary-v1',counts=dict(c),
            actor_update_means={k:v[0]/v[1] if v[1] else None for k,v in self.losses.items()},
            actor_update_maxima={k:v[2] for k,v in self.losses.items()},
            actor_update_active_vertical_logit_exceed_fraction=ratio(self.update_logit_exceed_count,self.update_active_count),
            actor_update_active_vertical_raw_saturation_fraction=ratio(self.update_raw_sat_count,self.update_active_count),
            behavior_actor_vertical_logit_exceed_fraction=ratio(c['actor_vertical_logits_over_limit'],c['actor_active_vertical_samples']),
            behavior_actor_raw_vertical_saturation_fraction=ratio(c['actor_raw_vertical_saturated'],c['actor_active_vertical_samples']),
            behavior_after_noise_parameter_vertical_saturation_fraction=ratio(c['behavior_parameter_vertical_saturated'],c['behavior_active_vertical_samples']),
            mean_commanded_abs_vertical_mps=ratio(self.sums['commanded_abs_vertical_mps'],c['active_uav_intervals']),
            mean_actual_abs_vertical_mps=ratio(self.sums['actual_abs_vertical_mps'],c['active_uav_intervals']),
            population_note='Behavior actor outputs exclude uniform warmup; update fractions count active coordinates across sampled batches; losses average actor-update events. No per-step tensors are retained.')


def persist_height_control_summary(run_directory, episode, scenario_id, summary):
    if run_directory is None:return
    folder=Path(run_directory)/'movement_control_summaries';folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'ep_{int(episode):06d}.json';temp=path.with_suffix('.json.tmp')
    payload=dict(episode=int(episode),scenario_id=scenario_id,**summary)
    temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)
