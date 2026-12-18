"""CPU-only, read-only Q/actor-gradient probes for legacy A altitude states.

Only actor/critic nn.Modules are copied. No TD3 agent or optimizer is created.
The Q input remains the original projected command, never a displacement.
"""
from __future__ import annotations
import argparse
import copy
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import time

SCHEMA='altitude-boundary-q-v1'
WORKSPACE=Path(__file__).resolve().parents[2]
DEFAULT_SOURCE=WORKSPACE/'results/periodic_20s/td3_dinkelbach/run-seed20260817-7fbf264-20261208T142204737628Z-8fcc0686'
CANDIDATES=(('actor',None),('zero',0.),('inward_0p5_mps',.25),('inward_1p0_mps',.5))


def file_sha256(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def audit_source(run=DEFAULT_SOURCE,*,output=None):
    """Pure metadata/CSV audit; no torch import or binary deserialization."""
    run=Path(run).resolve();checkpoint=run/'checkpoints/models/ep_0200'
    metadata_path=checkpoint/'metadata.json';model_path=checkpoint/'models.pt'
    hashes={str(path):file_sha256(path) for path in (metadata_path,model_path)}
    metadata=json.loads(metadata_path.read_text(encoding='utf8'));experiment=metadata['experiment']
    formal=experiment['formal_config'];delay=experiment['td3_delay_cost_state']
    resolved_path=run/'resolved_config.json';resolved=json.loads(resolved_path.read_text(encoding='utf8'))
    if (metadata['episode']!=199 or metadata['checkpoint_schema_version']!=40
            or metadata['movement_state_dim']!=619 or metadata['joint_action_dim']!=48
            or metadata['routing_state_dim']!=143 or metadata['movement_agent_gamma']!=1.
            or metadata['routing_ddqn_gamma']!=.99):raise ValueError('requires original legacy A ep200 interfaces')
    encoding=metadata.get('movement_critic_action_encoding',formal.get('movement_critic_action_encoding','raw_heading'))
    if encoding!='raw_heading' or formal.get('delay_constraint_mode','legacy')!='legacy':
        raise ValueError('altitude source must be legacy raw-heading A')
    expected=dict(episode_seconds=500,routing_slot_seconds=.25,warmup_joint_transitions=10000,
        task_reassignment_trigger_mode='new_roi_periodic',task_reassignment_interval_seconds=20,routing_mode='gs_reachable')
    if any(formal.get(key)!=value for key,value in expected.items()):raise ValueError('source timing/routing contract differs')
    starts={key:formal.get(key,formal['warmup_joint_transitions']) for key in
        ('movement_critic_start_steps','movement_actor_start_steps','movement_behavior_start_steps')}
    if set(starts.values())!={10000}:raise ValueError('requires original shared 10000-step starts')
    guard=experiment.get('mutual_next_hop_guard_enabled')
    if guard is not True or resolved.get('mutual_next_hop_guard') not in ('on',True):
        raise ValueError('requires source guard on')
    if not delay['enabled'] or delay['target_probability']!=.05 or delay['cost_scale_packets']!=10.:
        raise ValueError('source legacy delay contract differs')
    for _ in range(20):
        commit_raw=(run/'training_history_commit.json').read_bytes()
        raw=(run/'training_history.csv').read_bytes()
        after=(run/'training_history_commit.json').read_bytes()
        commit=json.loads(commit_raw)
        if commit_raw==after and hashlib.sha256(raw).hexdigest()==commit['csv_sha256']:break
        time.sleep(.05)
    else:raise RuntimeError('cannot read a committed source history snapshot')
    rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    if len(rows)!=commit['row_count'] or len(rows)<200:raise ValueError('source history incomplete')
    prefix=rows[:200]
    if any(int(row['episode'])!=i+1 for i,row in enumerate(prefix)):raise ValueError('source prefix not contiguous')
    mu=float(formal.get('td3_delay_cost_initial_mu',0.));before_last=None
    for row in prefix:
        before_last=mu;N=int(row['system_eligible_packets']);V=int(row['system_violated_packets'])
        if not 0<=V<=N:raise ValueError('invalid raw source packet counts')
        if N:mu=max(0.,mu+float(delay['eta_delay'])*(V/N-float(delay['target_probability'])))
    if not math.isclose(mu,float(delay['current_mu_delay']),rel_tol=1e-12,abs_tol=1e-12):
        raise ValueError('source mu recurrence disagrees with checkpoint')
    row=prefix[-1]
    route_after=float(metadata['routing_agent_configuration']['lambda_cost'])
    if not math.isclose(route_after,float(row['lambda_cost_after_episode']),rel_tol=1e-12,abs_tol=1e-12):
        raise ValueError('source routing multiplier disagrees with committed history')
    used=dict(lambda_ee=float(row['dinkelbach_lambda_used']),mu_delay=before_last,
        lambda_cost=float(row['lambda_cost_used']),cost_scale_packets=float(delay['cost_scale_packets']),
        weights=dict(experiment['effective_movement_constraint_penalty_weights']),
        source_checkpoint=str(checkpoint),source_episode=200,parameter_time='last_critic_update_episode_used',
        mu_reconstruction_verified=True,history_transaction_id=commit['transaction_id'],
        after_lambda_ee=float(experiment['lambda_ee']),after_mu_delay=mu)
    result=dict(schema='altitude-boundary-q-source-v1',status='VERIFIED',checkpoint=str(checkpoint),
        checkpoint_sha256_before=hashes,checkpoint_sha256_after={name:file_sha256(name) for name in hashes},
        used_reference=used,after_reference=dict(lambda_ee=float(experiment['lambda_ee']),mu_delay=mu,lambda_cost=route_after),
        source_contract=dict(**expected,**starts,movement_critic_action_encoding=encoding,
            movement_state_dim=619,joint_action_dim=48,routing_state_dim=143,movement_gamma=1.,routing_gamma=.99,
            mutual_next_hop_guard=True,delay_constraint_mode='legacy',
            routing_action_hold=experiment.get('routing_action_hold'),
            packet_forwarding_model=experiment.get('packet_forwarding_model'),
            routing_decision_scope=experiment.get('routing_decision_scope')),
        original_metadata_encoding_explicit='movement_critic_action_encoding' in metadata,
        original_metadata_start_fields_explicit={key:key in formal for key in starts},
        fallback_basis='pre-encoding legacy metadata uses raw48 and shared warmup; loaded Critic first width must separately equal619+48',
        history=dict(csv_sha256=commit['csv_sha256'],transaction_id=commit['transaction_id'],row_count=commit['row_count'],
            prefix_200_sha256=hashlib.sha256(json.dumps(prefix,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            episode200_raw_V=int(row['system_violated_packets']),episode200_raw_N=int(row['system_eligible_packets'])),
        source_config_sha256=file_sha256(resolved_path),new_neural_queries=0,new_training_updates=0,
        limitations=['USED reconstruction assumes the saved recurrence, no unlogged external mu edits, and the normal ep200 final learner schedule.',
            'Model-only metadata lacks actual A optimizer counters; configured thresholds are not restored optimizer evidence.',
            'Legacy Q input has no lambda/mu context; frozen USED values define rollout scoring, not a newly conditioned Q.'])
    if result['checkpoint_sha256_before']!=result['checkpoint_sha256_after']:raise AssertionError('source checkpoint changed')
    if output is not None:
        path=Path(output).resolve()
        if path.exists():raise FileExistsError('do not overwrite source audit')
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return result


def _torch_cpu():
    import torch
    if torch.cuda._is_compiled():raise RuntimeError('use the verified isolated CPU launcher; no CUDA query is allowed')
    return torch


def _module_digest(module,*,include_runtime=False):
    digest=hashlib.sha256()
    for name,tensor in module.state_dict().items():
        if tensor.device.type!='cpu':raise ValueError('probe source must already be on CPU')
        digest.update(name.encode());digest.update(str((tensor.dtype,tuple(tensor.shape))).encode())
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    if include_runtime:
        for name,item in module.named_modules():digest.update(str((name,item.training)).encode())
        for name,parameter in module.named_parameters():
            digest.update(str((name,parameter.requires_grad,parameter.grad is None)).encode())
            if parameter.grad is not None:digest.update(parameter.grad.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _gradient_summary(named_parameters,gradients):
    torch=_torch_cpu();total=0.;maximum=0.;nonzero=0;count=0;rows=[]
    for (name,parameter),gradient in zip(named_parameters,gradients):
        if gradient is None:
            rows.append(dict(name=name,unused=True,l2=0.,max_abs=0.));continue
        if not torch.isfinite(gradient).all():raise ValueError('nonfinite actor parameter gradient')
        value=gradient.detach().double();squared=float(value.square().sum());mx=float(value.abs().max())
        nz=int(torch.count_nonzero(value));total+=squared;maximum=max(maximum,mx);nonzero+=nz;count+=value.numel()
        rows.append(dict(name=name,unused=False,l2=math.sqrt(squared),max_abs=mx,nonzero=nz,elements=value.numel()))
    norm=math.sqrt(total)
    return dict(l2=norm,max_abs=maximum,nonzero=nonzero,elements=count,per_parameter=rows,
        native_clip_max_norm=5.,single_state_clip_coefficient=min(1.,5./(norm+1e-6)),
        interpretation='single-state gradient only; no optimizer state, clipping mutation, or parameter update applied')


class AltitudeBoundaryQProbe:
    def __init__(self,agent,*,curve_points=201,fd_epsilons=(1e-3,1e-4)):
        self.torch=_torch_cpu()
        from centralized_movement import project_joint_action
        self.project=project_joint_action
        if curve_points!=201 or tuple(fd_epsilons)!=(1e-3,1e-4):raise ValueError('keep the preregistered Q grid/FD contract')
        self.curve_points=curve_points;self.fd_epsilons=tuple(fd_epsilons)
        self.originals={name:getattr(agent,name) for name in ('actor','critic_1','critic_2')}
        self.source_digests={name:_module_digest(module,include_runtime=True) for name,module in self.originals.items()}
        self.models={name:copy.deepcopy(module).eval() for name,module in self.originals.items()}
        for name,module in self.models.items():
            module.requires_grad_(name=='actor')
            for parameter in module.parameters():parameter.grad=None
        for name in ('critic_1','critic_2'):
            critic=self.models[name]
            if getattr(critic,'critic_action_encoding','raw_heading')!='raw_heading':raise ValueError('requires legacy raw-heading critic')
            if hasattr(critic,'l1') and critic.l1.weight.shape[1]!=667:raise ValueError('loaded A critic must use619+48 input width')
        self.weight_digests={name:_module_digest(module) for name,module in self.models.items()}
        self.decode=agent.decode_action
        tests=[self.decode([0.,0.,vertical]) for vertical in (-1.,0.,1.)]
        if any(abs(float(value[2])-expected)>1e-7 for value,expected in zip(tests,(-2.,0.,2.))):
            raise ValueError('actual decoder vertical map is not dz=2*raw')
        self.decoder_audit=dict(raw_vertical=[-1.,0.,1.],decoded_vz_mps=[float(value[2]) for value in tests],
            physical_displacement_not_inferred=True)

    def _q(self,state,raw,mask):
        command=self.project(raw,movement_mask=mask)
        return command,self.models['critic_1'](state,command),self.models['critic_2'](state,command)

    def _assert_unchanged(self):
        if any(_module_digest(module,include_runtime=True)!=self.source_digests[name] for name,module in self.originals.items()):
            raise AssertionError('source network/runtime/grad changed')
        if any(_module_digest(module)!=self.weight_digests[name] for name,module in self.models.items()):
            raise AssertionError('offline copied weights changed')
        if any(parameter.grad is not None for module in self.models.values() for parameter in module.parameters()):
            raise AssertionError('autograd probe accumulated parameter .grad')

    def probe(self,state,movement_mask,selected_uav,baseline_raw_joint_action,boundary_side,z_m,z_min_m,z_max_m):
        torch=self.torch
        import numpy as np
        if boundary_side not in ('upper','lower'):raise ValueError('boundary_side must be upper/lower')
        uid=int(selected_uav);coordinate=3*uid+2
        if not 0<=uid<16:raise ValueError('selected UAV outside0..15')
        s=torch.as_tensor(np.asarray(state,dtype=np.float32).reshape(1,-1))
        raw=torch.as_tensor(np.asarray(baseline_raw_joint_action,dtype=np.float32).reshape(1,-1))
        mask=torch.as_tensor(np.asarray(movement_mask,dtype=bool).reshape(1,-1))
        if tuple(s.shape)!=(1,619) or tuple(raw.shape)!=(1,48) or tuple(mask.shape)!=(1,16):raise ValueError('source state/action/mask dimensions differ')
        if not bool(mask[0,uid]):raise ValueError('selected UAV must be policy-owned; Search/Hover is excluded')
        if not torch.isfinite(s).all() or not torch.isfinite(raw).all() or bool((raw.abs()>1.).any()):raise ValueError('nonfinite or illegal raw command')
        z_limit=float(z_max_m if boundary_side=='upper' else z_min_m)
        if abs(float(z_m)-z_limit)>1e-5:raise ValueError('selected state is not at the actual altitude boundary')
        inward=-1. if boundary_side=='upper' else 1.
        baseline_z=float(raw[0,coordinate])
        if baseline_z*inward>=0:raise ValueError('selected deterministic actor command must point outward')
        self._assert_unchanged();rng_before=torch.random.get_rng_state().clone()
        with torch.no_grad():
            actual_raw=self.models['actor'](s)
        raw_difference=float((actual_raw-raw).abs().max())
        if raw_difference>1e-6:raise ValueError('baseline must be the raw deterministic actor output, before role/domain projection')
        mask_fixed=mask.expand(1,16);other=[i for i in range(48) if i!=coordinate]
        with torch.no_grad():
            baseline_command,_,_=self._q(s,raw,mask_fixed)
            candidates=[]
            for name,magnitude in CANDIDATES:
                alternative=raw.clone()
                if magnitude is not None:alternative[0,coordinate]=inward*magnitude
                if not torch.equal(alternative[:,other],raw[:,other]):raise AssertionError('candidate modified another raw coordinate')
                command,q1,q2=self._q(s,alternative,mask_fixed)
                if not torch.equal(command[:,other],baseline_command[:,other]):raise AssertionError('candidate modified another critic command coordinate')
                velocity=np.asarray(self.decode(command[0,3*uid:3*uid+3].numpy()),dtype=np.float32)
                candidates.append(dict(candidate_id=name,raw_vertical=float(alternative[0,coordinate]),
                    projected_vertical=float(command[0,coordinate]),raw_joint_action=alternative[0].tolist(),
                    critic_action=command[0].tolist(),decoded_selected_velocity_mps=velocity.tolist(),
                    feasible=True,q1=float(q1.item()),q2=float(q2.item()),q_min=float(torch.minimum(q1,q2).item()),
                    other_raw_coordinates_unchanged=True,other_critic_coordinates_unchanged=True))
            grid=sorted(set(np.linspace(-1.,1.,201,dtype=np.float32).tolist()+[row['raw_vertical'] for row in candidates]))
            grid_raw=raw.expand(len(grid),48).clone();grid_raw[:,coordinate]=torch.tensor(grid,dtype=raw.dtype)
            _,q1,q2=self._q(s.expand(len(grid),619),grid_raw,mask.expand(len(grid),16))
            curve=dict(raw_vertical=grid,decoded_vz_mps=[2.*value for value in grid],q1=q1.reshape(-1).tolist(),
                q2=q2.reshape(-1).tolist(),q_min=torch.minimum(q1,q2).reshape(-1).tolist(),
                same_state_and_other_raw_coordinates_fixed=True,physical_displacement_not_inferred=True)
        command_leaf=baseline_command.detach().clone().requires_grad_(True)
        q_command=self.models['critic_1'](s,command_leaf)
        dq_command=torch.autograd.grad(q_command.sum(),command_leaf)[0][0,coordinate]
        raw_leaf=raw.detach().clone().requires_grad_(True)
        projected=self.project(raw_leaf,movement_mask=mask)
        q_raw=self.models['critic_1'](s,projected)
        dq_raw=torch.autograd.grad(q_raw.sum(),raw_leaf,retain_graph=True)[0][0,coordinate]
        projection_jacobian=torch.autograd.grad(projected[0,coordinate],raw_leaf)[0][0,coordinate]
        captured={}
        if not hasattr(self.models['actor'],'l5'):raise ValueError('original actor l5 pre-tanh output is required')
        hook=self.models['actor'].l5.register_forward_hook(lambda _module,_inputs,output:captured.update(pre=output))
        try:actor_raw=self.models['actor'](s)
        finally:hook.remove()
        actor_command=self.project(actor_raw,movement_mask=mask)
        actor_q=self.models['critic_1'](s,actor_command);actor_loss=-actor_q.mean()
        loss_raw=torch.autograd.grad(actor_loss,actor_raw,retain_graph=True)[0][0,coordinate]
        tanh_gradient=torch.autograd.grad(actor_raw[0,coordinate],captured['pre'],retain_graph=True)[0][0,coordinate]
        named=list(self.models['actor'].named_parameters());parameters=[value for _,value in named]
        full_gradients=torch.autograd.grad(actor_loss,parameters,retain_graph=True,allow_unused=True)
        selected_gradients=torch.autograd.grad(actor_raw[0,coordinate],parameters,grad_outputs=loss_raw.detach(),allow_unused=True)
        finite=[]
        with torch.no_grad():
            for epsilon in self.fd_epsilons:
                if baseline_z+epsilon>1.:lo,hi,scheme=baseline_z-epsilon,baseline_z,'backward_in_domain'
                elif baseline_z-epsilon< -1.:lo,hi,scheme=baseline_z,baseline_z+epsilon,'forward_in_domain'
                else:lo,hi,scheme=baseline_z-epsilon,baseline_z+epsilon,'central_in_domain'
                endpoints=raw.expand(2,48).clone();endpoints[0,coordinate]=lo;endpoints[1,coordinate]=hi
                _,values,_=self._q(s.expand(2,619),endpoints,mask.expand(2,16));difference=float(values[1]-values[0])
                actual_lo=float(endpoints[0,coordinate]);actual_hi=float(endpoints[1,coordinate])
                finite.append(dict(epsilon=epsilon,scheme=scheme,raw_lo=actual_lo,raw_hi=actual_hi,
                    q1_lo=float(values[0]),q1_hi=float(values[1]),delta_q1=difference,
                    dq1_d_raw_vertical=difference/(actual_hi-actual_lo),float32_cancellation_possible=True))
        max_action=float(getattr(self.models['actor'],'max_action',1.))
        gradients=dict(coordinate_semantics='raw vertical is actor tanh output a_z, not its pre-tanh logit',
            dq1_d_raw_vertical=float(dq_raw),dq1_d_critic_command_vertical=float(dq_command),
            projection_jacobian=float(projection_jacobian),actor_loss_gradient_selected_raw=float(loss_raw),
            actor_raw_vertical=float(actor_raw[0,coordinate]),actor_pre_tanh_vertical=float(captured['pre'][0,coordinate]),
            actor_tanh_derivative=float(tanh_gradient),tanh_derivative_formula=max_action*(1.-(float(actor_raw[0,coordinate])/max_action)**2),
            tanh_derivative_semantics='actual float32 autograd derivative at this output; exact float32 saturation can yield zero, unlike finite-real tanh',
            local_inward_directional_derivative=float(dq_raw)*inward,
            finite_differences=finite,
            full_joint_actor_parameter_gradients=_gradient_summary(named,full_gradients),
            selected_vertical_vjp_parameter_gradients=_gradient_summary(named,selected_gradients),
            actor_loss='single-state -Q1(state, project(actor(state), true movement mask))',
            selected_vjp='dL/da_z times da_z/d actor parameters; only selected coordinate contribution',
            clamp_endpoint_note='autograd uses PyTorch clamp endpoint subgradient; FD stays inside the legal raw domain',
            limitation='local derivatives do not determine preference for distant inward candidates or the historical Adam/batch update')
        self._assert_unchanged()
        if not torch.equal(rng_before,torch.random.get_rng_state()):raise AssertionError('Q probe consumed global torch RNG')
        return dict(schema=SCHEMA,selected_uav=uid,selected_raw_coordinate=coordinate,boundary_side=boundary_side,
            z_m=float(z_m),z_min_m=float(z_min_m),z_max_m=float(z_max_m),boundary_selection_tolerance_m=1e-5,
            movement_mask=mask[0].tolist(),baseline_raw_actor_match_max_abs=raw_difference,
            decoder_audit=self.decoder_audit,candidates=candidates,q_curve=curve,grad_summary=gradients,
            checks=dict(original_weights_modes_requires_grad_and_grad_unchanged=True,copied_weights_unchanged=True,
                no_parameter_grad_accumulation=True,process_torch_rng_unchanged=True,
                optimizers_created_by_probe=0,optimizer_steps=0,backward_calls=0,environment_rollouts=0),
            interpretations=['Q is a command-value query via original Critic.forward; it is not physical displacement or true return.',
                'Full-joint actor parameter gradients and selected-coordinate VJP are different quantities.',
                'One snapshot gradient is not the optimizer/batch direction used in historical training.'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-source',type=Path,default=DEFAULT_SOURCE)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=audit_source(args.audit_source,output=args.output)
    print(json.dumps(dict(status=result['status'],used_reference=result['used_reference'])),flush=True)
