"""Verify saved offline diagnostics and describe their residuals; no Q query."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import numpy as np

GROUPS=('legacy','episode_rate_global')


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_text(encoding='utf8'))


def describe(array):
    value=np.asarray(array,dtype=np.float64).reshape(-1)
    return dict(mean=float(value.mean()),std=float(value.std()),rmse=float(np.sqrt(np.mean(value**2))),
        mae=float(np.mean(np.abs(value))),p95_abs=float(np.quantile(np.abs(value),.95)),
        min=float(value.min()),median=float(np.median(value)),max=float(value.max()))


def summarize(root,output):
    root=Path(root).resolve();output=Path(output).resolve()
    if output.exists():raise FileExistsError('do not overwrite finished diagnostic evidence')
    plan=read(root/'critic_bellman_execution_plan.json')
    code_changed={name:dict(expected=digest,current=sha(name)) for name,digest in plan['source_sha256_at_waiter_launch'].items() if sha(name)!=digest}
    if code_changed:raise AssertionError('offline query source changed since its recorded launch: '+str(code_changed))
    results={};samples={};checks={}
    for group in GROUPS:
        directory=root/'critic_bellman'/f'{group}_ep0040'
        report=read(directory/'summary.json');sample_path=directory/'samples.npz'
        if (report['status']!='COMPLETED' or report['checkpoint_episode']!=40
                or not 1<=report['sample_count']<=256
                or any(report[key]!=0 for key in ('gradient_updates','backward_calls','environment_rollouts'))
                or not all(report[key] for key in ('checkpoint_files_unchanged','offline_networks_unchanged','process_torch_rng_unchanged'))):
            raise AssertionError('offline completion contract failed: '+group)
        if report['sample_seed']!=2026120929 or report['target_noise_seed']!=2026120929:
            raise AssertionError('predeclared local diagnostic seeds differ')
        if sha(sample_path)!=report['samples_sha256']:raise AssertionError('saved samples changed')
        if report['input_sha256_before']!=report['input_sha256_after']:raise AssertionError('source checkpoint changed during query')
        if any(sha(name)!=digest for name,digest in report['input_sha256_before'].items()):
            raise AssertionError('source checkpoint changed after query')
        with np.load(sample_path,allow_pickle=False) as archive:
            sample={key:archive[key].copy() for key in archive.files}
        if not all(np.isfinite(value).all() for value in sample.values()):raise AssertionError('nonfinite saved sample')
        base=sample['delivered_mbits']-sample['lambda_energy_penalty']-sample['c9_penalty']-sample['com_range_penalty']-sample['c10_penalty']
        reconstructed=base-sample['delay_weighted_cost']
        magnitude=(np.abs(sample['delivered_mbits'])+np.abs(sample['lambda_energy_penalty'])+
            np.abs(sample['c9_penalty'])+np.abs(sample['com_range_penalty'])+np.abs(sample['c10_penalty'])+
            np.abs(sample['delay_weighted_cost']))
        allowance=32*np.finfo(np.float32).eps*np.maximum(1.,magnitude)
        if not np.all(np.abs(reconstructed-sample['reward'])<=allowance):raise AssertionError('reward components do not reconcile')
        target=sample['reward']+sample['not_done']*report['hyperparameters']['gamma']*np.minimum(sample['target_q1'],sample['target_q2'])
        if not np.array_equal(target,sample['bellman_target']):raise AssertionError('stored Bellman equation differs')
        for suffix in ('q1','q2'):
            if not np.array_equal(sample[suffix]-sample['bellman_target'],sample['td_error_'+suffix]):
                raise AssertionError('stored residual equation differs')
        expanded=np.repeat(sample['next_movement_mask'],3,axis=1)
        if np.any(sample['target_policy_noise'][~expanded]!=0):raise AssertionError('noise on an inactive movement coordinate')
        checks[group]=dict(original_checkpoint_files_unchanged=True,offline_weights_and_rng_unchanged=True,
            samples_sha256=report['samples_sha256'],reward_component_max_abs_error=float(np.max(np.abs(reconstructed-sample['reward']))),
            reward_component_rounding_bound='32 float32 eps * max(1, sum absolute component magnitudes)',
            bellman_equation_bit_exact=True,td_error_equations_bit_exact=True,inactive_noise_zero=True,
            source_global_steps_known=report['replay_insertion_counter_matches_environment_steps'])
        metrics={key:describe(sample[key]) for key in ('q1','q2','bellman_target','td_error_q1','td_error_q2',
            'non_delay_reward','delay_raw_cost','delay_scaled_cost','delay_weighted_cost','reward')}
        target_rms=metrics['bellman_target']['rmse']
        results[group]=dict(sample_count=report['sample_count'],terminal_rows=report['terminal_rows_in_sample'],
            current_parameters=report['cost_parameters'],metrics=metrics,
            td1_rmse_over_target_rms=(metrics['td_error_q1']['rmse']/target_rms if target_rms>0 else None),
            td2_rmse_over_target_rms=(metrics['td_error_q2']['rmse']/target_rms if target_rms>0 else None),
            source_summary_path=str(directory/'summary.json'),source_summary_sha256=sha(directory/'summary.json'))
        samples[group]=sample
    left,right=(samples[group] for group in GROUPS)
    common_active=np.repeat(left['next_movement_mask'] & right['next_movement_mask'],3,axis=1)
    pair=dict(replay_indices_identical=np.array_equal(left['source_replay_indices'],right['source_replay_indices']),
        source_global_steps_identical=np.array_equal(left['source_global_movement_steps'],right['source_global_movement_steps']),
        common_active_action_coordinates=int(common_active.sum()),
        clipped_noise_identical_on_common_active_coordinates=np.array_equal(left['target_policy_noise'][common_active],right['target_policy_noise'][common_active]),
        masks_identical=np.array_equal(left['next_movement_mask'],right['next_movement_mask']),
        same_state_controlled_comparison=False)
    if not pair['replay_indices_identical'] or not pair['clipped_noise_identical_on_common_active_coordinates']:
        raise AssertionError('paired index/noise contract failed')
    payload=dict(status='PASSED',schema='preselection-bellman-pair-summary-v1',created_utc=datetime.now(timezone.utc).isoformat(),
        groups=results,checks=checks,paired_randomness=pair,query_source_sha256=plan['source_sha256_at_waiter_launch'],
        interpretation='Descriptive in-replay Bellman residuals on each own replay distribution, using current post-episode parameters and target networks. Not Q truth or an action-ranking improvement test.',
        limitations=['Different cost definitions, scales and historical policy distributions make absolute Q/error magnitudes incomparable as a performance ranking.',
            'Current post-episode mu was not necessarily used by the last historical optimizer step.',
            'Equal insertion/noise seeds do not make the two groups physical states or target actions equal.',
            'Normalized residuals describe tracking only; they do not establish causal explanation of the historical EE gap.'])
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(dict(status='PASSED',paired_randomness=pair,groups={g:dict(mu=x['current_parameters']['movement_mu_delay'],
        q1_mean=x['metrics']['q1']['mean'],target_mean=x['metrics']['bellman_target']['mean'],
        td1_rmse=x['metrics']['td_error_q1']['rmse'],relative_td1_rmse=x['td1_rmse_over_target_rms'],
        reward_mean=x['metrics']['reward']['mean'],weighted_delay_mean=x['metrics']['delay_weighted_cost']['mean'])
        for g,x in results.items()})),flush=True)
    return payload


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();summarize(args.root,args.output)
