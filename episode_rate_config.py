"""Explicit experiment configuration; legacy has no new runtime overrides."""
from pathlib import Path
import json
import hashlib
import re


def validate_episode_rate_normal_resume(resolved):
    """Reject diagnostic/pilot sources before ordinary resume mutates a run.

    Legacy has no additional requirement. Global checkpoint schema/control
    validation still occurs in the existing metadata preflight afterwards.
    """
    config=resolved.get('training_config') or {}
    if config.get('delay_constraint_mode','legacy')!='episode_rate_global':
        return
    source=config.get('episode_rate_scale_source','unspecified')
    if source not in {'calibrated','calibrated_with_explicit_overrides'}:
        raise RuntimeError('normal CLI resume requires a calibrated episode_rate_global source; predefined_experimental must use the bounded pilot entry, and engineering/unspecified runs cannot become formal training')
    digest=config.get('episode_rate_scale_artifact_sha256')
    if not isinstance(digest,str) or re.fullmatch(r'[0-9a-f]{64}',digest) is None:
        raise RuntimeError('normal episode_rate_global resume requires the original calibration artifact SHA256')
    if config.get('episode_rate_pilot_max_episodes') is not None:
        raise RuntimeError('pilot limits cannot be migrated into normal CLI resume')


def add_episode_rate_arguments(parser):
    parser.add_argument('--delay-constraint-mode', choices=('legacy','episode_rate_global'), default='legacy')
    parser.add_argument('--episode-rate-calibration-file')
    for key in ('K-move','K-route','eta-move','eta-route','initial-mu','initial-lambda'):
        parser.add_argument('--episode-rate-'+key, type=float, default=None)
    parser.add_argument('--episode-rate-diagnostic-episodes', type=int, nargs='*', default=[])
    parser.add_argument('--episode-rate-diagnostic-max-records', type=int, default=0)


def episode_rate_overrides(args):
    mode = getattr(args, 'delay_constraint_mode', 'legacy')
    path = getattr(args, 'episode_rate_calibration_file', None)
    keys = ('K_move','K_route','eta_move','eta_route','initial_mu','initial_lambda')
    supplied = {k: getattr(args,'episode_rate_'+k,None) for k in keys}
    if mode == 'legacy':
        if path or any(v is not None for v in supplied.values()):
            raise ValueError('episode-rate parameters require --delay-constraint-mode episode_rate_global')
        return {}
    result = dict(delay_constraint_mode=mode)
    if not path:
        raise ValueError('formal episode_rate_global training requires a CALIBRATED artifact; uncalibrated scales require the bounded pilot entry and explicit acceptance')
    if path:
        calibration=json.loads(Path(path).read_text(encoding='utf-8-sig'))
        if calibration.get('source') == 'predefined_experimental':
            raise ValueError('predefined_experimental scales are restricted to the bounded pilot entry')
        if calibration.get('ready_for_training') is not True:
            raise ValueError('calibration insufficient: formal ready_for_training guard is false')
        result['episode_rate_scale_source']='calibrated'
        result['episode_rate_scale_artifact_sha256']=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for layer, suffix, initial in [('movement','move','mu'),('routing','route','lambda')]:
            record=calibration['layers'][layer]
            if record['status'] != 'CALIBRATED':
                raise ValueError(f'{layer} calibration insufficient; no usable K')
            result.update({f'episode_rate_K_{suffix}': record['K'],
                           f'episode_rate_eta_{suffix}':record['multiplier_eta'],
                           f'episode_rate_initial_{initial}':record['multiplier_initial']})
    for k,v in supplied.items():
        if v is not None:
            if v != result['episode_rate_'+k]:
                result['episode_rate_scale_source']='calibrated_with_explicit_overrides'
            result['episode_rate_'+k]=v
    result['episode_rate_diagnostic_episodes']=tuple(args.episode_rate_diagnostic_episodes)
    result['episode_rate_diagnostic_max_records']=args.episode_rate_diagnostic_max_records
    if getattr(args,'record_reward_steps',False) and (not args.episode_rate_diagnostic_episodes or args.episode_rate_diagnostic_max_records<=0):
        raise ValueError('per-step diagnostics require explicit episode and row bounds')
    return result
