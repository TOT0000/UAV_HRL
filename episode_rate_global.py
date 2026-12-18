"""Causal, signed episode-rate costs and fixed-scale observable context.

Only observed deadline-window cohort counts enter this module. V and N always
refer to the same slot cohort; canonical event-time cumulative counts are not
interchangeable with this input. No final population/future count is used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from collections.abc import Mapping
import numpy as np

LEGACY_DELAY_COST_MODE = "legacy_packet_count"
EPISODE_RATE_GLOBAL_MODE = "episode_rate_global"
ROUTING_CONTROL_CONTRACT = "legacy-preselection-held-slot-v1"
EPISODE_RATE_GLOBAL_SCHEMA = "episode-rate-global-v1"
MOVEMENT_RATE_CONTEXT_DIM = 4
ROUTING_RATE_CONTEXT_DIM = 4
MOVEMENT_RATE_CONTEXT_SCHEMA = "movement-episode-rate-context-v1"
ROUTING_RATE_CONTEXT_SCHEMA = "routing-episode-rate-context-v2"
EPISODE_RATE_REPLAY_SCHEMA = "episode-rate-global-replay-v2"
RATE_REPLAY_FIELDS = (
    "rate_signed_cost", "rate_pre_V", "rate_pre_N", "rate_post_V", "rate_post_N",
    "rate_terminal", "rate_mode", "rate_K",
)


def normalize_delay_cost_mode(mode):
    if mode in ("legacy", LEGACY_DELAY_COST_MODE):
        return LEGACY_DELAY_COST_MODE
    if mode == EPISODE_RATE_GLOBAL_MODE:
        return mode
    raise ValueError("unsupported delay cost mode")


def positive_finite(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def nonnegative_finite(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


def _count(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer count")
    try:
        converted = int(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"{name} must be an integer count") from error
    if converted != value or not 0 <= converted <= np.iinfo(np.int64).max:
        raise ValueError(f"{name} must be a non-negative int64 count")
    return converted


def validate_counts(violated, eligible):
    violated, eligible = _count(violated, "V"), _count(eligible, "N")
    if violated > eligible:
        raise ValueError("V must not exceed N")
    return violated, eligible


def cumulative_rate(violated, eligible):
    violated, eligible = validate_counts(violated, eligible)
    return violated / eligible if eligible else 0.0


def signed_rate_cost(pre_V, pre_N, post_V, post_N, *, terminal=False, target_probability=.05):
    """D_after-D_before minus the terminal target, with no empty-episode bonus."""
    pre_V, pre_N = validate_counts(pre_V, pre_N)
    post_V, post_N = validate_counts(post_V, post_N)
    if post_V < pre_V or post_N < pre_N or post_V-pre_V > post_N-pre_N:
        raise ValueError("cumulative counts must advance by valid same-cohort raw slot counts")
    target = float(target_probability)
    if not math.isfinite(target) or not 0 <= target <= 1:
        raise ValueError("target_probability must lie in [0,1]")
    delta = cumulative_rate(post_V, post_N)-cumulative_rate(pre_V, pre_N)
    adjustment = -target if bool(terminal) and post_N > 0 else 0.0
    return delta + adjustment


def validate_rate_transition(signed_cost, pre_V, pre_N, post_V, post_N, *, terminal=False):
    expected = signed_rate_cost(pre_V, pre_N, post_V, post_N, terminal=terminal)
    value = float(signed_cost)
    if not math.isfinite(value) or not math.isclose(value, expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError("signed cost does not match causal pre/post counts and terminal adjustment")
    return value


@dataclass(frozen=True)
class RateCostStep:
    slot_index: int
    pre_V: int
    pre_N: int
    post_V: int
    post_N: int
    delta_D: float
    terminal_adjustment: float
    signed_c: float
    terminal: bool

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class RateCostInterval:
    first_slot_index: int
    last_slot_index: int
    slot_count: int
    pre_V: int
    pre_N: int
    post_V: int
    post_N: int
    signed_c: float
    terminal: bool

    def as_dict(self):
        return asdict(self)


def aggregate_interval(steps, slots_per_interval=4):
    steps = tuple(steps)
    if isinstance(slots_per_interval,bool) or int(slots_per_interval)!=slots_per_interval or slots_per_interval<=0:
        raise ValueError("slots_per_interval must be a positive integer")
    if len(steps) != int(slots_per_interval) or not steps:
        raise ValueError("movement interval must contain exactly its declared routing slots")
    if steps[0].slot_index % int(slots_per_interval):
        raise ValueError("movement interval must begin on its routing-slot boundary")
    for previous, current in zip(steps, steps[1:]):
        if previous.terminal or current.slot_index != previous.slot_index+1 or (previous.post_V,previous.post_N) != (current.pre_V,current.pre_N):
            raise ValueError("interval slot records are discontinuous or follow terminal")
    total = math.fsum(step.signed_c for step in steps)
    # Telescope from actual endpoint rates; custom target lives in the last adjustment.
    endpoint = cumulative_rate(steps[-1].post_V,steps[-1].post_N)-cumulative_rate(steps[0].pre_V,steps[0].pre_N)+sum(step.terminal_adjustment for step in steps)
    if not math.isclose(total,endpoint,rel_tol=0,abs_tol=1e-12):
        raise ValueError("interval signed costs do not telescope")
    return RateCostInterval(steps[0].slot_index,steps[-1].slot_index,len(steps),steps[0].pre_V,steps[0].pre_N,steps[-1].post_V,steps[-1].post_N,total,steps[-1].terminal)


class EpisodeRateLedger:
    def __init__(self, target_probability=.05, slots_per_interval=4):
        target = float(target_probability)
        if not math.isfinite(target) or not 0 <= target <= 1:
            raise ValueError("target_probability must lie in [0,1]")
        if isinstance(slots_per_interval,bool) or int(slots_per_interval)!=slots_per_interval or slots_per_interval<=0:
            raise ValueError("slots_per_interval must be a positive integer")
        self.target_probability, self.slots_per_interval = target, int(slots_per_interval)
        self.V, self.N, self.next_slot_index = 0, 0, 0
        self.terminal = False
        self.signed_cost_sum = 0.0

    def advance(self, slot_index, violated, eligible, terminal=False):
        slot_index = _count(slot_index,"slot_index")
        if self.terminal or slot_index != self.next_slot_index:
            raise ValueError("ledger slot must be the next slot of an unfinished episode")
        violated,eligible=validate_counts(violated,eligible)
        pre_V,pre_N=self.V,self.N
        post_V,post_N=validate_counts(pre_V+violated,pre_N+eligible)
        before,after=cumulative_rate(pre_V,pre_N),cumulative_rate(post_V,post_N)
        adjustment=-self.target_probability if terminal and post_N>0 else 0.0
        cost=signed_rate_cost(pre_V,pre_N,post_V,post_N,terminal=terminal,target_probability=self.target_probability)
        step=RateCostStep(slot_index,pre_V,pre_N,post_V,post_N,after-before,adjustment,cost,bool(terminal))
        self.V,self.N,self.next_slot_index,self.terminal=post_V,post_N,slot_index+1,bool(terminal)
        self.signed_cost_sum=math.fsum((self.signed_cost_sum,cost))
        return step

    def aggregate_interval(self, steps):
        return aggregate_interval(steps,self.slots_per_interval)

    def state_dict(self):
        return dict(schema=EPISODE_RATE_GLOBAL_SCHEMA,target_probability=self.target_probability,slots_per_interval=self.slots_per_interval,
                    V=self.V,N=self.N,next_slot_index=self.next_slot_index,terminal=self.terminal,signed_cost_sum=self.signed_cost_sum)

    @classmethod
    def from_state_dict(cls, state):
        if state.get("schema")!=EPISODE_RATE_GLOBAL_SCHEMA:
            raise ValueError("incompatible episode-rate ledger schema")
        result=cls(state['target_probability'],state['slots_per_interval'])
        result.V,result.N=validate_counts(state['V'],state['N'])
        result.next_slot_index=_count(state['next_slot_index'],'next_slot_index')
        result.terminal=bool(state['terminal']);result.signed_cost_sum=float(state['signed_cost_sum'])
        expected=cumulative_rate(result.V,result.N)-(result.target_probability if result.terminal and result.N>0 else 0)
        if not math.isfinite(result.signed_cost_sum) or not math.isclose(result.signed_cost_sum,expected,rel_tol=0,abs_tol=1e-10):
            raise ValueError("ledger persisted cost/count conservation failed")
        return result


@dataclass(frozen=True)
class RateContextScales:
    count_scale: float = 100000.0
    effective_cost_scale: float = 10000.0
    lambda_ee_scale: float = .001

    def __post_init__(self):
        for field in ('count_scale','effective_cost_scale','lambda_ee_scale'):
            object.__setattr__(self,field,positive_finite(getattr(self,field),field))

    def metadata(self):
        return asdict(self)


def coerce_context_scales(scales=None):
    if scales is None:
        return RateContextScales()
    if isinstance(scales,RateContextScales):
        return scales
    if isinstance(scales,Mapping):
        return RateContextScales(**{name:scales[name] for name in ('count_scale','effective_cost_scale','lambda_ee_scale')})
    raise TypeError("rate context scales must be RateContextScales or its numeric metadata")


def context_metadata(scales=None):
    scales=coerce_context_scales(scales)
    return dict(schema=EPISODE_RATE_GLOBAL_SCHEMA,scales=scales.metadata(),clipping=False,
        movement_schema=MOVEMENT_RATE_CONTEXT_SCHEMA,routing_schema=ROUTING_RATE_CONTEXT_SCHEMA,
        movement_features=[{'name':'cumulative_violated_packets','raw_unit':'packets','divide_by':scales.count_scale},
            {'name':'cumulative_eligible_packets','raw_unit':'packets','divide_by':scales.count_scale},
            {'name':'effective_mu_delay_times_K','raw_unit':'movement reward per unit episode-rate residual','divide_by':scales.effective_cost_scale},
            {'name':'lambda_EE','raw_unit':'Mbit/J','divide_by':scales.lambda_ee_scale}],
        routing_features=[{'name':'cumulative_violated_packets','raw_unit':'packets','divide_by':scales.count_scale},
            {'name':'cumulative_eligible_packets','raw_unit':'packets','divide_by':scales.count_scale},
            {'name':'effective_lambda_cost_times_K','raw_unit':'routing reward per unit episode-rate residual','divide_by':scales.effective_cost_scale},
            {'name':'episode_remaining_time_fraction','raw_unit':'known time remaining / fixed500-second horizon','divide_by':1.0}])


def _context_state(state, dimension, *, append=False):
    source=np.asarray(state)
    if source.ndim<1 or (not append and source.shape[-1]<=dimension):
        raise ValueError("state lacks base features and declared episode-rate context")
    dtype=source.dtype if np.issubdtype(source.dtype,np.floating) else np.float32
    result=source.astype(dtype,copy=True)
    if not np.isfinite(result).all():
        raise ValueError("state must be finite")
    if append:
        result=np.concatenate((result,np.zeros(result.shape[:-1]+(dimension,),dtype=dtype)),axis=-1)
    return result


def _set_count_context(result, dimension, pre_V, pre_N, scales):
    if (pre_V is None)!=(pre_N is None):
        raise ValueError("both cumulative V and N must be supplied")
    if pre_V is not None:
        v,n=np.broadcast_arrays(np.asarray(pre_V),np.asarray(pre_N))
        if v.shape==result.shape[:-1]+(1,):
            v,n=v[...,0],n[...,0]
        if not (np.isfinite(v).all() and np.isfinite(n).all() and (v>=0).all() and (n>=v).all() and (np.floor(v)==v).all() and (np.floor(n)==n).all()):
            raise ValueError("context raw V/N must be integer counts with0<=V<=N")
        result[...,-dimension]=v/scales.count_scale;result[...,-dimension+1]=n/scales.count_scale


def rewrite_movement_context(state,effective_mu,lambda_ee,scales=None,*,pre_V=None,pre_N=None):
    scales=coerce_context_scales(scales);result=_context_state(state,MOVEMENT_RATE_CONTEXT_DIM)
    _set_count_context(result,MOVEMENT_RATE_CONTEXT_DIM,pre_V,pre_N,scales)
    result[...,-2]=nonnegative_finite(effective_mu,'effective_mu')/scales.effective_cost_scale
    result[...,-1]=nonnegative_finite(lambda_ee,'lambda_ee')/scales.lambda_ee_scale
    return result


def rewrite_routing_context(state,effective_lambda_cost,scales=None,*,pre_V=None,pre_N=None):
    scales=coerce_context_scales(scales);result=_context_state(state,ROUTING_RATE_CONTEXT_DIM)
    _set_count_context(result,ROUTING_RATE_CONTEXT_DIM,pre_V,pre_N,scales)
    if not ((result[...,-1]>=0).all() and (result[...,-1]<=1).all()):
        raise ValueError("routing remaining-time fraction must lie in [0,1]")
    result[...,-2]=nonnegative_finite(effective_lambda_cost,'effective_lambda_cost')/scales.effective_cost_scale
    return result


def append_movement_context(base,Vcum,Ncum,effective_mu,lambda_ee,scales=None):
    return rewrite_movement_context(_context_state(base,MOVEMENT_RATE_CONTEXT_DIM,append=True),effective_mu,lambda_ee,scales,pre_V=Vcum,pre_N=Ncum)


def append_routing_context(base,Vcum,Ncum,effective_lambda_cost,scales=None,*,remaining_time):
    result=_context_state(base,ROUTING_RATE_CONTEXT_DIM,append=True)
    fraction=np.asarray(remaining_time)
    if not (np.isfinite(fraction).all() and (fraction>=0).all() and (fraction<=1).all()):
        raise ValueError("routing remaining-time fraction must lie in [0,1]")
    result[...,-1]=fraction
    return rewrite_routing_context(result,effective_lambda_cost,scales,pre_V=Vcum,pre_N=Ncum)


def allocate_rate_replay_arrays(max_size):
    result={name:np.zeros((int(max_size),1),dtype=np.int64) for name in ('rate_pre_V','rate_pre_N','rate_post_V','rate_post_N')}
    result.update(rate_signed_cost=np.zeros((int(max_size),1),dtype=np.float64),rate_terminal=np.zeros((int(max_size),1),dtype=bool),
                  rate_mode=np.ones((int(max_size),1),dtype=np.int8),rate_K=np.zeros((int(max_size),1),dtype=np.float64))
    return result


def write_rate_replay_row(buffer,index,*,signed_cost,pre_V,pre_N,post_V,post_N,terminal):
    validate_rate_transition(signed_cost,pre_V,pre_N,post_V,post_N,terminal=terminal)
    buffer.rate_signed_cost[index,0]=float(signed_cost)
    for name,value in (('rate_pre_V',pre_V),('rate_pre_N',pre_N),('rate_post_V',post_V),('rate_post_N',post_N)):
        getattr(buffer,name)[index,0]=_count(value,name)
    buffer.rate_terminal[index,0]=bool(terminal);buffer.rate_mode[index,0]=1;buffer.rate_K[index,0]=buffer.episode_rate_K
