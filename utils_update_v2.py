import os

import numpy as np
import torch

from episode_rate_global import (
    EPISODE_RATE_GLOBAL_MODE,
    EPISODE_RATE_REPLAY_SCHEMA,
    LEGACY_DELAY_COST_MODE,
    MOVEMENT_RATE_CONTEXT_DIM,
    ROUTING_RATE_CONTEXT_DIM,
    RATE_REPLAY_FIELDS,
    allocate_rate_replay_arrays,
    coerce_context_scales,
    normalize_delay_cost_mode,
    positive_finite,
    rewrite_movement_context,
    rewrite_routing_context,
    write_rate_replay_row,
)

from centralized_movement import (
    MOVEMENT_STATE_DIM,
    NUM_UAV,
    movement_mask_from_state,
    project_joint_action,
    validate_movement_mask,
)
from experiment_config import (
    MOVEMENT_CONSTRAINT_WEIGHT_C9,
    MOVEMENT_CONSTRAINT_WEIGHT_C10,
    MOVEMENT_CONSTRAINT_WEIGHT_COM,
    TASK_POTENTIAL_BETA_COM,
    TASK_POTENTIAL_BETA_SEARCH,
    TASK_POTENTIAL_BETA_VS,
)
from replay_auxiliary import (
    REPLAY_AUXILIARY_FIELDS,
    REPLAY_AUXILIARY_SCHEMA_VERSION,
    allocate_auxiliary_arrays,
    reset_auxiliary_arrays,
    write_auxiliary_transition,
)


def _to_np_float32(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    x = np.asarray(x)
    return x.astype(np.float32, copy=False)

class ReplayBufferContinuous:
    def __init__(self, state_dim, action_dim, max_size=50_000, n_step=3, gamma=0.99, rng=None):
        self.max_size = int(max_size)
        self.ptr = 0
        self.size = 0
        self.total_added = 0
        self.rng = rng or np.random.default_rng(0)

        # 預配置為 float32，節省記憶體
        self.state      = np.zeros((self.max_size, state_dim), dtype=np.float32)
        self.action     = np.zeros((self.max_size, action_dim), dtype=np.float32)
        self.next_state = np.zeros((self.max_size, state_dim), dtype=np.float32)
        self.reward     = np.zeros((self.max_size, 1), dtype=np.float32)
        self.not_done   = np.zeros((self.max_size, 1), dtype=np.float32)
        self.tag_gt = np.full((self.max_size, 1), -1, dtype=np.int16)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.n_step_buffer = []  # 只放純數值/np.float32

    @torch.no_grad()
    def add(self, state, action, next_state, reward, done, tag_gt=None):
        s  = _to_np_float32(state)
        a  = _to_np_float32(action)
        ns = _to_np_float32(next_state)
        r  = float(reward)
        # c  = float(cost)
        d  = bool(done)
        tg = int(tag_gt) if tag_gt is not None else -1
        
        self.n_step_buffer.append((s, a, ns, r, d, tg))
        if len(self.n_step_buffer) < self.n_step:
            return

        R, next_s, done_flag = 0.0, None, False
        for idx, (_, _, ns_i, r_i, d_i, _) in enumerate(self.n_step_buffer):
            g = self.gamma ** idx
            R += g * float(r_i)
            # C += g * float(c_i)
            if d_i:
                done_flag = True
                next_s = ns_i
                break
        if not done_flag:
            next_s = self.n_step_buffer[-1][2]

        s0, a0, _, _, _, tg0 = self.n_step_buffer[0]

        i = self.ptr
        self.state[i]      = s0
        self.action[i]     = a0
        self.next_state[i] = next_s
        self.reward[i, 0]  = R
        # self.cost[i, 0]    = C
        self.not_done[i, 0]= 1.0 - float(done_flag)
        self.tag_gt[i, 0]   = tg0 

        self.ptr  = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        self.total_added += 1

        if d:
            self.n_step_buffer.clear()
        else:
            self.n_step_buffer.pop(0)

    # @torch.no_grad()
    # def add_TD3(self, state, action, next_state, reward, done, cost):
    #     # 和 add() 一樣，先轉成乾淨數值
    #     s  = _to_np_float32(state)
    #     a  = _to_np_float32(action)
    #     ns = _to_np_float32(next_state)
    #     r  = float(reward)
    #     d  = bool(done)
    #     c  = float(cost)

    #     self.n_step_buffer.append((s, a, ns, r, d, c))
    #     if len(self.n_step_buffer) < self.n_step:
    #         return

    #     R, next_s, done_flag = 0.0, None, False
    #     for idx, (_, _, ns_i, r_i, d_i, _) in enumerate(self.n_step_buffer):
    #         R += (self.gamma ** idx) * float(r_i)
    #         if d_i:
    #             done_flag = True
    #             next_s = ns_i
    #             break
    #     if not done_flag:
    #         next_s = self.n_step_buffer[-1][2]

    #     s0, a0, _, _, _, c0 = self.n_step_buffer[0]
    #     i = self.ptr
    #     self.state[i]       = s0
    #     self.action[i]      = a0
    #     self.next_state[i]  = next_s
    #     self.reward[i, 0]   = R
    #     self.not_done[i, 0] = 1.0 - float(done_flag)
    #     self.cost[i, 0]     = c0  # 或者依需求放入累積 cost

    #     self.ptr  = (self.ptr + 1) % self.max_size
    #     self.size = min(self.size + 1, self.max_size)

    #     if d:
    #         self.n_step_buffer.clear()
    #     else:
    #         self.n_step_buffer.pop(0)
    def sample_by_tag(self, batch_size, curr_tag, neighbor_step=2,
                      p_same=0.6, p_neighbor=0.2, include_cost=False):
        size = self.size
        assert size > 0, "Replay buffer is empty."
        n_same = int(batch_size * p_same)
        n_nei  = int(batch_size * p_neighbor)
        n_mix  = batch_size - n_same - n_nei

        tags = self.tag_gt[:size, 0]
        all_idx = np.arange(size)
        same_idx = all_idx[tags == int(curr_tag)]
        neigh_tags = {int(curr_tag - neighbor_step), int(curr_tag + neighbor_step)}
        neigh_idx = all_idx[np.isin(tags, list(neigh_tags))]

        def _pick(pool, k):
            if k <= 0:
                return np.empty((0,), dtype=np.int64)
            if len(pool) == 0:
                return self.rng.integers(0, size, size=k)
            replace = len(pool) < k
            return self.rng.choice(pool, size=k, replace=replace)

        ind = np.concatenate([
            _pick(same_idx, n_same),
            _pick(neigh_idx, n_nei),
            self.rng.integers(0, size, size=n_mix),
        ])
        return self._gather(ind)

    def _gather(self, ind):
        s  = torch.from_numpy(self.state[ind]).to(self.device)
        a  = torch.from_numpy(self.action[ind]).to(self.device)
        ns = torch.from_numpy(self.next_state[ind]).to(self.device)
        r  = torch.from_numpy(self.reward[ind]).to(self.device)
        nd = torch.from_numpy(self.not_done[ind]).to(self.device)
        ng = torch.from_numpy(self.tag_gt[ind]).to(self.device)
        
        return s, a, ns, r, nd, ng


class ReplayBufferJoint:
    """One-step joint replay supporting Dinkelbach reward reconstruction and stored terminal ratio objectives."""

    def __init__(
        self,
        state_dim,
        action_dim,
        max_size=50_000,
        rng=None,
        record_auxiliary=False,
        record_llm_reward=False,
        record_potential_shaping=False,
        delay_cost_mode=LEGACY_DELAY_COST_MODE,
        episode_rate_K=None,
        rate_context_scales=None,
    ):
        self.state_dim = int(state_dim)
        delay_cost_mode = normalize_delay_cost_mode(delay_cost_mode)
        self.delay_cost_mode = delay_cost_mode
        self.episode_rate_K = (
            positive_finite(episode_rate_K, "episode_rate_K")
            if delay_cost_mode == EPISODE_RATE_GLOBAL_MODE else None
        )
        self.rate_context_scales = (
            coerce_context_scales(rate_context_scales)
            if delay_cost_mode == EPISODE_RATE_GLOBAL_MODE else None
        )
        self.replay_schema_version = (
            EPISODE_RATE_REPLAY_SCHEMA
            if delay_cost_mode == EPISODE_RATE_GLOBAL_MODE else None
        )
        if delay_cost_mode == EPISODE_RATE_GLOBAL_MODE and self.state_dim <= MOVEMENT_RATE_CONTEXT_DIM:
            raise ValueError("episode-rate movement replay requires base state plus4 context features")
        self.max_size = int(max_size)
        self.ptr = 0
        self.size = 0
        self.total_added = 0
        self.rng = rng or np.random.default_rng(0)
        self.n_step = 1
        self.state = np.zeros((self.max_size, state_dim), dtype=np.float32)
        self.action = np.zeros((self.max_size, action_dim), dtype=np.float32)
        self.next_state = np.zeros((self.max_size, state_dim), dtype=np.float32)
        self.current_movement_mask = np.zeros(
            (self.max_size, NUM_UAV), dtype=bool
        )
        self.next_movement_mask = np.zeros(
            (self.max_size, NUM_UAV), dtype=bool
        )
        self.movement_mask_valid = np.zeros((self.max_size, 1), dtype=bool)
        self.not_done = np.zeros((self.max_size, 1), dtype=np.float32)
        self.delivered_mbits = np.zeros((self.max_size, 1), dtype=np.float32)
        self.total_mobility_energy = np.zeros((self.max_size, 1), dtype=np.float32)
        self.ratio_objective_reward = np.zeros(
            (self.max_size, 1), dtype=np.float32
        )
        self.c9_penalty = np.zeros((self.max_size, 1), dtype=np.float32)
        self.c10_penalty = np.zeros((self.max_size, 1), dtype=np.float32)
        self.com_range_penalty = np.zeros((self.max_size, 1), dtype=np.float32)
        self.deadline_eligible_count = np.zeros(
            (self.max_size, 1), dtype=np.int32
        )
        self.deadline_violated_count = np.zeros(
            (self.max_size, 1), dtype=np.int32
        )
        if self.delay_cost_mode == EPISODE_RATE_GLOBAL_MODE:
            for field, array in allocate_rate_replay_arrays(self.max_size).items():
                setattr(self, field, array)
        self.auxiliary_fields = REPLAY_AUXILIARY_FIELDS
        self.auxiliary_schema_version = REPLAY_AUXILIARY_SCHEMA_VERSION
        self.record_auxiliary = bool(record_auxiliary)
        self.record_llm_reward = bool(record_llm_reward)
        self.record_potential_shaping = bool(record_potential_shaping)
        if self.record_llm_reward:
            self.llm_extra_reward = np.zeros((self.max_size, 1), dtype=np.float32)
        if self.record_potential_shaping:
            self.potential_shaping = np.zeros((self.max_size, 1), dtype=np.float32)
        if self.record_auxiliary:
            self._allocate_auxiliary_storage()
        # VERIFICATION-ONLY factored-critic prototype: per-UAV local reward parts.
        self.verify_factored = os.environ.get("UAV_VERIFY_FACTORED") == "1"
        if self.verify_factored:
            self.verify_local_bits = np.zeros((self.max_size, NUM_UAV), dtype=np.float32)
            self.verify_local_com_pen = np.zeros((self.max_size, NUM_UAV), dtype=np.float32)
            self.verify_local_energy = np.zeros((self.max_size, NUM_UAV), dtype=np.float32)
            self.verify_local_viol = np.zeros((self.max_size, NUM_UAV), dtype=np.float32)
            self.verify_phi_pre = np.zeros((self.max_size, NUM_UAV), dtype=np.float32)
            self.verify_phi_post = np.zeros((self.max_size, NUM_UAV), dtype=np.float32)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def sample_factored(self, batch_size, current_lambda, mu_delay=0.0, delay_cost_scale_packets=10.0):
        """VERIFICATION-ONLY: batch with per-UAV Dinkelbach-local rewards
        r_i = bits_i - penalty_i - lambda * energy_i - mu * violations_i / scale.
        (P1: bits_i = generation proxy, violations_i = 0; P2: delivered-bit and violation shares.)"""
        if self.size <= 0:
            raise ValueError("Replay buffer is empty")
        indices = self.rng.integers(0, self.size, size=int(batch_size))
        local = (
            self.verify_local_bits[indices]
            - self.verify_local_com_pen[indices]
            - float(current_lambda) * self.verify_local_energy[indices]
            - float(mu_delay) * self.verify_local_viol[indices] / float(delay_cost_scale_packets)
        ).astype(np.float32)
        to = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(self.device)
        return (
            to(self.state[indices]),
            to(self.action[indices]),
            to(self.next_state[indices]),
            to(self.not_done[indices]),
            to(self.current_movement_mask[indices]),
            to(self.next_movement_mask[indices]),
            to(local),
            to(self.verify_phi_pre[indices]),
            to(self.verify_phi_post[indices]),
        )

    def _allocate_auxiliary_storage(self):
        if hasattr(self, "auxiliary_valid"):
            return
        for field, array in allocate_auxiliary_arrays(self.max_size).items():
            setattr(self, field, array)
        self.record_auxiliary = True

    def _reset_auxiliary_storage(self):
        return reset_auxiliary_arrays(self)

    @torch.no_grad()
    def add(
        self,
        state,
        action,
        next_state,
        done,
        delivered_mbits,
        total_mobility_energy,
        c9_penalty,
        c10_penalty,
        com_range_penalty,
        ratio_objective_reward=0.0,
        current_movement_mask=None,
        next_movement_mask=None,
        current_auxiliary_snapshot=None,
        next_auxiliary_snapshot=None,
        episode_id=-1,
        td3_step=-1,
        global_transition_id=-1,
        scenario_index=-1,
        scenario_id=None,
        dinkelbach_lambda=0.0,
        llm_extra_reward=None,
        potential_shaping=None,
        deadline_eligible_count=0,
        deadline_violated_count=0,
        rate_signed_cost=None,
        rate_pre_V=None,
        rate_pre_N=None,
        rate_post_V=None,
        rate_post_N=None,
        verify_local_bits=None,
        verify_local_com_pen=None,
        verify_local_energy=None,
        verify_local_viol=None,
        verify_phi_pre=None,
        verify_phi_post=None,
    ):
        index = self.ptr
        if getattr(self, "verify_factored", False):
            if verify_local_bits is None or verify_local_com_pen is None or verify_local_energy is None:
                raise ValueError("factored prototype replay requires per-UAV local reward parts")
            self.verify_local_bits[index] = np.asarray(verify_local_bits, dtype=np.float32)
            self.verify_local_com_pen[index] = np.asarray(verify_local_com_pen, dtype=np.float32)
            self.verify_local_energy[index] = np.asarray(verify_local_energy, dtype=np.float32)
            self.verify_local_viol[index] = (
                0.0 if verify_local_viol is None else np.asarray(verify_local_viol, dtype=np.float32)
            )
            self.verify_phi_pre[index] = (
                0.0 if verify_phi_pre is None else np.asarray(verify_phi_pre, dtype=np.float32)
            )
            self.verify_phi_post[index] = (
                0.0 if verify_phi_post is None else np.asarray(verify_phi_post, dtype=np.float32)
            )
        rate_values = (rate_signed_cost, rate_pre_V, rate_pre_N, rate_post_V, rate_post_N)
        if self.delay_cost_mode == EPISODE_RATE_GLOBAL_MODE:
            if any(value is None for value in rate_values):
                raise ValueError("episode-rate movement replay requires raw signed cost and pre/post counts")
            write_rate_replay_row(self, index, signed_cost=rate_signed_cost, pre_V=rate_pre_V, pre_N=rate_pre_N,
                                  post_V=rate_post_V, post_N=rate_post_N, terminal=done)
        elif any(value is not None for value in rate_values):
            raise ValueError("legacy movement replay cannot receive episode-rate raw fields")
        state_array = _to_np_float32(state)
        next_state_array = _to_np_float32(next_state)
        self.state[index] = state_array
        self.next_state[index] = next_state_array
        if (current_movement_mask is None) != (next_movement_mask is None):
            raise ValueError(
                "current_movement_mask and next_movement_mask must be provided together"
            )
        base_state_dim = self.state_dim - (MOVEMENT_RATE_CONTEXT_DIM if self.delay_cost_mode == EPISODE_RATE_GLOBAL_MODE else 0)
        if current_movement_mask is None and base_state_dim == MOVEMENT_STATE_DIM:
            current_movement_mask = movement_mask_from_state(state_array[:MOVEMENT_STATE_DIM])
            next_movement_mask = movement_mask_from_state(next_state_array[:MOVEMENT_STATE_DIM])
        if current_movement_mask is not None:
            current_mask = validate_movement_mask(current_movement_mask)
            next_mask = validate_movement_mask(next_movement_mask)
            if current_mask.ndim != 1 or next_mask.ndim != 1:
                raise ValueError("one replay transition requires unbatched movement masks")
            self.current_movement_mask[index] = np.asarray(current_mask, dtype=bool)
            self.next_movement_mask[index] = np.asarray(next_mask, dtype=bool)
            self.movement_mask_valid[index, 0] = True
            self.action[index] = project_joint_action(
                action, movement_mask=current_mask
            )
        else:
            self.current_movement_mask[index] = False
            self.next_movement_mask[index] = False
            self.movement_mask_valid[index, 0] = False
            self.action[index] = _to_np_float32(action)
        self.not_done[index, 0] = 1.0 - float(bool(done))
        self.delivered_mbits[index, 0] = float(delivered_mbits)
        self.total_mobility_energy[index, 0] = float(total_mobility_energy)
        self.ratio_objective_reward[index, 0] = float(ratio_objective_reward)
        self.c9_penalty[index, 0] = float(c9_penalty)
        self.c10_penalty[index, 0] = float(c10_penalty)
        self.com_range_penalty[index, 0] = float(com_range_penalty)
        eligible = int(deadline_eligible_count)
        violated = int(deadline_violated_count)
        if eligible < 0 or violated < 0 or violated > eligible:
            raise ValueError("invalid movement deadline eligible/violated counts")
        self.deadline_eligible_count[index, 0] = eligible
        self.deadline_violated_count[index, 0] = violated
        if self.record_llm_reward:
            if llm_extra_reward is None or not np.isfinite(llm_extra_reward):
                raise ValueError("LLM replay requires a finite extra reward")
            self.llm_extra_reward[index, 0] = float(llm_extra_reward)
        elif llm_extra_reward is not None:
            raise ValueError("baseline replay must not receive an LLM extra reward")
        if self.record_potential_shaping:
            if potential_shaping is None or not np.isfinite(potential_shaping):
                raise ValueError("potential replay requires finite shaping")
            self.potential_shaping[index, 0] = float(potential_shaping)
        elif potential_shaping is not None:
            raise ValueError("non-potential replay must not receive potential shaping")
        if (
            self.record_auxiliary
            or current_auxiliary_snapshot is not None
            or next_auxiliary_snapshot is not None
        ):
            self._allocate_auxiliary_storage()
            write_auxiliary_transition(
                self,
                index,
                current_auxiliary_snapshot,
                next_auxiliary_snapshot,
                episode_id=episode_id,
                td3_step=td3_step,
                global_transition_id=global_transition_id,
                scenario_index=scenario_index,
                scenario_id=scenario_id,
                dinkelbach_lambda=dinkelbach_lambda,
            )
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        self.total_added += 1

    def diagnostics(self):
        if self.size == 0:
            oldest = newest = None
        elif self.size < self.max_size:
            oldest, newest = 0, self.size - 1
        else:
            oldest, newest = self.ptr, (self.ptr - 1) % self.max_size
        diagnostics = {
            "capacity": int(self.max_size),
            "size": int(self.size),
            "write_pointer": int(self.ptr),
            "total_added": int(self.total_added),
            "wrapped": bool(self.total_added > self.max_size),
            "oldest_physical_index": oldest,
            "newest_physical_index": newest,
            "oldest_age": self.size - 1 if self.size else None,
            "newest_age": 0 if self.size else None,
        }
        if self.record_auxiliary:
            valid_count = int(np.count_nonzero(self.auxiliary_valid[: self.size]))
            diagnostics.update(
                {
                    "auxiliary_schema_version": self.auxiliary_schema_version,
                    "auxiliary_valid_count": valid_count,
                    "auxiliary_missing_count": int(self.size - valid_count),
                }
            )
        diagnostics["llm_extra_reward_enabled"] = self.record_llm_reward
        if self.record_potential_shaping:
            diagnostics["potential_shaping_enabled"] = True
        return diagnostics

    def _reward_numpy(
        self,
        indices,
        current_lambda,
        gamma,
        beta_search=TASK_POTENTIAL_BETA_SEARCH,
        beta_vs=TASK_POTENTIAL_BETA_VS,
        beta_com=TASK_POTENTIAL_BETA_COM,
        reward_mode="dinkelbach",
        task_potential_enabled=True,
        c10_penalty_enabled=False,
        llm_reward_beta=0.0,
        potential_shaping_enabled=False,
        td3_delay_cost_enabled=False,
        mu_delay=0.0,
        delay_cost_scale_packets=1.0,
        delay_cost_mode=None,
        episode_rate_K=None,
    ):
        mode, rate_K = self._resolved_delay_contract(delay_cost_mode, episode_rate_K)
        not_done = self.not_done[indices]
        delivered = self.delivered_mbits[indices]
        energy = self.total_mobility_energy[indices]
        if reward_mode == "dinkelbach":
            objective = delivered - float(current_lambda) * energy
        elif reward_mode == "ratio":
            objective = self.ratio_objective_reward[indices].copy()
            objective[~np.isfinite(objective)] = 0.0
        else:
            raise ValueError(f"unsupported reward mode: {reward_mode}")
        del not_done, beta_search, beta_vs
        penalty_scale = 1.0 if task_potential_enabled else 0.0
        if not np.isclose(
            float(beta_com), MOVEMENT_CONSTRAINT_WEIGHT_COM,
            rtol=0.0,
            atol=0.0,
        ):
            raise ValueError("beta_com must equal the authoritative COM weight")
        constraint_penalty = (
            MOVEMENT_CONSTRAINT_WEIGHT_C9 * self.c9_penalty[indices]
            + float(beta_com) * self.com_range_penalty[indices]
        )
        if c10_penalty_enabled:
            constraint_penalty = (
                constraint_penalty
                + MOVEMENT_CONSTRAINT_WEIGHT_C10 * self.c10_penalty[indices]
            )
        reward = objective - penalty_scale * constraint_penalty
        if td3_delay_cost_enabled:
            scale = float(delay_cost_scale_packets)
            multiplier = float(mu_delay)
            if not np.isfinite(scale) or scale <= 0.0:
                raise ValueError("delay_cost_scale_packets must be positive")
            if not np.isfinite(multiplier) or multiplier < 0.0:
                raise ValueError("mu_delay must be finite and non-negative")
            if mode == EPISODE_RATE_GLOBAL_MODE:
                if not np.isclose(float(gamma), 1.0, rtol=0, atol=0):
                    raise ValueError("episode-rate movement cost requires gamma1")
                self._validate_sampled_rate_rows(indices)
                reward = reward - multiplier * rate_K * self.rate_signed_cost[indices]
            else:
                reward = reward - multiplier * (
                    self.deadline_violated_count[indices].astype(np.float32) / scale
                )
        beta = float(llm_reward_beta)
        if beta != 0.0:
            if not self.record_llm_reward:
                raise RuntimeError("LLM reward requested from a baseline replay")
            reward = reward + beta * self.llm_extra_reward[indices]
        if potential_shaping_enabled:
            if not self.record_potential_shaping:
                raise RuntimeError("potential shaping requested from a non-potential replay")
            reward = reward + self.potential_shaping[indices]
        return reward.astype(np.float32, copy=False)

    def _resolved_delay_contract(self, delay_cost_mode=None, episode_rate_K=None):
        mode = self.delay_cost_mode if delay_cost_mode is None else normalize_delay_cost_mode(delay_cost_mode)
        if mode != self.delay_cost_mode:
            raise ValueError("cannot sample movement replay under another delay cost mode")
        rate_K = self.episode_rate_K
        if mode == EPISODE_RATE_GLOBAL_MODE and episode_rate_K is not None:
            candidate = positive_finite(episode_rate_K, "episode_rate_K")
            if candidate != rate_K:
                raise ValueError("cannot change frozen episode-rate K while sampling replay")
        return mode, rate_K

    def _validate_sampled_rate_rows(self, indices):
        if not ((self.rate_mode[indices] == 1).all() and (self.rate_K[indices] == self.episode_rate_K).all()
                and np.array_equal(self.rate_terminal[indices], self.not_done[indices] == 0)):
            raise RuntimeError("episode-rate replay mode/K/terminal metadata is incompatible")

    def sample(
        self,
        batch_size,
        current_lambda,
        gamma,
        beta_search=TASK_POTENTIAL_BETA_SEARCH,
        beta_vs=TASK_POTENTIAL_BETA_VS,
        beta_com=TASK_POTENTIAL_BETA_COM,
        reward_mode="dinkelbach",
        task_potential_enabled=True,
        c10_penalty_enabled=False,
        include_movement_masks=False,
        llm_reward_beta=0.0,
        potential_shaping_enabled=False,
        td3_delay_cost_enabled=False,
        mu_delay=0.0,
        delay_cost_scale_packets=1.0,
        delay_cost_mode=None,
        episode_rate_K=None,
    ):
        if self.size <= 0:
            raise ValueError("Replay buffer is empty")
        indices = self.rng.integers(0, self.size, size=int(batch_size))
        reward = self._reward_numpy(
            indices,
            current_lambda=current_lambda,
            gamma=gamma,
            beta_search=beta_search,
            beta_vs=beta_vs,
            beta_com=beta_com,
            reward_mode=reward_mode,
            task_potential_enabled=task_potential_enabled,
            c10_penalty_enabled=c10_penalty_enabled,
            llm_reward_beta=llm_reward_beta,
            potential_shaping_enabled=potential_shaping_enabled,
            td3_delay_cost_enabled=td3_delay_cost_enabled,
            mu_delay=mu_delay,
            delay_cost_scale_packets=delay_cost_scale_packets,
            delay_cost_mode=delay_cost_mode,
            episode_rate_K=episode_rate_K,
        )
        state, next_state = self.state[indices], self.next_state[indices]
        mode, rate_K = self._resolved_delay_contract(delay_cost_mode, episode_rate_K)
        if mode == EPISODE_RATE_GLOBAL_MODE:
            self._validate_sampled_rate_rows(indices)
            effective_mu = float(mu_delay) * rate_K if td3_delay_cost_enabled else 0.0
            state = rewrite_movement_context(state, effective_mu, current_lambda, self.rate_context_scales,
                pre_V=self.rate_pre_V[indices], pre_N=self.rate_pre_N[indices])
            next_state = rewrite_movement_context(next_state, effective_mu, current_lambda, self.rate_context_scales,
                pre_V=self.rate_post_V[indices], pre_N=self.rate_post_N[indices])
        batch = (
            torch.from_numpy(state).to(self.device),
            torch.from_numpy(self.action[indices]).to(self.device),
            torch.from_numpy(next_state).to(self.device),
            torch.from_numpy(reward).to(self.device),
            torch.from_numpy(self.not_done[indices]).to(self.device),
        )
        if not include_movement_masks:
            return batch
        if not self.movement_mask_valid[indices].all():
            raise RuntimeError(
                "sampled joint replay transitions lack authoritative movement projection masks"
            )
        return batch + (
            torch.from_numpy(self.current_movement_mask[indices]).to(self.device),
            torch.from_numpy(self.next_movement_mask[indices]).to(self.device),
        )

    @property
    def all_fields(self):
        fields = (
            "state",
            "action",
            "next_state",
            "not_done",
            "delivered_mbits",
            "total_mobility_energy",
            "c9_penalty",
            "c10_penalty",
            "com_range_penalty",
            "ratio_objective_reward",
            "deadline_eligible_count",
            "deadline_violated_count",
            "current_movement_mask",
            "next_movement_mask",
            "movement_mask_valid",
        )
        if self.record_llm_reward:
            fields = fields + ("llm_extra_reward",)
        if self.record_potential_shaping:
            fields = fields + ("potential_shaping",)
        if self.delay_cost_mode == EPISODE_RATE_GLOBAL_MODE:
            fields = fields + RATE_REPLAY_FIELDS
        return fields + (
            tuple(self.auxiliary_fields) if self.record_auxiliary else ()
        )

    @property
    def checkpoint_fields(self):
        return self.all_fields

    @property
    def episode_rate_fields(self):
        return RATE_REPLAY_FIELDS if self.delay_cost_mode == EPISODE_RATE_GLOBAL_MODE else ()

    def save_npz(self, path):
        arrays = {
            field: np.asarray(getattr(self, field)[: self.size])
            for field in self.all_fields
        }
        np.savez_compressed(path, **arrays)


class ReplayBufferEpisodeRateRouting:
    """One sender/slot row with global signed cost, independent of packet credit.

    Reward and cost critics consume the same sampled row and the same slot-time
    successor. The caller records each sender once per slot; raw sender, slot
    and episode identities are retained for auditing that contract.
    """

    def __init__(self, state_dim, action_dim, max_size=50_000, rng=None, *, episode_rate_K, rate_context_scales=None):
        self.state_dim, self.action_dim = int(state_dim), int(action_dim)
        if self.state_dim <= ROUTING_RATE_CONTEXT_DIM or self.action_dim <= 0:
            raise ValueError("routing replay requires base state plus4 context features and actions")
        self.max_size = int(max_size)
        if self.max_size <= 0:
            raise ValueError("replay capacity must be positive")
        self.ptr = self.size = self.total_added = 0
        self.rng = rng or np.random.default_rng(0)
        self.delay_cost_mode = EPISODE_RATE_GLOBAL_MODE
        self.episode_rate_K = positive_finite(episode_rate_K, "episode_rate_K")
        self.rate_context_scales = coerce_context_scales(rate_context_scales)
        self.replay_schema_version = EPISODE_RATE_REPLAY_SCHEMA
        self.n_step, self.gamma, self.n_step_buffer = 1, 1.0, []
        # Legacy lifecycle counters remain explicitly empty: this replay stores
        # global sender/slot rows, never packet-path attribution rows.
        self.path_cost_ptr = self.path_cost_size = self.path_cost_total_added = 0
        self.state = np.zeros((self.max_size,self.state_dim),dtype=np.float32)
        self.next_state = np.zeros_like(self.state)
        self.action = np.zeros((self.max_size,),dtype=np.int64)
        self.reward = np.zeros((self.max_size,1),dtype=np.float32)
        self.not_done = np.zeros((self.max_size,1),dtype=np.float32)
        self.action_mask = np.ones((self.max_size,self.action_dim),dtype=bool)
        self.next_action_mask = np.ones_like(self.action_mask)
        self.tag_gt = np.full((self.max_size,1),-1,dtype=np.int16)
        self.sender_id = np.full((self.max_size,),-1,dtype=np.int64)
        self.slot_index = np.full((self.max_size,),-1,dtype=np.int64)
        self.episode_id = np.full((self.max_size,),-1,dtype=np.int64)
        for field,array in allocate_rate_replay_arrays(self.max_size).items():
            setattr(self,field,array)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def K_route(self):
        return self.episode_rate_K

    @property
    def cost_ready_size(self):
        return self.size

    def _mask(self, mask):
        result=np.ones(self.action_dim,dtype=bool) if mask is None else np.asarray(mask,dtype=bool)
        if result.shape != (self.action_dim,) or not result.any():
            raise ValueError("routing slot action mask must have the declared shape and a legal action")
        return result

    def add(self,state,action,next_state,reward,done=None,*,rate_signed_cost,rate_pre_V,rate_pre_N,rate_post_V,rate_post_N,
            sender_id,slot_index,action_mask=None,next_action_mask=None,tag_gt=None,episode_id=-1,terminal=None):
        if done is None and terminal is None:
            raise ValueError("routing slot replay requires a terminal/done flag")
        if done is not None and terminal is not None and bool(done)!=bool(terminal):
            raise ValueError("routing slot terminal and done flags disagree")
        done = bool(terminal if done is None else done)
        state,next_state=_to_np_float32(state),_to_np_float32(next_state)
        if state.shape!=(self.state_dim,) or next_state.shape!=(self.state_dim,) or not np.isfinite(state).all() or not np.isfinite(next_state).all():
            raise ValueError("routing slot replay state shape or values invalid")
        current_mask,next_mask=self._mask(action_mask),self._mask(next_action_mask)
        a=int(action)
        if a!=action or not 0<=a<self.action_dim or not current_mask[a]:
            raise ValueError("routing slot replay action is illegal under its stored mask")
        if not np.isfinite(float(reward)):
            raise ValueError("routing base reward must be finite")
        if int(sender_id)!=sender_id or sender_id<0 or int(slot_index)!=slot_index or slot_index<0 or int(episode_id)!=episode_id:
            raise ValueError("routing slot replay identities must be integer values")
        index=self.ptr
        write_rate_replay_row(self,index,signed_cost=rate_signed_cost,pre_V=rate_pre_V,pre_N=rate_pre_N,
                              post_V=rate_post_V,post_N=rate_post_N,terminal=done)
        self.state[index]=state;self.next_state[index]=next_state;self.action[index]=a
        self.reward[index,0]=float(reward);self.not_done[index,0]=1.-float(bool(done))
        self.action_mask[index]=current_mask;self.next_action_mask[index]=next_mask
        self.tag_gt[index,0]=-1 if tag_gt is None else int(tag_gt)
        self.sender_id[index]=int(sender_id);self.slot_index[index]=int(slot_index);self.episode_id[index]=int(episode_id)
        self.ptr=(index+1)%self.max_size;self.size=min(self.size+1,self.max_size);self.total_added+=1

    def sample_with_masks(self,batch_size,*,current_lambda_cost):
        if self.size<=0:
            raise ValueError("routing slot replay is empty")
        multiplier=float(current_lambda_cost)
        if not np.isfinite(multiplier) or multiplier<0:
            raise ValueError("current_lambda_cost must be finite and non-negative")
        indices=self.rng.integers(0,self.size,size=int(batch_size))
        if not ((self.rate_mode[indices]==1).all() and (self.rate_K[indices]==self.episode_rate_K).all()
                and np.array_equal(self.rate_terminal[indices],self.not_done[indices]==0)):
            raise RuntimeError("routing episode-rate replay mode/K/terminal metadata is incompatible")
        effective=multiplier*self.episode_rate_K
        states=rewrite_routing_context(self.state[indices],effective,self.rate_context_scales,
            pre_V=self.rate_pre_V[indices],pre_N=self.rate_pre_N[indices])
        next_states=rewrite_routing_context(self.next_state[indices],effective,self.rate_context_scales,
            pre_V=self.rate_post_V[indices],pre_N=self.rate_post_N[indices])
        cost=(self.episode_rate_K*self.rate_signed_cost[indices]).astype(np.float32)
        arrays=(states,self.action[indices],next_states,self.reward[indices],cost,self.not_done[indices],
                self.action_mask[indices],self.next_action_mask[indices])
        return tuple(torch.from_numpy(array).to(self.device) for array in arrays)

    @property
    def all_fields(self):
        return ("state","action","next_state","reward","not_done","action_mask","next_action_mask",
                "tag_gt","sender_id","slot_index","episode_id")+RATE_REPLAY_FIELDS

    @property
    def checkpoint_fields(self):
        return self.all_fields

    @property
    def episode_rate_fields(self):
        return RATE_REPLAY_FIELDS

    def save_npz(self,path):
        np.savez_compressed(path,**{field:getattr(self,field)[:self.size] for field in self.all_fields})


EpisodeRateRoutingReplayBuffer = ReplayBufferEpisodeRateRouting


class ReplayBufferDiscrete:
    def __init__(self, state_dim, action_dim, max_size=50_000, n_step=3, gamma=0.99, rng=None):
        self.max_size = int(max_size)
        self.ptr = 0
        self.size = 0
        self.total_added = 0
        self.rng = rng or np.random.default_rng(0)
        self.tag_gt = np.full((self.max_size, 1), -1, dtype=np.int16)
        self.transition_id = np.full((self.max_size,), -1, dtype=np.int64)

        self.state      = np.zeros((self.max_size, state_dim), dtype=np.float32)
        self.action     = np.zeros((self.max_size,), dtype=np.int64)
        self.action_mask = np.ones((self.max_size, action_dim), dtype=bool)
        self.next_state = np.zeros((self.max_size, state_dim), dtype=np.float32)
        self.next_action_mask = np.ones((self.max_size, action_dim), dtype=bool)
        self.reward     = np.zeros((self.max_size, 1), dtype=np.float32)
        self.cost       = np.zeros((self.max_size, 1), dtype=np.float32)
        self.not_done   = np.zeros((self.max_size, 1), dtype=np.float32)
        self.cost_next_state = np.zeros(
            (self.max_size, state_dim), dtype=np.float32
        )
        self.cost_not_done = np.zeros((self.max_size, 1), dtype=np.float32)
        self.cost_ready = np.zeros((self.max_size, 1), dtype=bool)
        # Packet-path cost samples are independent of sender-time reward rows.
        # One selected action may affect multiple packets, so a single reward
        # transition ID cannot be the storage key for cost causality.
        self.path_cost_state = np.zeros(
            (self.max_size, state_dim), dtype=np.float32
        )
        self.path_cost_action = np.zeros((self.max_size,), dtype=np.int64)
        self.path_cost_action_mask = np.ones(
            (self.max_size, action_dim), dtype=bool
        )
        self.path_cost_next_state = np.zeros(
            (self.max_size, state_dim), dtype=np.float32
        )
        self.path_cost_next_action_mask = np.ones(
            (self.max_size, action_dim), dtype=bool
        )
        self.path_cost_value = np.zeros((self.max_size, 1), dtype=np.float32)
        self.path_cost_not_done = np.zeros(
            (self.max_size, 1), dtype=np.float32
        )
        self.path_cost_tag_gt = np.full(
            (self.max_size, 1), -1, dtype=np.int16
        )
        self.path_cost_transition_id = np.full(
            (self.max_size,), -1, dtype=np.int64
        )
        self.path_cost_packet_id = np.full(
            (self.max_size,), -1, dtype=np.int64
        )
        self.path_cost_ptr = 0
        self.path_cost_size = 0
        self.path_cost_total_added = 0

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.n_step = int(n_step)
        self.gamma = float(gamma)
        self.n_step_buffer = []
        self.latest_index_by_agent = {}
        self.index_by_transition_id = {}

    @torch.no_grad()
    def add(
        self, state, action, next_state, reward, cost, done, tag_gt=None,
        agent_id=None, transition_id=None, action_mask=None,
        next_action_mask=None,
    ):
        s  = _to_np_float32(state)
        a  = _to_np_float32(action)
        ns = _to_np_float32(next_state)
        r  = float(reward)
        d  = bool(done)
        c  = float(cost)
        tg = int(tag_gt) if tag_gt is not None else -1
        tid = int(transition_id) if transition_id is not None else -1
        am = self._validated_action_mask(action_mask)
        nam = self._validated_action_mask(next_action_mask)
        action_index = int(a)
        if action_index < 0 or action_index >= am.size or not bool(am[action_index]):
            raise ValueError("routing replay action is illegal under its decision mask")

        self.n_step_buffer.append((s, a, ns, r, c, d, tg, tid, am, nam))
        if len(self.n_step_buffer) < self.n_step:
            return

        R, C, next_s, done_flag = 0.0, 0.0, None, False
        for idx, (_, _, ns_i, r_i, c_i, d_i, _, _, _, _) in enumerate(self.n_step_buffer):
            g = self.gamma ** idx
            R += g * float(r_i)
            C += g * float(c_i)
            if d_i:
                done_flag = True
                next_s = ns_i
                break
        if not done_flag:
            next_s = self.n_step_buffer[-1][2]

        s0, a0, _, _, _, _, tg0, tid0, am0, _ = self.n_step_buffer[0]
        next_am = self.n_step_buffer[idx][9]

        i = self.ptr
        previous_transition_id = int(self.transition_id[i])
        if previous_transition_id >= 0:
            self.index_by_transition_id.pop(previous_transition_id, None)
        self.state[i]       = s0
        self.action[i]      = a0
        self.action_mask[i] = am0
        self.next_state[i]  = next_s
        self.next_action_mask[i] = next_am
        self.reward[i, 0]   = R
        self.cost[i, 0]     = C
        self.not_done[i, 0] = 1.0 - float(done_flag)
        self.tag_gt[i, 0]   = tg0  # ★ 寫入場景標籤
        self.transition_id[i] = tid0
        self.cost_next_state[i] = next_s if tid0 < 0 else 0.0
        self.cost_not_done[i, 0] = (
            1.0 - float(done_flag) if tid0 < 0 else 0.0
        )
        self.cost_ready[i, 0] = tid0 < 0
        if tid0 >= 0:
            self.index_by_transition_id[tid0] = i
        if agent_id is not None:
            self.latest_index_by_agent[int(agent_id)] = i

        self.ptr  = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        self.total_added += 1

        if d:
            self.n_step_buffer.clear()
        else:
            self.n_step_buffer.pop(0)

    @property
    def cost_ready_size(self):
        return int(
            self.path_cost_size
            + np.count_nonzero(self.cost_ready[: self.size, 0])
        )

    def add_cost_transition(
        self,
        state,
        action,
        next_state,
        cost,
        done,
        *,
        tag_gt=None,
        transition_id=None,
        packet_id=None,
        action_mask=None,
        next_action_mask=None,
    ):
        """Append one packet-use cost transition without duplicating reward."""

        state_array = _to_np_float32(state)
        next_state_array = _to_np_float32(next_state)
        if state_array.shape != self.path_cost_state[0].shape:
            raise ValueError("packet cost state shape is incompatible with replay")
        if next_state_array.shape != self.path_cost_next_state[0].shape:
            raise ValueError(
                "packet cost next-state shape is incompatible with replay"
            )
        value = float(cost)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("packet-chain cost must be finite and non-negative")
        index = self.path_cost_ptr
        self.path_cost_state[index] = state_array
        self.path_cost_action[index] = int(action)
        stored_action_mask = self._validated_action_mask(
            action_mask
        )
        if not bool(stored_action_mask[int(action)]):
            raise ValueError(
                "packet-path action is illegal under its decision mask"
            )
        self.path_cost_action_mask[index] = stored_action_mask
        self.path_cost_next_state[index] = next_state_array
        self.path_cost_next_action_mask[index] = self._validated_action_mask(
            next_action_mask
        )
        self.path_cost_value[index, 0] = value
        self.path_cost_not_done[index, 0] = 1.0 - float(bool(done))
        self.path_cost_tag_gt[index, 0] = (
            -1 if tag_gt is None else int(tag_gt)
        )
        self.path_cost_transition_id[index] = (
            -1 if transition_id is None else int(transition_id)
        )
        self.path_cost_packet_id[index] = (
            -1 if packet_id is None else int(packet_id)
        )
        self.path_cost_ptr = (index + 1) % self.max_size
        self.path_cost_size = min(self.path_cost_size + 1, self.max_size)
        self.path_cost_total_added += 1
        audit = getattr(self, "routing_cost_audit_collector", None)
        if audit is not None and packet_id is not None:
            audit.observe_cost_replay_write(index=index, packet_id=packet_id, transition_id=transition_id, cost=value, done=done)
        return True

    def attach_cost_transition(self, transition_id, next_state, cost, done):
        """Attach packet-chain cost causality to an existing reward row."""

        transition_id = int(transition_id)
        index = self.index_by_transition_id.get(transition_id)
        if index is None:
            matches = np.flatnonzero(
                self.transition_id[: self.size] == transition_id
            )
            if matches.size != 1:
                return False
            index = int(matches[0])
            self.index_by_transition_id[transition_id] = index
        if int(self.transition_id[index]) != transition_id:
            self.index_by_transition_id.pop(transition_id, None)
            return False
        if bool(self.cost_ready[index, 0]):
            raise AssertionError("packet-chain cost transition was attached twice")
        next_state_array = _to_np_float32(next_state)
        if next_state_array.shape != self.cost_next_state[index].shape:
            raise ValueError("cost next-state shape is incompatible with replay")
        value = float(cost)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError("packet-chain cost must be finite and non-negative")
        self.cost_next_state[index] = next_state_array
        self.cost[index, 0] = value
        self.cost_not_done[index, 0] = 1.0 - float(bool(done))
        self.cost_ready[index, 0] = True
        return True

    def sample(self, batch_size, include_cost=False):
        ind = self.rng.integers(0, self.size, size=batch_size)
        return self._gather(ind, include_cost=include_cost)

    def sample_with_masks(self, batch_size):
        ind = self.rng.integers(0, self.size, size=batch_size)
        return (*self._gather(ind),
                torch.from_numpy(self.action_mask[ind]).to(self.device),
                torch.from_numpy(self.next_action_mask[ind]).to(self.device))

    def sample_cost(self, batch_size):
        if self.path_cost_size > 0:
            indices = self.rng.integers(
                0, self.path_cost_size, size=int(batch_size)
            )
            audit = getattr(self, "routing_cost_audit_collector", None)
            if audit is not None:
                self._routing_cost_audit_last_batch = audit.cost_batch_metadata(
                    indices, packet_ids=self.path_cost_packet_id[indices],
                    transition_ids=self.path_cost_transition_id[indices],
                    costs=self.path_cost_value[indices, 0],
                    not_done=self.path_cost_not_done[indices, 0],
                )
                audit.observe_cost_batch(self._routing_cost_audit_last_batch)
            return (
                torch.from_numpy(self.path_cost_state[indices]).to(self.device),
                torch.from_numpy(self.path_cost_action[indices]).to(self.device),
                torch.from_numpy(self.path_cost_next_state[indices]).to(self.device),
                torch.from_numpy(self.path_cost_value[indices]).to(self.device),
                torch.from_numpy(self.path_cost_not_done[indices]).to(self.device),
            )
        ready = np.flatnonzero(self.cost_ready[: self.size, 0])
        if ready.size == 0:
            raise ValueError("routing replay has no packet-chain cost transitions")
        indices = self.rng.choice(ready, size=int(batch_size), replace=True)
        audit = getattr(self, "routing_cost_audit_collector", None)
        if audit is not None:
            self._routing_cost_audit_last_batch = audit.cost_batch_metadata(
                [-1] * len(indices),
                transition_ids=self.transition_id[indices], costs=self.cost[indices, 0],
            )
            audit.observe_cost_batch(self._routing_cost_audit_last_batch)
        return (
            torch.from_numpy(self.state[indices]).to(self.device),
            torch.from_numpy(self.action[indices]).to(self.device),
            torch.from_numpy(self.cost_next_state[indices]).to(self.device),
            torch.from_numpy(self.cost[indices]).to(self.device),
            torch.from_numpy(self.cost_not_done[indices]).to(self.device),
        )

    def sample_cost_with_masks(self, batch_size):
        if self.path_cost_size > 0:
            indices = self.rng.integers(
                0, self.path_cost_size, size=int(batch_size)
            )
            audit = getattr(self, "routing_cost_audit_collector", None)
            if audit is not None:
                self._routing_cost_audit_last_batch = audit.cost_batch_metadata(
                    indices, packet_ids=self.path_cost_packet_id[indices],
                    transition_ids=self.path_cost_transition_id[indices],
                    costs=self.path_cost_value[indices, 0],
                    not_done=self.path_cost_not_done[indices, 0],
                )
                audit.observe_cost_batch(self._routing_cost_audit_last_batch)
            return (
                torch.from_numpy(self.path_cost_state[indices]).to(self.device),
                torch.from_numpy(self.path_cost_action[indices]).to(self.device),
                torch.from_numpy(self.path_cost_next_state[indices]).to(self.device),
                torch.from_numpy(self.path_cost_value[indices]).to(self.device),
                torch.from_numpy(self.path_cost_not_done[indices]).to(self.device),
                torch.from_numpy(self.path_cost_action_mask[indices]).to(self.device),
                torch.from_numpy(self.path_cost_next_action_mask[indices]).to(self.device),
            )
        ready = np.flatnonzero(self.cost_ready[: self.size, 0])
        if ready.size == 0:
            raise ValueError("routing replay has no packet-chain cost transitions")
        indices = self.rng.choice(ready, size=int(batch_size), replace=True)
        audit = getattr(self, "routing_cost_audit_collector", None)
        if audit is not None:
            self._routing_cost_audit_last_batch = audit.cost_batch_metadata(
                [-1] * len(indices),
                transition_ids=self.transition_id[indices], costs=self.cost[indices, 0],
            )
            audit.observe_cost_batch(self._routing_cost_audit_last_batch)
        return (
            torch.from_numpy(self.state[indices]).to(self.device),
            torch.from_numpy(self.action[indices]).to(self.device),
            torch.from_numpy(self.cost_next_state[indices]).to(self.device),
            torch.from_numpy(self.cost[indices]).to(self.device),
            torch.from_numpy(self.cost_not_done[indices]).to(self.device),
            torch.from_numpy(self.action_mask[indices]).to(self.device),
            torch.from_numpy(self.next_action_mask[indices]).to(self.device),
        )

    def _validated_action_mask(self, value):
        if value is None:
            return np.ones(self.action_mask.shape[1], dtype=bool)
        result = np.asarray(value, dtype=bool).copy()
        if result.shape != (self.action_mask.shape[1],):
            raise ValueError("routing replay action mask has incompatible shape")
        if not result.any():
            raise ValueError("routing replay action mask must allow one action")
        return result

    def sample_by_tag(self, batch_size, curr_tag, neighbor_step=2,
                      p_same=0.6, p_neighbor=0.2, include_cost=False):
        size = self.size
        assert size > 0, "Replay buffer is empty."
        n_same = int(batch_size * p_same)
        n_nei  = int(batch_size * p_neighbor)
        n_mix  = batch_size - n_same - n_nei

        tags = self.tag_gt[:size, 0]
        all_idx = np.arange(size)
        same_idx = all_idx[tags == int(curr_tag)]
        neigh_tags = {int(curr_tag - neighbor_step), int(curr_tag + neighbor_step)}
        neigh_idx = all_idx[np.isin(tags, list(neigh_tags))]

        def _pick(pool, k):
            if k <= 0:
                return np.empty((0,), dtype=np.int64)
            if len(pool) == 0:
                return self.rng.integers(0, size, size=k)
            replace = len(pool) < k
            return self.rng.choice(pool, size=k, replace=replace)

        ind = np.concatenate([
            _pick(same_idx, n_same),
            _pick(neigh_idx, n_nei),
            self.rng.integers(0, size, size=n_mix),
        ])
        return self._gather(ind, include_cost=include_cost)

    def _gather(self, ind, include_cost=False):
        s  = torch.from_numpy(self.state[ind]).to(self.device)
        a  = torch.from_numpy(self.action[ind]).to(self.device)
        ns = torch.from_numpy(self.next_state[ind]).to(self.device)
        r  = torch.from_numpy(self.reward[ind]).to(self.device)
        c  = torch.from_numpy(self.cost[ind]).to(self.device)
        nd = torch.from_numpy(self.not_done[ind]).to(self.device)
        if include_cost:
            return s, a, ns, r, c, nd
        else:
            return s, a, ns, r, c, nd
