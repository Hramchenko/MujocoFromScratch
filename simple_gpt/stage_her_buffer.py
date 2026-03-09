from __future__ import annotations

from typing import Any, Literal, Optional, Sequence, Tuple, Callable

import numpy as np
import torch as th
from stable_baselines3.her.her_replay_buffer import HerReplayBuffer
from stable_baselines3.her.goal_selection_strategy import GoalSelectionStrategy


StageFilter = Literal["none", "same", "same_or_future"]
StageEncoding = Literal["scalar", "onehot"]

def make_extract_stage_function(        
        stage_encoding: StageEncoding = "scalar",
        stage_index: int = 0,                     # used when stage_encoding="scalar"
        stage_slice: Tuple[int, int] = (0, 0)     # used when stage_encoding="onehot": [start, end)):
) -> Callable[[np.ndarray], np.ndarray]:
    def _extract_stage(goals_2d: np.ndarray) -> np.ndarray:
        """
        goals_2d: shape (batch, goal_dim)
        returns: int64 array (batch,)
        """
        if stage_encoding == "scalar":
            # stage stored as a single scalar (often float) -> round to nearest int
            return np.rint(goals_2d[:, stage_index]).astype(np.int64)

        if stage_encoding == "onehot":
            s0, s1 = stage_slice
            if s1 <= s0:
                raise ValueError("stage_slice must be (start, end) with end > start for onehot encoding.")
            return np.argmax(goals_2d[:, s0:s1], axis=1).astype(np.int64)

        raise ValueError(f"Unknown stage_encoding={stage_encoding}")    
    return _extract_stage


# class StageHerReplayBuffer(HerReplayBuffer):
#     """
#     HER replay buffer that supports multi-stage goals where stage id is embedded into the goal vector.

#     Key idea:
#       - achieved_goal and desired_goal have identical shape (SB3 requirement).
#       - stage id is a part of the goal vector.
#       - during HER relabeling we can restrict which stages are allowed:
#           * none: standard HER
#           * same: only relabel goals whose achieved_stage == desired_stage
#           * same_or_future: achieved_stage >= desired_stage (useful for sequential tasks)

#     Optional:
#       - relabel_mask: boolean mask over goal dims; if provided, only those dims are replaced by HER,
#         the rest are kept from the original desired_goal of the transition.
#     """

#     def __init__(
#         self,
#         *args,
#         extract_stage_function: Callable[[np.ndarray], np.ndarray],
#         stage_filter: StageFilter = "none",
#         max_resample_attempts: int = 10,
#         relabel_mask: Optional[Sequence[bool]] = None,
#         **kwargs,
#     ):
#         super().__init__(*args, **kwargs)

#         self._extract_stage = extract_stage_function
#         self.stage_filter = stage_filter
#         self.max_resample_attempts = int(max_resample_attempts)

#         self._relabel_mask = None
#         if relabel_mask is not None:
#             mask = np.asarray(relabel_mask, dtype=bool)
#             self._relabel_mask = mask



#     def _ok_stage(self, achieved_stage: int, desired_stage: int) -> bool:
#         if self.stage_filter == "none":
#             return True
#         if self.stage_filter == "same":
#             return achieved_stage == desired_stage
#         if self.stage_filter == "same_or_future":
#             return achieved_stage >= desired_stage
#         raise ValueError(f"Unknown stage_filter={self.stage_filter}")

#     def _sample_one_transition_index(self, batch_idx: int, env_idx: int) -> int:
#         """
#         Mirrors SB3 HerReplayBuffer goal sampling logic (episode/final/future),
#         then returns the buffer index for the sampled transition.
#         """
#         ep_start = int(self.ep_start[batch_idx, env_idx])
#         ep_len = int(self.ep_length[batch_idx, env_idx])

#         if self.goal_selection_strategy == GoalSelectionStrategy.FINAL:
#             t_in_ep = ep_len - 1

#         elif self.goal_selection_strategy == GoalSelectionStrategy.EPISODE:
#             t_in_ep = np.random.randint(0, ep_len)

#         elif self.goal_selection_strategy == GoalSelectionStrategy.FUTURE:
#             # inclusive future: current transition can be sampled in SB3 :contentReference[oaicite:1]{index=1}
#             cur_in_ep = int((batch_idx - ep_start) % self.buffer_size)
#             t_in_ep = np.random.randint(cur_in_ep, ep_len)

#         else:
#             raise ValueError(f"Unsupported goal strategy: {self.goal_selection_strategy}")

#         return (ep_start + t_in_ep) % self.buffer_size

#     def _sample_goals(self, batch_indices: np.ndarray, env_indices: np.ndarray) -> np.ndarray:
#         """
#         Override: add stage-aware filtering + optional partial relabeling via mask.
#         """
#         # original desired goals for those transitions (needed for stage_filter and optional relabel_mask)
#         desired_goals = self.observations["desired_goal"][batch_indices, env_indices, :]

#         # first, do a standard HER sampling (as in SB3) :contentReference[oaicite:2]{index=2}
#         # sample transition indices in episode according to strategy
#         batch_ep_start = self.ep_start[batch_indices, env_indices]
#         batch_ep_length = self.ep_length[batch_indices, env_indices]

#         if self.goal_selection_strategy == GoalSelectionStrategy.FINAL:
#             t_in_ep = batch_ep_length - 1
#         elif self.goal_selection_strategy == GoalSelectionStrategy.FUTURE:
#             cur_in_ep = (batch_indices - batch_ep_start) % self.buffer_size
#             t_in_ep = np.random.randint(cur_in_ep, batch_ep_length)
#         elif self.goal_selection_strategy == GoalSelectionStrategy.EPISODE:
#             t_in_ep = np.random.randint(0, batch_ep_length)
#         else:
#             raise ValueError(f"Unsupported goal strategy: {self.goal_selection_strategy}")

#         transition_indices = (t_in_ep + batch_ep_start) % self.buffer_size
#         sampled_goals = self.next_observations["achieved_goal"][transition_indices, env_indices]

#         if self.stage_filter != "none":
#             desired_stage = self._extract_stage(desired_goals)
#             sampled_stage = self._extract_stage(sampled_goals)

#             # resample those that violate stage constraint
#             bad = np.array([not self._ok_stage(int(a), int(d)) for a, d in zip(sampled_stage, desired_stage)], dtype=bool)
#             if bad.any():
#                 bad_idx = np.flatnonzero(bad)
#                 for j in bad_idx:
#                     b_i = int(batch_indices[j])
#                     e_i = int(env_indices[j])
#                     d_s = int(desired_stage[j])

#                     # try a few times; if still impossible, keep original sampled goal (fallback)
#                     for _ in range(self.max_resample_attempts):
#                         tr_idx = self._sample_one_transition_index(b_i, e_i)
#                         g = self.next_observations["achieved_goal"][tr_idx, e_i]
#                         a_s = int(self._extract_stage(g.reshape(1, -1))[0])
#                         if self._ok_stage(a_s, d_s):
#                             transition_indices[j] = tr_idx
#                             sampled_goals[j] = g
#                             break

#         # optional: only relabel selected dimensions
#         if self._relabel_mask is not None:
#             if self._relabel_mask.shape[0] != sampled_goals.shape[1]:
#                 raise ValueError(
#                     f"relabel_mask has dim {self._relabel_mask.shape[0]} but goal_dim is {sampled_goals.shape[1]}"
#                 )
#             new_goals = desired_goals.copy()
#             new_goals[:, self._relabel_mask] = sampled_goals[:, self._relabel_mask]
#             return new_goals.astype(np.float32)

#         return sampled_goals.astype(np.float32)


from typing import Callable, Optional, Sequence, Tuple, Dict

StageFilter = str  # "none" | "same" | "same_or_future"



import copy
import warnings
from bisect import bisect_left
from typing import Any, Callable, Optional, Union

import numpy as np
import torch as th
from gymnasium import spaces

from stable_baselines3.common.buffers import DictReplayBuffer
from stable_baselines3.common.type_aliases import DictReplayBufferSamples
from stable_baselines3.common.vec_env import VecEnv, VecNormalize
from stable_baselines3.her.goal_selection_strategy import KEY_TO_GOAL_STRATEGY, GoalSelectionStrategy

StageFilter = str  # "none" | "same" | "same_or_future"

class StageHerReplayBuffer(DictReplayBuffer):
    """
    Stage-aware HER replay buffer.

    Key differences vs SB3 HerReplayBuffer:
    - Stores stage per transition using `extract_stage_function(achieved_goal)`.
    - Samples HER goals only from future transitions in the SAME EPISODE with the SAME STAGE.
      If not found, that virtual transition is skipped (replaced by a real one in the final batch).
    - Supports custom desired_goal construction from future achieved_goal + info via callback
      `desired_goal_from_future(future_achieved_goal, future_info_list)`.
    """

    env: Optional[VecEnv]

    def __init__(
        self,
        buffer_size: int,
        observation_space: spaces.Dict,
        action_space: spaces.Space,
        env: VecEnv,
        device: Union[th.device, str] = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        handle_timeout_termination: bool = True,
        n_sampled_goal: int = 4,
        goal_selection_strategy: Union[GoalSelectionStrategy, str] = "future",
        stage_filter: StageFilter = "same_or_future",
        copy_info_dict: bool = False,
        # ---- new ----
        extract_stage_function: Callable[[np.ndarray], np.ndarray] = None,  # type: ignore[assignment]
        desired_goal_from_future: Optional[
            Callable[[np.ndarray, list[dict[str, Any]]], np.ndarray]
        ] = None,
    ):
        super().__init__(
            buffer_size,
            observation_space,
            action_space,
            device=device,
            n_envs=n_envs,
            optimize_memory_usage=optimize_memory_usage,
            handle_timeout_termination=handle_timeout_termination,
        )
        self.env = env
        self.copy_info_dict = copy_info_dict

        if isinstance(goal_selection_strategy, str):
            self.goal_selection_strategy = KEY_TO_GOAL_STRATEGY[goal_selection_strategy.lower()]
        else:
            self.goal_selection_strategy = goal_selection_strategy

        assert isinstance(
            self.goal_selection_strategy, GoalSelectionStrategy
        ), f"Invalid goal selection strategy, please use one of {list(GoalSelectionStrategy)}"

        self.n_sampled_goal = n_sampled_goal
        self.her_ratio = 1 - (1.0 / (self.n_sampled_goal + 1))

        self.infos = np.array([[{} for _ in range(self.n_envs)] for _ in range(self.buffer_size)])
        self.ep_start = np.zeros((self.buffer_size, self.n_envs), dtype=np.int64)
        self.ep_length = np.zeros((self.buffer_size, self.n_envs), dtype=np.int64)
        self._current_ep_start = np.zeros(self.n_envs, dtype=np.int64)

        # ---- new ----
        if extract_stage_function is None:
            raise ValueError("extract_stage_function must be provided.")
        self.extract_stage_function = extract_stage_function
        self.desired_goal_from_future = desired_goal_from_future

        # stage per transition (at time t)
        self.stages = np.zeros((self.buffer_size, self.n_envs), dtype=np.int32)

        # Per env: episode_start -> stage -> list[offset_in_episode]
        # offset_in_episode is in [0, ep_len-1] (mod buffer size arithmetic)
        self._episode_stage_offsets: list[dict[int, dict[int, list[int]]]] = [
            {} for _ in range(self.n_envs)
        ]

        self.stage_filter = stage_filter

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        del state["env"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        assert "env" not in state
        self.env = None

    def set_env(self, env: VecEnv) -> None:
        if self.env is not None:
            raise ValueError("Trying to set env of already initialized environment.")
        self.env = env

    def add(  # type: ignore[override]
        self,
        obs: dict[str, np.ndarray],
        next_obs: dict[str, np.ndarray],
        action: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        infos: list[dict[str, Any]],
    ) -> None:
        # When overwriting, invalidate old episodes (SB3 logic) + delete their stage maps.
        for env_idx in range(self.n_envs):
            episode_start = self.ep_start[self.pos, env_idx]
            episode_length = self.ep_length[self.pos, env_idx]
            if episode_length > 0:
                # delete mapping for that old episode
                self._episode_stage_offsets[env_idx].pop(int(episode_start), None)

                # SB3 invalidation of all transitions in old episode
                episode_end = episode_start + episode_length
                episode_indices = np.arange(self.pos, episode_end) % self.buffer_size
                self.ep_length[episode_indices, env_idx] = 0

        # Update episode start for this position
        self.ep_start[self.pos] = self._current_ep_start.copy()

        if self.copy_info_dict:
            self.infos[self.pos] = infos  # type: ignore[assignment]

        # ---- new: store stage + update dict incrementally (NO rebuilding at sampling) ----
        achieved = obs["achieved_goal"]  # shape: (n_envs, goal_dim)
        stages = self.extract_stage_function(achieved)
        stages = np.asarray(stages).reshape(-1)
        if stages.shape[0] != self.n_envs:
            raise ValueError(
                f"extract_stage_function must return shape (n_envs,), got {stages.shape} with n_envs={self.n_envs}"
            )
        self.stages[self.pos, :] = stages.astype(np.int32)

        for env_idx in range(self.n_envs):
            ep_start = int(self._current_ep_start[env_idx])
            stage = int(self.stages[self.pos, env_idx])

            # offset in episode (mod buffer size)
            offset = int((self.pos - ep_start) % self.buffer_size)

            per_env = self._episode_stage_offsets[env_idx]
            per_ep = per_env.get(ep_start)
            if per_ep is None:
                per_ep = {}
                per_env[ep_start] = per_ep
            per_stage_list = per_ep.get(stage)
            if per_stage_list is None:
                per_stage_list = []
                per_ep[stage] = per_stage_list
            per_stage_list.append(offset)

        # Store transition
        super().add(obs, next_obs, action, reward, done, infos)

        # Episode end -> store episode length
        for env_idx in range(self.n_envs):
            if done[env_idx]:
                self._compute_episode_length(env_idx)

    def _compute_episode_length(self, env_idx: int) -> None:
        episode_start = self._current_ep_start[env_idx]
        episode_end = self.pos
        if episode_end < episode_start:
            episode_end += self.buffer_size
        episode_indices = np.arange(episode_start, episode_end) % self.buffer_size
        self.ep_length[episode_indices, env_idx] = episode_end - episode_start
        self._current_ep_start[env_idx] = self.pos

    def sample(self, batch_size: int, env: Optional[VecNormalize] = None) -> DictReplayBufferSamples:  # type: ignore[override]
        is_valid = self.ep_length > 0
        if not np.any(is_valid):
            raise RuntimeError(
                "Unable to sample before the end of the first episode. We recommend choosing a value "
                "for learning_starts that is greater than the maximum number of timesteps in the environment."
            )

        valid_indices = np.flatnonzero(is_valid)
        sampled_indices = np.random.choice(valid_indices, size=batch_size, replace=True)
        batch_indices, env_indices = np.unravel_index(sampled_indices, is_valid.shape)

        nb_virtual = int(self.her_ratio * batch_size)
        virtual_batch_indices, real_batch_indices = np.split(batch_indices, [nb_virtual])
        virtual_env_indices, real_env_indices = np.split(env_indices, [nb_virtual])

        real_data = self._get_real_samples(real_batch_indices, real_env_indices, env)

        # Stage-aware virtuals; invalid virtuals become real samples (keeps batch_size constant)
        virtual_data, invalid_mask = self._get_virtual_samples(virtual_batch_indices, virtual_env_indices, env)
        # invalid_mask: True where virtual could NOT be built

        if np.any(invalid_mask):
            inv_b = virtual_batch_indices[invalid_mask]
            inv_e = virtual_env_indices[invalid_mask]
            inv_real = self._get_real_samples(inv_b, inv_e, env)
        else:
            inv_real = None

        # concat (real + inv_real + virtual)
        def _cat_dict(a: dict[str, th.Tensor], b: dict[str, th.Tensor]) -> dict[str, th.Tensor]:
            return {k: th.cat((a[k], b[k])) for k in a.keys()}

        observations = real_data.observations
        next_observations = real_data.next_observations
        actions = real_data.actions
        dones = real_data.dones
        rewards = real_data.rewards

        if inv_real is not None:
            observations = _cat_dict(observations, inv_real.observations)
            next_observations = _cat_dict(next_observations, inv_real.next_observations)
            actions = th.cat((actions, inv_real.actions))
            dones = th.cat((dones, inv_real.dones))
            rewards = th.cat((rewards, inv_real.rewards))

        observations = _cat_dict(observations, virtual_data.observations)
        next_observations = _cat_dict(next_observations, virtual_data.next_observations)
        actions = th.cat((actions, virtual_data.actions))
        dones = th.cat((dones, virtual_data.dones))
        rewards = th.cat((rewards, virtual_data.rewards))

        return DictReplayBufferSamples(
            observations=observations,
            actions=actions,
            next_observations=next_observations,
            dones=dones,
            rewards=rewards,
        )

    def _get_real_samples(
        self,
        batch_indices: np.ndarray,
        env_indices: np.ndarray,
        env: Optional[VecNormalize] = None,
    ) -> DictReplayBufferSamples:
        obs_ = self._normalize_obs({k: v[batch_indices, env_indices, :] for k, v in self.observations.items()}, env)
        next_obs_ = self._normalize_obs({k: v[batch_indices, env_indices, :] for k, v in self.next_observations.items()}, env)

        assert isinstance(obs_, dict)
        assert isinstance(next_obs_, dict)

        observations = {k: self.to_torch(v) for k, v in obs_.items()}
        next_observations = {k: self.to_torch(v) for k, v in next_obs_.items()}

        return DictReplayBufferSamples(
            observations=observations,
            actions=self.to_torch(self.actions[batch_indices, env_indices]),
            next_observations=next_observations,
            dones=self.to_torch(
                self.dones[batch_indices, env_indices] * (1 - self.timeouts[batch_indices, env_indices])
            ).reshape(-1, 1),
            rewards=self.to_torch(self._normalize_reward(self.rewards[batch_indices, env_indices].reshape(-1, 1), env)),
        )

    def _sample_goal_indices_stage_aware(
        self,
        batch_indices: np.ndarray,
        env_indices: np.ndarray,
        mode: str = "same_or_next",  # "same" | "same_or_next" | "next_only"
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(batch_indices)
        goal_indices = np.empty(n, dtype=np.int64)
        invalid = np.zeros(n, dtype=bool)

        for i in range(n):
            b = int(batch_indices[i])
            e = int(env_indices[i])

            ep_start = int(self.ep_start[b, e])
            ep_len = int(self.ep_length[b, e])
            if ep_len <= 0:
                invalid[i] = True
                continue

            cur_stage = int(self.stages[b, e])

            per_ep = self._episode_stage_offsets[e].get(ep_start)
            if per_ep is None:
                invalid[i] = True
                continue

            # список кандидатных стадий по режиму
            if mode == "same":
                candidate_stages = [cur_stage] if cur_stage in per_ep else []
            elif mode == "same_or_future":
                candidate_stages = [s for s in per_ep.keys() if s >= cur_stage]
            elif mode == "future_only":
                candidate_stages = [s for s in per_ep.keys() if s > cur_stage]
            else:
                raise ValueError(f"Unknown mode={mode}")

            if not candidate_stages:
                invalid[i] = True
                continue

            # Чтобы выбор был стабильнее, можно сортировать (опционально)
            candidate_stages.sort()

            cur_off = int((b - ep_start) % self.buffer_size)

            # Для FUTURE нужно найти хоть одну цель со временем >= текущего
            # Для EPISODE/FINAL ограничение по времени не обязано (как в SB3)
            if self.goal_selection_strategy == GoalSelectionStrategy.FUTURE:
                # соберем (stage, start_j) только где есть offsets >= cur_off
                valid_stage_slices = []
                total_choices = 0
                for s in candidate_stages:
                    offsets = per_ep.get(s, [])
                    if not offsets:
                        continue
                    j = bisect_left(offsets, cur_off)  # offsets отсортированы по add()
                    if j < len(offsets):
                        cnt = len(offsets) - j
                        valid_stage_slices.append((s, j, cnt))
                        total_choices += cnt

                if total_choices == 0:
                    invalid[i] = True
                    continue

                # Выбираем равновероятно среди всех допустимых оффсетов всех стадий (stage>=cur)
                r = np.random.randint(0, total_choices)
                acc = 0
                chosen_stage = None
                chosen_j = None
                for s, j, cnt in valid_stage_slices:
                    if acc + cnt > r:
                        chosen_stage = s
                        chosen_j = j + (r - acc)
                        break
                    acc += cnt

                offsets = per_ep[chosen_stage]
                chosen_offset = offsets[chosen_j]

            elif self.goal_selection_strategy == GoalSelectionStrategy.EPISODE:
                # Любая точка эпизода с stage>=cur (или >cur)
                # Равновероятно по всем оффсетам всех стадий-кандидатов:
                lengths = [len(per_ep[s]) for s in candidate_stages if per_ep.get(s)]
                total = sum(lengths)
                if total == 0:
                    invalid[i] = True
                    continue
                r = np.random.randint(0, total)
                acc = 0
                chosen_stage = None
                for s in candidate_stages:
                    offsets = per_ep.get(s, [])
                    if not offsets:
                        continue
                    if acc + len(offsets) > r:
                        chosen_stage = s
                        chosen_offset = offsets[r - acc]
                        break
                    acc += len(offsets)

            elif self.goal_selection_strategy == GoalSelectionStrategy.FINAL:
                # “Финал” среди кандидатных стадий:
                # берём самую позднюю по времени точку среди всех stage>=cur
                best_off = None
                for s in candidate_stages:
                    offsets = per_ep.get(s, [])
                    if offsets:
                        off = offsets[-1]
                        if best_off is None or off > best_off:
                            best_off = off
                if best_off is None:
                    invalid[i] = True
                    continue
                chosen_offset = best_off
            else:
                raise ValueError(f"Strategy {self.goal_selection_strategy} not supported!")

            goal_indices[i] = (ep_start + int(chosen_offset)) % self.buffer_size

        return goal_indices, invalid

    def _get_virtual_samples(
        self,
        batch_indices: np.ndarray,
        env_indices: np.ndarray,
        env: Optional[VecNormalize] = None,
    ) -> tuple[DictReplayBufferSamples, np.ndarray]:
        """
        Returns:
        - samples created with HER for valid entries (invalid entries are omitted)
        - invalid_mask for the input batch_indices/env_indices
        """
        # Sample goal transition indices with stage constraint
        goal_t_indices, invalid_mask = self._sample_goal_indices_stage_aware(batch_indices, env_indices, mode=self.stage_filter)
        valid_mask = ~invalid_mask

        # Select only valid subset for HER relabel
        vb = batch_indices[valid_mask]
        ve = env_indices[valid_mask]
        vt = goal_t_indices[valid_mask]

        # Prepare empty outputs if nothing valid
        if vb.size == 0:
            # create empty tensors with correct shapes
            obs0 = {k: self.to_torch(np.zeros((0, v.shape[-1]), dtype=v.dtype)) for k, v in self.observations.items()}
            next0 = {k: self.to_torch(np.zeros((0, v.shape[-1]), dtype=v.dtype)) for k, v in self.next_observations.items()}
            act0 = self.to_torch(self.actions[vb, ve])  # shape (0, act_dim)
            done0 = self.to_torch(self.dones[vb, ve]).reshape(-1, 1)
            rew0 = self.to_torch(np.zeros((0, 1), dtype=np.float32))
            return DictReplayBufferSamples(obs0, act0, next0, done0, rew0), invalid_mask

        obs = {k: v[vb, ve, :] for k, v in self.observations.items()}
        next_obs = {k: v[vb, ve, :] for k, v in self.next_observations.items()}

        # future achieved_goal taken from next_obs["achieved_goal"] at sampled transition indices
        future_achieved = self.next_observations["achieved_goal"][vt, ve, :]

        # infos from the FUTURE point (vt)
        if self.copy_info_dict:
            future_infos = copy.deepcopy(self.infos[vt, ve])
            # current infos are only needed for reward in some envs; we pass future infos as "info"
            infos_for_reward = copy.deepcopy(self.infos[vb, ve])
        else:
            future_infos = [{} for _ in range(len(vb))]
            infos_for_reward = [{} for _ in range(len(vb))]

        # Build desired_goal (either raw future achieved_goal, or callback)
        if self.desired_goal_from_future is not None:
            desired = self.desired_goal_from_future(future_achieved, list(future_infos))
            desired = np.asarray(desired, dtype=future_achieved.dtype)
            if desired.shape != future_achieved.shape:
                raise ValueError(
                    f"desired_goal_from_future must return shape {future_achieved.shape}, got {desired.shape}"
                )
        else:
            desired = future_achieved

        obs["desired_goal"] = desired
        next_obs["desired_goal"] = desired

        assert self.env is not None, "You must initialize StageHerReplayBuffer with a VecEnv to compute rewards"

        # Compute new rewards for HER transitions
        rewards_list = self.env.env_method(
            "compute_reward",
            next_obs["achieved_goal"],
            obs["desired_goal"],
            list(infos_for_reward),
            indices=[0],
        )
        rewards = rewards_list[0].astype(np.float32)

        obs = self._normalize_obs(obs, env)  # type: ignore[assignment]
        next_obs = self._normalize_obs(next_obs, env)  # type: ignore[assignment]

        observations = {k: self.to_torch(v) for k, v in obs.items()}
        next_observations = {k: self.to_torch(v) for k, v in next_obs.items()}

        return (
            DictReplayBufferSamples(
                observations=observations,
                actions=self.to_torch(self.actions[vb, ve]),
                next_observations=next_observations,
                dones=self.to_torch(
                    self.dones[vb, ve] * (1 - self.timeouts[vb, ve])
                ).reshape(-1, 1),
                rewards=self.to_torch(self._normalize_reward(rewards.reshape(-1, 1), env)),  # type: ignore[attr-defined]
            ),
            invalid_mask,
        )

    def truncate_last_trajectory(self) -> None:
        if (self._current_ep_start != self.pos).any():
            warnings.warn(
                "The last trajectory in the replay buffer will be truncated.\n"
                "If you are in the same episode as when the replay buffer was saved,\n"
                "you should use `truncate_last_trajectory=False` to avoid that issue."
            )
            for env_idx in np.where(self._current_ep_start != self.pos)[0]:
                self.dones[self.pos - 1, env_idx] = True
                self._compute_episode_length(int(env_idx))
                if self.handle_timeout_termination:
                    self.timeouts[self.pos - 1, env_idx] = True



class StageHerReplayBufferOld(HerReplayBuffer):
    def __init__(
        self,
        *args,
        extract_stage_function: Callable[[np.ndarray], np.ndarray],
        make_desired_goal: Callable,
        stage_filter: StageFilter = "none",
        relabel_mask: Optional[Sequence[bool]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._extract_stage = extract_stage_function
        self._make_desired_goal = make_desired_goal
        self.stage_filter = stage_filter

        self._relabel_mask = None
        if relabel_mask is not None:
            self._relabel_mask = np.asarray(relabel_mask, dtype=bool)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_extract_stage", None)
        state.pop("_make_desired_goal", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # восстановить “непиклимые” поля в дефолт
        self._extract_stage = None

    def _ok_stage(self, achieved_stage: int, desired_stage: int) -> bool:
        if self.stage_filter == "none":
            return True
        if self.stage_filter == "same":
            return achieved_stage == desired_stage
        if self.stage_filter == "same_or_future":
            return achieved_stage >= desired_stage
        raise ValueError(f"Unknown stage_filter={self.stage_filter}")

    def _segment_indices(
        self,
        ep_start: int,
        ep_len: int,
        batch_idx: int,
    ) -> np.ndarray:
        """Индексы внутри эпизода согласно goal_selection_strategy."""
        if self.goal_selection_strategy == GoalSelectionStrategy.FINAL:
            t0, t1 = ep_len - 1, ep_len
        elif self.goal_selection_strategy == GoalSelectionStrategy.EPISODE:
            t0, t1 = 0, ep_len
        elif self.goal_selection_strategy == GoalSelectionStrategy.FUTURE:
            cur_in_ep = int((batch_idx - ep_start) % self.buffer_size)
            t0, t1 = cur_in_ep, ep_len
        else:
            raise ValueError(f"Unsupported goal strategy: {self.goal_selection_strategy}")

        # (ep_start + arange) % buffer_size учитывает кольцевой буфер
        return (ep_start + np.arange(t0, t1, dtype=np.int64)) % self.buffer_size

    def _build_stage_buckets(
        self,
        seg_indices: np.ndarray,
        env_idx: int,
    ) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
        """
        Возвращает:
          - buckets: stage -> np.array(buffer_indices)
          - stages: achieved_stage для каждого элемента seg_indices (параллельный массив)
        """
        goals = self.next_observations["achieved_goal"][seg_indices, env_idx]  # (L, goal_dim)
        stages = self._extract_stage(goals).astype(np.int64)                   # (L,)

        buckets: Dict[int, np.ndarray] = {}
        # разложим по стадиям
        for s in np.unique(stages):
            buckets[int(s)] = seg_indices[stages == s]
        return buckets, stages

    def _pick_index_with_filter(
        self,
        seg_indices: np.ndarray,
        env_idx: int,
        desired_stage: int,
    ) -> Optional[int]:
        """
        Выбирает индекс transition внутри seg_indices, удовлетворя stage_filter.
        Возвращает None, если кандидатов нет.
        """
        buckets, stages = self._build_stage_buckets(seg_indices, env_idx)

        if self.stage_filter == "none":
            return int(np.random.choice(seg_indices))

        if self.stage_filter == "same":
            cand = buckets.get(int(desired_stage), None)
            if cand is None or cand.size == 0:
                return None
            return int(np.random.choice(cand))

        if self.stage_filter == "same_or_future":
            # кандидаты: все индексы, где achieved_stage >= desired_stage
            cand = seg_indices[stages >= int(desired_stage)]
            if cand.size == 0:
                return None
            return int(np.random.choice(cand))

        raise ValueError(f"Unknown stage_filter={self.stage_filter}")

    def _sample_goals(self, batch_indices: np.ndarray, env_indices: np.ndarray) -> np.ndarray:
        desired_goals = self.observations["desired_goal"][batch_indices, env_indices, :]
        sampled_goals = np.empty_like(desired_goals)

        if self.stage_filter != "none":
            desired_stage_arr = self._extract_stage(desired_goals).astype(np.int64)
        else:
            desired_stage_arr = None

        for j in range(batch_indices.shape[0]):
            b_i = int(batch_indices[j])
            e_i = int(env_indices[j])

            ep_start = int(self.ep_start[b_i, e_i])
            ep_len = int(self.ep_length[b_i, e_i])

            # 1) сегмент по стратегии (future/episode/final)
            seg = self._segment_indices(ep_start, ep_len, b_i)

            if self.stage_filter == "none":
                tr_idx = int(np.random.choice(seg))
            else:
                d_s = int(desired_stage_arr[j])

                tr_idx = self._pick_index_with_filter(seg, e_i, d_s)

                # 2) fallback: расширяем до всего эпизода
                if tr_idx is None:
                    full = (ep_start + np.arange(0, ep_len, dtype=np.int64)) % self.buffer_size
                    tr_idx = self._pick_index_with_filter(full, e_i, d_s)

                # 3) fallback: если всё равно пусто — не фильтруем
                if tr_idx is None:
                    tr_idx = int(np.random.choice(seg))

            #sampled_goals_ag = self.next_observations["achieved_goal"][tr_idx, e_i]
            #sampled_goals_obs = self.next_observations["observation"][tr_idx, e_i]
            #desired = self._make_desired_goal(self.next_observations["achieved_goal"][tr_idx, e_i], self.next_observations["extra_info"][tr_idx, e_i])
            #sampled_goals[j] = desired #self.next_observations["achieved_goal"][tr_idx, e_i]
            sampled_goals[j] = self.next_observations["achieved_goal"][tr_idx, e_i]

        # optional: partial relabeling
        if self._relabel_mask is not None:
            if self._relabel_mask.shape[0] != sampled_goals.shape[1]:
                raise ValueError(
                    f"relabel_mask has dim {self._relabel_mask.shape[0]} but goal_dim is {sampled_goals.shape[1]}"
                )
            new_goals = desired_goals.copy()
            new_goals[:, self._relabel_mask] = sampled_goals[:, self._relabel_mask]
            return new_goals.astype(np.float32)

        return sampled_goals.astype(np.float32)
