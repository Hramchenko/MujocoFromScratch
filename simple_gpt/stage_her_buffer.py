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


class StageHerReplayBuffer(HerReplayBuffer):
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
