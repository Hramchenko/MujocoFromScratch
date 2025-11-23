import argparse
import time
import tempfile
from typing import Optional, List, Tuple, Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.vec_env import (
    DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize, VecMonitor
)
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy

import math
import time
import argparse
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import gym
from typing import Callable, NamedTuple
from touch_cube_3dof import TouchCube3DOF
from mujoco_common import *



# =========================
# Реестр задач: имя -> (builder, one_hot)
# =========================
class TaskSpec(NamedTuple):
    builder: Callable[[TouchCube3DOF, "argparse.Namespace", bool], gym.Env]
    one_hot: np.ndarray  # 0/1 вектор одинаковой длины для всех задач запуска

TASK_REGISTRY: dict[str, TaskSpec] = {}

def register_task(name: str, builder: Callable, one_hot: list[float] | np.ndarray):
    key = name.strip().lower()
    assert key not in TASK_REGISTRY, f"Task '{name}' already registered"
    vec = np.asarray(one_hot, dtype=np.float32)
    assert vec.ndim == 1 and np.all((vec == 0.0) | (vec == 1.0)), "one_hot must be 1D 0/1 vector"
    TASK_REGISTRY[key] = TaskSpec(builder=builder, one_hot=vec)

# =========================
# MultiTask диспетчер с one-hot инъекцией
# =========================
class MultiTaskDispatchEnv(gym.Env):
    """
    Делегирует reset/step/compute_reward активной задаче.
    На каждом reset/step дописывает one_hot задачи в obs['observation'].
    compute_reward батчево роутится по info['task'] (copy_info_dict=True в HER!).
    """
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, tasks: list[gym.Env], names: list[str], one_hots: list[np.ndarray],
                 probs: list[float] | None = None, rng: np.random.Generator | None = None):
        super().__init__()
        assert len(tasks) >= 1
        self.tasks = tasks
        self.task_names = [str(n) for n in names]
        self.task_onehots = [np.asarray(v, dtype=np.float32) for v in one_hots]
        self._rng = rng or np.random.default_rng()
        self._probs = None if probs is None else np.asarray(probs, dtype=np.float32)

        if self._probs is not None:
            assert len(self._probs) == len(self.tasks) and np.isclose(self._probs.sum(), 1.0)
        k = len(self.task_onehots[0])
        assert all(len(v) == k for v in self.task_onehots), "all one_hot vectors must have equal length"

        # сверяем и расширяем пространства
        base_obs_space: spaces.Dict = tasks[0].observation_space
        base_act_space = tasks[0].action_space
        for t in tasks[1:]:
            assert t.action_space == base_act_space, "action_space differs across tasks"
            assert t.observation_space["achieved_goal"].shape == base_obs_space["achieved_goal"].shape
            assert t.observation_space["desired_goal"].shape == base_obs_space["desired_goal"].shape

        base_obs_box: spaces.Box = base_obs_space["observation"]
        low_ext  = np.concatenate([np.asarray(base_obs_box.low,  dtype=np.float32), np.zeros(k, dtype=np.float32)], 0)
        high_ext = np.concatenate([np.asarray(base_obs_box.high, dtype=np.float32), np.ones(k,  dtype=np.float32)], 0)
        self.observation_space = spaces.Dict({
            "observation":   spaces.Box(low_ext, high_ext, dtype=np.float32),
            "achieved_goal": base_obs_space["achieved_goal"],
            "desired_goal":  base_obs_space["desired_goal"],
        })
        self.action_space = base_act_space
        self._active_idx = 0

        # В начале __init__ после self.task_names/onehots:
        self._name2idx = {n: i for i, n in enumerate(self.task_names)}
        self.view_task_idx: int | None = None   # <- если не None, фиксируем задачу для визуализации

        
        self._bases = [ unwrap_to_base(t) for t in self.tasks ]  # может содержать None

    def _choose(self):
        if self._probs is None:
            self._active_idx = int(self._rng.integers(low=0, high=len(self.tasks)))
        else:
            self._active_idx = int(self._rng.choice(len(self.tasks), p=self._probs))

    @property
    def _active(self): return self.tasks[self._active_idx]
    @property
    def _active_name(self): return self.task_names[self._active_idx]
    @property
    def _active_onehot(self): return self.task_onehots[self._active_idx]

    def _augment_obs(self, obs: dict, one_hot: np.ndarray):
        out = dict(obs)
        out["observation"] = np.concatenate([obs["observation"].astype(np.float32), one_hot], 0)
        return out

    # --- делегация с инъекцией one_hot и меткой задачи ---
    def reset(self, *, seed=None, options=None):
        self._choose()
        obs, info = self._active.reset(seed=seed, options=options)
        obs = self._augment_obs(obs, self._active_onehot)
        info = dict(info) if info is not None else {}
        info["task"] = self._active_name
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self._active.step(action)
        obs = self._augment_obs(obs, self._active_onehot)
        info = dict(info) if info is not None else {}
        info["task"] = self._active_name
        return obs, r, term, trunc, info
    
    def env_method(self, name, *args, **kwargs):
        for task in self.tasks:
            f = getattr(task, name)
            f(*args, **kwargs)

    # HER батчевый роутинг
    def compute_reward(self, achieved: np.ndarray, desired: np.ndarray, infos: list[dict], **kwargs) -> np.ndarray:
        tasks = [i.get("task") for i in infos]
        if all(t == tasks[0] for t in tasks):
            idx = self.task_names.index(tasks[0]) if tasks[0] in self.task_names else self._active_idx
            return self.tasks[idx].compute_reward(achieved, desired, infos, **kwargs)
        rewards = np.zeros(len(infos), dtype=np.float32)
        for idx, name in enumerate(self.task_names):
            mask = np.array([t == name for t in tasks], dtype=bool)
            if mask.any():
                sel = np.where(mask)[0]
                rewards_ = self.tasks[idx].compute_reward(
                    achieved[mask], desired[mask], [infos[k] for k in sel]
                )
                rewards[mask] = rewards_
        return rewards
    
    def selected_tasks(self, task_id):
        if task_id is not None:
            task_idx = self._name2idx[task_id]
            task = self.tasks[task_idx]
            return [task]
        return self.tasks   

    # опциональные прокси
    def set_curriculum_stage(self, stage, task_id=None):
        if isinstance(stage, Dict):
            for task_id in stage:
                task_idx = self._name2idx[task_id]
                task = self.tasks[task_idx]
                task.set_curriculum_stage(stage[task_id])
            return                
        for t in self.selected_tasks(task_id):
            t.set_curriculum_stage(stage)

    def get_curriculum_stage(self):
        result = {}
        for t_name, t in zip(self.task_names, self.tasks):
            result[t_name] = t.get_curriculum_stage()
        return result

    def render(self, *a, **k):
        if hasattr(self._active, "render"):
            return self._active.render(*a, **k)

    def close(self):
        for t in self.tasks:
            if hasattr(t, "close"):
                t.close()

    def set_view_task(self, name_or_idx):
        """Зафиксировать задачу для демонстрации (reset/step всегда этой задачи)."""
        if isinstance(name_or_idx, str):
            key = name_or_idx.strip().lower()
            assert key in self._name2idx, f"Unknown task '{name_or_idx}', choices: {self.task_names}"
            self.view_task_idx = self._name2idx[key]
        else:
            idx = int(name_or_idx)
            assert 0 <= idx < len(self.tasks), "view_task index out of range"
            self.view_task_idx = idx

    def clear_view_task(self):
        """Снять фиксацию (вернуть эпизодный случайный выбор)."""
        self.view_task_idx = None

    # --- ИЗМЕНЕНО: выбор активной задачи ---
    def _choose(self):
        if self.view_task_idx is not None:
            self._active_idx = int(self.view_task_idx)
        else:
            if self._probs is None:
                self._active_idx = int(self._rng.integers(low=0, high=len(self.tasks)))
            else:
                self._active_idx = int(self._rng.choice(len(self.tasks), p=self._probs))

    # --- НОВОЕ: свойство .base для viewer (указывает на base активной/зафиксированной задачи) ---
    @property
    def base(self):
        idx = self._active_idx if self.view_task_idx is None else int(self.view_task_idx)
        b = self._bases[idx]
        if b is None:
            raise AttributeError("Selected task does not expose `.base` for viewer")
        return b   

    def get_debug_snapshot(self):
        return self._active.get_debug_snapshot()             

def make_multitask_dispatch_env_builder(_build_base):
    def make_multitask_dispatch_env(args, train_mode):
        task_names = [s.strip().lower() for s in args.tasks.split(",") if s.strip()]
        probs = None
        if getattr(args, "task_probs", ""):
            probs = [float(x) for x in args.task_probs.split(",")]
            assert len(probs) == len(task_names), "--task-probs must match --tasks length"

        tasks, names, one_hots = [], [], []
        oh_len = None
        for name in task_names:
            assert name in TASK_REGISTRY, f"Unknown task '{name}'. Available: {list(TASK_REGISTRY)}"
            spec = TASK_REGISTRY[name]
            base = _build_base(args)
            env = spec.builder(args, train_mode)
            setattr(env, "task_name", name)
            if oh_len is None:
                oh_len = len(spec.one_hot)
            else:
                assert len(spec.one_hot) == oh_len, "all one_hot vectors must have equal length"
            tasks.append(env); names.append(name); one_hots.append(spec.one_hot)

        return MultiTaskDispatchEnv(tasks, names=names, one_hots=one_hots, probs=probs)
    return make_multitask_dispatch_env