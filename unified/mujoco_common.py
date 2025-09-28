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
import mujoco

# ===================== helpers =====================
def quat_from_eulerXYZ(roll, pitch, yaw):
    cr, sr = math.cos(roll/2), math.sin(roll/2)
    cp, sp = math.cos(pitch/2), math.sin(pitch/2)
    cy, sy = math.cos(yaw/2), math.sin(yaw/2)
    w = cr*cp*cy + sr*sp*sy
    x = sr*cp*cy - cr*sp*sy
    y = cr*sp*cy + sr*cp*sy
    z = cr*cp*sy - sr*sp*cy
    return np.array([w, x, y, z], dtype=np.float64)

def set_freejoint_pose(model, data, joint_name: str, pos: np.ndarray, quat_wxyz: np.ndarray):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    assert jid != -1, f"no joint {joint_name}"
    adr = model.jnt_qposadr[jid]
    assert model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
    data.qpos[adr:adr+3] = pos
    data.qpos[adr+3:adr+7] = quat_wxyz


# ======================== Утилиты для единообразного reset/step ========================
def is_veclike_env(env: Any) -> bool:
    return isinstance(env, (VecEnv, VecNormalize, DummyVecEnv, VecMonitor))

def reset_robust(env):
    """
    Возвращает obs и не падает на различиях API:
      - VecEnv/VecNormalize/VecMonitor/DummyVecEnv: reset() -> obs
      - Gymnasium одиночная: reset() -> (obs, info)
    """
    out = env.reset()
    if is_veclike_env(env):
        return out
    if isinstance(out, tuple) and len(out) >= 1:
        return out[0]
    return out

def step_robust(env, act) -> Tuple[Any, dict, bool]:
    if is_veclike_env(env):
        obs, rewards, dones, infos = env.step(act)
        done = bool(np.asarray(dones)[0])
        info = infos[0] if isinstance(infos, (list, tuple)) else infos
        return obs, (info or {}), done
    else:
        obs, r, term, trunc, info = env.step(act)
        return obs, (info or {}), bool(term or trunc)

# --- общий хелпер для клонирования нормализации (train -> eval/demo) ---
def clone_vecnorm_stats(train_env, eval_venv):
    from stable_baselines3.common.vec_env import VecNormalize
    import tempfile
    if not isinstance(train_env, VecNormalize):
        return eval_venv
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=True) as tmp:
        train_env.save(tmp.name)
        eval_venv = VecNormalize.load(tmp.name, eval_venv)
    eval_venv.training = False
    eval_venv.norm_reward = False
    return eval_venv



# ======================== Curriculum Callback ========================
class CurriculumCallback(BaseCallback):
    """Переключает "стадии" по num_timesteps; вызывает set_curriculum_stage(stage) через env_method."""
    def __init__(self, boundaries: List[int]):
        super().__init__()
        self.boundaries = sorted(boundaries)
        self.current_stage = -1

    def _compute_stage(self, t: int) -> int:
        return sum(t >= b for b in self.boundaries)

    def _apply_stage(self, stage: int):
        env = self.training_env
        try:
            env.env_method("set_curriculum_stage", stage)  # штатный способ для VecEnv
        except Exception:
            try:
                if isinstance(env, VecNormalize):
                    for e in env.venv.envs: e.set_curriculum_stage(stage)
                elif isinstance(env, VecEnv):
                    for e in env.envs: e.set_curriculum_stage(stage)
                else:
                    env.set_curriculum_stage(stage)
            except Exception as ex:
                print(f"[curriculum] warning: could not apply stage: {ex}")

    def _on_training_start(self) -> None:
        s = self._compute_stage(self.model.num_timesteps)
        self.current_stage = s
        self._apply_stage(s)

    def _on_step(self) -> bool:
        t = self.model.num_timesteps
        s = self._compute_stage(t)
        if s != self.current_stage:
            self.current_stage = s
            self._apply_stage(s)
            print(f"[curriculum] switch to stage {s} at t={t}")
        return True


# ======================== Success Metrics Callback ========================
class SuccessMetricsCallback(BaseCallback):
    """
    Доп. метрика в TB: custom/min_distance (минимальное distance за окно).
    rolllout/success_rate логируется через VecMonitor/Monitor (is_success @ final step).
    """
    def __init__(self, window:int=100):
        super().__init__()
        self.window = int(window)
        self._dist_window: List[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for inf in infos:
            if isinstance(inf, dict) and "distance" in inf and inf["distance"] is not None:
                self._dist_window.append(float(inf["distance"]))
                if len(self._dist_window) > self.window:
                    self._dist_window.pop(0)
        if self._dist_window:
            self.logger.record("custom/min_distance", float(min(self._dist_window)))
        return True


# === NEW: success_rate по задачам (rolling) ===
from collections import defaultdict, deque

class MultiTaskSuccessCallback(BaseCallback):
    """
    Логирует success_rate отдельно для каждого task (по info['task']).
    Требование: VecMonitor должен прокидывать 'is_success' и 'task' (вы уже добавили).
    - window: длина скользящего окна по эпизодам
    - print_every: печатать в stdout каждые N завершённых эпизодов (0 = не печатать)
    """
    def __init__(self, window: int = 100, print_every: int = 0, verbose: int = 0):
        super().__init__(verbose)
        self.window = max(1, int(window))
        self.print_every = int(print_every)
        self._buffers = defaultdict(lambda: deque(maxlen=self.window))
        self._ep_counter = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos")
        dones = self.locals.get("dones")
        if infos is None or dones is None:
            return True

        # сбор завершённых эпизодов (батч по числу сред)
        for i, done in enumerate(dones):
            if not bool(done):
                continue
            info = infos[i] if isinstance(infos, (list, tuple)) else infos
            task = str(info.get("task", "unknown"))
            is_success = info.get("is_success", None)
            if is_success is None:
                continue
            self._buffers[task].append(1 if bool(is_success) else 0)
            self._ep_counter += 1

        # запись в logger (TensorBoard/консоль SB3)
        for task, buf in self._buffers.items():
            if len(buf) > 0:
                mean_val = sum(buf) / len(buf)
                self.logger.record(f"rollout/success_rate/{task}", float(mean_val))
                self.logger.record(f"rollout/episodes/{task}", len(buf))

        # опционально печатаем в stdout раз в N эпизодов
        if self.print_every > 0 and (self._ep_counter % self.print_every == 0) and self._ep_counter > 0:
            parts = []
            for task, buf in self._buffers.items():
                mean_val = (sum(buf) / len(buf)) if len(buf) else 0.0
                parts.append(f"{task}: {mean_val:.3f} (n={len(buf)})")
            if parts:
                print("[MultiTaskSuccess] " + " | ".join(parts))
        return True

# ======================== Вспомогательные обёртки/утилиты для VecEnv/Monitor ========================
def first_inner_env(env):
    """Вернёт (obj, is_vec), где obj — первая внутренняя env (может быть Monitor/VecMonitor)."""
    if isinstance(env, VecNormalize):
        return env.venv.envs[0], True
    if isinstance(env, VecEnv):
        return env.envs[0], True
    return env, False

def unwrap_to_base(obj):
    """Снять Monitor/TimeLimit и т.п., пока не найдём .base (TouchCubeHER_Shaped), затем вернуть .base (TouchCube3DOF)."""
    cur = obj
    for _ in range(32):
        if hasattr(cur, "base"):
            return cur.base
        if hasattr(cur, "env"):
            cur = cur.env
            continue
        break
    raise AttributeError("Cannot find `.base` inside wrapped environment (unwrap failed)")

def find_vecnormalize(e):
    cur = e
    for _ in range(8):
        if isinstance(cur, VecNormalize):
            return cur
        if hasattr(cur, "venv"):
            cur = cur.venv
        else:
            break
    return None

# ======================== Вспомогательное: длина эпизода ========================
def get_max_ep_len_from_any(env) -> int:
    try:
        if isinstance(env, VecNormalize):
            shaped = env.venv.envs[0]
            return shaped.base.max_steps
    except Exception:
        pass
    try:
        if isinstance(env, VecEnv):
            return env.envs[0].base.max_steps
    except Exception:
        pass
    try:
        return env.base.max_steps
    except Exception:
        return 1000

def make_dict_of_arrays(objs, keys):
    """
    objs: list[dict[str, np.ndarray]]
    -> dict[str, np.ndarray] где по оси 0 — индекс по списку
    """

    out = {}

    for k in keys:
        a0 = np.asarray(objs[0][k])
        shape = (len(objs),) + a0.shape
        dtype = a0.dtype
        buf = np.empty(shape, dtype=dtype)  # предвыделение под всё

        # быстрый цикл присваивания без доп. структур
        for i, d in enumerate(objs):
            buf[i] = d[k]  # копирование «вместо stack»
        out[k] = buf

    return out