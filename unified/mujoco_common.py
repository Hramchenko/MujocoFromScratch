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
import os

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
def clone_vecnorm_stats(train_env, eval_venv, freeze_stats):
    from stable_baselines3.common.vec_env import VecNormalize
    import tempfile
    if not isinstance(train_env, VecNormalize):
        return eval_venv
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=True) as tmp:
        train_env.save(tmp.name)
        eval_venv = VecNormalize.load(tmp.name, eval_venv)
    postprocess_vecnorm_loading(eval_venv, freeze_stats)
    return eval_venv


def save_vecnorm_strict(env, path: str):
    """
    Сохраняет VecNormalize-статистики. Если VecNormalize не найден — бросает RuntimeError.
    """
    vn = env
    if not isinstance(vn, VecNormalize):
        # возможен VecMonitor(VecNormalize(DummyVecEnv))
        vn = getattr(env, "venv", None)
    if not isinstance(vn, VecNormalize):
        raise RuntimeError("VecNormalize not found in env stack; cannot save normalization stats")
    vn.save(path)

def load_vecnorm_strict(base_venv, path: str, *, freeze_stats: bool) -> VecNormalize:
    """
    Жёсткая загрузка VecNormalize из 'path'. Если файла нет или что-то пошло не так — ошибка.
    Возвращает VecNormalize, обёрнутый вокруг base_venv.
    """
    if not os.path.exists(path):
        raise RuntimeError(f"VecNormalize file not found: {path}")
    venv = VecNormalize.load(path, base_venv)
    postprocess_vecnorm_loading(venv, freeze_stats)
    return venv    


def postprocess_vecnorm_loading(venv, freeze_stats):
    if freeze_stats:
        venv.training = False
        venv.norm_reward = False



# # --- строгий restore: либо clone_from, либо файл path; иначе ошибка ---
# def restore_vecnorm_or_fail(base_venv, *, clone_from=None, path: str,
#                             freeze_stats: bool, norm_obs_keys=("observation",)) -> VecNormalize:
#     """
#     Оборачивает base_venv в VecNormalize с корректными статистиками.
#     Порядок:
#       1) если clone_from — клонируем из тренировочного VecNormalize;
#       2) иначе грузим из path (файл .pkl должен существовать);
#       3) при freeze_stats=True — venv.training=False, norm_reward=False.
#     Если ничего не удалось — RuntimeError.
#     """
#     if clone_from is not None:
#         if not isinstance(clone_from, VecNormalize):
#             raise RuntimeError("clone_from must be a VecNormalize instance")
#         with tempfile.NamedTemporaryFile(suffix=".pkl", delete=True) as tmp:
#             clone_from.save(tmp.name)
#             venv = VecNormalize.load(tmp.name, base_venv)
#     else:
#         if not os.path.exists(path):
#             raise RuntimeError(f"VecNormalize file not found: {path}")
#         venv = VecNormalize.load(path, base_venv)
#     postprocess_vecnorm_loading(venv, freeze_stats)

#     return venv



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