import argparse
import time
import tempfile
from typing import Optional, List, Tuple, Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.vec_env import (
    DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize, VecMonitor, VecEnvWrapper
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

# # --- общий хелпер для клонирования нормализации (train -> eval/demo) ---
def clone_vecnorm_stats_wfile(train_env, eval_venv, freeze_stats):
    from stable_baselines3.common.vec_env import VecNormalize
    import tempfile
    if not isinstance(train_env, VecNormalize):
        raise Exception()
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=True) as tmp:
        train_env.save(tmp.name)
        eval_venv = VecNormalize.load(tmp.name, eval_venv)
    postprocess_vecnorm_loading(eval_venv, freeze_stats)
    return eval_venv

from copy import deepcopy

def clone_vecnorm_stats(env: VecEnv, eval_env: VecEnv, freeze_stats) -> None:
    """
    Synchronize the normalization statistics of an eval environment and train environment
    when they are both wrapped in a ``VecNormalize`` wrapper.

    :param env: Training env
    :param eval_env: Environment used for evaluation.
    """
    if isinstance(env, VecNormalize):
        raise Exception()
    env_tmp, eval_env_tmp = env, eval_env
    copied = False
    parent = eval_env
    while isinstance(env_tmp, VecEnvWrapper):
        assert type(env_tmp) == type(eval_env_tmp), (
            f"Error type of env_tmp({type(env_tmp)}) != type of eval_env_tmp({type(eval_env_tmp)})"
        )
        assert isinstance(eval_env_tmp, VecEnvWrapper), (
            "Error while synchronizing normalization stats: expected the eval env to be "
            f"a VecEnvWrapper but got {eval_env_tmp} instead. "
            "This is probably due to the training env not being wrapped the same way as the evaluation env. "
            f"Training env type: {env_tmp}."
        )
        if isinstance(env_tmp, VecNormalize):
            assert isinstance(eval_env_tmp, VecNormalize), (
                "Error while synchronizing normalization stats: expected the eval env to be "
                f"a VecNormalize but got {eval_env_tmp} instead. "
                "This is probably due to the training env not being wrapped the same way as the evaluation env. "
                f"Training env type: {env_tmp}."
            )
            # # Only synchronize if observation normalization exists
            # if hasattr(env_tmp, "obs_rms"):
            #     eval_env_tmp.obs_rms = deepcopy(env_tmp.obs_rms)
            # eval_env_tmp.ret_rms = deepcopy(env_tmp.ret_rms)
            # postprocess_vecnorm_loading(eval_env, freeze_stats)
            parent.venv = clone_vecnorm_stats_wfile(env_tmp, eval_env_tmp.venv, freeze_stats)
            postprocess_vecnorm_loading(parent.venv, freeze_stats)
            copied = True
        parent = eval_env_tmp
        env_tmp = env_tmp.venv
        eval_env_tmp = eval_env_tmp.venv
    if not copied:
        raise Exception()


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

def load_vecnorm_strict(env, path: str, *, freeze_stats: bool) -> VecNormalize:
    """
    Жёсткая загрузка VecNormalize из 'path'. Если файла нет или что-то пошло не так — ошибка.
    Возвращает VecNormalize, обёрнутый вокруг base_venv.
    """
    
    if not os.path.exists(path):
        raise RuntimeError(f"VecNormalize file not found: {path}")
    vn = env
    parent = None
    if not isinstance(vn, VecNormalize):
        vn = getattr(env, "venv", None)
        parent = env
    if not isinstance(vn, VecNormalize):
        raise RuntimeError("VecNormalize not found in env stack; cannot save normalization stats")
    v = VecNormalize.load(path, vn.venv)
    postprocess_vecnorm_loading(v, freeze_stats)
    if parent is not None:
        parent.venv = v
        return parent
    return v
    


def postprocess_vecnorm_loading(venv, freeze_stats):
    if freeze_stats:
        if not hasattr(venv, "training"):
            raise Exception
        venv.training = False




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

def make_dict_of_arrays(objs, keys, optional_keys={}):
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

    for k in optional_keys:
        a0 = np.asarray(optional_keys[k])
        shape = (len(objs),) + a0.shape
        dtype = a0.dtype
        buf = np.empty(shape, dtype=dtype)  # предвыделение под всё

        # быстрый цикл присваивания без доп. структур
        for i, d in enumerate(objs):
            if k not in d:
                val = optional_keys[k]
            else:
                val = d[k]
            buf[i] = val  # копирование «вместо stack»
        out[k] = buf


    return out