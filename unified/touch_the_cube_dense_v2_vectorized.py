# sac_her_runner_parallel_curriculum_v.py
# ---------------------------------------
# SAC+HER для TouchCube3DOF:
#  • Параллельные среды (Dummy/Subproc VecEnv) + VecMonitor(info_keywords)
#  • Curriculum Learning через колбэк (env_method)
#  • HER (relative goals) + potential-based shaping + EMA/Δaction штрафы
#  • rollout/success_rate в консоли/TensorBoard (через VecMonitor/Monitor)
#  • EvalCallback → eval/success_rate на отдельной env
#  • Периодический показ инференса во время обучения (PeriodicViewerCallback)
#  • Устойчивые reset()/step() для VecEnv/Gymnasium, reset перед каждым viewer-эпизодом
#
# Требования: mujoco>=3, gymnasium, stable-baselines3>=2.0
# python touch_the_cube/sac_her_runner_full.py   --n-envs 8 --env-type subproc --normalize   --train-steps 600000   --curr-boundaries 150000,350000   --ignore-base-termination   --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10   --action-smooth 0.85 --action-scale-mul 0.95   --ent-coef auto_0.05 --target-entropy -2.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3  --pv-stage 1

"""
python unified/touch_the_cube_dense_v2.py \
  --n-envs 8 --env-type subproc --normalize \
  --train-steps 600000 --curr-boundaries 150000,350000 \
  --ignore-base-termination \
  --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 \
  --action-smooth 0.85 --action-scale-mul 0.95 \
  --ent-coef auto_0.05 --target-entropy -3.5 \
  --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 1

Если захочется усилить запрет на «толкание» куба и неловкие позы — просто прибавьте веса, например:
--w-push-disp 15 --w-push-vel 0.8 --lambda-posture 1.5.

Примечание: оставляйте --ignore-base-termination включённым — мы теперь штрафуем касание пола в HER-обёртке и не хотим преждевременно обрывать эпизоды базовой средой (HER любит длинные траектории с подменой целей).
"""

#from set_seed import set_seed
#set_seed(1234)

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
from mujoco_common import *

from touch_cube_3dof import *
from callbacks import *


from penalties import PBRS



# ======================== HER-обёртка (relative-goal + shaping) ========================
class TouchCubeHER_Shaped(gym.Env):
    """
    Обёртка поверх TouchCube3DOF для HER:
      • obs = Dict(observation, achieved_goal=(cube-eef), desired_goal=(0,0,0))
      • compute_reward: 0 / -1 по ||cube-eef|| (порог по центрам)
      • step: potential-based shaping + EMA/Δaction штрафы
      • ignore_base_termination: на обучении можно игнорировать ранние терминации базы
      • set_curriculum_stage(stage): меняет «сложность» без пересоздания env (используется env_method)
    """

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        base_env: TouchCube3DOF,
        *,
        her_success_thresh: float = 0.065,
        success_exit: float = 0.075,
        success_hold: int = 5,
        gamma: float = 0.98,
        # shaping:
        w_dist: float = 4.0,
        w_top: float = 1.6,
        top_margin: float = 0.03,
        w_elbow: float = 1.0,
        elbow_margin: float = 0.06,
        dist_cap: float = 0.10,
        # действия:
        act_l2: float = 1e-3,
        act_rate_l2: float = 5e-3,
        action_smooth: float = 0.85,
        action_scale_mul: float = 0.9,
        # исследование:
        ignore_base_termination: bool = True,
        # --- ПОРТИРУЕМЫЕ ШТРАФЫ МАНИПУЛЯТОРА (из TouchCube3DOF) ---
        lambda_posture: float = 1.0,
        lambda_energy: float = 1.0,
        lambda_floor: float = 1.0,
        # разложенный "push"-штраф (контакт+смещение+скорость):
        w_push_contact: float = 1.0,
        w_push_disp: float = 10.0,
        w_push_vel: float = 0.5,
        # мягкие ограничения по суставам:
        lambda_limit: float = 1e-3,
        limit_width: float = 0.15,
        # базовый "time cost" в шаг:
        time_penalty_scale: float = 1.0,


        obs_extra: str = "ema_phys,ema_pinch", #"ema_phys,ema_pinch,stage1h",
        ema_beta: float = 0.25,
        obs_stage1h_n: int = 5        

    ):
        super().__init__()
        self.base = base_env
        self.thresh_enter = float(her_success_thresh)
        self.thresh_exit = float(success_exit)
        self.success_hold = int(success_hold)
        # self.gamma = float(gamma)

        # self.w_dist = float(w_dist)
        # self.w_top = float(w_top)
        # self.top_margin = float(top_margin)
        # self.w_elbow = float(w_elbow)
        # self.elbow_margin = float(elbow_margin)
        # self.dist_cap = float(dist_cap)
        self.pbrs = PBRS(gamma=gamma, dist_cap=dist_cap, elbow_margin=elbow_margin, top_margin=top_margin, w_elbow=w_elbow, w_top=w_top, w_dist=w_dist)

        self.act_l2 = float(act_l2)
        self.act_rate_l2 = float(act_rate_l2)
        self.action_smooth = float(action_smooth)
        self.action_scale_mul = float(action_scale_mul)
        self.ignore_base_termination = bool(ignore_base_termination)


        # храним веса штрафов манипулятора
        self.lambda_posture = float(lambda_posture)
        self.lambda_energy  = float(lambda_energy)
        self.lambda_floor   = float(lambda_floor)
        self.w_push_contact = float(w_push_contact)
        self.w_push_disp    = float(w_push_disp)
        self.w_push_vel     = float(w_push_vel)
        self.lambda_limit   = float(lambda_limit)
        self.limit_width    = float(limit_width)
        self.time_penalty_scale = float(time_penalty_scale)

       # --- OBS extras config ---
        toks = [t.strip() for t in obs_extra.split(",") if t.strip()]
        self._obs_flags = {
            "ema_phys":  "ema_phys"  in toks,
            "ema_pinch": "ema_pinch" in toks,
            "stage1h":   "stage1h"   in toks,
        }
        self._ema_beta = float(ema_beta)
        self._obs_stage1h_n = int(obs_stage1h_n)

        # буферы EMA
        self._ema_obs = None       # np.ndarray | None

        # размеры observation
        self._obs_dim_base = int(self.base.observation_space.shape[0])
        extra_dim = self.observation_extra_size()
        self._obs_dim = self._obs_dim_base + extra_dim

        self._action_dim_base = int(self.base.action_space.shape[0])

        self._action_dim = self._action_dim_base + self.action_extra_size()

        # объявляем обновлённое пространство наблюдений
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self._action_dim,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "observation":  spaces.Box(-np.inf, np.inf, (self._obs_dim,), np.float32),
            "achieved_goal": spaces.Box(-np.inf, np.inf, (3,), np.float32),
            "desired_goal":  spaces.Box(-np.inf, np.inf, (3,), np.float32),
        })


        import mujoco
        self.mj = mujoco
        self.elbow_bid = self.mj.mj_name2id(self.base.model, self.mj.mjtObj.mjOBJ_BODY, "elbow")

        self._a_prev = None
        self._succ_streak = 0
        self._ever_success = False  # <- успех «когда-либо в эпизоде»

        self.stage = 0

    def observation_extra_size(self):
        extra_dim = 0
        if self._obs_flags["ema_phys"]:
            extra_dim += self._obs_dim_base
        if self._obs_flags["stage1h"] and self._obs_stage1h_n > 0:
            extra_dim += self._obs_stage1h_n
        return extra_dim
    
    def action_extra_size(self) -> int:
        return 0

    # --- Goal API: цель — обнулить (cube-eef) ---
    def compute_reward(self, achieved, desired, info):

        F = make_dict_of_arrays(info, ["eef_prev", "elbow_z_prev", "eef", "elbow_z", "other_penalty"])

        d = np.linalg.norm(achieved - desired, axis=-1)
        sparse = np.where(d < self.thresh_enter, 0.0, -1.0).astype(np.float32)
        #print("zzz", desired.shape)
        eef_prev, elbow_z_prev, eef, elbow_z = F["eef_prev"], F["elbow_z_prev"], F["eef"], F["elbow_z"]

        try:
            phi_prev = self.pbrs.phi(desired, eef_prev, elbow_z_prev)
            phi_next = self.pbrs.phi(desired, eef, elbow_z)
        except:
            print("eef", eef)
            print("elbow_z", elbow_z)
            print("desired", desired)
            raise Exception()
            
        shaped = self.pbrs.calc(phi_prev=phi_prev, phi_next=phi_next)
        if shaped.shape[1] != 1:
            raise Exception()
        other = F["other_penalty"]
        r = (sparse + shaped + other)[:, 0]
        return r

    # --- утилиты ---
    def _eef(self):  return self.base._eef_pos()
    def _cube(self): return self.base._cube_pos()
    def _errvec(self): return (self._cube() - self._eef()).astype(np.float32)
    def _elbow_z(self): return float(self.base.data.xpos[self.elbow_bid][2])



    def _curr_stage_onehot(self) -> np.ndarray:
        n = max(0, self._obs_stage1h_n)
        if n <= 0:
            return np.zeros((0,), dtype=np.float32)
        idx = int(max(0, min(self._train_stage, n)))
        v = np.zeros((n,), dtype=np.float32)
        v[:idx] = 1.0
        return v

    def _update_ema_states(self, base_obs: np.ndarray):
        if self._obs_flags["ema_phys"]:
            if self._ema_obs is None:
                self._ema_obs = base_obs.astype(np.float32).copy()
            else:
                b = self._ema_beta
                self._ema_obs = (1.0 - b) * self._ema_obs + b * base_obs.astype(np.float32)

    def _make_observation_arr(self, base_obs: np.ndarray) -> List:
        parts = [base_obs.astype(np.float32)]
        if self._obs_flags["ema_phys"]:
            parts.append(self._ema_obs.astype(np.float32))
        if self._obs_flags["stage1h"] and self._obs_stage1h_n > 0:
            parts.append(self._curr_stage_onehot())
        return parts

    def _pack(self, obs_vec):
        # Переиспользуем существующую логику, но «оборачиваем» base_obs в расширенный вектор
        ag = self._eef().astype(np.float32)
        dg = self._cube().astype(np.float32)
        # обновляем EMA на базе текущего base_obs
        self._update_ema_states(obs_vec)
        obs_full = self._make_observation_arr(obs_vec)
        obs_full = np.concatenate(obs_full).astype(np.float32)
        return {"observation": obs_full, "achieved_goal": ag, "desired_goal": dg}

    def seed(self, seed=None):
        self.base.seed(seed)        

    def reset(self, *, seed=None, options=None):
        self.seed(seed=seed)
        # if self.stage > 0:
        #     print(f"touch curriculum {self.stage}")
        rng = self.base._rng
        episode = self.base._episode_idx
        # куррикулум спауна цели

        if self.stage == 0:
            yaw = rng.uniform(-np.deg2rad(60), np.deg2rad(60))
            r   = rng.uniform(0.30, 0.50)
            z   = 0.08
        elif self.stage == 1:
            yaw = rng.uniform(-np.deg2rad(120), np.deg2rad(120))
            r   = rng.uniform(0.25, 0.55)
            z   = rng.uniform(0.07, 0.09)
        else:
            yaw = rng.uniform(-math.pi, math.pi)
            r   = rng.uniform(0.25, 0.55)
            z   = rng.uniform(0.06, 0.10)

        # yaw = rng.uniform(-np.deg2rad(30), np.deg2rad(30))
        # r   = rng.uniform(0.35, 0.45)
        # z   = 0.08

        x, y  = r * math.cos(yaw), r * math.sin(yaw)
        cube_pos = (x, y, z)        
        obs_vec, info = self.base.reset_(cube_pos=cube_pos, seed=seed, options=options)

        self._a_prev = None
        self._succ_streak = 0
        self._ever_success = False

        # сброс EMA
        self.reset_ema()
        return self._pack(obs_vec), info

    def reset_ema(self):
        self._ema_obs = None

    def init_action(self, action):
        a = np.asarray(action, dtype=np.float64) * self.action_scale_mul
        if self.action_smooth < 1.0:
            if self._a_prev is None:
                self._a_prev = a
            else:
                beta = float(self.action_smooth)
                a = (1.0 - beta) * self._a_prev + beta * a  
        return a            


    def step(self, action):
        a = self.init_action(action)
        eef_prev, elbow_z_prev = self._eef(), self._elbow_z()

        obs_vec, _r_base, term_base, trunc, info = self.base.step(a[:self._action_dim_base])
        eef, elbow_z = self._eef(), self._elbow_z()

        # успех с удержанием+гистерезисом — по ||cube-eef||
        d = float(np.linalg.norm(self._errvec()))
        if d < self.thresh_enter:
            self._succ_streak += 1
        elif d > self.thresh_exit:
            self._succ_streak = 0
        term_success = (self._succ_streak >= self.success_hold)
        if term_success:
            self._ever_success = True  # зафиксировать факт успеха в эпизоде

        # # sparse reward для GoalEnv-стиля: 0 (успех) / -1 (иначе)
        # r_sparse = float(self.compute_reward(self._errvec(), np.zeros(3, np.float32), info))

        # sparse reward: 0 (успех) / -1 иначе, теперь в абсолютных координатах
        #r_sparse = float(self.compute_reward(self._eef(), self._cube(), info))

        #shaped   = self.gamma * phi_next - phi_prev



        act_pen  = self.act_l2 * float(np.square(a).sum())
        rate_pen = self.act_rate_l2 * float(np.square(a - self._a_prev).sum())

        # --- Штрафы манипулятора из базовой среды (перенесены в HER-обёртку) ---
        posture_pen = self.lambda_posture * float(info.get("posture", 0.0))
        energy_pen  = self.lambda_energy  * float(info.get("energy", 0.0))
        floor_pen   = self.lambda_floor   * (self.base.floor_penalty if info.get("touch_floor", False) else 0.0)
        push_pen    = (self.w_push_contact * float(info.get("bad_touch", False))
                       + self.w_push_disp  * float(info.get("cube_disp", 0.0))
                       + self.w_push_vel   * float(info.get("cube_speed", 0.0)))
        # мягкий штраф за близость к пределам суставов (ширина "полки" limit_width)
        limit_pen = 0.0
        if self.lambda_limit > 0.0:
            q = self.base.data.qpos[:3].copy()
            limit_pen = self.lambda_limit * float(np.sum(
                self.base._hinge_penalty(q, self.base.jnt_ranges, width=self.limit_width)))
        # базовый штраф за шаг времени (чтобы не тянуть эпизод)
        time_pen = self.time_penalty_scale * float(self.base.time_penalty)

        other_penalty = - act_pen - rate_pen \
            - (posture_pen + energy_pen +  limit_pen)

        info_reward = {
            "eef_prev": eef_prev.copy(),
            "elbow_z_prev": np.array([elbow_z_prev], dtype=np.float32),
            "eef": eef.copy(),
            "elbow_z": np.array([elbow_z], dtype=np.float32),
            "other_penalty": np.array([other_penalty], dtype=np.float32)
        }

        reward = self.compute_reward(self._eef()[None, ...], self._cube()[None, ...], [info_reward]).item()


        r = reward - (push_pen + floor_pen + time_pen)


        self._a_prev = a
        term = bool(term_success or (term_base and not self.ignore_base_termination))

        # ПУБЛИКУЕМ is_success ТОЛЬКО НА ФИНАЛЬНОМ ШАГЕ (это читает SB3 для success_rate)
        info = dict(info)

        info["rew_parts"]= { #"reward_comp"] = {
            "total": float(r),
            "sparse + shaping": float(reward),
            "act_l2": -float(act_pen),
            "rate_l2": -float(rate_pen),
            "posture": -float(posture_pen),
            "energy": -float(energy_pen),
            "floor": -float(floor_pen),
            "push": -float(push_pen),
            "limit": -float(limit_pen),
            "time": -float(time_pen),
        }
        info = info | info_reward
        # пометь причину окончания
        info["term_success"] = bool(term_success)
        info["term_base"] = bool(term_base)
        info["truncated"] = bool(trunc)
        info["stage"] = self.stage

        done_now = bool(term or trunc)
        if done_now:
            info["is_success"] = 1.0 if self._ever_success else 0.0
        else:
            if "is_success" in info:
                del info["is_success"]

        return self._pack(obs_vec), float(r), term, trunc, info

    # --- Curriculum API ---
    def set_curriculum_stage(self, stage: int):
        """Мягко меняем «сложность» (вызывается через env_method)."""
        s = int(stage)
        self.stage = stage
        if s <= 0:
            self.thresh_enter, self.thresh_exit, self.success_hold = 0.090, 0.105, 3
            self.w_top, self.elbow_margin = 0.6, 0.04
            self.action_smooth, self.action_scale_mul = 0.90, 1.2
        elif s == 1:
            self.thresh_enter, self.thresh_exit, self.success_hold = 0.075, 0.090, 5
            self.w_top, self.elbow_margin = 1.1, 0.05
            self.action_smooth, self.action_scale_mul = 0.85, 1.0
            
        else:  # s >= 2
            self.thresh_enter, self.thresh_exit, self.success_hold = 0.065, 0.075, 7
            self.w_top, self.elbow_margin = 1.6, 0.07
            self.action_smooth, self.action_scale_mul = 0.85, 0.9

    def get_curriculum_stage(self):
        return self.stage

def build_base(args) -> TouchCube3DOF:
    base = TouchCube3DOF(episode_len_sec=6.0, curriculum=not args.no_curriculum)
    if args.base_substeps > 0:
        base.substeps = int(args.base_substeps)
    if args.inner_action_scale_mul != 1.0:
        base.action_scale = np.asarray(base.action_scale, dtype=float) * float(args.inner_action_scale_mul)
    return base

# внутри touch_the_cube_wgripper_max_bad.py
def _make_single_env(args, env_builder, seed_offset: int, train_mode: bool):
    def _thunk():
        env = env_builder(args, train_mode)
        env.set_curriculum_stage(0)
        if args.seed is not None:
            env.reset(seed=args.seed + seed_offset)
        return env
    return _thunk


import json

def restore_curriculum_stage(ckpt_path, venv):
    curriculum = load_curriculum_stage(ckpt_path)
    venv.env_method("set_curriculum_stage", curriculum) 

def load_curriculum_stage(ckpt_path):
    meta_path = os.path.join(ckpt_path, "meta.json")
    with open(meta_path, "r") as f:
        json_data = json.load(f)
        curriculum = json_data["curriculum_stage"]
        if isinstance(curriculum, list):
            curriculum = curriculum[0]
    return curriculum   

def make_vec_env_train(args, env_builder, vec_monitor_keywords, resume, ckpt_path=None, dummy_env=False):
    if not dummy_env:
        thunks = [_make_single_env(args, env_builder, seed_offset=i, train_mode=True) for i in range(args.n_envs)]
        venv = SubprocVecEnv(thunks) if args.env_type == "subproc" and args.n_envs > 1 else DummyVecEnv(thunks)
    else:
        thunks = [_make_single_env(args, env_builder, seed_offset=0, train_mode=True)]
        venv = DummyVecEnv(thunks)
    if args.normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.999, norm_obs_keys=["observation"])
    venv = VecMonitor(venv, info_keywords=vec_monitor_keywords)
    if resume:
        if args.normalize:
            if ckpt_path is None:
                ckpt_path = args.ckpt_path
            p = os.path.join(ckpt_path, "vecnorm.pt")
            venv = load_vecnorm_strict(venv, path=p, freeze_stats=False)
        restore_curriculum_stage(ckpt_path, venv)
    return venv


import os



def make_env_demo(args, env_builder, clone_from=None, vec_monitor_keywords=None, resume=False, ckpt_path=None, freeze_stats=True, train_mode_flag=True):
    """
    Собирает одиночную env для демо/вьюера.
    - Если активен мульти-таск и передан args.pv_task, фиксируем тип задачи для показа.
    - Если включена нормализация: оборачиваем в DummyVecEnv -> VecNormalize (clone/load/new, freeze stats) -> VecMonitor.
    - Иначе: обычный Monitor.
    """
    # 1) Создаём "сырую" среду (без VecNormalize/Monitor)

    ckpt_path_ = ckpt_path
    if ckpt_path_ is None:
        ckpt_path_ = args.ckpt_path


    if vec_monitor_keywords is None:
        raise Exception()

    def make_demo_env_():
        env = _make_single_env(args, env_builder, seed_offset=0, train_mode=train_mode_flag)()
        env.env_method("set_rehearsal", 0.0, False)
        if env is None:
            raise Exception()

        # 2) Если это MultiTaskDispatchEnv и пользователь задал конкретную задачу для показа — фиксируем её
        pv_task = getattr(args, "pv_task", "")
        try:
            # импорт здесь, чтобы функция не зависела жёстко от порядка импорта модулей
            from multitask_dispatching import MultiTaskDispatchEnv  # или оттуда, где объявлен класс
        except Exception:
            MultiTaskDispatchEnv = None  # fallback: просто пропустим фиксацию

        if pv_task and MultiTaskDispatchEnv is not None and isinstance(env, MultiTaskDispatchEnv):
            env.set_view_task(pv_task)  # теперь reset/step будут всегда этой задачи, и .base станет доступен для viewer
        return env

    if (clone_from is not None) and resume:
        raise Exception()



    # 3) Нормализация (если нужна) — всегда через VecEnv-обёртку
    if args.normalize:
        venv = DummyVecEnv([make_demo_env_])
        #vecnorm_path = ""
        # if args.resume:

        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0,  gamma=0.999, norm_obs_keys=["observation"])
        venv = VecMonitor(venv, info_keywords=vec_monitor_keywords)

        if clone_from is not None:
            clone_vecnorm_stats(clone_from, venv, freeze_stats=freeze_stats)
        elif resume:
            vecnorm_path = os.path.join(ckpt_path_, "vecnorm.pt")
            venv = load_vecnorm_strict(venv, vecnorm_path, freeze_stats=freeze_stats)
            restore_curriculum_stage(ckpt_path_, venv)
        else:
            raise Exception()
        # лог полезных info (в т.ч. 'task' для пер-тасковых метрик)
        #venv = VecMonitor(venv, info_keywords=("is_success", "distance", "task"))
        if venv is None:
            raise Exception()
        return venv

    raise Exception()
    # 4) Без нормализации — одиночный Monitor
    return Monitor(env, info_keywords=("is_success", "distance", "task"))





# ======================== Периодический viewer во время обучения ========================
import mujoco
from model_viewer import *

def save_model_builder(args, env, model, env_builder, vec_monitor_keywords):
    def save_model(ckpt_path):
        model_path = os.path.join(ckpt_path, "model.zip")
        model.save(model_path)
        print(f"[train] saved model: {model_path}")
        if args.normalize:
            vecnorm_path = os.path.join(ckpt_path, "vecnorm.pt")
            save_vecnorm_strict(env, vecnorm_path)
            print(f"[train] saved VecNormalize: {vecnorm_path}")




        

        
    return save_model

def save_training_builder(args, env, model, env_builder, vec_monitor_keywords):
    save_model = save_model_builder(args, env, model, env_builder, vec_monitor_keywords)
    def save_training(ckpt_path):
        save_model(ckpt_path)

        if True:
            replay_buffer_path = os.path.join(ckpt_path, "replay_buffer.pkl")
            model.save_replay_buffer(replay_buffer_path)
            print(f"[train] saved replay buffer: {replay_buffer_path}")

        meta_path = os.path.join(ckpt_path, "meta.json")
        curriculum = env.env_method("get_curriculum_stage")
        stamp = time.strftime("%Y%m%d_%H%M%S")

        meta = {
            "timestamp": stamp,
            "num_timesteps": model.num_timesteps,
            "curriculum_stage": curriculum,
        }

        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)


        env__ = make_vec_env_train(args, env_builder, vec_monitor_keywords=vec_monitor_keywords, resume=True, ckpt_path=ckpt_path, dummy_env=True)
        clone_vecnorm_stats(env, env__, True)


        print("Evaluation on saving...")
        # print("Original model")
        # rate_orig = evaluate_model(env, model)
        
        print("Restored model")
        vecnorm_path = os.path.join(ckpt_path, "vecnorm.pt")
        env_ = make_env_demo(args, env_builder, vec_monitor_keywords=vec_monitor_keywords, resume=True, ckpt_path=ckpt_path)
        model_ = SAC.load(os.path.join(ckpt_path, "model.zip"), env=env, tensorboard_log=args.tb_log, print_system_info=False)
        rate_restored = evaluate_model(env_, model_)            
    return save_training



# ======================== ТРЕНИРОВКА / ДЕМО ========================
def train_sac_her(args, env_builder, curriculum_callback=None, vec_monitor_keywords=None):
    

    env = make_vec_env_train(args, env_builder=env_builder, vec_monitor_keywords=vec_monitor_keywords, resume=args.resume)

    # 2) если резюмируем — подхватим последний чекпойнт
    ckpt_path = args.ckpt_path or ( _latest_ckpt(args.ckpt_dir) if args.resume else "" )

    # # если normalize включён — загрузим соответствующие статы, чтобы размеры/масштабы совпали
    # if resume and args.normalize:
    #     # предполагаем имя вида model_step_123456.zip -> vecnormalize_step_123456.pkl
    #     tag = os.path.basename(ckpt_path).replace("model_", "").replace(".zip", "")
    #     vn_candidate = os.path.join(args.ckpt_dir, f"vecnormalize_{tag}.pkl")
    #     env = load_vecnorm_if_any(env, vn_candidate)

    # 3) модель
    if args.resume:

        if args.normalize:
            env = load_vecnorm_strict(env, os.path.join(ckpt_path, "vecnorm.pt"), freeze_stats=False)

        print(f"[train] resume from {ckpt_path}")
        model = SAC.load(os.path.join(ckpt_path, "model.zip"), env=env, tensorboard_log=args.tb_log, print_system_info=False)
        if True:
            # replay_buffer_step_*.pkl
            
            rb_path = os.path.join(ckpt_path, f"replay_buffer")
            try:
                model.load_replay_buffer(rb_path)
                print(f"[train] loaded replay buffer: {rb_path}")
            except Exception as e:
                print(f"[train] replay buffer load failed: {e}")
        evaluate_model(env, model)
    else:    
        # HER-буфер: можно сэмплировать только после конца 1-го эпизода → задержим старт
        max_ep_len = get_max_ep_len_from_any(env)
        learning_starts = max(args.learning_starts, max_ep_len + 1)

        # Совместимо с n_envs>1: step-based обновления
        train_freq_steps = args.train_freq_steps if args.train_freq_steps > 0 else max_ep_len
        train_freq = (train_freq_steps, "step")
        gradient_steps = args.gradient_steps  # -1 → столько же градиентных шагов, сколько собрано

        model = SAC(
            policy="MultiInputPolicy",            # Dict-obs (GoalEnv) — необходимо для HER
            env=env,
            replay_buffer_class=HerReplayBuffer,  # HER как буфер (SB3)
            replay_buffer_kwargs=dict(
                n_sampled_goal=args.n_sampled_goal,
                goal_selection_strategy=args.goal_strategy,
                copy_info_dict=True,
            ),
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            gamma=args.gamma,
            learning_rate=args.lr,
            ent_coef=args.ent_coef,
            target_entropy=args.target_entropy,
            learning_starts=learning_starts,
            train_freq=train_freq,
            gradient_steps=gradient_steps,
            verbose=1,
            device="auto",
            tensorboard_log=args.tb_log,
            stats_window_size=args.stats_window_size,  # сглаживание mean-метрик в консоли
        )
        print(f"[train] n_envs={args.n_envs}, max_ep_len={max_ep_len}, "
            f"learning_starts={learning_starts}, train_freq={train_freq}, gradient_steps={gradient_steps}")

    if curriculum_callback is None:
        # Колбэки: куррикулам + метрика + (опц.) периодический viewer + EvalCallback
        boundaries = [int(x) for x in args.curr_boundaries.split(",")] if args.curr_boundaries else [100_000, 200_000]
        curriculum_callback = CurriculumCallback(boundaries=boundaries)
    callback_list: List[BaseCallback] = [
        curriculum_callback,
        SuccessMetricsCallback(window=args.stats_window_size),
        MultiTaskSuccessCallback(window=args.stats_window_size, print_every=100),        
    ]

    # Периодический viewer
    
    def _single_env_factory_for_viewer(clone_from):
        demo_env = make_env_demo(args, env_builder=env_builder, clone_from=clone_from, vec_monitor_keywords=vec_monitor_keywords, train_mode_flag=False)
        return demo_env




    if args.pv_enabled:
        pv_cb = PeriodicViewerCallback(
            make_single_env_fn=_single_env_factory_for_viewer,
            pv_every=args.pv_every,
            pv_episodes=args.pv_episodes,
            pv_slowdown=args.pv_slowdown,
            pv_stage=args.pv_stage,
            normalize=args.normalize,
        )
        callback_list.append(pv_cb)

    save_training = save_training_builder(args, env, model, env_builder, vec_monitor_keywords)

    # периодическое сохранение
    if args.save_every > 0:
        callback_list.append(CheckpointEverythingCallback(
            save_model_fn=save_training,
            ckpt_dir=args.ckpt_dir,
            save_every=args.save_every,
            verbose=1,
        ))


    eval_env = make_env_demo(args, env_builder=env_builder, clone_from=env, vec_monitor_keywords=vec_monitor_keywords)
    eval_cb = EvalCallbackOrig(
        eval_env=eval_env,#_single_env_factory_for_viewer(train_mode=False)(),
        n_eval_episodes=30,
        eval_freq=args.eval_freq, #max(10_000, train_freq_steps),
        deterministic=True,
        render=False,
        verbose=1
    )
    
    callback_list.append(eval_cb)

    # log_interval — для off-policy: "эпизодов между логами" (реже печатать таблицу).
    model.learn(total_timesteps=args.train_steps,
                tb_log_name=args.tb_name,
                callback=callback_list,
                log_interval=args.log_interval)
    save_training(os.path.join(args.ckpt_dir, "last"))




def demo_sac_her(args, env_builder, vec_monitor_keywords=None):
    eval_env = make_env_demo(args, env_builder, vec_monitor_keywords=vec_monitor_keywords, resume=True)
    env = make_env_demo(args, env_builder, vec_monitor_keywords=vec_monitor_keywords, resume=True, train_mode_flag=False)


    model = SAC.load(os.path.join(args.ckpt_path, "model.zip"), env=env)  # для HER грузим с env

    evaluate_model(eval_env, model)


    # корректное извлечение базовой среды для viewer
    inner, is_vec = first_inner_env(env)     # может быть Monitor/VecMonitor
    base = unwrap_to_base(inner)             # снимаем обёртки → TouchCube3DOF

    step_wall = args.slowdown * (base.dt * base.substeps)

    with mujoco.viewer.launch_passive(base.model, base.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        for ep in range(args.demo_episodes):
            obs = reset_robust(env)          # ОБЯЗАТЕЛЬНО reset перед каждым эпизодом
            done = False
            while viewer.is_running() and not done:
                t0 = time.perf_counter()
                act, _ = model.predict(obs, deterministic=True)
                obs, info, done = step_robust(env, act)
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw:
                    time.sleep(step_wall - dtw)
        print("[demo] finished")

def evaluate_model(env, model, curriculum_stage=None):
    _is_success_buffer = []
    def _log_success_callback(locals_: dict[str, Any], globals_: dict[str, Any]) -> None:
        info = locals_["info"]
        if locals_["done"]:
            maybe_is_success = info.get("is_success")
            if maybe_is_success is not None:
                _is_success_buffer.append(maybe_is_success)

    print("Policy evaluation...")
    episode_rewards, episode_lengths = evaluate_policy(
        model,
        env,
        n_eval_episodes=100,
        render=False,
        deterministic=False,
        return_episode_rewards=True,
        warn=True,
        callback=_log_success_callback,
    )
    curriculum_stage = env.env_method("get_curriculum_stage")
    print(f"Curriculum stage: {curriculum_stage}")
    sucess_rate = sum(_is_success_buffer)/len(_is_success_buffer)
    print(f"Success rate: {sucess_rate}")
    return sucess_rate


# ======================== CLI ========================
def build_argparser():
    p = argparse.ArgumentParser(description="SAC+HER (parallel + curriculum + periodic viewer + eval) for TouchCube3DOF")

    # Режимы
    p.add_argument("--train-steps", type=int, default=0)
    p.add_argument("--demo-episodes", type=int, default=0)
    p.add_argument("--model-path", type=str, default="sac_her_touchcube_parallel.zip")
    p.add_argument("--slowdown", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=None)


    p.add_argument("--ckpt-dir", type=str, default="./checkpoints",
                help="Папка для периодических чекпойнтов")
    p.add_argument("--save-every", type=int, default=50000,
                help="Сохранять чекпойнт каждые N шагов обучения (0 = выкл)")
    p.add_argument("--resume", action="store_true",
                help="Продолжить обучение из чекпойнта (--ckpt-path или последний в --ckpt-dir)")
    p.add_argument("--ckpt-path", type=str, default="",
                help="Путь к .zip модели для рестарта (если пусто — берётся последний из --ckpt-dir)")
    p.add_argument("--resume-buffer", action="store_true",
                help="Подгрузить replay buffer из чекпойнта, если есть")      

    # Параллельные среды
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--env-type", type=str, default="subproc", choices=["dummy", "subproc"])

    # HER / геометрия успеха
    p.add_argument("--thresh", type=float, default=0.065)
    p.add_argument("--success-exit", type=float, default=0.075)
    p.add_argument("--success-hold", type=int, default=5)
    p.add_argument("--gamma", type=float, default=0.98)

    # Shaping
    p.add_argument("--w-dist", type=float, default=4.0)
    p.add_argument("--w-top", type=float, default=1.6)
    p.add_argument("--top-margin", type=float, default=0.03)
    p.add_argument("--w-elbow", type=float, default=1.0)
    p.add_argument("--elbow-margin", type=float, default=0.06)
    p.add_argument("--dist-cap", type=float, default=0.10)

    # Действия
    p.add_argument("--act-l2", type=float, default=1e-3)
    p.add_argument("--act-rate-l2", type=float, default=5e-3)
    p.add_argument("--action-smooth", type=float, default=0.85)
    p.add_argument("--action-scale-mul", type=float, default=0.9)
    p.add_argument("--ignore-base-termination", action="store_true")

    # «ускорители» без правки исходника
    p.add_argument("--base-substeps", type=int, default=0)
    p.add_argument("--inner-action-scale-mul", type=float, default=1.0)

    # HER / SAC гиперпараметры
    p.add_argument("--n-sampled-goal", type=int, default=4)
    p.add_argument("--goal-strategy", type=str, default="future", choices=["future", "final", "episode"])
    p.add_argument("--buffer-size", type=int, default=600_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", default="auto_0.05")
    p.add_argument("--target-entropy", type=str, default="-3.5")
    p.add_argument("--learning-starts", type=int, default=0,
                   help="если 0 — автоматически max_ep_len+1; иначе использовать заданное значение")

    # Step-based обучение (совместимо с n_envs>1)
    p.add_argument("--train-freq-steps", type=int, default=0,
                   help="K для train_freq=(K,'step'); 0 → автоматически = max_ep_len")
    p.add_argument("--gradient-steps", type=int, default=-1,
                   help="-1 → столько же шагов градиента, сколько собрано в rollout")
    
    p.add_argument("--eval-freq", type=int, default=30000)

    # Логи/нормализация
    p.add_argument("--tb-log", type=str, default="./tb_logs")
    p.add_argument("--tb-name", type=str, default="SAC_HER_TouchCube_ParCurr")
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--vecnorm-path", type=str, default="vecnormalize_touchcube_parallel.pkl")
    p.add_argument("--stats-window-size", type=int, default=100,
                   help="окно усреднения метрик rollout/* (успех/длина/награда) в консоли/TB")
    p.add_argument("--log-interval", type=int, default=50,
                   help="для off-policy: кол-во эпизодов между логами (реже печатать таблицу)")



    # Curriculum
    p.add_argument("--curr-boundaries", type=str, default="150000,350000")
    p.add_argument("--no-curriculum", action="store_true")
    p.add_argument("--curriculum-start", type=int, default=-1)

    # Periodic viewer во время обучения
    p.add_argument("--pv-enabled", action="store_true",
                   help="Показывать MuJoCo viewer во время обучения")
    p.add_argument("--pv-every", type=int, default=10000,
                   help="Период (в шагах обучения) между показами viewer")
    p.add_argument("--pv-episodes", type=int, default=2,
                   help="Сколько эпизодов показывать в каждом запуске viewer")
    p.add_argument("--pv-slowdown", type=float, default=3.0,
                   help="Коэффициент замедления анимации в viewer")
    p.add_argument("--pv-stage", type=int, default=0,
                   help="Curriculum-стадия для демо viewer (0 = лёгкая)")
    
    # Перенесённые штрафы манипулятора
    p.add_argument("--lambda-posture", type=float, default=1.0)
    p.add_argument("--lambda-energy", type=float, default=1.0)
    p.add_argument("--lambda-floor", type=float, default=1.0)
    p.add_argument("--w-push-contact", type=float, default=1.0)
    p.add_argument("--w-push-disp", type=float, default=10.0)
    p.add_argument("--w-push-vel", type=float, default=0.5)
    p.add_argument("--lambda-limit", type=float, default=1e-3)
    p.add_argument("--limit-width", type=float, default=0.15)
    p.add_argument("--time-penalty-scale", type=float, default=1.0)

    return p


# ---------- дефолтная фабрика обёртки задачи (оставляет прежнее поведение) ----------
def make_task_wrapper(args, train_mode: bool):
    base_env = build_base(args)
    return TouchCubeHER_Shaped(
        base_env=base_env,
        her_success_thresh=args.thresh,
        success_exit=args.success_exit,
        success_hold=args.success_hold,
        gamma=args.gamma,
        w_dist=args.w_dist,
        w_top=args.w_top,
        top_margin=args.top_margin,
        w_elbow=args.w_elbow,
        elbow_margin=args.elbow_margin,
        dist_cap=args.dist_cap,
        act_l2=args.act_l2,
        act_rate_l2=args.act_rate_l2,
        action_smooth=args.action_smooth,
        action_scale_mul=args.action_scale_mul,
        ignore_base_termination=args.ignore_base_termination if train_mode else False,
        lambda_posture=args.lambda_posture,
        lambda_energy=args.lambda_energy,
        lambda_floor=args.lambda_floor,
        w_push_contact=args.w_push_contact,
        w_push_disp=args.w_push_disp,
        w_push_vel=args.w_push_vel,
        lambda_limit=args.lambda_limit,
        limit_width=args.limit_width,
        time_penalty_scale=args.time_penalty_scale,
    )


def main():
    import shlex
    #cmd_string = """  --n-envs 2 --env-type subproc --normalize   --train-steps 600000 --curr-boundaries 150000,350000   --ignore-base-termination   --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10   --action-smooth 0.85 --action-scale-mul 0.95   --ent-coef auto_0.05 --target-entropy -3.5   --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 1"""
    #args = build_argparser().parse_args(shlex.split(cmd_string))

    args = build_argparser().parse_args()
    env_builder = make_task_wrapper
    if args.train_steps > 0:
        train_sac_her(args, env_builder=env_builder, vec_monitor_keywords=("is_success", "distance"))
    if args.demo_episodes > 0:
        demo_sac_her(args, env_builder=env_builder, vec_monitor_keywords=("is_success", "distance"))


if __name__ == "__main__":
    main()
