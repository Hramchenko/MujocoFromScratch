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

        # мягкие ограничения по суставам:
        lambda_limit: float = 1e-3,
        limit_width: float = 0.15,
        # базовый "time cost" в шаг:
        time_penalty_scale: float = 1.0,
        obs_extra: str = "ema_phys,ema_pinch", 
        ema_beta: float = 0.25,
        obs_stage1h_n: int = 5        

    ):
        super().__init__()
        self.base = base_env
        self.thresh_enter = float(her_success_thresh)
        self.thresh_exit = float(success_exit)
        self.success_hold = int(success_hold)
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
        push_pen    = info["push_pen"]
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
    
    def _ensure_ids(self):
        if not hasattr(self, "_eef_site_id"):
            self._eef_site_id = mujoco.mj_name2id(self.base.model, mujoco.mjtObj.mjOBJ_SITE, "ee_center_site")  # поменяйте имя

    # Возвращает словарь numpy-массивов/чисел для логгинга.
    def get_debug_snapshot(self):
        
        self._ensure_ids()
        m, d = self.base.model, self.base.data

        snap = {
            "t": float(d.time),
            "qpos": d.qpos.copy(),                       # (nq,)
            "qvel": d.qvel.copy(),                       # (nv,)
            "ctrl": d.ctrl.copy(),                       # (nu,)
            "qfrc_actuator": d.qfrc_actuator.copy(),     # (nv,) крутящие моменты/силы в DOF от актуаторов
            "actuator_force": d.actuator_force.copy(),   # (nu,) сила/момент в каждом актуаторе
            "qfrc_constraint": d.qfrc_constraint.copy(), # (nv,) контакты/ограничения
            "cfrc_ext": d.cfrc_ext.copy().reshape(m.nbody, 6),  # (nbody, 6) внешн. сила/момент на каждом теле (мировые координаты)
            "eef_xyz": d.site_xpos[self._eef_site_id].copy(),   # (3,)
        }
        # Если цель храните в среде:
        if hasattr(self, "target_xyz"):
            snap["target_xyz"] = np.array(self.target_xyz, dtype=float)
            snap["to_target"] = snap["target_xyz"] - snap["eef_xyz"]
        # (опционально) последняя награда/компоненты
        if hasattr(self, "last_reward"):
            snap["reward"] = float(self.last_reward)
        if hasattr(self, "last_reward_components"):
            for k in self.last_reward_components:
                snap[f"reward_component/{k}"] = float(self.last_reward_components[k])
        reward_function_params = deepcopy(self.last_reward_params)
        return snap, reward_function_params, deepcopy(self.last_step_info)


def build_base(args) -> TouchCube3DOF:
    cube_push_penalty_params=dict(w_push_pen_contact=args.w_push_contact, w_push_pen_disp=args.w_push_disp, w_push_pen_vel=args.w_push_vel)
    base = TouchCube3DOF(episode_len_sec=6.0, curriculum=not args.no_curriculum, cube_push_penalty_params=cube_push_penalty_params, use_mocap=(args.use_mocap > 0))
    if args.base_substeps > 0:
        base.substeps = int(args.base_substeps)
    if args.inner_action_scale_mul != 1.0:
        base.action_scale = np.asarray(base.action_scale, dtype=float) * float(args.inner_action_scale_mul)
    return base



from training_helpers import *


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
