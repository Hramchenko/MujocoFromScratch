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
python pick_and_place/touch_the_cube_wgripper_max.py \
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

# ====== замедление показа ======
SLOWDOWN = 3.0  # показывать в 3 раза медленнее сим-времени

# ====== длина звеньев (равные) ======
L = 0.28  # м, одинаково для плеча и предплечья

# ===================== MJCF =====================
MJCF = f"""
<mujoco model="arm_3dof_touch_cube">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4">
    <flag clampctrl="enable" multiccd="enable"/>  
  </option>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"/>
    <material name="mat_floor" texture="grid" texrepeat="6 6" reflectance="0.2"/>
    <material name="mat_link" rgba="0.1 0.6 0.9 1"/>
    <material name="mat_eef"  rgba="0.9 0.4 0.1 1"/>
    <material name="mat_cube" rgba="0.2 0.8 0.3 1"/>
    <!-- для пальцев -->
    <material name="mat_fing" rgba="0.95 0.95 0.2 1"/>    
  </asset>

  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1" material="mat_floor" pos="0 0 0"/>

    <!-- БАЗА: 2 DoF (yaw + pitch) в одном теле -->
    <body name="base" pos="0 0 0.05">
      <joint name="j_yaw"   type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="1"/>
      <joint name="j_pitch" type="hinge" axis="0 1 0" range="-2.2 2.2"   damping="1"/>

      <!-- Звено 1: длина L -->
      <geom name="link1" type="capsule" fromto="0 0 0 {L} 0 0" size="0.03" material="mat_link"/>

      <!-- Локоть + Звено 2 (тоже длиной L) -->
      <body name="elbow" pos="{L} 0 0">
        <joint name="j_elbow" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="0.7"/>
        <geom name="link2" type="capsule" fromto="0 0 0 {L} 0 0" size="0.028" material="mat_link"/>

        <!-- Энд-эффектор + U-схват (идентично pick_place_3dof_gripper_v1.py) -->
        <body name="eef" pos="{L} 0 0">
          <!-- «ладонь» и референсный сайт -->
          <geom name="eef_ball" type="sphere" size="0.022" material="mat_eef" contype="1" conaffinity="1"/>
          <geom name="palm"     type="box"    size="0.040 0.015 0.012" pos="0.055 0 -0.010" material="mat_fing"
                 contype="1" conaffinity="1"/>
          <site name="eef_site" pos="0.090 0 0" size="0.006" rgba="1 1 1 0.12"/>

          <!-- Левая створка "U": шарнир вокруг +Z -->
          <body name="finger_left" pos="0.050  0.040 0">
            <joint name="j_finger_l" type="hinge" axis="0 0 1"
                   range="-0.45 0.45" damping="3.0" armature="0.002" frictionloss="0.02"/>
            <geom name="fing_l_leg" type="box" size="0.010 0.016 0.012" pos="0.030 0 0" material="mat_fing"
                  margin="0.0015" friction="1.2 0.005 0.0001" condim="3" contype="1" conaffinity="1"/>
            <geom name="fing_l_tip" type="box" size="0.035 0.008 0.010" pos="0.090 0.018 0" material="mat_fing"
                  margin="0.0015" friction="1.6 0.01 0.002" solref="0.01 1" solimp="0.9 0.95 0.001 0.5 2" condim="3" conaffinity="1"/>
            <site name="fing_l_tip_site" pos="0.115 0.018 0" size="0.006" rgba="1 0.2 0.2 0.9"/>
          </body>

          <!-- Правая створка "U": зеркально -->
          <body name="finger_right" pos="0.050 -0.040 0">
            <joint name="j_finger_r" type="hinge" axis="0 0 1"
                   range="-0.45 0.45" damping="3.0" armature="0.002" frictionloss="0.02"/>
            <geom name="fing_r_leg" type="box" size="0.010 0.016 0.012" pos="0.030 0 0" material="mat_fing"
                  margin="0.0015" friction="1.2 0.005 0.0001" condim="3" contype="1" conaffinity="1"/>
            <geom name="fing_r_tip" type="box" size="0.035 0.008 0.010" pos="0.090 -0.018 0" material="mat_fing"
                  margin="0.0015" friction="1.6 0.01 0.002" solref="0.01 1" solimp="0.9 0.95 0.001 0.5 2" condim="3" conaffinity="1"/>
            <site name="fing_r_tip_site" pos="0.115 -0.018 0" size="0.006" rgba="1 0.2 0.2 0.9"/>
          </body>
        </body>
      </body>
    </body>

    <!-- Свободный куб -->
    <body name="cube" pos="0.4 0 0.05">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.03 0.03 0.03" material="mat_cube" mass="0.1"
             friction="1.2 0.01 0.002" solref="0.01 1" solimp="0.9 0.95 0.001 0.5 2" condim="3"/>
    </body>
  </worldbody>

  <!-- РАННИЕ контакты между створками (без взаимного «проезда») -->
  <contact>
    <pair geom1="fing_l_tip" geom2="fing_r_tip"
          margin="0.003" condim="4"
          solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>
    <pair geom1="fing_l_leg" geom2="fing_r_leg"
          margin="0.003" condim="4"
          solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>
  </contact>

  <!-- Симметрия створок: q_l = - q_r (относительно qpos0) -->
  <equality>
    <joint joint1="j_finger_l" joint2="j_finger_r" polycoef="0 -1 0 0 0"/>
  </equality>  


  <actuator>
    <!-- Позиционные сервоактуаторы: ctrl = целевой угол (рад) -->
    <position name="a_yaw"   joint="j_yaw"   kp="220"/>
    <position name="a_pitch" joint="j_pitch" kp="220"/>
    <position name="a_elbow" joint="j_elbow" kp="220"/>
    <!-- Привод схвата: одна створка, вторая зеркалится через <equality/joint> -->
    <position name="a_grip"  joint="j_finger_l" kp="120" ctrllimited="true" ctrlrange="-0.45 0.45"/>
  </actuator>
</mujoco>
"""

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

@dataclass
class ShapingCfg:
    alpha: float = 5.0  # вес разностной награды (метры -> награда)




# ваша исходная среда (PPO не ломаем)
# ===================== ENV =====================
class TouchCube3DOF(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, episode_len_sec: float = 6.0, shaping: ShapingCfg = ShapingCfg(), curriculum: bool = True):
        super().__init__()
        self.shaping = shaping
        self.curriculum = curriculum

        self.model = mujoco.MjModel.from_xml_string(MJCF)
        self.data  = mujoco.MjData(self.model)

        # ids
        self.eef_site  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE,  "eef_site")
        self.cube_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,  "cube")
        self.floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,  "floor")
        self.cube_gid  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,  "cube_geom")
        self.eef_gid   = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,  "eef_geom")
        # позиция эффектора читаем через site (глобальные координаты будут в data.site_xpos)
        self.eef_site  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "eef_site")

        # геомы руки (КРОМЕ энд-эффектора) — теперь только link1 и link2
        self.arm_non_eef_gids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
                                 for n in ["link1", "link2"]]
        

        # --- Gripper (optional, если есть j_finger_l) ---
        self.has_gripper = (mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_finger_l") != -1)
        if self.has_gripper:
            self.j_finger_l = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_finger_l")
            self.j_finger_r = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_finger_r")
            self.a_grip     = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "a_grip")
            # адреса qpos пальцев
            self.j_finger_l_qadr = int(self.model.jnt_qposadr[self.j_finger_l])
            self.j_finger_r_qadr = int(self.model.jnt_qposadr[self.j_finger_r])
            # диапазон схвата — по диапазону сустава
            self.grip_range = self.model.jnt_range[self.j_finger_l].copy()
            # геомы энд-эффектора (ладонь+пальцы+шарик если есть)
            eef_geom_names = ["eef_geom", "eef_ball", "palm", "fing_l_leg", "fing_l_tip", "fing_r_leg", "fing_r_tip"]
            self.eef_gids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in eef_geom_names]
            self.eef_gids = [gid for gid in self.eef_gids if gid != -1]
            # группы геомов пальцев — для pinch-детекции
            self.fing_l_gids = [g for g in (mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fing_l_leg"),
                                            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fing_l_tip")) if g != -1]
            self.fing_r_gids = [g for g in (mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fing_r_leg"),
                                            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fing_r_tip")) if g != -1]
        else:
            # на всякий случай, если остался шарик eef_geom
            self.eef_gids = [self.eef_gid] if self.eef_gid != -1 else []


        # действие = приращение к текущей целевой позе (рад)
        self.action_scale = np.array([0.15, 0.15, 0.15, 0.30], dtype=np.float64)
        self.joint_names  = ["j_yaw", "j_pitch", "j_elbow"]
        self.jnt_ids      = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        self.jnt_ranges   = np.vstack([self.model.jnt_range[jid] for jid in self.jnt_ids])
        assert float(self.jnt_ranges[0, 1]) > 3.0, "joint ranges too small: check angle units"

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        obs_dim = 15 + (3 if self.has_gripper else 0)
        high    = np.inf * np.ones(obs_dim, dtype=np.float32)  # + [ql, qr, width] если есть схват

        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        # длительность эпизода
        self.dt        = self.model.opt.timestep
        self.substeps  = 10
        self.max_steps = int(episode_len_sec / (self.dt * self.substeps))

        # постурные приоры для базового pitch и локтя
        self.comfy = {
            "j_pitch": {"min": np.deg2rad(-60),  "max": np.deg2rad(110), "coef": 0.5},
            "j_elbow": {"min": np.deg2rad(-150), "max": np.deg2rad(150), "coef": 0.2},
        }

        # пороги/штрафы
        self.success_thresh   = 0.035
        self.time_penalty     = 0.002
        self.floor_penalty    = 2.0
        self.push_pen_contact = 1.0
        self.push_pen_disp    = 10.0
        self.push_pen_vel     = 0.5

        self._rng           = np.random.default_rng()
        self._step_count    = 0
        self._episode_idx   = 0
        self._prev_cube_pos = None

    def seed(self, seed=None):
        self._rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.seed(seed)

        mujoco.mj_resetData(self.model, self.data)

        # случайная умеренная поза
        start_q = np.array([0.0,
                            self._rng.uniform(-0.3, 0.3),
                            self._rng.uniform(-0.2, 0.2)], dtype=np.float64)
        self.data.qpos[0:3] = start_q
        if self.has_gripper and self.data.ctrl.shape[0] >= 4:
            self.data.ctrl[:3] = start_q
            # полураскрытое стартовое положение схвата
            self.data.ctrl[3]  = float(np.clip(0.2, float(self.grip_range[0]), float(self.grip_range[1])))
        else:
            self.data.ctrl[:]  = start_q

        # куррикулум спауна цели
        if not self.curriculum:
            yaw = self._rng.uniform(-math.pi, math.pi)
            r   = self._rng.uniform(0.25, 0.55)
            z   = self._rng.uniform(0.06, 0.10)
        else:
            if self._episode_idx < 500:
                yaw = self._rng.uniform(-np.deg2rad(60), np.deg2rad(60))
                r   = self._rng.uniform(0.30, 0.50)
                z   = 0.08
            elif self._episode_idx < 1500:
                yaw = self._rng.uniform(-np.deg2rad(120), np.deg2rad(120))
                r   = self._rng.uniform(0.25, 0.55)
                z   = self._rng.uniform(0.07, 0.09)
            else:
                yaw = self._rng.uniform(-math.pi, math.pi)
                r   = self._rng.uniform(0.25, 0.55)
                z   = self._rng.uniform(0.06, 0.10)

        x, y  = r * math.cos(yaw), r * math.sin(yaw)
        quat  = quat_from_eulerXYZ(0, 0, self._rng.uniform(-math.pi, math.pi))
        set_freejoint_pose(self.model, self.data, "cube_free", np.array([x, y, z]), quat)

        mujoco.mj_forward(self.model, self.data)
        self._step_count     = 0
        self._episode_idx   += 1
        self._prev_cube_pos  = self._cube_pos()

        obs  = self._get_obs()
        info = {"distance": self._distance()}
        return obs, info

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float64)

        # целевая поза = текущая ctrl + приращение (клип по диапазонам)
        target = self.data.ctrl.copy()
        target[:3] = np.clip(
            target[:3] + self.action_scale[:3] * action[:3],
            self.jnt_ranges[:, 0],
            self.jnt_ranges[:, 1]
        )
        if self.has_gripper:
            target[3] = np.clip(
                target[3] + self.action_scale[3] * action[3], float(self.grip_range[0]), float(self.grip_range[1]))

        self.data.ctrl[:] = target

        prev_dist = self._distance()
        prev_cube = self._prev_cube_pos if self._prev_cube_pos is not None else self._cube_pos()

        # физика: несколько подшагов
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        obs  = self._get_obs()
        dist = self._distance()
        curr_cube = self._cube_pos()

        success = dist < self.success_thresh
        reward_sparse = 10.0 if success else 0.0
        dense = self.shaping.alpha * (prev_dist - dist)

        # мягкие штрафы
        effort      = 0.001 * float(np.square(action).sum())
        # штраф за приближение к пределам ТОЛЬКО для суставов руки (3 DoF)
        target_arm  = target[:3]
        limit_pen   = 0.001 * float(
            np.sum(self._hinge_penalty(target_arm, self.jnt_ranges, width=0.15))
        )
        posture_pen = self._posture_penalty(self.data.qpos[:3])
        time_pen    = self.time_penalty

        # энергетические штрафы (реальные обобщенные силы)
        tau_bias   = np.linalg.norm(self.data.qfrc_bias[:3])     # C+G
        tau_act    = np.linalg.norm(self.data.qfrc_actuator[:3]) # от актуаторов
        energy_pen = 0.0002 * tau_bias + 0.0005 * tau_act

        # контакт с полом
        touch_floor = self._floor_contact()
        floor_pen   = self.floor_penalty if touch_floor else 0.0

        # плохие контакты с кубом + «проталкивание»
        bad_touch, push_pen, cube_disp, cube_speed = self._cube_push_penalty(prev_cube, curr_cube)

        reward = (reward_sparse + dense
                  - effort - limit_pen - posture_pen - time_pen - energy_pen - floor_pen
                  - push_pen)

        terminated = success or touch_floor
        truncated  = self._step_count >= self.max_steps

        self._prev_cube_pos = curr_cube

        info = {
            "distance": dist,
            "reward_sparse": reward_sparse,
            "dense": dense,
            "posture": posture_pen,
            "energy": energy_pen,
            "touch_floor": touch_floor,
            "bad_touch": bad_touch,
            "cube_disp": cube_disp,
            "cube_speed": cube_speed,
            "push_pen": push_pen
        }
        return obs, reward, terminated, truncated, info

    # ---- utils ----
    def _hinge_penalty(self, q: np.ndarray, bounds: np.ndarray, width=0.15):
        """
        Мягкий штраф за приближение к пределам диапазона. Устойчив к разной
        длине q и bounds: считает по общему минимуму размерностей.
        """
        q = np.asarray(q)
        lo_full, hi_full = bounds[:, 0], bounds[:, 1]
        n = min(q.shape[0], lo_full.shape[0])
        q  = q[:n]
        lo = lo_full[:n]
        hi = hi_full[:n]
        pen = np.zeros(n, dtype=float)
        d_lo = lo + width - q
        pen += np.where(d_lo > 0, d_lo**2, 0.0)
        d_hi = q - (hi - width)
        pen += np.where(d_hi > 0, d_hi**2, 0.0)
        return pen

    def _posture_penalty(self, q):
        def hinge(x, lo, hi):
            under = np.clip(lo - x, 0, None)
            over  = np.clip(x - hi, 0, None)
            return under**2 + over**2
        pen = 0.0
        pen += self.comfy["j_pitch"]["coef"] * hinge(q[1],
              self.comfy["j_pitch"]["min"], self.comfy["j_pitch"]["max"])
        pen += self.comfy["j_elbow"]["coef"] * hinge(q[2],
              self.comfy["j_elbow"]["min"], self.comfy["j_elbow"]["max"])
        return pen

    def _floor_contact(self) -> bool:
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if (g1 == self.floor_gid and (g2 in self.arm_non_eef_gids or g2 in self.eef_gids)) or \
               (g2 == self.floor_gid and (g1 in self.arm_non_eef_gids or g1 in self.eef_gids)):
                return True
        return False

    def _cube_push_penalty(self, prev_cube: np.ndarray, curr_cube: np.ndarray):
        bad_touch = False
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if (g1 == self.cube_gid and g2 in self.arm_non_eef_gids) or \
               (g2 == self.cube_gid and g1 in self.arm_non_eef_gids):
                bad_touch = True
                break
        disp = float(np.linalg.norm(curr_cube - prev_cube))
        step_time = self.dt * self.substeps
        speed = disp / step_time if step_time > 0 else 0.0
        push_pen = 0.0
        if bad_touch:
            push_pen = self.push_pen_contact + self.push_pen_disp * disp + self.push_pen_vel * speed
        return bad_touch, push_pen, disp, speed


    def _pinch_both_fingers_on_cube(self) -> bool:
        """True, если обе створки одновременно касаются куба."""
        if not self.has_gripper:
            return False
        left = right = False
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if self.cube_gid in (g1, g2):
                if (g1 in self.fing_l_gids) or (g2 in self.fing_l_gids):
                    left = True
                if (g1 in self.fing_r_gids) or (g2 in self.fing_r_gids):
                    right = True
            if left and right:
                return True
        return False

    def _eef_pos(self) -> np.ndarray:
        mujoco.mj_forward(self.model, self.data)
        return self.data.site_xpos[self.eef_site].copy()

    def _cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_body].copy()

    def _distance(self) -> float:
        return float(np.linalg.norm(self._eef_pos() - self._cube_pos()))

    def _get_obs(self) -> np.ndarray:
        # базовые состояния
        q = self.data.qpos[:3].copy()   # [yaw, pitch, elbow]
        v = self.data.qvel[:3].copy()
        eef  = self._eef_pos()
        cube = self._cube_pos()
        diff = cube - eef
        # добавляем состояния схвата, если он есть: левый/правый угол и ширину схвата
        if self.has_gripper:
            ql = float(self.data.qpos[self.j_finger_l_qadr])
            qr = float(self.data.qpos[self.j_finger_r_qadr])
            grip_width = ql - qr
            obs = np.concatenate([q, v, eef, cube, diff, [ql, qr, grip_width]]).astype(np.float32)
        else:
            obs = np.concatenate([q, v, eef, cube, diff]).astype(np.float32)
        return obs

    # # --- хелперы позиции (в глобальных координатах) ---
    # def _eef_pos(self) -> np.ndarray:
    #     mujoco.mj_forward(self.model, self.data)
    #     return self.data.site_xpos[self.eef_site].copy()

    def _cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_body].copy()

    def _distance(self) -> float:
        return float(np.linalg.norm(self._eef_pos() - self._cube_pos()))



# ======================== Утилиты для единообразного reset/step ========================
def _is_veclike_env(env: Any) -> bool:
    return isinstance(env, (VecEnv, VecNormalize, DummyVecEnv, VecMonitor))

def _reset_robust(env):
    """
    Возвращает obs и не падает на различиях API:
      - VecEnv/VecNormalize/VecMonitor/DummyVecEnv: reset() -> obs
      - Gymnasium одиночная: reset() -> (obs, info)
    """
    out = env.reset()
    if _is_veclike_env(env):
        return out
    if isinstance(out, tuple) and len(out) >= 1:
        return out[0]
    return out

def _step_robust(env, act) -> Tuple[Any, dict, bool]:
    if _is_veclike_env(env):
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

    ):
        super().__init__()
        self.base = base_env
        self.thresh_enter = float(her_success_thresh)
        self.thresh_exit = float(success_exit)
        self.success_hold = int(success_hold)
        self.gamma = float(gamma)

        self.w_dist = float(w_dist)
        self.w_top = float(w_top)
        self.top_margin = float(top_margin)
        self.w_elbow = float(w_elbow)
        self.elbow_margin = float(elbow_margin)
        self.dist_cap = float(dist_cap)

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

        self.action_space = self.base.action_space
        # goal-пространство = вектор ошибки (3,), желаемый = 0
        self.observation_space = spaces.Dict(
            {
                "observation": self.base.observation_space,
                "achieved_goal": spaces.Box(-np.inf, np.inf, (3,), np.float32),  # (cube - eef)
                "desired_goal": spaces.Box(-np.inf, np.inf, (3,), np.float32),   # (0,0,0)
            }
        )

        import mujoco
        self.mj = mujoco
        self.elbow_bid = self.mj.mj_name2id(self.base.model, self.mj.mjtObj.mjOBJ_BODY, "elbow")

        self._a_prev = np.zeros(self.action_space.shape, dtype=np.float64)
        self._succ_streak = 0
        self._ever_success = False  # <- успех «когда-либо в эпизоде»

    # --- Goal API: цель — обнулить (cube-eef) ---
    def compute_reward(self, achieved, desired, info):
        d = np.linalg.norm(achieved - desired, axis=-1)
        return np.where(d < self.thresh_enter, 0.0, -1.0).astype(np.float32)

    # --- утилиты ---
    def _eef(self):  return self.base._eef_pos()
    def _cube(self): return self.base._cube_pos()
    def _errvec(self): return (self._cube() - self._eef()).astype(np.float32)
    def _elbow_z(self): return float(self.base.data.xpos[self.elbow_bid][2])

    def _phi(self) -> float:
        """
        Это потенциальная функция Φ(s), из которой далее строится PBRS-шейпинг:
        shaping = γ·Φ(s′) − Φ(s). Если робот делает «правильное» действие (подходит к кубу, поднимает хватку над кубом, не опускает «локоть»), сумма штрафов уменьшается → Φ становится более высокой (т.к. стоит минус перед суммой) → разность γΦ(s′)−Φ(s) положительная и даёт дополнительную награду. Такой шейпинг по теореме Ng–Harada–Russell не меняет оптимальную политику, если используется именно как разность потенциалов между соседними состояниями (а не как абсолютная добавка в каждом шаге) — поэтому это безопасный способ «подталкивать» политику без искажения цели обучения. 
        people.eecs.berkeley.edu
        +1

        (Доп. факт: PBRS эквивалентен особой инициализации Q-значений, что даёт ещё интуиции о том, почему он ускоряет обучение. 
        arXiv
        )

        Интерпретация трёх слагаемых:

        dist (с dist_cap) — тянет EEF к кубу, но не раздувает градиенты на дальних расстояниях.

        top — штрафует, если EEF ниже плоскости «чуть выше куба» (куб.z + top_margin): подталкивает подводить хват сверху.

        elbow — мягкое требование держать «локоть» выше порога (геометрическая безопасность/кинетика).
        """
        dist = min(np.linalg.norm(self._errvec()), self.dist_cap)
        top  = max(0.0, (self._cube()[2] + self.top_margin) - self._eef()[2])
        elbow= max(0.0, self.elbow_margin - self._elbow_z())
        return -(self.w_dist*dist + self.w_top*top + self.w_elbow*elbow)

    def _pack(self, obs_vec):
        ag = self._eef().astype(np.float32)   # achieved = абсолютная позиция эффектора
        dg = self._cube().astype(np.float32)  # desired  = абсолютная позиция куба
        return {"observation": obs_vec, "achieved_goal": ag, "desired_goal": dg}

    # --- Gym API ---
    def reset(self, *, seed=None, options=None):
        obs_vec, info = self.base.reset(seed=seed, options=options)
        self._a_prev.fill(0.0)
        self._succ_streak = 0
        self._ever_success = False
        return self._pack(obs_vec), info

    def step(self, action):
        a = np.asarray(action, dtype=np.float64) * self.action_scale_mul
        if self.action_smooth < 1.0:
            beta = float(self.action_smooth)
            a = (1.0 - beta) * self._a_prev + beta * a

        phi_prev = self._phi()
        obs_vec, _r_base, term_base, trunc, info = self.base.step(a)
        phi_next = self._phi()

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
        r_sparse = float(self.compute_reward(self._eef(), self._cube(), info))

        shaped   = self.gamma * phi_next - phi_prev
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

        r = r_sparse + shaped - act_pen - rate_pen \
            - (posture_pen + energy_pen + floor_pen + push_pen + limit_pen + time_pen)


        self._a_prev = a
        term = bool(term_success or (term_base and not self.ignore_base_termination))

        # ПУБЛИКУЕМ is_success ТОЛЬКО НА ФИНАЛЬНОМ ШАГЕ (это читает SB3 для success_rate)
        info = dict(info)

        info["rew_parts"] = {
            "total": float(r),
            "sparse": float(r_sparse),
            "shaping": float(shaped),
            "act_l2": -float(act_pen),
            "rate_l2": -float(rate_pen),
            "posture": -float(posture_pen),
            "energy": -float(energy_pen),
            "floor": -float(floor_pen),
            "push": -float(push_pen),
            "limit": -float(limit_pen),
            "time": -float(time_pen),
        }
        # пометь причину окончания
        info["term_success"] = bool(term_success)
        info["term_base"] = bool(term_base)
        info["truncated"] = bool(trunc)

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


# ======================== Вспомогательные обёртки/утилиты для VecEnv/Monitor ========================
def _first_inner_env(env):
    """Вернёт (obj, is_vec), где obj — первая внутренняя env (может быть Monitor/VecMonitor)."""
    if isinstance(env, VecNormalize):
        return env.venv.envs[0], True
    if isinstance(env, VecEnv):
        return env.envs[0], True
    return env, False

def _unwrap_to_base(obj):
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



def _make_single_env_old(args, seed_offset: int, train_mode: bool, wrapper_fn=None):
    def _thunk():
        base = TouchCube3DOF(episode_len_sec=6.0, curriculum=not args.no_curriculum)
        # «ускорители» без правки исходной среды
        if args.base_substeps > 0:
            base.substeps = int(args.base_substeps)
        if args.inner_action_scale_mul != 1.0:
            base.action_scale = np.asarray(base.action_scale, dtype=float) * float(args.inner_action_scale_mul)

        # Точка расширения: оборачиваем базовую среду задачной обёрткой
        wrap = wrapper_fn or make_task_wrapper
        env = wrap(base, args, train_mode)
        env.set_curriculum_stage(0)

        # Сидим только одиночную env тут (VecEnv/VecMonitor собираются выше по уровню)
        if args.seed is not None:
            env.reset(seed=args.seed + seed_offset)
        return env
    return _thunk


# внутри touch_the_cube_wgripper_max_bad.py
def _make_single_env(args, seed_offset: int, train_mode: bool, wrapper_fn=None):
    def _thunk():
        base = TouchCube3DOF(episode_len_sec=6.0, curriculum=not args.no_curriculum)
        if args.base_substeps > 0:
            base.substeps = int(args.base_substeps)
        if args.inner_action_scale_mul != 1.0:
            base.action_scale = np.asarray(base.action_scale, dtype=float) * float(args.inner_action_scale_mul)

        wrap = wrapper_fn or make_task_wrapper
        env = wrap(base, args, train_mode)
        env.set_curriculum_stage(0)

        if args.seed is not None:
            env.reset(seed=args.seed + seed_offset)
        return env
    return _thunk


def make_vec_env_train(args, wrapper_fn=None):
    thunks = [_make_single_env(args, i, train_mode=True, wrapper_fn=wrapper_fn) for i in range(args.n_envs)]
    venv = SubprocVecEnv(thunks) if args.env_type == "subproc" and args.n_envs > 1 else DummyVecEnv(thunks)
    if args.normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, norm_obs_keys=["observation"])
    venv = VecMonitor(venv, info_keywords=("is_success", "distance"))
    return venv


import os

def _find_vecnormalize(e):
    cur = e
    for _ in range(8):
        if isinstance(cur, VecNormalize):
            return cur
        if hasattr(cur, "venv"):
            cur = cur.venv
        else:
            break
    return None




def make_env_demo(args, clone_from=None, wrapper_fn=None):
    # Собираем "сырой" одиночный env без Monitor (монитор повесим ниже по веткам)
    env = _make_single_env(args, seed_offset=0, train_mode=False, wrapper_fn=wrapper_fn)()

    if args.normalize:
        # Для VecNormalize нужен VecEnv → оборачиваем в DummyVecEnv
        venv = DummyVecEnv([lambda: env])

        # 1) Клонируем статистики нормализации из тренировочного VecNormalize, если передали
        if clone_from is not None:
            venv = clone_vecnorm_stats(clone_from, venv)
            venv.training = False
            venv.norm_reward = False

        # 2) Иначе пробуем загрузить сохранённые статы
        elif os.path.exists(args.vecnorm_path):
            venv = VecNormalize.load(args.vecnorm_path, venv)
            # freeze stats при инференсе/демо (см. доку SB3)
            venv.training = False
            venv.norm_reward = False
            # если это Dict-obs: нормализуем только те ключи, для которых есть статы
            if isinstance(venv.obs_rms, dict):
                venv.norm_obs_keys = (
                    ["observation"] if "observation" in venv.obs_rms else list(venv.obs_rms.keys())
                )

        # 3) Если нет ни clone_from, ни сохранённых статов — создаём пустую нормализацию (frozen)
        else:
            venv = VecNormalize(
                venv, norm_obs=True, norm_reward=False, clip_obs=10.0,
                norm_obs_keys=["observation"]  # Dict-obs best practice
            )
            venv.training = False
            venv.norm_reward = False

        # Векторный монитор для VecEnv (без внутреннего Monitor, чтобы не ловить warning)
        venv = VecMonitor(venv, info_keywords=("is_success", "distance"))
        return venv

    # Без нормализации — обычный одиночный Monitor
    return Monitor(env, info_keywords=("is_success", "distance"))




# ======================== Вспомогательное: длина эпизода ========================
def _get_max_ep_len_from_any(env) -> int:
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


# ======================== Периодический viewer во время обучения ========================
import mujoco
import mujoco.viewer

class PeriodicViewerCallback(BaseCallback):
    """
    Раз в pv_every шагов показывает инференс в MuJoCo viewer на pv_episodes эпизодов.
    - Создаёт отдельную одиночную env с теми же настройками и теми же VecNormalize-статами.
    - Выставляет curriculum-стадию для демо (pv_stage).
    - Предсказывает детерминированно (deterministic=True).
    Обучение на время показа блокируется (нормально для мониторинга).
    """
    def __init__(self, make_single_env_fn, *, pv_every=10_000, pv_episodes=2, pv_slowdown=3.0,
                 pv_stage=0, normalize: bool=False, log_name="periodic_view"):
        super().__init__()
        self.make_single_env_fn = make_single_env_fn
        self.pv_every = int(pv_every)
        self.pv_episodes = int(pv_episodes)
        self.pv_slowdown = float(pv_slowdown)
        self.pv_stage = int(pv_stage)
        self.normalize = bool(normalize)
        self._next_tick = self.pv_every
        self.log_name = log_name

    def _run_viewer_once(self):
        # 1) одиночная демо-среда (с Monitor внутри)
        base_single = self.make_single_env_fn(train_mode=False)()
        # 2) при необходимости подключаем VecNormalize со статами тренировки
        if self.normalize and isinstance(self.training_env, VecNormalize):
            demo_env = DummyVecEnv([lambda: base_single])
            #demo_env = self._clone_vecnorm_stats(self.training_env, demo_env)
            demo_env = clone_vecnorm_stats(self.training_env, demo_env)
            demo_env = VecMonitor(demo_env, info_keywords=("is_success", "distance"))
            env_for_policy = demo_env
            inner, _ = _first_inner_env(demo_env)
        else:
            env_for_policy = base_single
            inner = base_single

        # 3) выставим стадию куррикулама
        try:
            if _is_veclike_env(env_for_policy):
                env_for_policy.env_method("set_curriculum_stage", self.pv_stage)
            else:
                target = inner.env if hasattr(inner, "env") else inner
                if hasattr(target, "set_curriculum_stage"):
                    target.set_curriculum_stage(self.pv_stage)
        except Exception:
            pass

        # 4) достанем базовую модель для viewer
        base = _unwrap_to_base(inner)
        step_wall = self.pv_slowdown * (base.dt * base.substeps)


        import matplotlib.pyplot as plt
        plt.ion()
        fig, ax = plt.subplots(figsize=(4, 6))
        ax.axis("off")
        txt = ax.text(0.0, 1.0, "", va="top", family="monospace", transform=ax.transAxes)
        fig.canvas.manager.set_window_title("Reward HUD")        

        with mujoco.viewer.launch_passive(base.model, base.data,
                                          show_left_ui=False, show_right_ui=False) as viewer:
            for ep in range(self.pv_episodes):
                # ОБЯЗАТЕЛЬНО: reset перед КАЖДЫМ эпизодом (иначе Monitor бросит "needs reset").
                obs = _reset_robust(env_for_policy)
                done = False
                while viewer.is_running() and not done:
                    t0 = time.perf_counter()
                    act, _ = self.model.predict(obs, deterministic=True)
                    obs, info, done = _step_robust(env_for_policy, act)

                    def _fmt(info: dict) -> str:
                        rp = info.get("rew_parts", {})
                        lines = []
                        if rp:
                            lines += [
                                f"r_total:  {rp.get('total', 0): .3f}",
                                f"  sparse: {rp.get('sparse', 0): .3f}",
                                f"  shape:  {rp.get('shaping', 0): .3f}",
                                f"  act:    {rp.get('act_l2', 0): .3f}",
                                f"  rate:   {rp.get('rate_l2', 0): .3f}",
                                f"  post:   {rp.get('posture', 0): .3f}",
                                f"  energy: {rp.get('energy', 0): .3f}",
                                f"  floor:  {rp.get('floor', 0): .3f}",
                                f"  push:   {rp.get('push', 0): .3f}",
                                f"  limit:  {rp.get('limit', 0): .3f}",
                                f"  time:   {rp.get('time', 0): .3f}",
                            ]
                        lines += [
                            "",
                            f"hold_streak: {info.get('hold_streak', 0)}",
                            f"pinch/geoOK: {int(info.get('pinch', False))}/{int(info.get('geo_ok', False))}",
                            f"terminated:  {int(info.get('term_success', False) or info.get('term_base', False))}",
                            f"truncated:   {int(info.get('truncated', False))}",
                        ]
                        return "\n".join(lines)

                    # …после obs, info, done = _step_robust(...)
                    txt.set_text(_fmt(info))
                    fig.canvas.draw_idle()
                    fig.canvas.flush_events()

                    viewer.sync()
                    dtw = time.perf_counter() - t0
                    if step_wall > dtw:
                        time.sleep(step_wall - dtw)

        plt.close(fig)
        plt.ioff()
        
        # 5) отметки в логи
        self.logger.record(f"{self.log_name}/last_step", float(self.model.num_timesteps))
        self.logger.record(f"{self.log_name}/episodes_shown", float(self.pv_episodes))

    def _on_step(self) -> bool:
        # В VecEnv timesteps приходят пачками → триггерим по ">= next_tick"
        t = self.model.num_timesteps
        if self.pv_every > 0 and t >= self._next_tick:
            print(f"[PeriodicViewer] t={t}: launching viewer for {self.pv_episodes} episode(s) at stage {self.pv_stage}")
            self._run_viewer_once()
            self._next_tick += self.pv_every
        return True


# ======================== ТРЕНИРОВКА / ДЕМО ========================
def train_sac_her(args, wrapper_fn=None):
    env = make_vec_env_train(args, wrapper_fn=wrapper_fn)

    # HER-буфер: можно сэмплировать только после конца 1-го эпизода → задержим старт
    max_ep_len = _get_max_ep_len_from_any(env)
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

    # Колбэки: куррикулам + метрика + (опц.) периодический viewer + EvalCallback
    boundaries = [int(x) for x in args.curr_boundaries.split(",")] if args.curr_boundaries else [100_000, 200_000]
    callback_list: List[BaseCallback] = [
        CurriculumCallback(boundaries=boundaries),
        SuccessMetricsCallback(window=args.stats_window_size),
    ]

    # Периодический viewer
    
    def _single_env_factory_for_viewer(train_mode=False):
        return _make_single_env(args, seed_offset=12345, train_mode=train_mode, wrapper_fn=wrapper_fn)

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

    # Оценка/валидация: отдельная env с теми же VecNormalize статами; логирует eval/success_rate.
    #eval_env = make_env_demo(args)

    vecnorm_ref = _find_vecnormalize(env)
    eval_env = make_env_demo(args, clone_from=vecnorm_ref, wrapper_fn=wrapper_fn)
    eval_cb = EvalCallback(
        eval_env=eval_env,
        n_eval_episodes=10,
        eval_freq=max(10_000, train_freq_steps),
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
    model.save(args.model_path)
    print(f"[train] saved model: {args.model_path}")

    if args.normalize and isinstance(env, VecNormalize):
        env.save(args.vecnorm_path)
        print(f"[train] saved VecNormalize: {args.vecnorm_path}")

    if args.save_replay_buffer:
        rb_path = args.replay_buffer_path
        model.save_replay_buffer(rb_path)
        print(f"[train] saved replay buffer: {rb_path}")


def demo_sac_her(args, wrapper_fn=None):
    env = make_env_demo(args, wrapper_fn=wrapper_fn)
    model = SAC.load(args.model_path, env=env)  # для HER грузим с env

    # корректное извлечение базовой среды для viewer
    inner, is_vec = _first_inner_env(env)     # может быть Monitor/VecMonitor
    base = _unwrap_to_base(inner)             # снимаем обёртки → TouchCube3DOF

    step_wall = args.slowdown * (base.dt * base.substeps)

    with mujoco.viewer.launch_passive(base.model, base.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        for ep in range(args.demo_episodes):
            obs = _reset_robust(env)          # ОБЯЗАТЕЛЬНО reset перед каждым эпизодом
            done = False
            while viewer.is_running() and not done:
                t0 = time.perf_counter()
                act, _ = model.predict(obs, deterministic=True)
                obs, info, done = _step_robust(env, act)
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw:
                    time.sleep(step_wall - dtw)
        print("[demo] finished")


# ======================== CLI ========================
def build_argparser():
    p = argparse.ArgumentParser(description="SAC+HER (parallel + curriculum + periodic viewer + eval) for TouchCube3DOF")

    # Режимы
    p.add_argument("--train-steps", type=int, default=0)
    p.add_argument("--demo-episodes", type=int, default=0)
    p.add_argument("--model-path", type=str, default="sac_her_touchcube_parallel.zip")
    p.add_argument("--slowdown", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=None)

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

    # Логи/нормализация
    p.add_argument("--tb-log", type=str, default="./tb_logs")
    p.add_argument("--tb-name", type=str, default="SAC_HER_TouchCube_ParCurr")
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--vecnorm-path", type=str, default="vecnormalize_touchcube_parallel.pkl")
    p.add_argument("--stats-window-size", type=int, default=100,
                   help="окно усреднения метрик rollout/* (успех/длина/награда) в консоли/TB")
    p.add_argument("--log-interval", type=int, default=50,
                   help="для off-policy: кол-во эпизодов между логами (реже печатать таблицу)")

    # Replay buffer
    p.add_argument("--save-replay-buffer", action="store_true")
    p.add_argument("--load-replay-buffer", action="store_true")
    p.add_argument("--replay-buffer-path", type=str, default="replay_buffer_touchcube_parallel.pkl")

    # Curriculum
    p.add_argument("--curr-boundaries", type=str, default="150000,350000")
    p.add_argument("--no-curriculum", action="store_true")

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


def main():
    args = build_argparser().parse_args()
    if args.train_steps > 0:
        train_sac_her(args)
    if args.demo_episodes > 0:
        demo_sac_her(args)


# ---------- дефолтная фабрика обёртки задачи (оставляет прежнее поведение) ----------
def make_task_wrapper(base_env: TouchCube3DOF, args, train_mode: bool):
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


if __name__ == "__main__":
    main()
