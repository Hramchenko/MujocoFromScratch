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

# ====== замедление показа ======
SLOWDOWN = 3.0  # показывать в 3 раза медленнее сим-времени

from model import load_model



@dataclass
class ShapingCfg:
    alpha: float = 5.0  # вес разностной награды (метры -> награда)

class EnvParameter:

    def __init__(self, env):
        self.env = env

    @property
    def data(self):
        return self.env.data
    
    @property
    def model(self):
        return self.env.model
    
    @property
    def base(self):
        return self.env.base



def get_joint_ids(env, joint_names):
    result = [mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in joint_names]
    return result


class JointLimitsPenalty(EnvParameter):

    # def __init__(self, env,width=0.15):
    #     super().__init__(env)
    #     self.width = width
    #     self.jnt_ids      = get_joint_ids(env, env.joint_names)
    #     self.jnt_ranges   = np.vstack([env.model.jnt_range[jid] for jid in self.jnt_ids])
    #     assert float(self.jnt_ranges[0, 1]) > 3.0, "joint ranges too small: check angle units"        

    # def reset(self):
    #     pass

    # def step(self):        
    #     target_arm_position = self.data.ctrl[self.jnt_ids]
    #     return float(
    #         np.sum(self._hinge_penalty(target_arm_position, self.jnt_ranges, width=self.width))
    #     )
    

    def __init__(self, env, width=0.15):
        super().__init__(env)
        self.width = width
        self.jnt_ids      = get_joint_ids(env, env.joint_names)
        self.jnt_ranges   = np.vstack([env.model.jnt_range[jid] for jid in self.jnt_ids])
        # индексы в qpos для этих суставов
        self.qpos_idx = np.array([env.model.jnt_qposadr[jid] for jid in self.jnt_ids], dtype=int)
        assert float(self.jnt_ranges[0, 1]) > 3.0, "joint ranges too small: check angle units"

    def reset(self):
        pass

    def step(self):
        # штраф по реальному положению суставов
        q_arm = self.data.qpos[self.qpos_idx]
        return float(
            np.sum(self._hinge_penalty(q_arm, self.jnt_ranges, width=self.width))
        )

    def _hinge_penalty(self, q: np.ndarray, bounds: np.ndarray, width):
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


class PosturePenalty(EnvParameter):

    def __init__(self, env):
        super().__init__(env)
        jnt_pitch_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "j_pitch")
        jnt_elbow_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "j_elbow")
        # постурные приоры для базового pitch и локтя
        self.comfy = {
            "j_pitch": {"j_id": jnt_pitch_id, "min": np.deg2rad(-60),  "max": np.deg2rad(110), "coef": 0.5},
            "j_elbow": {"j_id": jnt_elbow_id, "min": np.deg2rad(-150), "max": np.deg2rad(150), "coef": 0.2},
        }

    def reset(self):
        pass

    def step(self):
        q = self.data.qpos
        return self._posture_penalty(q)

    def _posture_penalty(self, q):
        def hinge(x, lo, hi):
            under = np.clip(lo - x, 0, None)
            over  = np.clip(x - hi, 0, None)
            return under**2 + over**2
        pen = 0.0
        for k in self.comfy:
            info = self.comfy[k]
            pen += info["coef"] * hinge(info["j_id"],
              info["min"], info["max"])
        return pen


class CubePushPenalty(EnvParameter):

    def __init__(self, env,         
                    w_push_pen_contact = 1.0,
                    w_push_pen_disp    = 10.0,
                    w_push_pen_vel     = 0.5):
        super().__init__(env)
        self.w_push_pen_contact = w_push_pen_contact
        self.w_push_pen_disp    = w_push_pen_disp
        self.w_push_pen_vel     = w_push_pen_vel
        self.compat = False

    def reset(self):
        self._prev_cube_pos = None

    def set_mj_state(self):
        self._prev_cube_pos = self.env._cube_pos().copy()

    def step(self):
        curr_cube = self.env._cube_pos()
        prev_cube = self._prev_cube_pos if self._prev_cube_pos is not None else curr_cube
        bad_touch, push_pen, cube_disp, cube_speed = self._cube_push_penalty(prev_cube, curr_cube)
        self._prev_cube_pos = curr_cube
        return push_pen

    def _cube_push_penalty(self, prev_cube, curr_cube):
        env = self.env
        bad_touch = False
        bilat = self._pinch_both_fingers_on_cube()  # уже есть в классе

        # считаем любое соприкосновение С МИРОМ РОБОТА плохим, если это ещё НЕ пинч
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            is_cube = (g1 == env.cube_gid) or (g2 == env.cube_gid)
            is_robot = (g1 in env.arm_non_eef_gids or g1 in env.eef_gids or
                        g2 in env.arm_non_eef_gids or g2 in env.eef_gids)
            if is_cube and is_robot and not bilat:
                bad_touch = True
                break

        disp = float(np.linalg.norm(curr_cube - prev_cube))
        step_time = env.dt * env.substeps
        speed = disp / step_time if step_time > 0 else 0.0

        if self.compat:
            push_pen = self.compose_push_penalty_compat(bad_touch, disp, speed)
        else:
            push_pen = self.compose_push_penalty(bad_touch, disp, speed)

        return bad_touch, push_pen, disp, speed

    def compose_push_penalty(self, bad_touch, disp, speed):
        # Почему этот вариант работает лучше? Как это сказывается на фазе 3?
        push_pen = self.w_push_pen_contact*float(bad_touch) + self.w_push_pen_disp * disp + self.w_push_pen_vel * speed
        return push_pen

    def compose_push_penalty_compat(self, bad_touch, disp, speed):
        push_pen = 0.0
        if bad_touch:
            # усиливаем штраф: контакт без пинча = «плохой толчок»
            push_pen = self.w_push_pen_contact + self.w_push_pen_disp * disp + self.w_push_pen_vel * speed
        return push_pen

    def _pinch_both_fingers_on_cube(self) -> bool:
        """True, если обе створки одновременно касаются куба."""
        env = self.env
        if not env.has_gripper:
            return False
        left = right = False
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if env.cube_gid in (g1, g2):
                if (g1 in env.fing_l_gids) or (g2 in env.fing_l_gids):
                    left = True
                if (g1 in env.fing_r_gids) or (g2 in env.fing_r_gids):
                    right = True
            if left and right:
                return True
        return False    


class FloorContactDetection(EnvParameter):

    def __init__(self, env):
        super().__init__(env)

    def reset(self):
        pass

    def step(self):
        result = self._floor_contact()
        return float(result)

    def _floor_contact(self) -> bool:
        env = self.env
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if (g1 == env.floor_gid and (g2 in env.arm_non_eef_gids or g2 in env.eef_gids)) or \
               (g2 == env.floor_gid and (g1 in env.arm_non_eef_gids or g1 in env.eef_gids)):
                return True
        return False


class EnergyPenalty(EnvParameter):

    def __init__(self, env):
        super().__init__(env)
        self.joint_ids = get_joint_ids(env, env.joint_names)

    def reset(self):
        pass

    def step(self):
        # энергетические штрафы (реальные обобщенные силы)
        tau_bias   = np.linalg.norm(self.data.qfrc_bias[self.joint_ids])     # C+G
        tau_act    = np.linalg.norm(self.data.qfrc_actuator[self.joint_ids]) # от актуаторов
        energy_pen = 0.0002 * tau_bias + 0.0005 * tau_act  
        return energy_pen      



# ваша исходная среда (PPO не ломаем)
# ===================== ENV =====================
class TouchCube3DOF(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, episode_len_sec: float = 6.0, use_mocap=False, shaping: ShapingCfg = ShapingCfg(), curriculum: bool = True, 
                 cube_push_penalty_params=dict(w_push_pen_contact = 1.0, w_push_pen_disp = 10.0, w_push_pen_vel = 0.5)):
        super().__init__()
        self.shaping = shaping
        self.curriculum = curriculum
        self.use_mocap = use_mocap

        self.model = mujoco.MjModel.from_xml_string(load_model(use_mocap=use_mocap))
        self.data  = mujoco.MjData(self.model)

        # ids
        self.cube_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,  "cube")
        self.floor_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,  "floor")
        self.cube_gid  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,  "cube_geom")
        self.eef_gid   = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,  "eef_geom")
        # позиция эффектора читаем через site (глобальные координаты будут в data.site_xpos)
        self.eef_site  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "eef_site")


        # === mocap-режим ===
        if self.use_mocap:
            # находим индекс mocap-тела
            mocap_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "mocap_eef")
            assert mocap_body != -1, "body 'mocap_eef' not found in model"
            mocap_id = int(self.model.body_mocapid[mocap_body])
            assert mocap_id >= 0, "body 'mocap_eef' is not marked as mocap"
            self.mocap_id = mocap_id

            # отключаем сервоприводы суставов (они нам больше не нужны)
            for name in ["a_yaw", "a_pitch", "a_elbow"]:
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                if aid != -1:
                    # для position-актуатора kp обычно лежит в gainprm[0]
                    self.model.actuator_gainprm[aid, 0] = 0.0

            # масштаб действия по mocap: сколько метров за 1 шаг при action=1
            self.mocap_action_scale = np.array([0.08, 0.08, 0.08, 0.30], dtype=np.float64)
            # рабочий объём эффектора (грубая коробка)
            self.mocap_workspace = np.array([
                [0.20, 0.85],   # x
                [-0.45, 0.45],  # y
                [0.02, 0.45],   # z
            ], dtype=np.float64)        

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

        self.tau_yaw = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "tau_yaw")
        self.tau_pitch = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "tau_pitch")
        self.tau_elbow = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "tau_elbow")
        self.tau_grip = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "tau_grip") if self.has_gripper else None

        self.joint_effort_ids = [self.tau_yaw, self.tau_pitch, self.tau_elbow] + ([self.tau_grip] if self.has_gripper else [])

        e_sensors_dim = 0
        for s_id in self.joint_effort_ids:
            dim = int(self.model.sensor_dim[s_id])
            e_sensors_dim += dim 

        # действие = приращение к текущей целевой позе (рад)
        self.action_scale = np.array([0.15, 0.15, 0.15, 0.30], dtype=np.float64)
        self.joint_names  = ["j_yaw", "j_pitch", "j_elbow"]
        self.jnt_ids      = get_joint_ids(self, self.joint_names) #[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        self.jnt_ranges   = np.vstack([self.model.jnt_range[jid] for jid in self.jnt_ids])
        assert float(self.jnt_ranges[0, 1]) > 3.0, "joint ranges too small: check angle units"

        if not self.use_mocap:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        else:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3 + 1,), dtype=np.float32)
        obs_dim = + e_sensors_dim + 15 + (3 if self.has_gripper else 0) 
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

        self._rng           = np.random.default_rng()
        self._step_count    = 0
        self._episode_idx   = 0
        self._prev_cube_pos = None

        self.limits_penalty_obj = JointLimitsPenalty(self, width=0.15)
        self.posture_penalty_obj = PosturePenalty(self)
        self.cube_push_penalty_obj = CubePushPenalty(self, **cube_push_penalty_params)
        self.floor_contact_detector = FloorContactDetection(self)
        self.energy_penalty_obj = EnergyPenalty(self)

        

    def seed(self, seed=None):
        self._rng = np.random.default_rng(seed)

    def reset_(self, cube_pos, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.seed(seed)

        mujoco.mj_resetData(self.model, self.data)

        # случайная умеренная поза
        # start_q = np.array([0.0,
        #                     self._rng.uniform(-0.3, 0.3),
        #                     self._rng.uniform(-0.2, 0.2)], dtype=np.float64)

        start_q = np.array([np.deg2rad(0.0),
                            np.deg2rad(-60.0),
                            np.deg2rad(90.0)], dtype=np.float64)


        
        self.data.qpos[0:3] = start_q
        if not self.use_mocap:
            self.data.ctrl[:3] = start_q

        if self.has_gripper:
            # полураскрытое стартовое положение схвата
            self.data.ctrl[self.a_grip]  = float(np.clip(0.2, float(self.grip_range[0]), float(self.grip_range[1])))
            assert(self.a_grip == 3)

        x, y, z = cube_pos
        quat  = quat_from_eulerXYZ(0, 0, self._rng.uniform(-math.pi, math.pi))
        set_freejoint_pose(self.model, self.data, "cube_free", np.array([x, y, z]), quat)






        mujoco.mj_forward(self.model, self.data)


        if self.use_mocap:
            self._sync_mocap_to_eef()

        self._step_count     = 0
        self._episode_idx   += 1
        self._prev_cube_pos  = self._cube_pos()

        obs  = self._get_obs()
        info = {"distance": self._distance()}

        self.cube_push_penalty_obj.reset()

        return obs, info



    def _sync_mocap_to_eef(self):
        """Поставить mocap-тело ровно в текущую позу эффектора."""
        if not self.use_mocap:
            return
        m_id = self.mocap_id
        self.data.mocap_pos[m_id] = self.data.xpos[self.eef_site].copy()
        self.data.mocap_quat[m_id] = self.data.xquat[self.eef_site].copy()


    def reset(self, *, seed=None, options=None):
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
        cube_pos = (x, y, z)        
        return self.reset_(cube_pos=cube_pos, seed=seed, options=options)


    # === State snapshot / restore (для backplay) ===
    def get_mj_state(self) -> dict:
        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "ctrl": self.data.ctrl.copy(),
        }

    def set_mj_state(self, state: dict):
        self.data.qpos[:] = state["qpos"]
        self.data.qvel[:] = state["qvel"]
        self.data.ctrl[:] = state["ctrl"]
        mujoco.mj_forward(self.model, self.data)
        # обновим служебные поля
        self._prev_cube_pos = self._cube_pos().copy()
        self.cube_push_penalty_obj.set_mj_state()

    def step(self, action):
        action = np.clip(action, -1.0, 1.0).astype(np.float64)

        prev_dist = self._distance()
        prev_cube = self._prev_cube_pos if self._prev_cube_pos is not None else self._cube_pos()

        if not self.use_mocap:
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
        else:
            # === mocap-режим: [d_x, d_y, d_z, d_grip] ===
            dx, dy, dz = self.mocap_action_scale[:3] * action[:3]

            mpos = self.data.mocap_pos[self.mocap_id].copy()
            mpos = mpos + np.array([dx, dy, dz], dtype=np.float64)

            # ограничиваем рабочее пространство
            low = self.mocap_workspace[:, 0]
            high = self.mocap_workspace[:, 1]
            mpos = np.clip(mpos, low, high)

            self.data.mocap_pos[self.mocap_id] = mpos

            # привод схвата — тот же a_grip
            if self.has_gripper:
                curr = self.data.ctrl[self.a_grip]
                curr = np.clip(
                    curr + self.mocap_action_scale[3] * action[3],
                    float(self.grip_range[0]),
                    float(self.grip_range[1]),
                )
                self.data.ctrl[self.a_grip] = curr            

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
        #target_arm  = target[:3]
        limit_pen = 0.001 * self.limits_penalty_obj.step()
        # limit_pen   = 0.001 * float(
        #     np.sum(self._hinge_penalty(target_arm, self.jnt_ranges, width=0.15))
        # )
        posture_pen = self.posture_penalty_obj.step() #self._posture_penalty(self.data.qpos[:3])
        time_pen    = self.time_penalty

        # # энергетические штрафы (реальные обобщенные силы)
        # tau_bias   = np.linalg.norm(self.data.qfrc_bias[:3])     # C+G
        # tau_act    = np.linalg.norm(self.data.qfrc_actuator[:3]) # от актуаторов
        # energy_pen = 0.0002 * tau_bias + 0.0005 * tau_act
        energy_pen = self.energy_penalty_obj.step()

        # контакт с полом
        touch_floor = self.floor_contact_detector.step()
        floor_pen   = self.floor_penalty*touch_floor

        # плохие контакты с кубом + «проталкивание»
        push_pen = self.cube_push_penalty_obj.step()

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
            "push_pen": push_pen
        }
        return obs, reward, terminated, truncated, info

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
        e_sensors = []
        sensors_data = self.data.sensordata
        for s_id in self.joint_effort_ids:
            addr = int(self.model.sensor_adr[s_id])
            dim = int(self.model.sensor_dim[s_id])
            data = sensors_data[addr: addr + dim]
            e_sensors.append(data)
        e_sensors = np.concatenate(e_sensors).astype(np.float32)
        eef  = self._eef_pos()
        cube = self._cube_pos()
        diff = cube - eef
        # добавляем состояния схвата, если он есть: левый/правый угол и ширину схвата
        obs_data = [q, v, e_sensors, eef, cube, diff]
        if self.has_gripper:
            ql = float(self.data.qpos[self.j_finger_l_qadr])
            qr = float(self.data.qpos[self.j_finger_r_qadr])
            grip_width = ql - qr
            obs_data.append([ql, qr, grip_width])
        obs = np.concatenate(obs_data).astype(np.float32)
        return obs

