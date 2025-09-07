# pick_place_3dof_claw.py
# -----------------------
# Манипулятор: база = 2 DoF (yaw+pitch), локоть = pitch, на конце параллельный схват (2 "пальца" со слайдом).
# Задача: схватить кубик, ПОДНЯТЬ (lift), перенести к целевой XY-точке, отпустить.
#
# Быстрый старт:
#   pip install "mujoco>=3.1.3" gymnasium==0.29.1 "stable-baselines3>=2.3.0" numpy
#   python pick_place_3dof_claw.py --sanity
#   python pick_place_3dof_claw.py --algo her --train-steps 300000 --demo-episodes 3
#
# Пояснения:
#  • Углы в XML — радианы (<compiler angle="radian"/>).
#  • Схват: два слайд-шарнира (оси противоположны), один скаляр управления "grip" открывает/закрывает симметрично.
#  • HER-вариант: achieved_goal = позиция куба (x,y,z), desired_goal = целевая точка (x,y,z_drop).
#    compute_reward возвращает 0 (успех), только если (1) куб близко к цели и (2) эпизод "видел" подъём (lifted=True).
#  • Успех эпизода (terminated=True): поднято хотя бы раз, куб вблизи цели, схват раскрыт и нет контакта пальцев с кубом, высота куба ~ плоскость.
#  • Штрафы: за контакт руки с полом (терминатор), за "плохой" контакт не-пальцами с кубом, энергопенальти, постурный приор, тайм-штраф.
#  • Показ замедляется через time.sleep в пассивном вьюере (SLOWDOWN).
#
import math
import time
import argparse
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer

# ====== параметры визуализации/геометрии ======
SLOWDOWN = 3.0             # замедлить показ в 3 раза
L = 0.28                   # длина звеньев (оба равные)
FINGER_TRAVEL = 0.045      # максимальный ход каждого пальца (м)
FINGER_THICK = 0.01        # толщина "подушечки" пальца (м)
GRIP_NEUTRAL = 0.03        # стартовая полу-ширина (м), близко к "приоткрыт"
GRIP_DELTA = 0.01          # шаг изменения открытия на действие (м)

# ====== MJCF-модель ======
MJCF = f"""
<mujoco model="arm_pick_place">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4"/>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"/>
    <material name="mat_floor" texture="grid" texrepeat="6 6" reflectance="0.2"/>
    <material name="mat_link" rgba="0.1 0.6 0.9 1"/>
    <material name="mat_eef"  rgba="0.9 0.4 0.1 1"/>
    <material name="mat_finger" rgba="0.9 0.9 0.1 1"/>
    <material name="mat_cube" rgba="0.2 0.8 0.3 1"/>
  </asset>

  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1" material="mat_floor" pos="0 0 0"/>

    <!-- БАЗА: 2 DoF (yaw + pitch) -->
    <body name="base" pos="0 0 0.05">
      <joint name="j_yaw"   type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="1"/>
      <joint name="j_pitch" type="hinge" axis="0 1 0" range="-2.2 2.2"   damping="1"/>

      <!-- звено 1 -->
      <geom name="link1" type="capsule" fromto="0 0 0 {L} 0 0" size="0.03" material="mat_link"/>

      <!-- ЛОКОТЬ + звено 2 -->
      <body name="elbow" pos="{L} 0 0">
        <joint name="j_elbow" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="0.7"/>
        <geom name="link2" type="capsule" fromto="0 0 0 {L} 0 0" size="0.028" material="mat_link"/>

        <!-- КАРЕТКА СХВАТА (без шарниров, просто опорное тело на конце) -->
        <body name="eef" pos="{L} 0 0">
          <geom name="eef_geom" type="sphere" size="0.02" material="mat_eef" contype="1" conaffinity="1"/>
          <site name="eef_site" pos="0 0 0" size="0.005" rgba="1 1 1 0"/>

          <!-- Левый палец: слайд вдоль +y -->
          <body name="finger_l" pos="0 0 0">
            <joint name="j_finger_l" type="slide" axis="0 1 0" range="0 {FINGER_TRAVEL}" damping="0.01"/>
            <geom name="finger_l_pad" type="box" size="{FINGER_THICK} {FINGER_THICK} 0.025" pos="0 {FINGER_THICK} 0" material="mat_finger"/>
          </body>

          <!-- Правый палец: слайд вдоль -y (ось инвертирована) -->
          <body name="finger_r" pos="0 0 0">
            <joint name="j_finger_r" type="slide" axis="0 -1 0" range="0 {FINGER_TRAVEL}" damping="0.01"/>
            <geom name="finger_r_pad" type="box" size="{FINGER_THICK} {FINGER_THICK} 0.025" pos="0 -{FINGER_THICK} 0" material="mat_finger"/>
          </body>

        </body>
      </body>
    </body>

    <!-- Свободный куб -->
    <body name="cube" pos="0.4 0 0.05">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.03 0.03 0.03" material="mat_cube" mass="0.1"
            friction="1 0.005 0.0001" condim="3"/>
    </body>

    <!-- Маркер цели (не физичный) -->
    <body name="goal_marker" pos="0.5 0.0 0.001">
      <geom name="goal_geom" type="cylinder" size="0.03 0.001" rgba="1 0 0 0.5" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <actuator>
    <!-- Позиционные сервоактуаторы -->
    <position name="a_yaw"      joint="j_yaw"      kp="220"/>
    <position name="a_pitch"    joint="j_pitch"    kp="220"/>
    <position name="a_elbow"    joint="j_elbow"    kp="220"/>
    <position name="a_finger_l" joint="j_finger_l" kp="400"/>
    <position name="a_finger_r" joint="j_finger_r" kp="400"/>
  </actuator>
</mujoco>
"""

# ====== утилиты ======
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
    assert jid != -1
    adr = model.jnt_qposadr[jid]
    assert model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
    data.qpos[adr:adr+3] = pos
    data.qpos[adr+3:adr+7] = quat_wxyz

@dataclass
class ShapingCfg:
    alpha_reach: float = 4.0   # к кубу (EEF→cube)
    alpha_goal:  float = 3.0   # куб→цель (XY)
    lift_bonus:  float = 2.0   # бонус единоразово при первом подъёме
    grasp_bonus: float = 1.0   # бонус за "обжатие" (контакты двумя пальцами)

# ====== базовая среда ======
class PickPlaceClaw(gym.Env):
    """Не-goal версия (для PPO/демо). Для HER смотри класс ниже."""
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, episode_len_sec: float = 8.0, shaping: ShapingCfg = ShapingCfg(), curriculum: bool = True):
        super().__init__()
        self.shaping = shaping
        self.curriculum = curriculum

        self.model = mujoco.MjModel.from_xml_string(MJCF)
        self.data  = mujoco.MjData(self.model)

        # id объектов
        self.eef_site   = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE,  "eef_site")
        self.cube_body  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,  "cube")
        self.floor_gid  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,  "floor")
        self.cube_gid   = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,  "cube_geom")
        self.goal_body  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,  "goal_marker")

        # геомы руки
        self.geoms_arm_all = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
                              for n in ["link1", "link2", "eef_geom", "finger_l_pad", "finger_r_pad"]]
        self.geoms_fingers = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
                              for n in ["finger_l_pad", "finger_r_pad"]]
        self.geoms_non_finger = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
                                 for n in ["link1", "link2", "eef_geom"]]

        # joints / act indices
        self.joint_names = ["j_yaw", "j_pitch", "j_elbow", "j_finger_l", "j_finger_r"]
        self.jnt_ids     = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        self.jnt_ranges  = np.vstack([self.model.jnt_range[jid] for jid in self.jnt_ids])
        assert float(self.jnt_ranges[0, 1]) > 3.0, "angle units look wrong"

        # действие: [Δyaw, Δpitch, Δelbow, Δgrip]  (рад, рад, рад, м)
        self.action_scale_angles = np.array([0.12, 0.12, 0.12], dtype=np.float64)  # ~6.9° за шаг
        self.grip_delta = GRIP_DELTA
        self._grip_opening = GRIP_NEUTRAL  # полу-ширина (м), будем держать отдельно и маппить в 2 слайда

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # наблюдение: q(3 угла + 2 слайда) + v(5) + eef(3) + cube(3) + goal(3: x,y,z_drop) + misc(3: diff_to_cube, diff_xy_to_goal_norm)
        self.obs_dim = 5 + 5 + 3 + 3 + 3 + 4
        high = np.inf * np.ones(self.obs_dim, dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        # время
        self.dt = self.model.opt.timestep
        self.substeps = 10
        self.max_steps = int(episode_len_sec / (self.dt * self.substeps))

        # цель/успех
        self.z_lift = 0.12            # выше этого считаем "поднял"
        self.z_drop = 0.055           # цель на плоскости (≈ высота центра куба при касании пола)
        self.eps_goal = 0.05          # допуск по 3D при успехе (для HER/метрик)
        self.eps_goal_xy = 0.04       # допуск по XY при финальном релизе
        self.open_thresh = 0.018      # раскрытие пальцев, чтобы засчитать "отпустил"

        # штрафы
        self.time_penalty = 0.002
        self.floor_penalty = 2.0
        self.push_pen_contact = 1.0
        self.push_pen_disp = 10.0
        self.push_pen_vel = 0.5

        # постурный приор (на базовый pitch и локоть)
        self.comfy = {
            "j_pitch": {"min": np.deg2rad(-60),  "max": np.deg2rad(110), "coef": 0.4},
            "j_elbow": {"min": np.deg2rad(-150), "max": np.deg2rad(150), "coef": 0.2},
        }

        # состояние эпизода
        self._rng = np.random.default_rng()
        self._step_count = 0
        self._ever_lifted = False
        self._prev_cube_pos = None

    # ---------- ресет ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)

        # стартовая поза руки
        start_q = np.array([0.0,
                            self._rng.uniform(-0.25, 0.25),
                            self._rng.uniform(-0.2, 0.2)], dtype=np.float64)
        self.data.qpos[0:3] = start_q

        # раскрыть схват до нейтрального
        self._grip_opening = np.clip(GRIP_NEUTRAL, 0.0, FINGER_TRAVEL)
        self._apply_grip_to_ctrl()

        # ctrl по умолчанию = текущая поза
        self.data.ctrl[:3] = self.data.qpos[:3]

        # спавн куба
        r = self._rng.uniform(0.25, 0.50)
        yaw = self._rng.uniform(-np.deg2rad(80), np.deg2rad(80))
        x, y = r * math.cos(yaw), r * math.sin(yaw)
        z = 0.06
        set_freejoint_pose(self.model, self.data, "cube_free", np.array([x, y, z]), quat_from_eulerXYZ(0,0,self._rng.uniform(-math.pi, math.pi)))

        # спавн цели (2D-точка на плоскости): слегка правее/левее, в пределах досягаемости
        gr = self._rng.uniform(0.30, 0.55)
        gyaw = self._rng.uniform(-np.deg2rad(100), np.deg2rad(100))
        gx, gy = gr * math.cos(gyaw), gr * math.sin(gyaw)
        self.data.xpos[self.goal_body] = np.array([gx, gy, 0.001])
        # goal в qpos писать не нужно (нет шарниров)

        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._ever_lifted = False
        self._prev_cube_pos = self._cube_pos()

        obs = self._get_obs()
        info = self._info_dict()
        return obs, info

    # ---------- шаг ----------
    def step(self, action: np.ndarray):
        action = np.clip(action, -1.0, 1.0).astype(np.float64)

        # 1) Обновить целевые углы (инкремент)
        target = self.data.ctrl.copy()
        target[:3] = np.clip(target[:3] + self.action_scale_angles * action[:3],
                             self.jnt_ranges[:3,0], self.jnt_ranges[:3,1])
        self.data.ctrl[:3] = target[:3]

        # 2) Обновить схват (скаляр открытия -> 2 слайд-ctrl)
        self._grip_opening = np.clip(self._grip_opening + self.grip_delta * action[3], 0.0, FINGER_TRAVEL)
        self._apply_grip_to_ctrl()

        # ДО шага
        prev_dist_eef_cube = self._eef_cube_dist()
        prev_cube = self._prev_cube_pos

        # несколько подшагов физики
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        # Обновить флаги стадий
        if self._cube_pos()[2] > self.z_lift:
            self._ever_lifted = True

        # Награды
        dense = 0.0
        # приближение ЭЭФ к кубу
        dense += self.shaping.alpha_reach * (prev_dist_eef_cube - self._eef_cube_dist())
        # приближение куба к цели (XY-компонента)
        dense += self.shaping.alpha_goal * (self._prev_cube_goal_xy_dist() - self._cube_goal_xy_dist())

        # бонусы за события
        if self._just_grasped():
            dense += self.shaping.grasp_bonus
        lift_bonus = self.shaping.lift_bonus if (prev_cube[2] <= self.z_lift and self._cube_pos()[2] > self.z_lift) else 0.0

        # мягкие штрафы
        time_pen = self.time_penalty
        effort = 0.0008 * float(np.square(action[:3]).sum()) + 0.0004 * float(action[3]**2)
        limit_pen = 0.001 * float(np.sum(self._hinge_penalty(self.data.ctrl[:3], self.jnt_ranges[:3], width=0.12)))
        posture_pen = self._posture_penalty(self.data.qpos[:3])

        # энергия
        tau_bias = np.linalg.norm(self.data.qfrc_bias[:3])
        tau_act  = np.linalg.norm(self.data.qfrc_actuator[:3])
        energy_pen = 0.0002 * tau_bias + 0.0005 * tau_act

        # пол (штраф + терминатор)
        touch_floor = self._floor_contact()
        floor_pen = self.floor_penalty if touch_floor else 0.0

        # "плохое" касание: не-пальцами трогаем куб (штраф по факту + за смещение и скорость)
        bad_touch, push_pen, cube_disp, cube_speed = self._cube_push_penalty(prev_cube, self._cube_pos())

        reward = dense + lift_bonus - (time_pen + effort + limit_pen + posture_pen + energy_pen + floor_pen + push_pen)

        # Условие успеха эпизода: поднял хотя бы раз, куб у цели (XY), схват открыт, нет контакта пальцами, куб у плоскости
        success = self._success_final()
        terminated = bool(touch_floor or success)
        truncated = self._step_count >= self.max_steps

        self._prev_cube_pos = self._cube_pos()
        obs = self._get_obs()
        info = self._info_dict()
        info.update(dict(
            dense=dense, lift_bonus=lift_bonus, posture=posture_pen, energy=energy_pen,
            bad_touch=bad_touch, cube_disp=cube_disp, cube_speed=cube_speed,
            is_success=success
        ))
        return obs, float(reward), terminated, truncated, info

    # ---------- утилиты динамики/геометрии ----------
    def _apply_grip_to_ctrl(self):
        # слайд-джойнты имеют оси противоположные -> одинаковое положительное ctrl сводит пальцы внутрь
        # ctrl[3]=left, ctrl[4]=right
        # Целевая "позиция" — полу-ширина раскрытия (0..FINGER_TRAVEL)
        self.data.ctrl[3] = self._grip_opening
        self.data.ctrl[4] = self._grip_opening

    def _eef_pos(self): 
        mujoco.mj_forward(self.model, self.data)
        return self.data.site_xpos[self.eef_site].copy()

    def _cube_pos(self): 
        return self.data.xpos[self.cube_body].copy()

    def _goal_pos(self):
        return self.data.xpos[self.goal_body].copy()  # z≈0

    def _eef_cube_dist(self) -> float:
        return float(np.linalg.norm(self._eef_pos() - self._cube_pos()))

    def _cube_goal_xy_dist(self) -> float:
        a = self._cube_pos(); b = self._goal_pos()
        return float(np.linalg.norm(a[:2] - b[:2]))

    def _prev_cube_goal_xy_dist(self) -> float:
        a = self._prev_cube_pos; b = self._goal_pos()
        return float(np.linalg.norm(a[:2] - b[:2]))

    def _floor_contact(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 == self.floor_gid and c.geom2 in self.geoms_arm_all) or \
               (c.geom2 == self.floor_gid and c.geom1 in self.geoms_arm_all):
                return True
        return False

    def _grasp_contacts(self) -> Tuple[bool,bool]:
        left, right = False, False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 == self.cube_gid and c.geom2 == self.geoms_fingers[0]) or \
               (c.geom2 == self.cube_gid and c.geom1 == self.geoms_fingers[0]):
                left = True
            if (c.geom1 == self.cube_gid and c.geom2 == self.geoms_fingers[1]) or \
               (c.geom2 == self.cube_gid and c.geom1 == self.geoms_fingers[1]):
                right = True
        return left, right

    def _just_grasped(self) -> bool:
        # оба пальца прикасаются в текущем шаге
        l, r = self._grasp_contacts()
        return l and r

    def _cube_push_penalty(self, prev_cube: np.ndarray, curr_cube: np.ndarray):
        bad_touch = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if ((c.geom1 == self.cube_gid and c.geom2 in self.geoms_non_finger) or
                (c.geom2 == self.cube_gid and c.geom1 in self.geoms_non_finger)):
                bad_touch = True
                break
        disp = float(np.linalg.norm(curr_cube - prev_cube))
        step_time = self.dt * self.substeps
        speed = disp / step_time if step_time > 0 else 0.0
        push_pen = 0.0
        if bad_touch:
            push_pen = self.push_pen_contact + self.push_pen_disp * disp + self.push_pen_vel * speed
        return bad_touch, push_pen, disp, speed

    def _hinge_penalty(self, q: np.ndarray, bounds: np.ndarray, width=0.12):
        lo, hi = bounds[:, 0], bounds[:, 1]
        pen = np.zeros_like(q)
        d_lo = lo + width - q
        pen += np.where(d_lo > 0, d_lo**2, 0)
        d_hi = q - (hi - width)
        pen += np.where(d_hi > 0, d_hi**2, 0)
        return pen

    def _posture_penalty(self, q):
        def hinge(x, lo, hi):
            under = np.clip(lo - x, 0, None)
            over  = np.clip(x - hi, 0, None)
            return under**2 + over**2
        pen = 0.0
        pen += self.comfy["j_pitch"]["coef"] * hinge(q[1], self.comfy["j_pitch"]["min"], self.comfy["j_pitch"]["max"])
        pen += self.comfy["j_elbow"]["coef"] * hinge(q[2], self.comfy["j_elbow"]["min"], self.comfy["j_elbow"]["max"])
        return pen

    def _success_final(self) -> bool:
        # условия финала: (1) был подъем; (2) близко к цели по XY; (3) схват раскрыт; (4) куб отпущен; (5) куб близко к плоскости
        lifted = self._ever_lifted
        near_xy = (self._cube_goal_xy_dist() < self.eps_goal_xy)
        open_ok = (self._grip_opening >= self.open_thresh)
        l, r = self._grasp_contacts()
        released = (not l) and (not r)
        near_plane = (self._cube_pos()[2] < 0.075)
        return bool(lifted and near_xy and open_ok and released and near_plane)

    def _get_obs(self) -> np.ndarray:
        q = self.data.qpos[:5].copy()         # [yaw, pitch, elbow, finger_l, finger_r]
        v = self.data.qvel[:5].copy()
        eef = self._eef_pos()
        cube = self._cube_pos()
        goal = np.array([*self._goal_pos()[:2], self.z_drop], dtype=np.float64)
        diff_eef_cube = cube - eef
        diff_xy_goal = cube[:2] - goal[:2]
        obs = np.concatenate([q, v, eef, cube, goal, diff_eef_cube, diff_xy_goal, [self._ever_lifted*1.0]]).astype(np.float32)
        return obs

    def _info_dict(self) -> Dict[str, Any]:
        d3 = float(np.linalg.norm(self._cube_pos() - np.array([*self._goal_pos()[:2], self.z_drop])))
        return {
            "is_success": d3 < self.eps_goal and self._ever_lifted,
            "lifted": self._ever_lifted,
            "goal": np.array([*self._goal_pos()[:2], self.z_drop], dtype=np.float32),
            "cube_pos": self._cube_pos().astype(np.float32),
            "eef_pos": self._eef_pos().astype(np.float32),
        }

# ====== GoalEnv для HER ======
class PickPlaceClawGoal(PickPlaceClaw):
    """GoalEnv-вариант: obs = {observation, achieved_goal (cube xyz), desired_goal (goal xyz)}.
       compute_reward использует и расстояние, и флаг lifted из info."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.observation_space = spaces.Dict({
            "observation":    spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32),
            "achieved_goal":  spaces.Box(-np.inf, np.inf, (3,), np.float32),
            "desired_goal":   spaces.Box(-np.inf, np.inf, (3,), np.float32),
        })

    def reset(self, **kw):
        obs, info = super().reset(**kw)
        return self._pack(obs), info

    def step(self, action):
        obs, r_env, term, trunc, info = super().step(action)
        return self._pack(obs), r_env, term, trunc, info

    def _pack(self, obs_vec: np.ndarray):
        ag = self._cube_pos().astype(np.float32)
        dg = np.array([*self._goal_pos()[:2], self.z_drop], dtype=np.float32)
        return {"observation": obs_vec, "achieved_goal": ag, "desired_goal": dg}

    def compute_reward(self, achieved, desired, info):
        # Sparse HER-вознаграждение: 0 если (дистанция < eps_goal) и (эпизод видел lift), иначе -1.
        d = np.linalg.norm(achieved - desired, axis=-1)
        lifted = info.get("lifted", False)
        # info["lifted"] может быть массивом при батче — приводим к np.ndarray
        if isinstance(lifted, (list, tuple)): lifted = np.array(lifted)
        return np.where((d < self.eps_goal) & (lifted), 0.0, -1.0).astype(np.float32)

# ====== обучение / демо / sanity ======
def train_ppo(total_steps=300_000):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    def make_env():
        return PickPlaceClaw(episode_len_sec=8.0, curriculum=True)

    env = DummyVecEnv([make_env])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=1024,
        batch_size=256,
        gae_lambda=0.95,
        gamma=0.99,
        learning_rate=3e-4,
        clip_range=0.2,
        vf_coef=0.5,
        ent_coef=0.0,
        use_sde=True, sde_sample_freq=4,
        policy_kwargs=dict(net_arch=[256,256]),
        device="auto",
    )
    model.learn(total_timesteps=total_steps)
    model.save("ppo_pick_place.zip")
    env.save("vecnorm.pkl")
    print("[train PPO] saved model and vec normalize stats")

def demo_ppo(episodes=3, deterministic=True):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    model = PPO.load("ppo_pick_place.zip")
    def make_env(): return PickPlaceClaw(episode_len_sec=8.0, curriculum=False)
    env = DummyVecEnv([make_env])
    env = VecNormalize.load("vecnorm.pkl", env); env.training=False; env.norm_reward=False
    base: PickPlaceClaw = env.venv.envs[0]

    with mujoco.viewer.launch_passive(base.model, base.data, show_left_ui=False, show_right_ui=False) as viewer:
        step_wall = SLOWDOWN * (base.dt * base.substeps)
        for ep in range(episodes):
            obs = env.reset()
            done = np.array([False])
            ep_rew = 0.0
            while viewer.is_running() and not done[0]:
                t0 = time.perf_counter()
                act, _ = model.predict(obs, deterministic=deterministic)
                obs, rew, done, info = env.step(act)
                ep_rew += float(rew[0])
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw: time.sleep(step_wall - dtw)
            print(f"[demo PPO] ep={ep+1} return={ep_rew:.2f}")

def train_her(total_steps=300_000):
    from stable_baselines3 import SAC
    from stable_baselines3 import HER
    env = PickPlaceClawGoal(episode_len_sec=8.0, curriculum=True)
    model = HER(
        policy="MlpPolicy",
        env=env,
        model_class=SAC,
        n_sampled_goal=4,
        goal_selection_strategy="future",
        online_sampling=True,
        max_episode_length=env.max_steps,
        policy_kwargs=dict(net_arch=[256,256]),
        buffer_size=300_000,
        batch_size=256,
        gamma=0.98,
        learning_rate=3e-4,
        verbose=1,
    )
    model.learn(total_timesteps=total_steps)
    model.save("her_sac_pick_place.zip")
    print("[train HER+SAC] saved model")

def demo_her(episodes=3, deterministic=True):
    from stable_baselines3 import HER
    model: HER = HER.load("her_sac_pick_place.zip")
    env = PickPlaceClawGoal(episode_len_sec=8.0, curriculum=False)

    with mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False) as viewer:
        step_wall = SLOWDOWN * (env.dt * env.substeps)
        for ep in range(episodes):
            obs, _ = env.reset()
            done = False
            while viewer.is_running() and not done:
                t0 = time.perf_counter()
                act, _ = model.predict(obs, deterministic=deterministic)
                obs, r, term, trunc, info = env.step(act)
                done = bool(term or trunc)
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw: time.sleep(step_wall - dtw)
        print("[demo HER] finished")

def sanity_test():
    """Быстрый ручной прогон: открыть/закрыть щипцы, подвигать суставы (замедленный показ)."""
    env = PickPlaceClaw()
    obs, _ = env.reset(seed=0)
    env.data.ctrl[:3] = env.data.qpos[:3]
    with mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False) as viewer:
        def go(n=250):
            step_wall = SLOWDOWN * env.dt
            for _ in range(n):
                t0 = time.perf_counter()
                mujoco.mj_step(env.model, env.data)
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw: time.sleep(step_wall - dtw)

        print("[sanity] open-close gripper...")
        env._grip_opening = FINGER_TRAVEL; env._apply_grip_to_ctrl(); go()
        env._grip_opening = 0.0;           env._apply_grip_to_ctrl(); go()
        env._grip_opening = GRIP_NEUTRAL;  env._apply_grip_to_ctrl(); go()

        print("[sanity] joints...")
        env.data.ctrl[0] += np.deg2rad(50); go()
        env.data.ctrl[1] -= np.deg2rad(30); go()
        env.data.ctrl[2] += np.deg2rad(60); go()
        env.data.ctrl[:3] = 0.0;            go()

# ====== CLI ======
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ppo","her"], default="her")
    p.add_argument("--train-steps", type=int, default=0)
    p.add_argument("--demo-episodes", type=int, default=0)
    p.add_argument("--sanity", action="store_true")
    args = p.parse_args()

    if args.sanity:
        sanity_test(); return

    if args.algo == "ppo":
        if args.train_steps > 0: train_ppo(args.train_steps)
        if args.demo_episodes > 0: demo_ppo(args.demo_episodes, deterministic=True)
    else:
        if args.train_steps > 0: train_her(args.train_steps)
        if args.demo_episodes > 0: demo_her(args.demo_episodes, deterministic=True)

if __name__ == "__main__":
    main()
