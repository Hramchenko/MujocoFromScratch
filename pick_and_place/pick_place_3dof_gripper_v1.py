# touch_the_cube/pick_place_3dof_gripper_v1.py
# ------------------------------------------------
# 3DoF рука + U-схват (две створки на hinge, симметрия через equality/joint).
# Устойчивость: умеренные kp, повышенный joint.damping, небольшой armature,
# старт ctrl = текущему qpos, мягкие контакты/solver, clampctrl.
#
# При позиционных актуаторах MuJoCo реализует PD: tau = kp*(q_des - q) - kv*qdot.
# Рецепты стабилизации: добавить damping/armature, уменьшить шаг/жесткости, проверить старт позы. :contentReference[oaicite:3]{index=3}

import math, time
from dataclasses import dataclass
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer

SLOWDOWN = 3.0

def quat_from_eulerXYZ(roll, pitch, yaw):
    cr, sr = math.cos(roll/2), math.sin(roll/2)
    cp, sp = math.cos(pitch/2), math.sin(pitch/2)
    cy, sy = math.cos(yaw/2), math.sin(yaw/2)
    return np.array([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
    ], dtype=np.float64)

def set_freejoint_pose(model, data, joint_name: str, pos: np.ndarray, quat_wxyz: np.ndarray):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    assert jid != -1, f"no joint {joint_name}"
    adr = model.jnt_qposadr[jid]
    assert model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE
    data.qpos[adr:adr+3] = pos
    data.qpos[adr+3:adr+7] = quat_wxyz

MJCF = """
<mujoco model="arm_3dof_pick_place">
  <compiler angle="radian"/>

  <!-- устойчивые опции интегратора/солвера/контакта -->
  <option timestep="0.0012" gravity="0 0 -9.81" integrator="Euler" solver="Newton"
          iterations="100" ls_iterations="50"
          o_solref="0.06 1" o_solimp="0.9 0.95 0.001 0.5 2">
    <flag clampctrl="enable" multiccd="enable"/>
  </option>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"/>
    <material name="mat_floor" texture="grid" texrepeat="6 6" reflectance="0.2"/>
    <material name="mat_link" rgba="0.1 0.6 0.9 1"/>
    <material name="mat_eef"  rgba="0.9 0.4 0.1 1"/>
    <material name="mat_cube" rgba="0.2 0.8 0.3 1"/>
    <material name="mat_goal" rgba="0.9 0.1 0.9 1"/>
    <material name="mat_fing" rgba="0.95 0.95 0.2 1"/>
  </asset>

  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1" material="mat_floor" pos="0 0 0"/>

    <body name="base" pos="0 0 0.05">
      <joint name="j_yaw"   type="hinge" axis="0 0 1" range="-3.1416 3.1416" damping="10" armature="0.04"/>
      <joint name="j_pitch" type="hinge" axis="0 1 0" range="-2.2 2.2"   damping="10" armature="0.04"/>
      <geom name="link1" type="capsule" fromto="0 0 0 0.28 0 0" size="0.03" material="mat_link"/>

      <body name="elbow" pos="0.28 0 0">
        <joint name="j_elbow" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="8" armature="0.03"/>
        <geom name="link2" type="capsule" fromto="0 0 0 0.28 0 0" size="0.028" material="mat_link"/>

        <!-- Энд-эффектор + U-схват -->
        <body name="eef" pos="0.28 0 0">
          <!-- «ладонь» и референсный сайт -->
          <geom name="eef_ball" type="sphere" size="0.022" material="mat_eef" contype="1" conaffinity="1"/>
          <geom name="palm"    type="box"    size="0.040 0.015 0.012" pos="0.055 0 -0.010" material="mat_fing"
                contype="1" conaffinity="1"/>
          <site name="eef_site" pos="0 0 0" size="0.006" rgba="1 1 1 0.12"/>

          <!-- Левая створка "U": шарнир вокруг +Z -->
          <body name="finger_left" pos="0.050  0.040 0">
            <joint name="j_finger_l" type="hinge" axis="0 0 1"
                   range="-0.45 0.45" damping="3.0" armature="0.002" frictionloss="0.02"/>
            <geom name="fing_l_leg" type="box" size="0.010 0.016 0.012" pos="0.030 0 0" material="mat_fing"
                  margin="0.0015" friction="1.2 0.005 0.0001" condim="3" contype="1" conaffinity="1"/>
            <geom name="fing_l_tip" type="box" size="0.035 0.008 0.010" pos="0.090 0.018 0" material="mat_fing"
                  margin="0.0015" friction="1.4 0.005 0.0002" condim="3" conaffinity="1"/>
            <site name="fing_l_tip_site" pos="0.115 0.018 0" size="0.006" rgba="1 0.2 0.2 0.9"/>
          </body>

          <!-- Правая створка "U": зеркально -->
          <body name="finger_right" pos="0.050 -0.040 0">
            <joint name="j_finger_r" type="hinge" axis="0 0 1"
                   range="-0.45 0.45" damping="3.0" armature="0.002" frictionloss="0.02"/>
            <geom name="fing_r_leg" type="box" size="0.010 0.016 0.012" pos="0.030 0 0" material="mat_fing"
                  margin="0.0015" friction="1.2 0.005 0.0001" condim="3" contype="1" conaffinity="1"/>
            <geom name="fing_r_tip" type="box" size="0.035 0.008 0.010" pos="0.090 -0.018 0" material="mat_fing"
                  margin="0.0015" friction="1.4 0.005 0.0002" condim="3" conaffinity="1"/>
            <site name="fing_r_tip_site" pos="0.115 -0.018 0" size="0.006" rgba="1 0.2 0.2 0.9"/>
          </body>
        </body>
      </body>
    </body>

    <!-- Объект -->
    <body name="cube" pos="0.40 0 0.05">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.03 0.03 0.03" material="mat_cube" mass="0.08"
            friction="1.0 0.005 0.0001" condim="3" priority="1"/>
      <site name="cube_site" pos="0 0 0" size="0.010" rgba="0.2 0.9 0.2 0.9"/>
    </body>

    <!-- Цель -->
    <body name="goal" pos="0.25 0.25 0.05">
      <freejoint name="goal_free"/>
      <site name="goal_site" pos="0 0 0" size="0.012" rgba="0.9 0.1 0.9 1"/>
      <geom name="goal_marker" type="sphere" size="0.01" material="mat_goal" contype="0" conaffinity="0"/>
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

  <!-- Симметрия створок: q_r = - q_l (относительно qpos0) -->
  <equality>
    <joint joint1="j_finger_l" joint2="j_finger_r" polycoef="0 -1 0 0 0"/>
  </equality>

  <!-- Позиционные серво-актуаторы; демпфирование задаём через joint.damping -->
  <actuator>
    <position name="a_yaw"   joint="j_yaw"   kp="220" ctrllimited="true" ctrlrange="-3.1416 3.1416"/>
    <position name="a_pitch" joint="j_pitch" kp="220" ctrllimited="true" ctrlrange="-2.2 2.2"/>
    <position name="a_elbow" joint="j_elbow" kp="220" ctrllimited="true" ctrlrange="-2.4 2.4"/>
    <!-- один привод двигает обе створки из-за equality/joint -->
    <position name="a_grip"  joint="j_finger_l" kp="120" ctrllimited="true" ctrlrange="-0.45 0.45"/>
  </actuator>
</mujoco>

"""

@dataclass
class ShapingCfg:
    w_reach: float = 4.0
    w_lift:  float = 1.0
    w_place: float = 1.6
    elbow_margin: float = 0.06
    dist_cap: float = 0.10
    lift_h: float = 0.12
    place_cap: float = 0.15

class PickPlace3DOF_Gripper(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}
    def __init__(self, episode_len_sec: float = 8.0,
                 shaping: ShapingCfg = ShapingCfg(),
                 curriculum: bool = True):
        super().__init__()
        self.shaping = shaping
        self.curriculum = curriculum

        self.model = mujoco.MjModel.from_xml_string(MJCF)
        self.data  = mujoco.MjData(self.model)

        # --- имена и адреса ---
        self.joint_names = ["j_yaw","j_pitch","j_elbow","j_finger_l","j_finger_r"]
        self.jnt_ids     = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        self.qadr        = {n: int(self.model.jnt_qposadr[j]) for n, j in zip(self.joint_names, self.jnt_ids)}
        self.jnt_ranges  = np.vstack([self.model.jnt_range[j] for j in self.jnt_ids[:3]]).astype(np.float64)

        self.act_names = ["a_yaw","a_pitch","a_elbow","a_grip"]
        self.act_ids   = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in self.act_names]
        self.grip_act_id = self.act_ids[-1]
        self.grip_ctrlrange = self.model.actuator_ctrlrange[self.grip_act_id].copy()

        self.eef_site   = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "eef_site")
        self.goal_site  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_site")
        self.cube_body  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.cube_gid   = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
        self.fing_gids  = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
                           for n in ["fing_l_leg","fing_l_tip","fing_r_leg","fing_r_tip"]]

        # --- действие/наблюдение ---
        self.action_scale = np.array([0.15, 0.15, 0.15, 0.02], dtype=np.float64)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        high = np.inf * np.ones(25, dtype=np.float32)  # q(5)+v(5)+eef(3)+cube(3)+goal(3)+diffs(6)=25
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

        self.dt = self.model.opt.timestep
        self.substeps = 12
        self.max_steps = int(episode_len_sec / (self.dt * self.substeps))

        self.success_thresh = 0.05
        self.success_hold = 8
        self.time_penalty = 0.002

        self._rng = np.random.default_rng()
        self._step_count = 0
        self._succ_streak = 0

    # --- быстрые геттеры поз ---
    def _eef_pos(self):  return self.data.site_xpos[self.eef_site].copy()
    def _cube_pos(self): return self.data.xpos[self.cube_body].copy()
    def _goal_pos(self): return self.data.site_xpos[self.goal_site].copy()

    def _distance_reach(self) -> float: return float(np.linalg.norm(self._cube_pos() - self._eef_pos()))
    def _distance_place(self) -> float: return float(np.linalg.norm(self._goal_pos() - self._cube_pos()))

    def _is_grasping(self) -> bool:
        left_t, right_t = False, False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1==self.cube_gid and c.geom2 in self.fing_gids) or (c.geom2==self.cube_gid and c.geom1 in self.fing_gids):
                g = c.geom1 if c.geom1 in self.fing_gids else c.geom2
                nm = self.model.names[self.model.name_geomadr[g]:]
                if b"_l_" in nm or b"l_" in nm: left_t = True
                if b"_r_" in nm or b"r_" in nm: right_t = True
        # при U-схвате щель ~2*|q_l|; считаем «схватил», если есть контакты с обеих сторон
        return left_t and right_t

    def seed(self, seed=None): self._rng = np.random.default_rng(seed)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None: self.seed(seed)
        mujoco.mj_resetData(self.model, self.data)

        # стартовая поза: умеренно открытые створки, рука не на пределе
        q0 = {
            "j_yaw": 0.0,
            "j_pitch": float(self._rng.uniform(-0.3, 0.3)),
            "j_elbow": float(self._rng.uniform(-0.2, 0.2)),
            "j_finger_l": -0.10,
            "j_finger_r":  0.10,   # антисимметрия; equality/joint «стянет» как нужно :contentReference[oaicite:4]{index=4}
        }
        for n, val in q0.items():
            self.data.qpos[self.qadr[n]] = val

        # ВАЖНО: позиционные актуаторы — ставим ctrl равным текущим qpos (нет ударов на шаге 0) :contentReference[oaicite:5]{index=5}
        self.data.ctrl[:] = 0.0
        self.data.ctrl[0] = q0["j_yaw"]
        self.data.ctrl[1] = q0["j_pitch"]
        self.data.ctrl[2] = q0["j_elbow"]
        self.data.ctrl[3] = q0["j_finger_l"]

        # спаун куба
        yaw = self._rng.uniform(-math.pi, math.pi)
        r   = self._rng.uniform(0.30, 0.55)
        x, y = r*math.cos(yaw), r*math.sin(yaw)
        set_freejoint_pose(self.model, self.data, "cube_free", np.array([x, y, 0.06]), np.array([1,0,0,0], dtype=np.float64))

        # спаун цели
        yaw_g = self._rng.uniform(-math.pi, math.pi)
        r_g   = self._rng.uniform(0.25, 0.55)
        gx, gy = r_g*math.cos(yaw_g), r_g*math.sin(yaw_g)
        set_freejoint_pose(self.model, self.data, "goal_free", np.array([gx, gy, 0.06]), np.array([1,0,0,0], dtype=np.float64))

        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        self._succ_streak = 0
        return self._get_obs(), {"distance": self._distance_reach(), "place_dist": self._distance_place()}

    def step(self, action):
        a = np.clip(action, -1.0, 1.0).astype(np.float64)
        target = self.data.ctrl.copy()
        inc = self.action_scale * a

        # суставы руки
        for i, jname in enumerate(["j_yaw","j_pitch","j_elbow"]):
            lo, hi = self.jnt_ranges[i]
            target[i] = np.clip(target[i] + inc[i], lo, hi)

        # привод схвата (угол левой створки)
        g_lo, g_hi = self.grip_ctrlrange
        target[3] = np.clip(target[3] + inc[3], g_lo, g_hi)
        self.data.ctrl[:] = target

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        self._step_count += 1

        obs = self._get_obs()
        d_reach = self._distance_reach()
        d_place = self._distance_place()
        cube_z  = float(self._cube_pos()[2])
        grasp   = self._is_grasping()

        cap_r = self.shaping.dist_cap
        cap_p = self.shaping.place_cap
        reach_term = min(d_reach, cap_r)
        lift_term  = max(0.0, self.shaping.lift_h - cube_z)
        place_term = min(d_place, cap_p)

        dense = -( self.shaping.w_reach*reach_term + self.shaping.w_lift*lift_term + self.shaping.w_place*place_term )
        bonus_lift  = 1.0 if cube_z > self.shaping.lift_h*0.9 else 0.0
        bonus_place = 10.0 if d_place < self.success_thresh else 0.0
        effort = 0.001 * float(np.square(a).sum())
        reward = dense + bonus_lift + bonus_place - effort - self.time_penalty

        if d_place < self.success_thresh: self._succ_streak += 1
        else: self._succ_streak = 0
        success = self._succ_streak >= self.success_hold

        terminated = bool(success)
        truncated  = self._step_count >= self.max_steps
        info = {"distance": d_reach, "place_dist": d_place, "grasp": grasp}
        return obs, float(reward), terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        q = np.array([self.data.qpos[self.qadr[n]] for n in self.joint_names], dtype=np.float64)
        v = np.array([self.data.qvel[self.qadr[n]] for n in self.joint_names], dtype=np.float64)
        eef  = self._eef_pos(); cube = self._cube_pos(); goal = self._goal_pos()
        diff_reach = (cube - eef); diff_place = (goal - cube)
        return np.concatenate([q, v, eef, cube, goal, diff_reach, diff_place]).astype(np.float32)

def demo(episodes=1, slowdown=SLOWDOWN):
    env = PickPlace3DOF_Gripper()
    with mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False) as viewer:
        step_wall = slowdown * (env.dt * env.substeps)
        for _ in range(episodes):
            obs, _ = env.reset(); done = False
            while viewer.is_running() and not done:
                t0 = time.perf_counter()
                obs, r, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
                done = bool(term or trunc)
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw: time.sleep(step_wall - dtw)

if __name__ == "__main__":
    demo(episodes=1)
