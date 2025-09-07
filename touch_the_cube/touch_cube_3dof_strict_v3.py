# touch_cube_3dof_equal_links.py
# -------------------------------
# 3-осевой манипулятор: база = 2 DoF (yaw+pitch), локоть = pitch.
# ДВА РАВНЫХ ЗВЕНА (L и L) => рука «сгибается пополам».
# Цель — дотронуться энд-эффектором до куба. Есть штрафы за
# пол/плохие контакты, постурный приор, энергопенальти, куррикулум.
# Демо замедлено в 3 раза для наглядности (passive viewer + sync).

import math
import time
import argparse
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer

# ====== замедление показа ======
SLOWDOWN = 3.0  # показывать в 3 раза медленнее сим-времени

# ====== длина звеньев (равные) ======
L = 0.28  # м, одинаково для плеча и предплечья

# ===================== MJCF =====================
MJCF = f"""
<mujoco model="arm_3dof_touch_cube">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4"/>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"/>
    <material name="mat_floor" texture="grid" texrepeat="6 6" reflectance="0.2"/>
    <material name="mat_link" rgba="0.1 0.6 0.9 1"/>
    <material name="mat_eef"  rgba="0.9 0.4 0.1 1"/>
    <material name="mat_cube" rgba="0.2 0.8 0.3 1"/>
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

        <!-- Энд-эффектор в конце второго звена -->
        <body name="eef" pos="{L} 0 0">
          <geom name="eef_geom" type="sphere" size="0.03" material="mat_eef" contype="1" conaffinity="1"/>
          <site name="eef_site" pos="0 0 0" size="0.005" rgba="1 1 1 0"/>
        </body>
      </body>
    </body>

    <!-- Свободный куб -->
    <body name="cube" pos="0.4 0 0.05">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.03 0.03 0.03" material="mat_cube" mass="0.1"
            friction="1 0.005 0.0001" condim="3"/>
    </body>
  </worldbody>

  <actuator>
    <!-- Позиционные сервоактуаторы: ctrl = целевой угол (рад) -->
    <position name="a_yaw"   joint="j_yaw"   kp="220"/>
    <position name="a_pitch" joint="j_pitch" kp="220"/>
    <position name="a_elbow" joint="j_elbow" kp="220"/>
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
        # геомы руки (КРОМЕ энд-эффектора) — теперь только link1 и link2
        self.arm_non_eef_gids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, n)
                                 for n in ["link1", "link2"]]

        # действие = приращение к текущей целевой позе (рад)
        self.action_scale = np.array([0.15, 0.15, 0.15], dtype=np.float64)
        self.joint_names  = ["j_yaw", "j_pitch", "j_elbow"]
        self.jnt_ids      = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        self.jnt_ranges   = np.vstack([self.model.jnt_range[jid] for jid in self.jnt_ids])
        assert float(self.jnt_ranges[0, 1]) > 3.0, "joint ranges too small: check angle units"

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        high              = np.inf * np.ones(15, dtype=np.float32)  # q(3), v(3), eef(3), cube(3), diff(3)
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
        self.data.ctrl[:]   = start_q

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
            target[:3] + self.action_scale * action,
            self.jnt_ranges[:, 0],
            self.jnt_ranges[:, 1]
        )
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
        limit_pen   = 0.001 * float(np.sum(self._hinge_penalty(target, self.jnt_ranges, width=0.15)))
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
        pen += self.comfy["j_pitch"]["coef"] * hinge(q[1],
              self.comfy["j_pitch"]["min"], self.comfy["j_pitch"]["max"])
        pen += self.comfy["j_elbow"]["coef"] * hinge(q[2],
              self.comfy["j_elbow"]["min"], self.comfy["j_elbow"]["max"])
        return pen

    def _floor_contact(self) -> bool:
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if (g1 == self.floor_gid and (g2 in self.arm_non_eef_gids or g2 == self.eef_gid)) or \
               (g2 == self.floor_gid and (g1 in self.arm_non_eef_gids or g1 == self.eef_gid)):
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

    def _eef_pos(self) -> np.ndarray:
        mujoco.mj_forward(self.model, self.data)
        return self.data.site_xpos[self.eef_site].copy()

    def _cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_body].copy()

    def _distance(self) -> float:
        return float(np.linalg.norm(self._eef_pos() - self._cube_pos()))

    def _get_obs(self) -> np.ndarray:
        q = self.data.qpos[:3].copy()   # [yaw, base pitch, elbow]
        v = self.data.qvel[:3].copy()
        eef  = self._eef_pos()
        cube = self._cube_pos()
        diff = cube - eef
        obs  = np.concatenate([q, v, eef, cube, diff]).astype(np.float32)
        return obs

# ===================== HER GoalEnv (опция) =====================
class ReachGoalEnv(TouchCube3DOF):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.observation_space = spaces.Dict({
            "observation":    self.observation_space,
            "achieved_goal":  spaces.Box(-np.inf, np.inf, (3,), np.float32),
            "desired_goal":   spaces.Box(-np.inf, np.inf, (3,), np.float32),
        })

    def _ag(self): return self._eef_pos().astype(np.float32)
    def _dg(self): return self._cube_pos().astype(np.float32)

    def compute_reward(self, achieved, desired, info: Dict[str, Any]):
        d = np.linalg.norm(achieved - desired, axis=-1)
        return (d < self.success_thresh).astype(np.float32) * 0.0 - (d >= self.success_thresh).astype(np.float32)

    def reset(self, **kw):
        obs, info = super().reset(**kw)
        return {"observation": obs, "achieved_goal": self._ag(), "desired_goal": self._dg()}, info

    def step(self, a):
        obs, _r_dense, term, trunc, info = super().step(a)
        d = np.linalg.norm(self._ag() - self._dg())
        r_sparse = 0.0 if d < self.success_thresh else -1.0
        return {"observation": obs, "achieved_goal": self._ag(), "desired_goal": self._dg()}, r_sparse, term, trunc, info

# ===================== TRAIN / DEMO / SANITY =====================
def train_ppo(total_steps=300_000):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    def make_env():
        return TouchCube3DOF(episode_len_sec=6.0, curriculum=True)

    train_env = DummyVecEnv([make_env])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    policy_kwargs = dict(log_std_init=0.0, ortho_init=False, net_arch=[256, 256])
    model = PPO(
        "MlpPolicy", train_env, verbose=1,
        n_steps=1024, batch_size=256,
        gae_lambda=0.95, gamma=0.99,
        learning_rate=3e-4, clip_range=0.2,
        ent_coef=0.0, vf_coef=0.5,
        use_sde=True, sde_sample_freq=4,
        policy_kwargs=policy_kwargs, device="auto",
    )
    model.learn(total_timesteps=total_steps)
    model.save("ppo_touch_cube.zip")
    train_env.save("vecnormalize.pkl")
    print("[train PPO] saved model and vec normalize stats")

def demo_ppo(episodes=3, deterministic=True):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    model = PPO.load("ppo_touch_cube.zip")
    def make_env():
        return TouchCube3DOF(episode_len_sec=6.0, curriculum=False)

    eval_env = DummyVecEnv([make_env])
    eval_env = VecNormalize.load("vecnormalize.pkl", eval_env)
    eval_env.training = False
    eval_env.norm_reward = False

    base_env: TouchCube3DOF = eval_env.venv.envs[0]

    with mujoco.viewer.launch_passive(base_env.model, base_env.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        step_wall = SLOWDOWN * (base_env.dt * base_env.substeps)
        for ep in range(episodes):
            obs = eval_env.reset()
            done = np.array([False])
            ep_rew = 0.0
            while viewer.is_running() and not done[0]:
                t0 = time.perf_counter()
                act, _ = model.predict(obs, deterministic=deterministic)
                act = np.asarray(act).reshape(1, -1)
                obs, rew, done, info = eval_env.step(act)
                ep_rew += float(rew[0])
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw:
                    time.sleep(step_wall - dtw)
            print(f"[demo PPO] episode {ep+1} return = {ep_rew:.2f}")

def train_her(total_steps=300_000):
    from stable_baselines3 import SAC
    from stable_baselines3 import HerReplayBuffer

    env = ReachGoalEnv(episode_len_sec=6.0, curriculum=True)
    model = SAC(
        policy="MultiInputPolicy",      # Dict-obs для GoalEnv
        env=env,
        # ВКЛЮЧАЕМ HER:
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(
            n_sampled_goal=4,                   # сколько виртуальных целей на переход
            goal_selection_strategy="future",   # или: "final"/"episode"
            # copy_info_dict=True  # опционально, если нужно info в compute_reward
        ),
        buffer_size=300_000,
        batch_size=256,
        gamma=0.98,
        learning_rate=3e-4,
        verbose=1,
    )
    model.learn(total_timesteps=total_steps)
    model.save("her_sac_touch_cube.zip")
    print("[train HER+SAC] saved model")

def demo_her(episodes=3, deterministic=True):
    from stable_baselines3 import SAC, HerReplayBuffer

    env = ReachGoalEnv(episode_len_sec=6.0, curriculum=False)
    model = SAC.load("her_sac_touch_cube.zip", env=env)

    with mujoco.viewer.launch_passive(env.model, env.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        step_wall = SLOWDOWN * (env.dt * env.substeps)
        for ep in range(episodes):
            obs, _ = env.reset()
            ep_rew = 0.0
            done = False
            while viewer.is_running() and not done:
                t0 = time.perf_counter()
                act, _ = model.predict(obs, deterministic=deterministic)
                obs, r, term, trunc, info = env.step(act)
                done = bool(term or trunc)
                ep_rew += float(r)
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw:
                    time.sleep(step_wall - dtw)
            print(f"[demo HER] episode {ep+1} return = {ep_rew:.2f}")

def sanity_test():
    """Проверка: 2 DoF на базе + локоть, радианы, равные звенья; замедленный показ."""
    env = TouchCube3DOF()
    print("[sanity] joint ranges (rad):", env.jnt_ranges)
    assert float(env.jnt_ranges[0, 1]) > 3.0
    obs, _ = env.reset(seed=0)
    env.data.ctrl[:] = env.data.qpos[:3]

    with mujoco.viewer.launch_passive(env.model, env.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        def go(steps=300):
            step_wall = SLOWDOWN * env.dt
            for _ in range(steps):
                t0 = time.perf_counter()
                mujoco.mj_step(env.model, env.data)
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw:
                    time.sleep(step_wall - dtw)

        print("[sanity] start qpos:", env.data.qpos[:3].copy())
        env.data.ctrl[0] += np.deg2rad(60);  go()  # yaw +60°
        env.data.ctrl[1] -= np.deg2rad(45);  go()  # base pitch -45°
        env.data.ctrl[2] += np.deg2rad(90);  go()  # elbow +90° (складываем пополам)
        env.data.ctrl[:] = 0.0;              go()
        print("[sanity] final qpos:", env.data.qpos[:3].copy())

# ===================== CLI =====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["ppo", "her"], default="her", help="Какой алгоритм использовать")
    parser.add_argument("--train-steps", type=int, default=0, help="Сколько шагов обучения")
    parser.add_argument("--demo-episodes", type=int, default=0, help="Сколько эпизодов показать")
    parser.add_argument("--sanity", action="store_true", help="Запустить sanity-тест")
    args = parser.parse_args()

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
