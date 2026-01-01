# touch_cube_env.py
# Soft-gating multi-stage dense reward for MuJoCo arm_3dof_touch_cube (your model.xml)
#
# Requirements:
#   pip install "mujoco>=2.3" "gymnasium>=0.29"
#
# Usage:
#   from touch_cube_env import TouchCubeSoftEnv
#   env = TouchCubeSoftEnv("model.xml")

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

import mujoco


def _name2id(model: mujoco.MjModel, objtype: mujoco.mjtObj, name: str) -> int:
    _id = mujoco.mj_name2id(model, objtype, name)
    if _id < 0:
        raise ValueError(f"Name not found in model: {name} (type={objtype})")
    return _id


class TouchCubeSoftEnv(gym.Env):
    """
    MuJoCo env for XML: arm_3dof_touch_cube

    Actions:
      - 4D in [-1, 1]: [yaw, pitch, elbow, grip]
      - scaled to actuator ctrlrange (position actuators in XML)

    Observations (flat vector):
      - arm qpos (yaw, pitch, elbow, finger_l)        4
      - arm qvel (yaw, pitch, elbow, finger_l)        4
      - gripper aperture (distance between tips)      1
      - cube freejoint qpos (x,y,z,qw,qx,qy,qz)       7
      - cube freejoint qvel (wx,wy,wz,vx,vy,vz)       6
      - eef site pos                                  3
      - left tip site pos                             3
      - right tip site pos                            3
      - target pos                                    3
      -----------------------------------------------
        total = 37

    Reward:
      Soft-gating multi-stage dense reward (no discrete stages):
        reach -> grasp -> lift -> move -> place -> release
      Each sub-task produces "progress" = metric(t-1) - metric(t).
      Later tasks are weighted by smooth "readiness" probabilities p_i in [0,1].

    Termination:
      terminated = success if p_release > success_threshold
      truncated = max_steps

    Notes:
      - This env is intentionally "training-friendly": dense progress, mild action penalty.
      - If it still struggles, tune temperatures (s_*), scales, and grasp definition.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        xml_path: str,
        frame_skip: int = 10,
        max_steps: int = 300,
        seed: int | None = None,
        render_mode: str | None = None,
    ):
        super().__init__()

        self.xml_path = xml_path
        self.frame_skip = int(frame_skip)
        self.max_steps = int(max_steps)
        self.render_mode = render_mode

        self.rng = np.random.default_rng(seed)

        # --- Load MuJoCo model ---
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)

        # --- IDs from your XML ---
        self.eef_site_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "eef_site")
        self.tip_l_site_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "fing_l_tip_site")
        self.tip_r_site_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "fing_r_tip_site")

        self.cube_body_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.cube_geom_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")

        self.fing_l_tip_geom_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fing_l_tip")
        self.fing_r_tip_geom_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fing_r_tip")
        self.fing_l_leg_geom_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fing_l_leg")
        self.fing_r_leg_geom_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "fing_r_leg")

        # joints
        self.j_yaw = _name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_yaw")
        self.j_pitch = _name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_pitch")
        self.j_elbow = _name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_elbow")
        self.j_finger_l = _name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "j_finger_l")
        self.j_cube_free = _name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")

        # Actuators: in your XML there are 4 position actuators
        if self.model.nu != 4:
            raise ValueError(f"Expected nu=4 actuators, got {self.model.nu}")

        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        # Internal state
        self.steps = 0
        self.target_pos = np.zeros(3, dtype=np.float32)
        self.prev_submetrics: dict[str, float] | None = None

        # SB3-friendly action space
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # Observation space
        obs_dim = self._obs().shape[0]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        # --- Task params / thresholds (you will tune these) ---
        self.reach_tol = 0.05
        self.grip_close_tip_dist = 0.075  # smaller => "more closed"
        self.lift_z = 0.10
        self.move_tol_xy = 0.06
        self.place_tol_xy = 0.05
        self.place_z_tol = 0.055
        self.stable_vel = 0.15

        # Reward coefficients
        self.progress_scale = 10.0
        self.action_penalty = 0.001
        self.success_bonus = 10.0
        self.success_threshold = 0.95

        # Optional viewer
        self._viewer = None

        mujoco.mj_forward(self.model, self.data)

    # ----------------- low-level helpers -----------------
    def _joint_qpos(self, j_id: int) -> float:
        adr = int(self.model.jnt_qposadr[j_id])
        return float(self.data.qpos[adr])

    def _joint_qvel(self, j_id: int) -> float:
        adr = int(self.model.jnt_dofadr[j_id])
        return float(self.data.qvel[adr])

    def _cube_free_qpos(self) -> np.ndarray:
        adr = int(self.model.jnt_qposadr[self.j_cube_free])
        return self.data.qpos[adr : adr + 7].copy()

    def _cube_free_qvel(self) -> np.ndarray:
        adr = int(self.model.jnt_dofadr[self.j_cube_free])
        return self.data.qvel[adr : adr + 6].copy()

    def _eef_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.eef_site_id].copy()

    def _tip_pos(self) -> tuple[np.ndarray, np.ndarray]:
        l = self.data.site_xpos[self.tip_l_site_id].copy()
        r = self.data.site_xpos[self.tip_r_site_id].copy()
        return l, r

    def _cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_body_id].copy()

    def _cube_linvel(self) -> np.ndarray:
        # freejoint qvel: [wx, wy, wz, vx, vy, vz]
        v = self._cube_free_qvel()
        return v[3:6].copy()

    def _has_contact_with_cube(self, geom_id: int) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == geom_id and g2 == self.cube_geom_id) or (g2 == geom_id and g1 == self.cube_geom_id):
                return True
        return False

    def _grip_aperture(self) -> float:
        l, r = self._tip_pos()
        return float(np.linalg.norm(l - r))

    def _obs(self) -> np.ndarray:
        qpos = np.array(
            [
                self._joint_qpos(self.j_yaw),
                self._joint_qpos(self.j_pitch),
                self._joint_qpos(self.j_elbow),
                self._joint_qpos(self.j_finger_l),
            ],
            dtype=np.float32,
        )
        qvel = np.array(
            [
                self._joint_qvel(self.j_yaw),
                self._joint_qvel(self.j_pitch),
                self._joint_qvel(self.j_elbow),
                self._joint_qvel(self.j_finger_l),
            ],
            dtype=np.float32,
        )
        aperture = np.array([self._grip_aperture()], dtype=np.float32)

        cube_qpos = self._cube_free_qpos().astype(np.float32)  # 7
        cube_qvel = self._cube_free_qvel().astype(np.float32)  # 6

        eef = self._eef_pos().astype(np.float32)
        tip_l, tip_r = self._tip_pos()
        tip_l = tip_l.astype(np.float32)
        tip_r = tip_r.astype(np.float32)

        obs = np.concatenate(
            [
                qpos,
                qvel,
                aperture,
                cube_qpos,
                cube_qvel,
                eef,
                tip_l,
                tip_r,
                self.target_pos.astype(np.float32),
            ],
            axis=0,
        )
        return obs

    def _scale_action(self, a: np.ndarray) -> np.ndarray:
        a = np.clip(a, -1.0, 1.0)
        mid = 0.5 * (self.ctrl_low + self.ctrl_high)
        half = 0.5 * (self.ctrl_high - self.ctrl_low)
        return (mid + half * a).astype(np.float32)

    # ----------------- soft-gating reward -----------------
    @staticmethod
    def _sigmoid(x: float) -> float:
        # safe sigmoid
        x = float(np.clip(x, -60.0, 60.0))
        return float(1.0 / (1.0 + np.exp(-x)))

    def _submetrics(self) -> dict[str, float]:
        """
        Compute continuous metrics (smaller=better) + signals needed for gating.
        """
        cube = self._cube_pos()
        eef = self._eef_pos()
        tip_dist = self._grip_aperture()
        dxy = float(np.linalg.norm(cube[:2] - self.target_pos[:2]))
        v = float(np.linalg.norm(self._cube_linvel()))
        z = float(cube[2])

        # contacts (discrete but helpful as a hint)
        contact_l = self._has_contact_with_cube(self.fing_l_tip_geom_id) or self._has_contact_with_cube(self.fing_l_leg_geom_id)
        contact_r = self._has_contact_with_cube(self.fing_r_tip_geom_id) or self._has_contact_with_cube(self.fing_r_leg_geom_id)
        contact_score = 0.5 * float(contact_l) + 0.5 * float(contact_r)  # 0 / 0.5 / 1
        no_contact = float(not (contact_l or contact_r))

        dist = float(np.linalg.norm(eef - cube))
        lift_err = float(max(0.0, self.lift_z - z))
        place_z_err = float(abs(z - self.place_z_tol))

        # Metrics per "stage" (used only for progress)
        m_reach = dist
        m_grasp = float(0.7 * dist + 0.3 * tip_dist)
        m_lift = lift_err
        m_move = float(dxy + 0.5 * lift_err)
        m_place = float(dxy + 0.5 * place_z_err + 0.25 * v)

        open_thresh = self.grip_close_tip_dist + 0.03
        # release wants: opened, no contact, stable
        m_release = float(max(0.0, open_thresh - tip_dist) + (1.0 - no_contact) * 0.5 + 0.25 * v)

        return {
            "dist": dist,
            "tip_dist": float(tip_dist),
            "dxy": dxy,
            "z": z,
            "v": v,
            "contact_score": float(contact_score),
            "no_contact": float(no_contact),
            "m_reach": float(m_reach),
            "m_grasp": float(m_grasp),
            "m_lift": float(m_lift),
            "m_move": float(m_move),
            "m_place": float(m_place),
            "m_release": float(m_release),
        }

    def _soft_weights(self, S: dict[str, float]) -> dict[str, float]:
        """
        Smooth "readiness" probabilities in [0,1].
        Later readiness depends on earlier readiness (soft hierarchy).
        """
        # Temperatures (smaller => sharper gating)
        s_reach = 0.02
        s_grip = 0.01
        s_lift = 0.02
        s_move = 0.03
        s_place = 0.03
        s_z = 0.02
        s_v = 0.05
        s_open = 0.02

        dist = S["dist"]
        tip_dist = S["tip_dist"]
        dxy = S["dxy"]
        z = S["z"]
        v = S["v"]
        contact = S["contact_score"]
        no_contact = S["no_contact"]

        # reach: close eef to cube
        p_reach = self._sigmoid((self.reach_tol - dist) / s_reach)

        # grasp: close + (optional) contact hint
        p_close = self._sigmoid((self.grip_close_tip_dist - tip_dist) / s_grip)
        p_grasp = p_reach * p_close * (0.5 + 0.5 * contact)

        # lift: cube above lift_z
        p_lift = p_grasp * self._sigmoid((z - self.lift_z) / s_lift)

        # move: cube xy close to target
        p_move = p_lift * self._sigmoid((self.move_tol_xy - dxy) / s_move)

        # place: xy close + z close + low velocity
        p_place = (
            p_move
            * self._sigmoid((self.place_tol_xy - dxy) / s_place)
            * self._sigmoid((0.03 - abs(z - self.place_z_tol)) / s_z)
            * self._sigmoid((self.stable_vel - v) / s_v)
        )

        # release: opened + no contact + stable
        open_thresh = self.grip_close_tip_dist + 0.03
        p_open = self._sigmoid((tip_dist - open_thresh) / s_open)
        p_release = p_place * p_open * self._sigmoid((self.stable_vel - v) / s_v) * no_contact

        return {
            "p_reach": float(p_reach),
            "p_grasp": float(p_grasp),
            "p_lift": float(p_lift),
            "p_move": float(p_move),
            "p_place": float(p_place),
            "p_release": float(p_release),
        }

    # ----------------- gym api -----------------
    def reset(self, *, seed: int | None = None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.steps = 0
        mujoco.mj_resetData(self.model, self.data)

        # Randomize arm joints (small)
        def set_joint(j_id: int, val: float):
            adr = int(self.model.jnt_qposadr[j_id])
            self.data.qpos[adr] = val

        set_joint(self.j_yaw, float(self.rng.uniform(-0.2, 0.2)))
        set_joint(self.j_pitch, float(self.rng.uniform(-0.2, 0.2)))
        set_joint(self.j_elbow, float(self.rng.uniform(-0.2, 0.2)))
        set_joint(self.j_finger_l, 0.35)  # start a bit open

        # Randomize cube pose (freejoint)
        cube_adr = int(self.model.jnt_qposadr[self.j_cube_free])
        x = float(self.rng.uniform(0.32, 0.48))
        y = float(self.rng.uniform(-0.10, 0.10))
        z = 0.05
        self.data.qpos[cube_adr : cube_adr + 3] = np.array([x, y, z], dtype=np.float64)
        self.data.qpos[cube_adr + 3 : cube_adr + 7] = np.array([1, 0, 0, 0], dtype=np.float64)  # identity quat

        cube_dof = int(self.model.jnt_dofadr[self.j_cube_free])
        self.data.qvel[cube_dof : cube_dof + 6] = 0.0

        # Randomize target (on "table")
        tx = float(self.rng.uniform(0.28, 0.55))
        ty = float(self.rng.uniform(-0.18, 0.18))
        tz = float(self.place_z_tol)
        self.target_pos = np.array([tx, ty, tz], dtype=np.float32)

        mujoco.mj_forward(self.model, self.data)

        S = self._submetrics()
        self.prev_submetrics = S

        obs = self._obs()
        info = {"is_success": False, "target": self.target_pos.copy()}
        return obs, info

    def step(self, action):
        self.steps += 1

        a = np.asarray(action, dtype=np.float32)
        ctrl = self._scale_action(a)
        self.data.ctrl[:] = ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        # Compute soft reward
        S = self._submetrics()
        W = self._soft_weights(S)

        if self.prev_submetrics is None:
            self.prev_submetrics = S

        def prog(key: str) -> float:
            # positive if metric improved (decreased)
            return float(self.prev_submetrics[key] - S[key])

        r = 0.0
        # Always present reach progress
        r += self.progress_scale * prog("m_reach")

        # Later progress is softly gated by readiness of earlier subtasks
        r += self.progress_scale * W["p_reach"] * prog("m_grasp")
        r += self.progress_scale * W["p_grasp"] * prog("m_lift")
        r += self.progress_scale * W["p_lift"] * prog("m_move")
        r += self.progress_scale * W["p_move"] * prog("m_place")
        r += self.progress_scale * W["p_place"] * prog("m_release")

        # Small action penalty
        r -= float(self.action_penalty * np.sum(np.square(a)))

        success = bool(W["p_release"] > self.success_threshold)
        if success:
            r += float(self.success_bonus)

        self.prev_submetrics = S

        terminated = success
        truncated = bool(self.steps >= self.max_steps)

        obs = self._obs()
        info = {
            "is_success": success,
            "target": self.target_pos.copy(),
            "W": W,  # loggable: readiness of each subtask
            "submetrics": {k: float(S[k]) for k in ("m_reach", "m_grasp", "m_lift", "m_move", "m_place", "m_release")},
        }
        return obs, float(r), terminated, truncated, info

    # ----------------- rendering -----------------
    def render(self):
        if self.render_mode != "human":
            return None
        try:
            import mujoco.viewer
            if self._viewer is None:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
        except Exception:
            # In headless setups this may fail; training does not require rendering.
            return None

    def close(self):
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
