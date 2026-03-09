import numpy as np

# SB3 v2 uses gymnasium, but many setups still have classic gym installed.
try:  # pragma: no cover
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    import gym
    from gym import spaces

import mujoco


def _name2id(model, objtype, name: str) -> int:
    idx = mujoco.mj_name2id(model, objtype, name)
    if idx < 0:
        raise ValueError(f"MuJoCo name not found: type={objtype}, name={name}")
    return idx


class TouchCubeEnv(gym.Env):
    """
    Correct HER GoalEnv-style env:

      observation = {
        "observation": <state-only>,
        "achieved_goal": <goal-space>,
        "desired_goal": <goal-space>
      }

    IMPORTANT HER principle (SB3):
      - HerReplayBuffer relabels desired_goal by copying achieved_goal from a future timestep.
        Therefore achieved_goal and desired_goal MUST have the same shape and semantics.

    Goal vector here (both achieved_goal and desired_goal):
      [goal_x, goal_y, goal_z, stage_id]

    - achieved_goal = current cube position + current inferred stage_id (intrinsic, does NOT depend on desired_goal)
    - desired_goal  = target cube position + desired stage (default: RELEASE)

    Reward used for training (HER-friendly):
      sparse: 0 if goal achieved else -1

    You can still log your old dense reward separately if needed,
    but it should NOT be used as the training reward with HER.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    REACH, GRASP, LIFT, MOVE, PLACE, RELEASE = range(6)
    NO_STAGE = -1

    def __init__(
        self,
        xml_path: str,
        frame_skip: int = 10,
        max_steps: int = 300,
        seed: int | None = None,
        render_mode: str | None = None,
        desired_stage: int = RELEASE,
        reward_type: str = "sparse",  # "sparse" recommended for HER
    ):
        super().__init__()
        self.xml_path = xml_path
        self.frame_skip = int(frame_skip)
        self.max_steps = int(max_steps)
        self.render_mode = render_mode
        self.desired_stage = int(desired_stage)
        self.reward_type = str(reward_type)

        self.rng = np.random.default_rng(seed)

        # --- Load model ---
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)

        # IDs we need (from your xml)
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

        # ctrl ranges from actuators in xml (4 actuators)
        if self.model.nu != 4:
            raise ValueError(f"Expected nu=4, got {self.model.nu}")
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        # SB3 commonly uses [-1, 1] actions
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # thresholds (reused from your env)
        self.reach_tol = 0.05
        self.grip_close_tip_dist = 0.075
        self.lift_z = 0.10
        self.move_min_xy = 0.005  # intrinsic MOVE detection
        self.move_tol_xy = 0.06
        self.place_tol_xy = 0.05
        self.place_z = 0.055
        self.stable_vel = 0.15

        # episode state
        self.steps = 0
        self.target_pos = np.zeros(3, dtype=np.float32)
        self.cube_start_xy = np.zeros(2, dtype=np.float32)

        # observation spaces
        obs_dim = self._state_obs().shape[0]
        goal_dim = 4
        self.observation_space = spaces.Dict(
            {
                "observation": spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32),
                "achieved_goal": spaces.Box(low=-np.inf, high=np.inf, shape=(goal_dim,), dtype=np.float32),
                "desired_goal": spaces.Box(low=-np.inf, high=np.inf, shape=(goal_dim,), dtype=np.float32),
            }
        )

        self._viewer = None
        mujoco.mj_forward(self.model, self.data)

    # ----------------- low-level helpers -----------------
    def _joint_qpos(self, j_id: int) -> float:
        adr = self.model.jnt_qposadr[j_id]
        return float(self.data.qpos[adr])

    def _joint_qvel(self, j_id: int) -> float:
        adr = self.model.jnt_dofadr[j_id]
        return float(self.data.qvel[adr])

    def _cube_free_qpos(self) -> np.ndarray:
        adr = self.model.jnt_qposadr[self.j_cube_free]
        return self.data.qpos[adr : adr + 7].copy()

    def _cube_free_qvel(self) -> np.ndarray:
        adr = self.model.jnt_dofadr[self.j_cube_free]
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
        v = self._cube_free_qvel()
        return v[3:6].copy()

    def _has_contact_with_cube(self, geom_id: int) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (g1 == geom_id and g2 == self.cube_geom_id) or (g2 == geom_id and g1 == self.cube_geom_id):
                return True
        return False

    def _grip_aperture(self) -> float:
        l, r = self._tip_pos()
        return float(np.linalg.norm(l - r))

    def _scale_action(self, a: np.ndarray) -> np.ndarray:
        a = np.clip(a, -1.0, 1.0)
        mid = 0.5 * (self.ctrl_low + self.ctrl_high)
        half = 0.5 * (self.ctrl_high - self.ctrl_low)
        return (mid + half * a).astype(np.float32)

    # ----------------- observation/goal -----------------
    def _state_obs(self) -> np.ndarray:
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

        cube_qpos = self._cube_free_qpos().astype(np.float32)
        cube_qvel = self._cube_free_qvel().astype(np.float32)

        eef = self._eef_pos().astype(np.float32)
        tip_l, tip_r = self._tip_pos()
        tip_l = tip_l.astype(np.float32)
        tip_r = tip_r.astype(np.float32)
        aperture = np.array([self._grip_aperture()], dtype=np.float32)

        return np.concatenate([qpos, qvel, aperture, cube_qpos, cube_qvel, eef, tip_l, tip_r], axis=0)

    def _infer_stage(self) -> int:
        cube = self._cube_pos()
        eef = self._eef_pos()
        tip_dist = self._grip_aperture()

        contact_l = self._has_contact_with_cube(self.fing_l_tip_geom_id) or self._has_contact_with_cube(
            self.fing_l_leg_geom_id
        )
        contact_r = self._has_contact_with_cube(self.fing_r_tip_geom_id) or self._has_contact_with_cube(
            self.fing_r_leg_geom_id
        )
        any_contact = contact_l or contact_r

        v = float(np.linalg.norm(self._cube_linvel()))

        reach = float(np.linalg.norm(eef - cube)) < self.reach_tol
        grasp = contact_l and contact_r and (tip_dist < self.grip_close_tip_dist)
        lift = grasp and (cube[2] > self.lift_z)

        moved = lift and (float(np.linalg.norm(cube[:2] - self.cube_start_xy)) > self.move_min_xy)

        place = (abs(float(cube[2] - self.place_z)) < 0.03) and (v < self.stable_vel)
        opened = tip_dist > (self.grip_close_tip_dist + 0.02)
        release = place and (not any_contact) and opened

        if release:
            return self.RELEASE
        if place:
            return self.PLACE
        if moved:
            return self.MOVE
        if lift:
            return self.LIFT
        if grasp:
            return self.GRASP
        if reach:
            return self.REACH
        return self.NO_STAGE

    def _achieved_goal(self) -> np.ndarray:
        cube = self._cube_pos().astype(np.float32)
        stage = np.float32(self._infer_stage())
        return np.array([cube[0], cube[1], cube[2], stage], dtype=np.float32)

    def _desired_goal(self) -> np.ndarray:
        return np.array(
            [self.target_pos[0], self.target_pos[1], self.target_pos[2], np.float32(self.desired_stage)],
            dtype=np.float32,
        )

    def _obs_dict(self) -> dict:
        return {
            "observation": self._state_obs(),
            "achieved_goal": self._achieved_goal(),
            "desired_goal": self._desired_goal(),
        }

    # ----------------- HER API -----------------
    def compute_reward(self, achieved_goal, desired_goal, info):
        ag = np.asarray(achieved_goal, dtype=np.float32)
        dg = np.asarray(desired_goal, dtype=np.float32)

        single = ag.ndim == 1
        if single:
            ag = ag[None, :]
            dg = dg[None, :]

        a_pos = ag[:, :3]
        d_pos = dg[:, :3]
        a_stage = np.rint(ag[:, 3]).astype(np.int32)
        d_stage = np.rint(dg[:, 3]).astype(np.int32)

        a_stage = np.clip(a_stage, self.NO_STAGE, self.RELEASE)
        d_stage = np.clip(d_stage, self.NO_STAGE, self.RELEASE)

        base = a_stage >= d_stage

        dxy = np.linalg.norm(a_pos[:, :2] - d_pos[:, :2], axis=1)
        dz = np.abs(a_pos[:, 2] - d_pos[:, 2])

        success = np.zeros(len(a_stage), dtype=bool)

        mask_move = d_stage == self.MOVE
        mask_place = d_stage == self.PLACE
        mask_release = d_stage == self.RELEASE

        success[~(mask_move | mask_place | mask_release)] = base[~(mask_move | mask_place | mask_release)]

        if np.any(mask_move):
            success[mask_move] = base[mask_move] & (dxy[mask_move] < self.move_tol_xy)

        if np.any(mask_place):
            success[mask_place] = base[mask_place] & (dxy[mask_place] < self.place_tol_xy) & (dz[mask_place] < 0.03)

        if np.any(mask_release):
            success[mask_release] = base[mask_release] & (dxy[mask_release] < self.place_tol_xy) & (dz[mask_release] < 0.03)

        rew = np.where(success, 0.0, -1.0).astype(np.float32)
        return rew[0] if single else rew

    # ----------------- gym api -----------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.steps = 0
        mujoco.mj_resetData(self.model, self.data)

        def set_joint(j_id, val):
            adr = self.model.jnt_qposadr[j_id]
            self.data.qpos[adr] = val

        set_joint(self.j_yaw, self.rng.uniform(-0.2, 0.2))
        set_joint(self.j_pitch, self.rng.uniform(-0.2, 0.2))
        set_joint(self.j_elbow, self.rng.uniform(-0.2, 0.2))
        set_joint(self.j_finger_l, 0.35)

        cube_adr = self.model.jnt_qposadr[self.j_cube_free]
        x = self.rng.uniform(0.32, 0.48)
        y = self.rng.uniform(-0.10, 0.10)
        z = 0.05
        self.data.qpos[cube_adr : cube_adr + 3] = np.array([x, y, z], dtype=np.float64)
        self.data.qpos[cube_adr + 3 : cube_adr + 7] = np.array([1, 0, 0, 0], dtype=np.float64)
        cube_dof = self.model.jnt_dofadr[self.j_cube_free]
        self.data.qvel[cube_dof : cube_dof + 6] = 0.0

        self.cube_start_xy = np.array([x, y], dtype=np.float32)

        tx = self.rng.uniform(0.28, 0.55)
        ty = self.rng.uniform(-0.18, 0.18)
        tz = self.place_z
        self.target_pos = np.array([tx, ty, tz], dtype=np.float32)

        mujoco.mj_forward(self.model, self.data)

        obs = self._obs_dict()
        info = {
            "stage": int(np.rint(obs["achieved_goal"][3])),
            "is_success": False,
            "target": self.target_pos.copy(),
        }
        return obs, info

    def step(self, action):
        self.steps += 1

        ctrl = self._scale_action(np.asarray(action, dtype=np.float32))
        self.data.ctrl[:] = ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        obs = self._obs_dict()

        reward = float(self.compute_reward(obs["achieved_goal"], obs["desired_goal"], info=None))
        success = (reward == 0.0)

        terminated = bool(success)
        truncated = bool(self.steps >= self.max_steps)

        info = {
            "stage": int(np.rint(obs["achieved_goal"][3])),
            "is_success": bool(success),
            "target": self.target_pos.copy(),
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            try:
                import mujoco.viewer

                if self._viewer is None:
                    self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
                self._viewer.sync()
            except Exception:
                pass

    def close(self):
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
