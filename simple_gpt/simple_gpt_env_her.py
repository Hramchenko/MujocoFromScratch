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
    return mujoco.mj_name2id(model, objtype, name)


class TouchCubeEnvHer(gym.Env):
    """HER-ready wrapper around your original dense-reward env.

    Key points:
      - Keeps your original dense reward in `step()` (progress + stage bonuses + action penalty)
      - Exposes GoalEnv-style dict observation for SB3 HerReplayBuffer
      - Adds current stage into both achieved_goal and desired_goal
      - Implements `compute_reward(next_achieved_goal, desired_goal, infos)`

    IMPORTANT (SB3 HER detail): virtual transition rewards are computed by calling
    `compute_reward(next_obs['achieved_goal'], new_desired_goal, infos)`.
    See SB3 HerReplayBuffer source (it uses next_achieved_goal, not current). 

    To preserve your *progress = prev_metric - metric* shaping under HER relabeling,
    we store previous achieved_goal in `info['prev_ag']` and require
    `copy_info_dict=True` in HerReplayBuffer kwargs.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    # stages
    REACH, GRASP, LIFT, MOVE, PLACE, RELEASE = range(6)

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
        assert self.model.nu == 4, f"Expected nu=4, got {self.model.nu}"
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        # SB3 usually uses [-1,1] actions
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # stage machine state (same as original)
        self.stage = self.REACH
        self.prev_metric = None
        self.steps = 0
        self.target_pos = np.zeros(3, dtype=np.float32)
        self.desired_stage = self.RELEASE  # stage component of desired_goal

        # thresholds (same as original)
        self.reach_tol = 0.05
        self.grip_close_tip_dist = 0.075
        self.lift_z = 0.10
        self.move_tol_xy = 0.06
        self.place_tol_xy = 0.05
        self.place_z_tol = 0.055
        self.stable_vel = 0.15

        # bonuses per stage completion (same as original)
        self.stage_bonus = {
            self.REACH: 1.0,
            self.GRASP: 3.0,
            self.LIFT: 3.0,
            self.MOVE: 2.0,
            self.PLACE: 5.0,
            self.RELEASE: 10.0,
        }

        # scales (same as original)
        self.progress_scale = 10.0
        self.action_penalty = 0.001

        # --- Observation spaces (HER-ready) ---
        obs_dim = self._state_obs().shape[0]
        ag_dim = self._achieved_goal().shape[0]

        self.observation_space = spaces.Dict(
            {
                "observation": spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32),
                "achieved_goal": spaces.Box(low=-np.inf, high=np.inf, shape=(ag_dim,), dtype=np.float32),
                # desired_goal: target (xyz) + desired stage
                "desired_goal": spaces.Box(
                    low=np.array([-np.inf, -np.inf, -np.inf, 0.0], dtype=np.float32),
                    high=np.array([np.inf, np.inf, np.inf, float(self.RELEASE)], dtype=np.float32),
                    dtype=np.float32,
                ),
            }
        )

        # render (optional)
        self._viewer = None

        mujoco.mj_forward(self.model, self.data)

    # ----------------- helpers -----------------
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

    # ----------------- obs/goals -----------------
    def _state_obs(self) -> np.ndarray:
        """State-only observation (no target, no stage onehot).

        This is important for HER: desired_goal will be relabeled in replay,
        so we must avoid having an 'old' target embedded inside observation.
        """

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

    def _achieved_goal(self) -> np.ndarray:
        """Achieved goal includes current stage (as requested) + state features needed for dense HER reward."""
        cube = self._cube_pos().astype(np.float32)
        eef = self._eef_pos().astype(np.float32)
        tip_dist = np.float32(self._grip_aperture())
        v_norm = np.float32(np.linalg.norm(self._cube_linvel()))

        contact_l = np.float32(
            self._has_contact_with_cube(self.fing_l_tip_geom_id) or self._has_contact_with_cube(self.fing_l_leg_geom_id)
        )
        contact_r = np.float32(
            self._has_contact_with_cube(self.fing_r_tip_geom_id) or self._has_contact_with_cube(self.fing_r_leg_geom_id)
        )

        stage = np.float32(self.stage)

        # [cube(3), eef(3), tip_dist(1), cube_v_norm(1), contact_l(1), contact_r(1), stage(1)] => 11
        return np.array(
            [cube[0], cube[1], cube[2], eef[0], eef[1], eef[2], tip_dist, v_norm, contact_l, contact_r, stage],
            dtype=np.float32,
        )

    def _desired_goal(self) -> np.ndarray:
        # final target + desired stage (always RELEASE for the task)
        return np.array([self.target_pos[0], self.target_pos[1], self.target_pos[2], np.float32(self.desired_stage)], dtype=np.float32)

    def _obs_dict(self) -> dict:
        return {
            "observation": self._state_obs(),
            "achieved_goal": self._achieved_goal(),
            "desired_goal": self._desired_goal(),
        }

    # ----------------- original stage logic (unchanged) -----------------
    def _metric_for_stage(self) -> float:
        cube = self._cube_pos()
        eef = self._eef_pos()
        tip_dist = self._grip_aperture()

        if self.stage == self.REACH:
            return float(np.linalg.norm(eef - cube))

        if self.stage == self.GRASP:
            return float(0.7 * np.linalg.norm(eef - cube) + 0.3 * tip_dist)

        if self.stage == self.LIFT:
            return float(max(0.0, self.lift_z - cube[2]))

        if self.stage == self.MOVE:
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            dz = max(0.0, self.lift_z - cube[2])
            return float(dxy + 0.5 * dz)

        if self.stage == self.PLACE:
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            dz = abs(cube[2] - self.place_z_tol)
            return float(dxy + 0.5 * dz)

        if self.stage == self.RELEASE:
            aperture = tip_dist
            v = np.linalg.norm(self._cube_linvel())
            return float(max(0.0, (0.10 - aperture)) + 0.5 * v)

        return 0.0

    def _check_stage_done(self) -> bool:
        cube = self._cube_pos()
        eef = self._eef_pos()
        tip_dist = self._grip_aperture()

        contact_l = self._has_contact_with_cube(self.fing_l_tip_geom_id) or self._has_contact_with_cube(self.fing_l_leg_geom_id)
        contact_r = self._has_contact_with_cube(self.fing_r_tip_geom_id) or self._has_contact_with_cube(self.fing_r_leg_geom_id)

        if self.stage == self.REACH:
            return np.linalg.norm(eef - cube) < self.reach_tol

        if self.stage == self.GRASP:
            return (contact_l and contact_r and tip_dist < self.grip_close_tip_dist)

        if self.stage == self.LIFT:
            return cube[2] > self.lift_z

        if self.stage == self.MOVE:
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            return (dxy < self.move_tol_xy) and (cube[2] > self.lift_z * 0.8)

        if self.stage == self.PLACE:
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            v = np.linalg.norm(self._cube_linvel())
            return (dxy < self.place_tol_xy) and (abs(cube[2] - self.place_z_tol) < 0.03) and (v < self.stable_vel)

        if self.stage == self.RELEASE:
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            v = np.linalg.norm(self._cube_linvel())
            no_contact = not (contact_l or contact_r)
            opened = tip_dist > (self.grip_close_tip_dist + 0.02)
            return (dxy < self.place_tol_xy) and no_contact and opened and (v < self.stable_vel)

        return False

    # ----------------- goal-conditioned dense reward for HER virtual samples -----------------
    @staticmethod
    def _unpack_ag(ag: np.ndarray):
        """ag: [..., 11] -> dict of tensors"""
        cube = ag[..., 0:3]
        eef = ag[..., 3:6]
        tip_dist = ag[..., 6]
        v_norm = ag[..., 7]
        contact_l = ag[..., 8]
        contact_r = ag[..., 9]
        stage = ag[..., 10]
        return cube, eef, tip_dist, v_norm, contact_l, contact_r, stage

    def _metric_for_goal_stage(self, ag_row: np.ndarray, dg_row: np.ndarray) -> float:
        """Metric equivalent to _metric_for_stage but parameterized by desired goal (stage+target).

        dg_row: [tx, ty, tz, stage_id]
        ag_row: achieved_goal row (len=11)
        """
        tx, ty, tz, gstage_f = float(dg_row[0]), float(dg_row[1]), float(dg_row[2]), float(dg_row[3])
        gstage = int(np.clip(np.rint(gstage_f), self.REACH, self.RELEASE))

        cube, eef, tip_dist, v_norm, _, _, _ = self._unpack_ag(ag_row)
        cube = np.asarray(cube, dtype=np.float32)
        eef = np.asarray(eef, dtype=np.float32)
        tip_dist = float(tip_dist)
        v_norm = float(v_norm)

        if gstage == self.REACH:
            return float(np.linalg.norm(eef - cube))
        if gstage == self.GRASP:
            return float(0.7 * np.linalg.norm(eef - cube) + 0.3 * tip_dist)
        if gstage == self.LIFT:
            return float(max(0.0, self.lift_z - cube[2]))
        if gstage == self.MOVE:
            dxy = float(np.linalg.norm(cube[:2] - np.array([tx, ty], dtype=np.float32)))
            dz = float(max(0.0, self.lift_z - cube[2]))
            return float(dxy + 0.5 * dz)
        if gstage == self.PLACE:
            dxy = float(np.linalg.norm(cube[:2] - np.array([tx, ty], dtype=np.float32)))
            dz = float(abs(cube[2] - self.place_z_tol))
            return float(dxy + 0.5 * dz)
        if gstage == self.RELEASE:
            return float(max(0.0, (0.10 - tip_dist)) + 0.5 * v_norm)
        return 0.0

    def _done_for_goal_stage(self, ag_row: np.ndarray, dg_row: np.ndarray) -> bool:
        tx, ty, tz, gstage_f = float(dg_row[0]), float(dg_row[1]), float(dg_row[2]), float(dg_row[3])
        gstage = int(np.clip(np.rint(gstage_f), self.REACH, self.RELEASE))

        cube, eef, tip_dist, v_norm, contact_l, contact_r, _ = self._unpack_ag(ag_row)
        cube = np.asarray(cube, dtype=np.float32)
        eef = np.asarray(eef, dtype=np.float32)
        tip_dist = float(tip_dist)
        v_norm = float(v_norm)
        contact_l = bool(contact_l > 0.5)
        contact_r = bool(contact_r > 0.5)

        if gstage == self.REACH:
            return float(np.linalg.norm(eef - cube)) < self.reach_tol
        if gstage == self.GRASP:
            return (contact_l and contact_r and tip_dist < self.grip_close_tip_dist)
        if gstage == self.LIFT:
            return float(cube[2]) > self.lift_z
        if gstage == self.MOVE:
            dxy = float(np.linalg.norm(cube[:2] - np.array([tx, ty], dtype=np.float32)))
            return (dxy < self.move_tol_xy) and (float(cube[2]) > self.lift_z * 0.8)
        if gstage == self.PLACE:
            dxy = float(np.linalg.norm(cube[:2] - np.array([tx, ty], dtype=np.float32)))
            return (dxy < self.place_tol_xy) and (abs(float(cube[2]) - self.place_z_tol) < 0.03) and (v_norm < self.stable_vel)
        if gstage == self.RELEASE:
            dxy = float(np.linalg.norm(cube[:2] - np.array([tx, ty], dtype=np.float32)))
            no_contact = not (contact_l or contact_r)
            opened = tip_dist > (self.grip_close_tip_dist + 0.02)
            return (dxy < self.place_tol_xy) and no_contact and opened and (v_norm < self.stable_vel)
        return False

    def compute_reward(self, achieved_goal, desired_goal, info):
        """Dense reward for HER virtual samples.

        SB3 HER calls this with:
          achieved_goal = next_obs['achieved_goal']
          desired_goal  = relabeled goal
          info          = list of infos if copy_info_dict=True else empty dicts

        We emulate your original shaping as close as possible:
          progress = (metric(prev_state, goal) - metric(next_state, goal)) * progress_scale
          + stage_bonus(goal_stage) when goal_stage becomes done (prev not done, next done)

        Note: action penalty cannot be reconstructed here (HER does not pass actions).
        """
        ag = np.asarray(achieved_goal, dtype=np.float32)
        dg = np.asarray(desired_goal, dtype=np.float32)

        single = ag.ndim == 1
        if single:
            ag = ag[None, :]
            dg = dg[None, :]
            infos = [info] if isinstance(info, dict) else (info or [{}])
        else:
            infos = info if isinstance(info, (list, tuple, np.ndarray)) else [{} for _ in range(len(ag))]

        rewards = np.zeros((len(ag),), dtype=np.float32)

        for i in range(len(ag)):
            dg_i = dg[i]
            ag_next = ag[i]

            # previous achieved_goal for delta shaping
            prev_ag = None
            if i < len(infos) and isinstance(infos[i], dict):
                prev_ag = infos[i].get("prev_ag", None)
            if prev_ag is None:
                # fallback: no delta possible -> just negative metric
                metric_next = self._metric_for_goal_stage(ag_next, dg_i)
                rewards[i] = np.float32(-metric_next)
                continue

            prev_ag = np.asarray(prev_ag, dtype=np.float32)
            metric_prev = self._metric_for_goal_stage(prev_ag, dg_i)
            metric_next = self._metric_for_goal_stage(ag_next, dg_i)

            progress = (metric_prev - metric_next) * self.progress_scale

            # bonus when the goal stage becomes satisfied
            done_prev = self._done_for_goal_stage(prev_ag, dg_i)
            done_next = self._done_for_goal_stage(ag_next, dg_i)

            # stage id stored in desired_goal
            gstage = int(np.clip(np.rint(float(dg_i[3])), self.REACH, self.RELEASE))
            bonus = self.stage_bonus.get(gstage, 0.0) if (done_next and not done_prev) else 0.0

            rewards[i] = np.float32(progress + bonus)

        return rewards[0] if single else rewards

    # ----------------- gym api -----------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.steps = 0
        self.stage = self.REACH
        self.prev_metric = None

        mujoco.mj_resetData(self.model, self.data)

        def set_joint(j_id, val):
            adr = self.model.jnt_qposadr[j_id]
            self.data.qpos[adr] = val

        set_joint(self.j_yaw, self.rng.uniform(-0.2, 0.2))
        set_joint(self.j_pitch, self.rng.uniform(-0.2, 0.2))
        set_joint(self.j_elbow, self.rng.uniform(-0.2, 0.2))
        set_joint(self.j_finger_l, 0.35)

        # cube random start
        cube_adr = self.model.jnt_qposadr[self.j_cube_free]
        x = self.rng.uniform(0.32, 0.48)
        y = self.rng.uniform(-0.10, 0.10)
        z = 0.05
        self.data.qpos[cube_adr : cube_adr + 3] = np.array([x, y, z], dtype=np.float64)
        self.data.qpos[cube_adr + 3 : cube_adr + 7] = np.array([1, 0, 0, 0], dtype=np.float64)
        cube_dof = self.model.jnt_dofadr[self.j_cube_free]
        self.data.qvel[cube_dof : cube_dof + 6] = 0.0

        # target
        tx = self.rng.uniform(0.28, 0.55)
        ty = self.rng.uniform(-0.18, 0.18)
        tz = self.place_z_tol
        self.target_pos = np.array([tx, ty, tz], dtype=np.float32)
        self.desired_stage = self.RELEASE

        mujoco.mj_forward(self.model, self.data)

        self.prev_metric = self._metric_for_stage()

        obs = self._obs_dict()
        info = {"stage": self.stage, "is_success": False, "target": self.target_pos.copy()}
        return obs, info

    def step(self, action):
        self.steps += 1

        # store prev achieved_goal for HER virtual reward delta
        prev_ag = self._achieved_goal().copy()

        ctrl = self._scale_action(np.asarray(action, dtype=np.float32))
        self.data.ctrl[:] = ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        # --- original dense reward (unchanged) ---
        metric = self._metric_for_stage()
        if self.prev_metric is None:
            self.prev_metric = metric
        progress = (self.prev_metric - metric) * self.progress_scale
        self.prev_metric = metric

        reward = float(progress)
        reward -= float(self.action_penalty * np.sum(np.square(action)))

        stage_advanced = False
        if self._check_stage_done():
            reward += float(self.stage_bonus[self.stage])
            if self.stage < self.RELEASE:
                self.stage += 1
                stage_advanced = True
                self.prev_metric = self._metric_for_stage()

        success = (self.stage == self.RELEASE) and self._check_stage_done()
        terminated = bool(success)
        truncated = bool(self.steps >= self.max_steps)

        obs = self._obs_dict()
        info = {
            "stage": self.stage,
            "stage_advanced": stage_advanced,
            "is_success": success,
            "target": self.target_pos.copy(),
            # for HER virtual rewards:
            "prev_ag": prev_ag,
        }
        self.last_step_info = info
        self.last_reward_params = {}

        self.last_reward_components = {
            "total": reward, "stage": self.stage,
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

    def get_debug_snapshot(self):
        from mujoco_debugging.trajectory_logger import make_snapshot
        from copy import deepcopy
        snap = make_snapshot(self.model, self.data)
        for k in self.last_reward_components:
            snap[f"reward_component/{k}"] = float(self.last_reward_components[k])        
        reward_function_params = deepcopy(self.last_reward_params)
        return snap, reward_function_params, deepcopy(self.last_step_info)     