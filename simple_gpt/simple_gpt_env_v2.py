from __future__ import annotations

import numpy as np
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    import gym
    from gym import spaces

import mujoco


def _name2id(model, objtype, name: str) -> int:
    return mujoco.mj_name2id(model, objtype, name)


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Distance from point p to segment a-b, plus the segment coordinate t in [0,1]."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(p - a)), 0.0
    t = float(np.dot(p - a, ab) / denom)
    t = float(np.clip(t, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj)), t


class TouchCubeEnvV2(gym.Env):
    """MuJoCo env для XML: arm_3dof_touch_cube

    Изменения относительно базовой версии:
    1) Delta-control: action управляет приращением к internal ctrl_target (ограничены max_ctrl_delta).
       Это сильно уменьшает "флик"-политики, которые бьют куб вместо захвата.
    2) Hold-to-advance: стадия считается пройденной только если условие выполняется N шагов подряд.
       Это убирает ложные переходы стадии "на один кадр".
    3) Чуть более строгий GRASP: куб должен быть между пальцами (по расстоянию до отрезка tipL-tipR).
    4) В MOVE/PLACE метрика включает небольшой термин за скорость куба (поощряет аккуратную переноску/укладку).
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
        # control
        use_delta_control: bool = True,
        max_ctrl_delta: np.ndarray | None = None,
        # hold-to-advance (steps per stage)
        hold_steps: tuple[int, int, int, int, int, int] = (1, 6, 6, 3, 8, 8),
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

        # IDs we need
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
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy().astype(np.float32)
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy().astype(np.float32)

        # action space
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # delta-control
        self.use_delta_control = bool(use_delta_control)
        if max_ctrl_delta is None:
            # per env step (after frame_skip), in radians
            self.max_ctrl_delta = np.array([0.12, 0.12, 0.12, 0.08], dtype=np.float32)
        else:
            self.max_ctrl_delta = np.asarray(max_ctrl_delta, dtype=np.float32)
            assert self.max_ctrl_delta.shape == (4,)
        self.ctrl_target = np.zeros(4, dtype=np.float32)

        # stage machine
        self.stage = self.REACH
        self.stage_hold = 0
        self.hold_steps = np.array(hold_steps, dtype=np.int32)
        assert self.hold_steps.shape == (6,)

        self.prev_metric: float | None = None
        self.steps = 0
        self.target_pos = np.zeros(3, dtype=np.float32)

        # thresholds
        self.reach_tol = 0.05
        self.grip_close_tip_dist = 0.075
        self.lift_z = 0.10
        self.move_tol_xy = 0.06
        self.place_tol_xy = 0.05
        self.place_z_tol = 0.055
        self.stable_vel = 0.15

        # grasp geometry heuristics
        self.grasp_mid_tol = 0.045   # distance from cube center to segment(tipL-tipR)
        self.grasp_t_min = 0.20      # cube should project inside the segment, not beyond tip
        self.grasp_t_max = 0.80
        self.grasp_palm_dist = 0.12  # eef-cube proximity to avoid "remote" contacts

        # bonuses
        self.stage_bonus = {
            self.REACH: 1.0,
            self.GRASP: 3.0,
            self.LIFT: 3.0,
            self.MOVE: 2.0,
            self.PLACE: 5.0,
            self.RELEASE: 10.0,
        }

        # reward scaling
        self.progress_scale = 10.0
        self.action_penalty = 0.001

        # render
        self._viewer = None

        mujoco.mj_forward(self.model, self.data)

        # observation space (computed dynamically)
        obs_dim = self._obs().shape[0]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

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

    def _contact_flags(self) -> tuple[float, float]:
        contact_l = self._has_contact_with_cube(self.fing_l_tip_geom_id) or self._has_contact_with_cube(self.fing_l_leg_geom_id)
        contact_r = self._has_contact_with_cube(self.fing_r_tip_geom_id) or self._has_contact_with_cube(self.fing_r_leg_geom_id)
        return float(contact_l), float(contact_r)

    def _grip_aperture(self) -> float:
        l, r = self._tip_pos()
        return float(np.linalg.norm(l - r))

    def _stage_onehot(self) -> np.ndarray:
        oh = np.zeros(6, dtype=np.float32)
        oh[self.stage] = 1.0
        return oh

    def _cube_in_gripper(self) -> bool:
        """Heuristic: cube center lies near the segment between fingertip sites."""
        cube = self._cube_pos()
        tip_l, tip_r = self._tip_pos()
        d, t = _point_segment_distance(cube, tip_l, tip_r)
        return (d < self.grasp_mid_tol) and (self.grasp_t_min < t < self.grasp_t_max)

    def _obs(self) -> np.ndarray:
        # arm joints (3) + finger_l (1)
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

        cube_qpos = self._cube_free_qpos().astype(np.float32)  # (x,y,z,qw,qx,qy,qz)
        cube_qvel = self._cube_free_qvel().astype(np.float32)  # (wx,wy,wz,vx,vy,vz)

        eef = self._eef_pos().astype(np.float32)
        tip_l, tip_r = self._tip_pos()
        tip_l = tip_l.astype(np.float32)
        tip_r = tip_r.astype(np.float32)

        aperture = np.array([self._grip_aperture()], dtype=np.float32)

        # extra "easy" features
        cube_pos = cube_qpos[:3]
        rel_cube_eef = (cube_pos - eef).astype(np.float32)
        rel_cube_target = (cube_pos - self.target_pos).astype(np.float32)
        rel_eef_target = (eef - self.target_pos).astype(np.float32)
        contact_l, contact_r = self._contact_flags()
        contacts = np.array([contact_l, contact_r], dtype=np.float32)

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
                rel_cube_eef,
                rel_cube_target,
                rel_eef_target,
                contacts,
                self._stage_onehot(),
            ],
            axis=0,
        )

        return obs

    def _scale_action_absolute(self, a: np.ndarray) -> np.ndarray:
        """a in [-1,1] -> ctrlrange (absolute control)."""
        a = np.clip(a, -1.0, 1.0)
        mid = 0.5 * (self.ctrl_low + self.ctrl_high)
        half = 0.5 * (self.ctrl_high - self.ctrl_low)
        return (mid + half * a).astype(np.float32)

    # ----------------- stage logic -----------------
    def _metric_for_stage(self) -> float:
        cube = self._cube_pos()
        eef = self._eef_pos()
        tip_dist = self._grip_aperture()
        v = np.linalg.norm(self._cube_linvel())

        if self.stage == self.REACH:
            return float(np.linalg.norm(eef - cube))

        if self.stage == self.GRASP:
            # want: close + cube near palm
            return float(0.7 * np.linalg.norm(eef - cube) + 0.3 * tip_dist)

        if self.stage == self.LIFT:
            # want: raise along z
            return float(max(0.0, self.lift_z - cube[2]))

        if self.stage == self.MOVE:
            # want: bring above target (XY), keep lifted, and avoid shaking
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            dz = max(0.0, self.lift_z - cube[2])
            return float(dxy + 0.5 * dz + 0.25 * v)

        if self.stage == self.PLACE:
            # want: lower into target, settle
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            dz = abs(cube[2] - self.place_z_tol)
            return float(dxy + 0.5 * dz + 0.35 * v)

        if self.stage == self.RELEASE:
            # want: open + no shaking
            aperture = tip_dist
            return float(max(0.0, (0.10 - aperture)) + 0.5 * v)

        return 0.0

    def _stage_condition(self) -> bool:
        """Raw condition for current stage (WITHOUT hold)."""
        cube = self._cube_pos()
        eef = self._eef_pos()
        tip_dist = self._grip_aperture()
        v = np.linalg.norm(self._cube_linvel())

        contact_l, contact_r = self._contact_flags()
        contact_l = bool(contact_l)
        contact_r = bool(contact_r)
        any_contact = contact_l or contact_r

        if self.stage == self.REACH:
            return np.linalg.norm(eef - cube) < self.reach_tol

        if self.stage == self.GRASP:
            close = tip_dist < self.grip_close_tip_dist
            near_palm = np.linalg.norm(eef - cube) < self.grasp_palm_dist
            between = self._cube_in_gripper()
            return (contact_l and contact_r and close and between and near_palm)

        if self.stage == self.LIFT:
            # IMPORTANT: require contact to avoid "toss-up" lifts
            close_enough = tip_dist < (self.grip_close_tip_dist + 0.03)
            return (cube[2] > self.lift_z) and any_contact and close_enough and self._cube_in_gripper()

        if self.stage == self.MOVE:
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            return (dxy < self.move_tol_xy) and (cube[2] > self.lift_z * 0.8) and any_contact

        if self.stage == self.PLACE:
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            return (dxy < self.place_tol_xy) and (abs(cube[2] - self.place_z_tol) < 0.03) and (v < self.stable_vel)

        if self.stage == self.RELEASE:
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            no_contact = not any_contact
            opened = tip_dist > (self.grip_close_tip_dist + 0.02)
            return (dxy < self.place_tol_xy) and no_contact and opened and (v < self.stable_vel)

        return False

    # ----------------- gym api -----------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.steps = 0
        self.stage = self.REACH
        self.stage_hold = 0
        self.prev_metric = None

        mujoco.mj_resetData(self.model, self.data)

        def set_joint(j_id: int, val: float):
            adr = self.model.jnt_qposadr[j_id]
            self.data.qpos[adr] = val

        # --- randomize arm joints slightly ---
        yaw0 = float(self.rng.uniform(-0.2, 0.2))
        pitch0 = float(self.rng.uniform(-0.2, 0.2))
        elbow0 = float(self.rng.uniform(-0.2, 0.2))
        finger0 = 0.35  # a bit open

        set_joint(self.j_yaw, yaw0)
        set_joint(self.j_pitch, pitch0)
        set_joint(self.j_elbow, elbow0)
        set_joint(self.j_finger_l, finger0)

        # initialize ctrl target to current qpos (important for delta-control)
        self.ctrl_target = np.array([yaw0, pitch0, elbow0, finger0], dtype=np.float32)
        self.data.ctrl[:] = self.ctrl_target

        # --- cube random start (on floor area) ---
        cube_adr = self.model.jnt_qposadr[self.j_cube_free]
        x = float(self.rng.uniform(0.32, 0.48))
        y = float(self.rng.uniform(-0.10, 0.10))
        z = 0.05
        self.data.qpos[cube_adr : cube_adr + 3] = np.array([x, y, z], dtype=np.float64)
        self.data.qpos[cube_adr + 3 : cube_adr + 7] = np.array([1, 0, 0, 0], dtype=np.float64)

        # zero velocities
        cube_dof = self.model.jnt_dofadr[self.j_cube_free]
        self.data.qvel[cube_dof : cube_dof + 6] = 0.0

        # --- target on floor ---
        tx = float(self.rng.uniform(0.28, 0.55))
        ty = float(self.rng.uniform(-0.18, 0.18))
        tz = float(self.place_z_tol)
        self.target_pos = np.array([tx, ty, tz], dtype=np.float32)

        mujoco.mj_forward(self.model, self.data)

        self.prev_metric = self._metric_for_stage()

        obs = self._obs()
        info = {"stage": self.stage, "stage_hold": self.stage_hold, "is_success": False, "target": self.target_pos.copy()}
        return obs, info

    def step(self, action):
        self.steps += 1

        a = np.asarray(action, dtype=np.float32)
        a = np.clip(a, -1.0, 1.0)

        if self.use_delta_control:
            delta = a * self.max_ctrl_delta
            self.ctrl_target = np.clip(self.ctrl_target + delta, self.ctrl_low, self.ctrl_high)
            self.data.ctrl[:] = self.ctrl_target
        else:
            self.data.ctrl[:] = self._scale_action_absolute(a)

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        # progress reward
        metric = self._metric_for_stage()
        if self.prev_metric is None:
            self.prev_metric = metric
        progress = (self.prev_metric - metric) * self.progress_scale
        self.prev_metric = metric

        reward = float(progress)

        # small action penalty (still ok with delta-control)
        reward -= float(self.action_penalty * np.sum(np.square(a)))

        # hold-to-advance
        cond = self._stage_condition()
        if cond:
            self.stage_hold += 1
        else:
            self.stage_hold = 0

        stage_advanced = False
        success = False

        if self.stage_hold >= int(self.hold_steps[self.stage]):
            # stage complete
            reward += float(self.stage_bonus[self.stage])

            if self.stage < self.RELEASE:
                self.stage += 1
                stage_advanced = True
                self.stage_hold = 0
                self.prev_metric = self._metric_for_stage()
            else:
                # RELEASE complete => success
                success = True

        terminated = bool(success)
        truncated = bool(self.steps >= self.max_steps)

        obs = self._obs()
        info = {
            "stage": self.stage,
            "stage_hold": self.stage_hold,
            "stage_advanced": stage_advanced,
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
