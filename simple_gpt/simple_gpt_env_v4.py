import numpy as np
import gymnasium as gym
from gymnasium import spaces

import mujoco


def _name2id(model, objtype, name: str) -> int:
    return mujoco.mj_name2id(model, objtype, name)


class TouchCubeEnvV4(gym.Env):
    """
    MuJoCo env для XML: arm_3dof_touch_cube
    - действия: 4D (yaw, pitch, elbow, grip) -> target positions для position actuators
    - dense reward: машина состояний + progress (reach->grasp->lift->move->place->release)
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

        # IDs we need (from твоего xml)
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
        # order in xml: a_yaw, a_pitch, a_elbow, a_grip
        # model.actuator_ctrlrange shape: (nu, 2)
        assert self.model.nu == 4, f"Expected nu=4, got {self.model.nu}"
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        # SB3 обычно удобнее [-1,1] actions
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)


        # stage machine state
        self.stage = self.REACH
        self.prev_metric = None
        self.steps = 0
        self.target_pos = np.zeros(3, dtype=np.float32)


        # Observation: (arm qpos/qvel) + (grip aperture) + cube pose/vel + eef pos + target pos + stage onehot
        obs_dim = self._obs().shape[0]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)


        # thresholds (подбираются, но эти обычно “заводятся”)
        self.reach_tol = 0.05
        self.grip_close_tip_dist = 0.075
        self.lift_z = 0.10
        self.move_tol_xy = 0.06
        self.place_tol_xy = 0.05
        self.place_z_tol = 0.055  # центр куба около z~0.05 в твоём xml
        self.stable_vel = 0.15

        # bonuses per stage completion
        self.stage_bonus = {
            self.REACH: 1.0,
            self.GRASP: 3.0,
            self.LIFT: 3.0,
            self.MOVE: 2.0,
            self.PLACE: 5.0,
            self.RELEASE: 10.0,
        }

        # scale for progress reward
        self.progress_scale = 10.0
        self.action_penalty = 0.001

        # render (optional)
        self._viewer = None

        mujoco.mj_forward(self.model, self.data)

        # ----------------- grasp detection via pad pressure + penetration (with hysteresis) -----------------
        # pads (geoms)
        self.pad_l_geom_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pad_l")
        self.pad_r_geom_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pad_r")

        # touch sensors (already present in your XML)
        self.pad_l_sensor_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "pad_l_touch")
        self.pad_r_sensor_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "pad_r_touch")
        self.pad_l_sensor_adr = int(self.model.sensor_adr[self.pad_l_sensor_id])
        self.pad_r_sensor_adr = int(self.model.sensor_adr[self.pad_r_sensor_id])

        # approximate contact face area for box pads (inner face, normal ~ ±Y): A = (2*sx) * (2*sz)
        sx_l, sy_l, sz_l = self.model.geom_size[self.pad_l_geom_id]
        sx_r, sy_r, sz_r = self.model.geom_size[self.pad_r_geom_id]
        self.pad_area_l = float(4.0 * sx_l * sz_l)
        self.pad_area_r = float(4.0 * sx_r * sz_r)

        # target "pressed" thickness (penetration into pad) and pressure thresholds (hysteresis)
        # Tune these to your pad softness and desired indentation.
        self.press_depth_on = 0.0015   # [m] e.g. 1.5 mm indentation -> "grasp" turns ON
        self.press_depth_off = 0.0010  # [m] turns OFF below this depth
        self.pressure_on = 8000.0      # [Pa] turns ON above this pressure
        self.pressure_off = 6000.0     # [Pa] turns OFF below this pressure
        self._on_count_need = 3        # require N consecutive checks to turn ON (anti-flicker)

        self.pressed_l = False
        self.pressed_r = False
        self._on_count_l = 0
        self._on_count_r = 0

    # ----------------- helpers -----------------
    def _joint_qpos(self, j_id: int) -> float:
        adr = self.model.jnt_qposadr[j_id]
        return float(self.data.qpos[adr])

    def _joint_qvel(self, j_id: int) -> float:
        adr = self.model.jnt_dofadr[j_id]
        return float(self.data.qvel[adr])

    def _cube_free_qpos(self) -> np.ndarray:
        adr = self.model.jnt_qposadr[self.j_cube_free]
        return self.data.qpos[adr:adr + 7].copy()

    def _cube_free_qvel(self) -> np.ndarray:
        adr = self.model.jnt_dofadr[self.j_cube_free]
        return self.data.qvel[adr:adr + 6].copy()

    def _eef_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.eef_site_id].copy()

    def _tip_pos(self) -> tuple[np.ndarray, np.ndarray]:
        l = self.data.site_xpos[self.tip_l_site_id].copy()
        r = self.data.site_xpos[self.tip_r_site_id].copy()
        return l, r

    def _cube_pos(self) -> np.ndarray:
        return self.data.xpos[self.cube_body_id].copy()

    def _cube_linvel(self) -> np.ndarray:
        # cvel: (nbody, 6) [ang vel, lin vel] in body frame; data.cvel is in global? depends;
        # safer: approximate from qvel freejoint part (last 3 are linear vel in global)
        v = self._cube_free_qvel()
        return v[3:6].copy()

    # --------- pad pressure / penetration based grasp detection ---------
    def _pad_force(self, sensor_adr: int) -> float:
        # touch sensor output is a scalar normal force [N]
        return float(self.data.sensordata[sensor_adr])

    def _pad_pressure(self, sensor_adr: int, area: float) -> float:
        # pressure ~ normal_force / nominal_contact_area [Pa]
        # (area is a constant approximation; good enough for stable hysteresis)
        f = self._pad_force(sensor_adr)
        return float(f / max(area, 1e-9))

    def _pad_penetration(self, pad_geom_id: int) -> float:
        # max penetration depth between this pad geom and cube geom [m]
        max_pen = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (g1 == pad_geom_id and g2 == self.cube_geom_id) or (g2 == pad_geom_id and g1 == self.cube_geom_id):
                # c.dist < 0 means penetration
                pen = -float(c.dist)
                if pen > max_pen:
                    max_pen = pen
        return max_pen

    def _update_pressed_state(self):
        """Update per-finger pressed flags with hysteresis + small debounce."""
        p_l = self._pad_pressure(self.pad_l_sensor_adr, self.pad_area_l)
        p_r = self._pad_pressure(self.pad_r_sensor_adr, self.pad_area_r)
        d_l = self._pad_penetration(self.pad_l_geom_id)
        d_r = self._pad_penetration(self.pad_r_geom_id)

        # LEFT
        if not self.pressed_l:
            if (p_l >= self.pressure_on) and (d_l >= self.press_depth_on):
                self._on_count_l += 1
                if self._on_count_l >= self._on_count_need:
                    self.pressed_l = True
                    self._on_count_l = 0
            else:
                self._on_count_l = 0
        else:
            if (p_l <= self.pressure_off) or (d_l <= self.press_depth_off):
                self.pressed_l = False

        # RIGHT
        if not self.pressed_r:
            if (p_r >= self.pressure_on) and (d_r >= self.press_depth_on):
                self._on_count_r += 1
                if self._on_count_r >= self._on_count_need:
                    self.pressed_r = True
                    self._on_count_r = 0
            else:
                self._on_count_r = 0
        else:
            if (p_r <= self.pressure_off) or (d_r <= self.press_depth_off):
                self.pressed_r = False

        return {
            "pad_pressure_l": p_l,
            "pad_pressure_r": p_r,
            "pad_depth_l": d_l,
            "pad_depth_r": d_r,
            "pressed_l": self.pressed_l,
            "pressed_r": self.pressed_r,
            "grasped": bool(self.pressed_l and self.pressed_r),
        }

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

    def _stage_onehot(self) -> np.ndarray:
        oh = np.zeros(6, dtype=np.float32)
        oh[self.stage] = 1.0
        return oh

    def _obs(self) -> np.ndarray:
        # arm joints (3) + finger_l (1)
        qpos = np.array([
            self._joint_qpos(self.j_yaw),
            self._joint_qpos(self.j_pitch),
            self._joint_qpos(self.j_elbow),
            self._joint_qpos(self.j_finger_l),
        ], dtype=np.float32)

        qvel = np.array([
            self._joint_qvel(self.j_yaw),
            self._joint_qvel(self.j_pitch),
            self._joint_qvel(self.j_elbow),
            self._joint_qvel(self.j_finger_l),
        ], dtype=np.float32)

        cube_qpos = self._cube_free_qpos().astype(np.float32)   # (x,y,z,qw,qx,qy,qz)
        cube_qvel = self._cube_free_qvel().astype(np.float32)   # (wx,wy,wz,vx,vy,vz)

        eef = self._eef_pos().astype(np.float32)
        tip_l, tip_r = self._tip_pos()
        tip_l = tip_l.astype(np.float32)
        tip_r = tip_r.astype(np.float32)

        aperture = np.array([self._grip_aperture()], dtype=np.float32)

        obs = np.concatenate([
            qpos, qvel,
            aperture,
            cube_qpos, cube_qvel,
            eef, tip_l, tip_r,
            self.target_pos.astype(np.float32),
            self._stage_onehot(),
        ], axis=0)

        return obs

    def _scale_action(self, a: np.ndarray) -> np.ndarray:
        # a in [-1,1] -> ctrlrange
        a = np.clip(a, -1.0, 1.0)
        mid = 0.5 * (self.ctrl_low + self.ctrl_high)
        half = 0.5 * (self.ctrl_high - self.ctrl_low)
        return (mid + half * a).astype(np.float32)

    # ----------------- stage logic -----------------
    def _metric_for_stage(self) -> float:
        cube = self._cube_pos()
        eef = self._eef_pos()
        tip_dist = self._grip_aperture()

        if self.stage == self.REACH:
            return float(np.linalg.norm(eef - cube))

        if self.stage == self.GRASP:
            # хотим: маленький tip_dist + куб около ладони
            return float(0.7 * np.linalg.norm(eef - cube) + 0.3 * tip_dist)

        if self.stage == self.LIFT:
            # хотим поднять по z
            return float(max(0.0, self.lift_z - cube[2]))

        if self.stage == self.MOVE:
            # хотим привести куб над целью (XY), сохраняя поднятие
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            dz = max(0.0, self.lift_z - cube[2])
            return float(dxy + 0.5 * dz)

        if self.stage == self.PLACE:
            # хотим опустить куб в цель (xy близко + z около place_z_tol)
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            dz = abs(cube[2] - self.place_z_tol)
            return float(dxy + 0.5 * dz)

        if self.stage == self.RELEASE:
            # хотим: раскрыть + стабильность
            aperture = tip_dist
            v = np.linalg.norm(self._cube_linvel())
            return float(max(0.0, (0.10 - aperture)) + 0.5 * v)

        return 0.0

    def _check_stage_done(self) -> bool:
        cube = self._cube_pos()
        eef = self._eef_pos()
        tip_dist = self._grip_aperture()

        # "grasp" is defined by pad indentation + pressure on EACH finger, with hysteresis
        grasped = bool(self.pressed_l and self.pressed_r)

        if self.stage == self.REACH:
            return np.linalg.norm(eef - cube) < self.reach_tol

        if self.stage == self.GRASP:
            # условие: оба пальца реально "продавили" мягкий материал + челюсти не слишком открыты
            return (grasped and tip_dist < self.grip_close_tip_dist)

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
            # раскрылись, контактов с кубом нет, куб стабилен в цели
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            v = np.linalg.norm(self._cube_linvel())
            # считаем что отпустили, когда давление/вдавливание ушло (по гистерезису)
            no_contact = not grasped
            opened = tip_dist > (self.grip_close_tip_dist + 0.02)
            return (dxy < self.place_tol_xy) and no_contact and opened and (v < self.stable_vel)

        return False

    # ----------------- gym api -----------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.steps = 0
        self.stage = self.REACH
        self.prev_metric = None

        # reset grasp hysteresis state
        self.pressed_l = False
        self.pressed_r = False
        self._on_count_l = 0
        self._on_count_r = 0

        mujoco.mj_resetData(self.model, self.data)

        # --- randomize arm joints slightly ---
        def set_joint(j_id, val):
            adr = self.model.jnt_qposadr[j_id]
            self.data.qpos[adr] = val

        set_joint(self.j_yaw, self.rng.uniform(-0.2, 0.2))
        set_joint(self.j_pitch, self.rng.uniform(-0.2, 0.2))
        set_joint(self.j_elbow, self.rng.uniform(-0.2, 0.2))
        set_joint(self.j_finger_l, 0.35)  # старт: чуть более открыто

        # --- cube random start (on floor area) ---
        cube_adr = self.model.jnt_qposadr[self.j_cube_free]
        x = self.rng.uniform(0.32, 0.48)
        y = self.rng.uniform(-0.10, 0.10)
        z = 0.05
        self.data.qpos[cube_adr:cube_adr + 3] = np.array([x, y, z], dtype=np.float64)
        # quat identity (w,x,y,z)
        self.data.qpos[cube_adr + 3:cube_adr + 7] = np.array([1, 0, 0, 0], dtype=np.float64)
        # zero velocities
        cube_dof = self.model.jnt_dofadr[self.j_cube_free]
        self.data.qvel[cube_dof:cube_dof + 6] = 0.0

        # --- target on floor (can randomize) ---
        tx = self.rng.uniform(0.28, 0.55)
        ty = self.rng.uniform(-0.18, 0.18)
        tz = self.place_z_tol
        self.target_pos = np.array([tx, ty, tz], dtype=np.float32)

        mujoco.mj_forward(self.model, self.data)

        self.prev_metric = self._metric_for_stage()

        obs = self._obs()
        info = {"stage": self.stage, "is_success": False, "target": self.target_pos.copy()}
        return obs, info

    def step(self, action):
        self.steps += 1

        ctrl = self._scale_action(np.asarray(action, dtype=np.float32))
        self.data.ctrl[:] = ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        # update pad-based grasp state (stable, with hysteresis)
        grasp_dbg = self._update_pressed_state()

        # progress reward
        metric = self._metric_for_stage()
        if self.prev_metric is None:
            self.prev_metric = metric
        progress = (self.prev_metric - metric) * self.progress_scale
        self.prev_metric = metric

        reward = float(progress)

        # small action penalty (smooth control)
        reward -= float(self.action_penalty * np.sum(np.square(action)))

        # stage transition + bonus
        stage_advanced = False
        if self._check_stage_done():
            reward += float(self.stage_bonus[self.stage])
            if self.stage < self.RELEASE:
                self.stage += 1
                stage_advanced = True
                # reset metric baseline after switch
                self.prev_metric = self._metric_for_stage()

        terminated = False
        success = (self.stage == self.RELEASE) and self._check_stage_done()
        if success:
            terminated = True

        truncated = (self.steps >= self.max_steps)

        obs = self._obs()
        info = {
            "stage": self.stage,
            "stage_advanced": stage_advanced,
            "is_success": success,
            "target": self.target_pos.copy(),
            **grasp_dbg,
        }
        return obs, reward, terminated, truncated, info

    def render(self):
        # Минимально: если хочешь, можно подключить mujoco.viewer (зависит от окружения)
        # Для обучения рендер обычно выключают.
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

