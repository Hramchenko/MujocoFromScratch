import numpy as np
import gymnasium as gym
from gymnasium import spaces

import mujoco


def _name2id(model, objtype, name: str) -> int:
    """mj_name2id wrapper. Returns -1 if name is not found."""
    return mujoco.mj_name2id(model, objtype, name)


class TouchCubeEnvV6(gym.Env):
    """
    MuJoCo env для XML: arm_3dof_touch_cube

    - Действия: 4D (yaw, pitch, elbow, grip) -> target positions для position actuators.
    - Награда: машина состояний + progress (reach->grasp->lift->move->place->release).

    Дополнения (под мягкие площадки/"резину"):
    - Захват детектируется по "давлению" на каждой площадке (touch-сенсоры) + по продавливанию (penetration depth),
      с гистерезисом (on/off пороги) и небольшим антидребезгом по времени.
    - Во время перемещения (MOVE) добавлен контроль высоты нижней точки куба (bottom-z) в диапазоне [10%, 30%] ребра.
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
        # --- grasp (pressure) detection ---
        grasp_pressure_on_kpa: float = 12.0,
        grasp_pressure_off_kpa: float = 7.0,
        grasp_depth_on: float = 0.0015,
        grasp_depth_off: float = 0.0008,
        grasp_debounce_steps: int = 2,
        pressure_ema_alpha: float = 0.25,
        # --- transport height control (cube bottom as fraction of edge) ---
        transport_bottom_min_frac: float = 0.10,
        transport_bottom_max_frac: float = 0.30,
        transport_height_weight: float = 2.0,

        # --- drop / потеря куба ---
        # Одноразовый штраф, когда захват был и пропал (на стадиях LIFT/MOVE/PLACE).
        drop_penalty: float = 0.5,
        # Базовый сдвиг метрики, который добавляется, когда куб НЕ удерживается на поздних стадиях.
        # Нужен, чтобы потеря захвата почти наверняка давала отрицательный progress (и не было "позитива" на падении).
        lost_grasp_metric_bias: float = 1.5,
        # Условия, чтобы считать что куб реально "уронили" (для события drop):
        # - куб далеко от центра между пальцами
        drop_far_dist: float = 0.14,
        # - или куб быстро падает вниз
        drop_fall_vel_z: float = -0.05,
        # - или куб почти на столе
        drop_table_z: float = 0.003,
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

        # IDs we need (from xml)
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

        # target placeholder (real target sampled in reset)
        self.target_pos = np.zeros(3, dtype=np.float32)

        # --- мягкие площадки (pads) + pressure sensors ---
        # Ожидается, что в XML есть:
        #   <geom name="pad_l" .../> <geom name="pad_r" .../>
        #   <touch name="pad_l_touch" site="pad_l_site"/> <touch name="pad_r_touch" .../>
        self.pad_l_geom_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pad_l")
        self.pad_r_geom_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "pad_r")
        self.pad_l_touch_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "pad_l_touch")
        self.pad_r_touch_id = _name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "pad_r_touch")

        if (self.pad_l_geom_id < 0) or (self.pad_r_geom_id < 0) or (self.pad_l_touch_id < 0) or (self.pad_r_touch_id < 0):
            raise ValueError("XML must define pad geoms (pad_l/pad_r) and touch sensors (pad_l_touch/pad_r_touch). Check names in model.xml.")


        # геометрия куба (для bottom-z диапазона)
        # cube_geom type=box => geom_size = (sx, sy, sz) half-sizes
        self.cube_half = float(self.model.geom_size[self.cube_geom_id][0])
        self.cube_edge = float(2.0 * self.cube_half)

        # площадь площадки (примерная), для перевода силы touch -> давление:
        # pad geom type=box, нормаль контакта обычно по оси толщины (y), значит площадь ~ (2*sx)*(2*sz)
        self.pad_l_area = self._geom_contact_area(self.pad_l_geom_id)
        self.pad_r_area = self._geom_contact_area(self.pad_r_geom_id)

        # grasp detection params
        self.grasp_pressure_on_kpa = float(grasp_pressure_on_kpa)
        self.grasp_pressure_off_kpa = float(grasp_pressure_off_kpa)
        self.grasp_depth_on = float(grasp_depth_on)
        self.grasp_depth_off = float(grasp_depth_off)
        self.grasp_debounce_steps = int(max(1, grasp_debounce_steps))
        self.pressure_ema_alpha = float(np.clip(pressure_ema_alpha, 0.0, 1.0))

        # transport height control
        self.transport_bottom_min = float(transport_bottom_min_frac) * self.cube_edge
        self.transport_bottom_max = float(transport_bottom_max_frac) * self.cube_edge
        self.transport_height_weight = float(transport_height_weight)

        # drop / потеря куба
        self.drop_penalty = float(drop_penalty)
        self.lost_grasp_metric_bias = float(lost_grasp_metric_bias)
        self.drop_far_dist = float(drop_far_dist)
        self.drop_fall_vel_z = float(drop_fall_vel_z)
        self.drop_table_z = float(drop_table_z)

        # stage machine state
        self.stage = self.REACH
        self.steps = 0
        self.prev_metric = None

        # grasp state with hysteresis
        self._grasped = False
        self._grasp_on_count = 0
        self._grasp_off_count = 0
        self._pad_pressure_ema = np.zeros(2, dtype=np.float64)
        self._pad_depth_ema = np.zeros(2, dtype=np.float64)

        # drop event latching
        self._drop_event = False
        self._drop_reported = False

        # ctrl ranges from actuators in xml (4 actuators)
        # order in xml: a_yaw, a_pitch, a_elbow, a_grip
        assert self.model.nu == 4, f"Expected nu=4, got {self.model.nu}"
        self.ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self.ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()

        # SB3 обычно удобнее [-1,1] actions
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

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
        self._reset_grasp_state()

        # Observation: (arm qpos/qvel) + cube pose/vel + eef/tips + target + stage onehot + pad pressures + grasp flag
        obs_dim = self._obs().shape[0]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

    # ----------------- helpers -----------------
    def _geom_contact_area(self, geom_id: int) -> float:
        """Approximate pad area for pressure conversion. Defaults to 1.0 if unknown."""
        if geom_id < 0:
            return 1.0
        gtype = int(self.model.geom_type[geom_id])
        # mjtGeom.mjGEOM_BOX == 6 (in MuJoCo), but avoid importing enum: assume box pads here.
        # model.geom_size stores half-sizes for box
        sx, sy, sz = self.model.geom_size[geom_id]
        # choose the two largest dimensions as the contact face
        dims = np.array([2.0 * sx, 2.0 * sy, 2.0 * sz], dtype=np.float64)
        a, b = np.sort(dims)[-2:]
        area = float(max(1e-8, a * b))
        return area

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

    def _cube_bottom_z(self) -> float:
        cube = self._cube_pos()
        return float(cube[2] - self.cube_half)

    def _cube_linvel(self) -> np.ndarray:
        # safer: approximate from qvel freejoint part (last 3 are linear vel in global)
        v = self._cube_free_qvel()
        return v[3:6].copy()

    def _has_contact_with_cube(self, geom_id: int) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (g1 == geom_id and g2 == self.cube_geom_id) or (g2 == geom_id and g1 == self.cube_geom_id):
                return True
        return False

    def _pad_penetration(self, pad_geom_id: int) -> float:
        """Max penetration depth (m) between pad geom and cube geom for current step."""
        if pad_geom_id < 0:
            return 0.0
        depth = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            if (g1 == pad_geom_id and g2 == self.cube_geom_id) or (g2 == pad_geom_id and g1 == self.cube_geom_id):
                # c.dist < 0 means penetration
                if c.dist < 0.0:
                    depth = max(depth, -float(c.dist))
        return depth

    def _sensor_scalar(self, sensor_id: int) -> float:
        if sensor_id < 0:
            return 0.0
        adr = int(self.model.sensor_adr[sensor_id])
        return float(self.data.sensordata[adr])

    # def _pad_force(self) -> tuple[float, float]:
    #     """Normal contact force on each pad (N), from touch sensors."""
    #     return self._sensor_scalar(self.pad_l_touch_id), self._sensor_scalar(self.pad_r_touch_id)


    def _pad_force(self) -> tuple[float, float]:
        """Normal contact force on each pad (N), computed from pad<->cube contacts."""
        fL = 0.0
        fR = 0.0
        cf = np.zeros(6, dtype=np.float64)  # [normal, tangent1, tangent2, ...]
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2

            is_L = (g1 == self.pad_l_geom_id and g2 == self.cube_geom_id) or (g2 == self.pad_l_geom_id and g1 == self.cube_geom_id)
            is_R = (g1 == self.pad_r_geom_id and g2 == self.cube_geom_id) or (g2 == self.pad_r_geom_id and g1 == self.cube_geom_id)
            if not (is_L or is_R):
                continue

            mujoco.mj_contactForce(self.model, self.data, i, cf)
            fn = max(0.0, float(cf[0]))  # нормальная сила

            if is_L:
                fL += fn
            else:
                fR += fn

        return fL, fR


    def _pad_pressure_kpa(self) -> tuple[float, float]:
        """Pressure proxy (kPa) on each pad: touch_force / pad_area."""
        fL, fR = self._pad_force()
        pL = (fL / self.pad_l_area) / 1000.0
        pR = (fR / self.pad_r_area) / 1000.0
        return float(pL), float(pR)

    def _update_grasp_state(self) -> None:
        """Update self._grasped using pad pressures+penetration with hysteresis."""
        # raw signals
        pL, pR = self._pad_pressure_kpa()
        dL = self._pad_penetration(self.pad_l_geom_id)
        dR = self._pad_penetration(self.pad_r_geom_id)

        # EMA to avoid instant toggles from noisy contacts
        a = self.pressure_ema_alpha
        self._pad_pressure_ema = (1.0 - a) * self._pad_pressure_ema + a * np.array([pL, pR], dtype=np.float64)
        self._pad_depth_ema = (1.0 - a) * self._pad_depth_ema + a * np.array([dL, dR], dtype=np.float64)

        pL_e, pR_e = float(self._pad_pressure_ema[0]), float(self._pad_pressure_ema[1])
        dL_e, dR_e = float(self._pad_depth_ema[0]), float(self._pad_depth_ema[1])

        # per-finger pressed predicates
        pressed_on_L = (pL_e >= self.grasp_pressure_on_kpa) and (dL_e >= self.grasp_depth_on)
        pressed_on_R = (pR_e >= self.grasp_pressure_on_kpa) and (dR_e >= self.grasp_depth_on)

        released_off_L = (pL_e <= self.grasp_pressure_off_kpa) or (dL_e <= self.grasp_depth_off)
        released_off_R = (pR_e <= self.grasp_pressure_off_kpa) or (dR_e <= self.grasp_depth_off)

        if not self._grasped:
            if pressed_on_L and pressed_on_R:
                self._grasp_on_count += 1
            else:
                self._grasp_on_count = 0

            if self._grasp_on_count >= self.grasp_debounce_steps:
                self._grasped = True
                self._grasp_off_count = 0
        else:
            # drop grasp if any finger released (with debounce)
            if released_off_L or released_off_R:
                self._grasp_off_count += 1
            else:
                self._grasp_off_count = 0

            if self._grasp_off_count >= self.grasp_debounce_steps:
                self._grasped = False
                self._grasp_on_count = 0

    def _reset_grasp_state(self) -> None:
        self._grasped = False
        self._grasp_on_count = 0
        self._grasp_off_count = 0
        self._pad_pressure_ema[:] = 0.0
        self._pad_depth_ema[:] = 0.0

    def _grip_aperture(self) -> float:
        l, r = self._tip_pos()
        return float(np.linalg.norm(l - r))

    def _stage_onehot(self) -> np.ndarray:
        oh = np.zeros(6, dtype=np.float32)
        oh[self.stage] = 1.0
        return oh

    def _obs(self) -> np.ndarray:
        # arm joints (3) + finger_l (1)   (finger_r is coupled by actuator in XML)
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

        # pad pressures (kPa) + grasp flag
        pL, pR = self._pad_pressure_kpa()
        pad_press = np.array([pL, pR], dtype=np.float32)
        grasp_flag = np.array([1.0 if self._grasped else 0.0], dtype=np.float32)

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
                self._stage_onehot(),
                pad_press,
                grasp_flag,
            ],
            axis=0,
        )

        return obs

    def _scale_action(self, a: np.ndarray) -> np.ndarray:
        # a in [-1,1] -> ctrlrange
        a = np.clip(a, -1.0, 1.0)
        mid = 0.5 * (self.ctrl_low + self.ctrl_high)
        half = 0.5 * (self.ctrl_high - self.ctrl_low)
        return (mid + half * a).astype(np.float32)

    def _metric_recover_grasp(
        self,
        cube: np.ndarray | None = None,
        eef: np.ndarray | None = None,
        tip_dist: float | None = None,
    ) -> float:
        """Метрика для восстановления захвата (reach+close+pressure+penetration).

        Важно: не включает прогресс к цели, чтобы не было "керлинга" (толкания куба к цели без захвата)
        на стадиях MOVE/PLACE.
        """
        if cube is None:
            cube = self._cube_pos()
        if eef is None:
            eef = self._eef_pos()
        if tip_dist is None:
            tip_dist = self._grip_aperture()

        pL, pR = self._pad_pressure_kpa()
        dL = self._pad_penetration(self.pad_l_geom_id)
        dR = self._pad_penetration(self.pad_r_geom_id)

        press_def = max(0.0, self.grasp_pressure_on_kpa - min(pL, pR))  # kPa
        depth_def = max(0.0, self.grasp_depth_on - min(dL, dR))         # m

        base = float(
            0.55 * np.linalg.norm(eef - cube)
            + 0.25 * tip_dist
            + 0.15 * (press_def / 10.0)
            + 0.05 * (depth_def / 0.002)
        )
        # bias: чтобы потеря захвата почти наверняка ухудшала метрику (и давала отрицательный progress)
        return base + float(self.lost_grasp_metric_bias)

    def _is_drop_now(self) -> bool:
        """Эвристика события "уронил куб".

        Мы используем её только когда захват был и пропал на стадиях LIFT/MOVE/PLACE.
        """
        cube = self._cube_pos()
        tip_l, tip_r = self._tip_pos()
        mid = 0.5 * (tip_l + tip_r)
        dist_mid = float(np.linalg.norm(cube - mid))

        vz = float(self._cube_linvel()[2])
        bottom_z = float(self._cube_bottom_z())

        far = dist_mid >= self.drop_far_dist
        falling = vz <= self.drop_fall_vel_z
        near_table = bottom_z <= self.drop_table_z

        # достаточно любого из сигналов: далеко / падает вниз / почти на столе
        return bool(far or falling or near_table)

    # ----------------- stage logic -----------------
    def _metric_for_stage(self) -> float:
        cube = self._cube_pos()
        eef = self._eef_pos()
        tip_dist = self._grip_aperture()

        if self.stage == self.REACH:
            return float(np.linalg.norm(eef - cube))

        if self.stage == self.GRASP:
            # хотим: подвести ладонь + закрыть + нарастить давление/продавливание
            pL, pR = self._pad_pressure_kpa()
            dL = self._pad_penetration(self.pad_l_geom_id)
            dR = self._pad_penetration(self.pad_r_geom_id)

            press_def = max(0.0, self.grasp_pressure_on_kpa - min(pL, pR))  # kPa
            depth_def = max(0.0, self.grasp_depth_on - min(dL, dR))        # m

            # масштабируем depth_def до "метров" сопоставимых с расстояниями
            return float(0.55 * np.linalg.norm(eef - cube) + 0.25 * tip_dist + 0.15 * (press_def / 10.0) + 0.05 * (depth_def / 0.002))

        if self.stage == self.LIFT:
            # хотим поднять по z, но если захват потерян — переключаемся на восстановление захвата.
            # (иначе агент учится "наказывать себя" и замирает, либо начинает толкать куб вместо перехвата)
            if not self._grasped:
                return self._metric_recover_grasp(cube=cube, eef=eef, tip_dist=tip_dist)
            return float(max(0.0, self.lift_z - cube[2]))

        if self.stage == self.MOVE:
            # хотим привести куб над целью (XY), сохраняя захват и высоту нижней точки в заданном диапазоне.
            # Если куб НЕ удерживается, не учитываем dxy к цели (чтобы не поощрять "керлинг"),
            # и вместо этого требуем восстановить захват.
            if not self._grasped:
                return self._metric_recover_grasp(cube=cube, eef=eef, tip_dist=tip_dist)

            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            dz = max(0.0, self.lift_z - cube[2])

            bottom_z = self._cube_bottom_z()
            below = max(0.0, self.transport_bottom_min - bottom_z)
            above = max(0.0, bottom_z - self.transport_bottom_max)
            height_violation = below + above  # 0 внутри диапазона

            return float(dxy + 0.5 * dz + self.transport_height_weight * height_violation)

        if self.stage == self.PLACE:
            # хотим опустить куб в цель (xy близко + z около place_z_tol).
            # Если куб не удерживается, сначала восстановить захват (без награды за подталкивание к цели).
            if not self._grasped:
                return self._metric_recover_grasp(cube=cube, eef=eef, tip_dist=tip_dist)

            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            dz = abs(cube[2] - self.place_z_tol)
            return float(dxy + 0.5 * dz)

        if self.stage == self.RELEASE:
            # хотим: раскрыть + стабильность + нет "давления"
            aperture = tip_dist
            v = np.linalg.norm(self._cube_linvel())
            pL, pR = self._pad_pressure_kpa()
            # хотим, чтобы давление ушло вниз
            press_left = max(0.0, min(pL, pR) - self.grasp_pressure_off_kpa)
            return float(max(0.0, (0.10 - aperture)) + 0.5 * v + 0.2 * press_left)

        return 0.0

    def _check_stage_done(self) -> bool:
        cube = self._cube_pos()
        eef = self._eef_pos()
        tip_dist = self._grip_aperture()

        # для RELEASE всё равно полезно знать "есть ли хоть какой-то контакт" (включая не-pad геомы)
        contact_l = (
            self._has_contact_with_cube(self.pad_l_geom_id)
            or self._has_contact_with_cube(self.fing_l_tip_geom_id)
            or self._has_contact_with_cube(self.fing_l_leg_geom_id)
        )
        contact_r = (
            self._has_contact_with_cube(self.pad_r_geom_id)
            or self._has_contact_with_cube(self.fing_r_tip_geom_id)
            or self._has_contact_with_cube(self.fing_r_leg_geom_id)
        )

        if self.stage == self.REACH:
            return np.linalg.norm(eef - cube) < self.reach_tol

        if self.stage == self.GRASP:
            # Захват: по давлению/продавливанию с гистерезисом.
            # Дополнительно: не слишком открыты
            return self._grasped and (tip_dist < (self.grip_close_tip_dist + 0.03))

        if self.stage == self.LIFT:
            # Поднимать имеет смысл только если держим
            return self._grasped and (cube[2] > self.lift_z)

        if self.stage == self.MOVE:
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            bottom_z = self._cube_bottom_z()
            in_height = (bottom_z >= self.transport_bottom_min) and (bottom_z <= self.transport_bottom_max)
            return self._grasped and (dxy < self.move_tol_xy) and (cube[2] > self.lift_z * 0.8) and in_height

        if self.stage == self.PLACE:
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            return self._grasped and (dxy < self.place_tol_xy) and (abs(cube[2] - self.place_z_tol) < 0.03)

        if self.stage == self.RELEASE:
            # раскрылись, давления/контакта нет, куб стабилен в цели
            dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
            v = np.linalg.norm(self._cube_linvel())

            pL, pR = self._pad_pressure_kpa()
            no_pressure = (pL < self.grasp_pressure_off_kpa) and (pR < self.grasp_pressure_off_kpa) and (not self._grasped)

            no_contact = not (contact_l or contact_r)
            opened = tip_dist > (self.grip_close_tip_dist + 0.02)

            return (dxy < self.place_tol_xy) and opened and no_pressure and no_contact and (v < self.stable_vel)

        return False

    # ----------------- gym api -----------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.steps = 0
        self.stage = self.REACH
        self.prev_metric = None
        self._reset_grasp_state()

        self._drop_event = False
        self._drop_reported = False

        mujoco.mj_resetData(self.model, self.data)

        # --- randomize arm joints slightly ---
        def set_joint(j_id, val):
            adr = self.model.jnt_qposadr[j_id]
            self.data.qpos[adr] = val

        set_joint(self.j_yaw, self.rng.uniform(-0.2, 0.2))
        set_joint(self.j_pitch, self.rng.uniform(-0.7, 0.1))
        set_joint(self.j_elbow, self.rng.uniform(-0.5, 0.5))
        set_joint(self.j_finger_l, self.rng.uniform(-0.15, 0.15))

        # --- cube random pose ---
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
        self._reset_grasp_state()
        self._update_grasp_state()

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

        # обновляем grasp state ПОСЛЕ симуляции шага, чтобы reward/условия использовали актуальные значения
        prev_grasped = bool(self._grasped)
        self._update_grasp_state()

        # событие drop (однократно на потерю захвата) — только на поздних стадиях
        self._drop_event = False
        if self._grasped:
            # как только снова ухватили — разрешаем следующий drop
            self._drop_reported = False
        if (
            prev_grasped
            and (not self._grasped)
            and (self.stage in (self.LIFT, self.MOVE, self.PLACE))
            and (not self._drop_reported)
            and self._is_drop_now()
        ):
            self._drop_event = True
            self._drop_reported = True

        # progress reward
        metric = self._metric_for_stage()
        if self.prev_metric is None:
            self.prev_metric = metric
        progress = (self.prev_metric - metric) * self.progress_scale
        self.prev_metric = metric

        reward = float(progress)

        # штраф за событие "уронил куб" (однократно)
        if self._drop_event:
            reward -= float(self.drop_penalty)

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
            "grasped": bool(self._grasped),
            "pad_pressure_kpa": tuple(map(float, self._pad_pressure_ema)),
            "pad_depth_m": tuple(map(float, self._pad_depth_ema)),
            "cube_bottom_z": float(self._cube_bottom_z()),

            "drop_event": bool(self._drop_event),

            "term": terminated,
            "trunc": truncated,
        }
        self.last_step_info = info
        self.last_reward_params = {}

        

        self.last_reward_components = {
            "total": reward, "stage": self.stage,
            "drop_event": float(1.0 if self._drop_event else 0.0),
            "drop_penalty": float(self.drop_penalty if self._drop_event else 0.0),
            "_grasp_on_count": self._grasp_on_count,
            "_grasp_off_count": self._grasp_off_count,
            "_pad_pressure_ema_0": self._pad_pressure_ema[0],
            "_pad_pressure_ema_1": self._pad_pressure_ema[1],
            "_pad_depth_ema_0": self._pad_depth_ema[0],
            "_pad_depth_ema_1": self._pad_depth_ema[1],
            "_grasped": self._grasped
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

    def get_debug_snapshot(self):
        from mujoco_debugging.trajectory_logger import make_snapshot
        from copy import deepcopy
        snap = make_snapshot(self.model, self.data)
        for k in self.last_reward_components:
            snap[f"reward_component/{k}"] = float(self.last_reward_components[k])        
        reward_function_params = deepcopy(self.last_reward_params)
        return snap, reward_function_params, deepcopy(self.last_step_info)        