import numpy as np
import gymnasium as gym
from gymnasium import spaces

import mujoco


def _name2id(model, objtype, name: str) -> int:
    return mujoco.mj_name2id(model, objtype, name)


class TouchCubeEnvHerM(gym.Env):
    """
    MuJoCo env для XML: arm_3dof_touch_cube
    - действия: 4D (yaw, pitch, elbow, grip) -> target positions для position actuators
    - dense reward: машина состояний + progress (reach->grasp->lift->move->place->release)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    # stages
    STAGE_SIZE = 6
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
        #obs_dim = self._obs().shape[0]
        #self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        # --- Observation spaces (HER-ready) ---
        obs_dim = self._obs().shape[0]
        ag_dim = self._achieved_goal().shape[0]

        self.observation_space = spaces.Dict(
            {
                "observation": spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32),
                "achieved_goal": spaces.Box(low=-np.inf, high=np.inf, shape=(ag_dim,), dtype=np.float32),
                "desired_goal": spaces.Box(low=-np.inf, high=np.inf, shape=(ag_dim,), dtype=np.float32),
            }
        )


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

        a_offsets = self.get_offsets(self._achieved_goal_raw())
        d_offsets = self.get_offsets(self._desired_goal_raw())
        if len(a_offsets) != len(d_offsets):
            raise Exception()
        for idx in range(len(a_offsets)):
            a = a_offsets[idx]
            d = d_offsets[idx]
            if a != d:
                raise Exception()

        self._STAGE_ONE_HOT, self._POS, self._VEL, self._CONTACT, self._TIP_DIST, self._CUBE, self._TARGET = a_offsets

    # ----------------- helpers -----------------
    def _joint_qpos(self, j_id: int) -> float:
        adr = self.model.jnt_qposadr[j_id]
        return float(self.data.qpos[adr])

    def _joint_qvel(self, j_id: int) -> float:
        adr = self.model.jnt_dofadr[j_id]
        return float(self.data.qvel[adr])

    # def _joint_qpos_full(self, j_id: int) -> float:
    #     adr = self.model.jnt_qposadr[j_id]
    #     return float(self.data.qpos[adr:adr + 7])

    # def _joint_qvel_full(self, j_id: int) -> float:
    #     adr = self.model.jnt_dofadr[j_id]
    #     return float(self.data.qvel[adr:adr + 6])

    def _cube_free_qpos(self) -> np.ndarray:
        adr = self.model.jnt_qposadr[self.j_cube_free]
        return self.data.qpos[adr:adr + 7].copy()

    def _cube_free_qvel(self) -> np.ndarray:
        adr = self.model.jnt_dofadr[self.j_cube_free]
        return self.data.qvel[adr:adr + 6].copy()
    
    def _eef_pose_world(self) -> np.ndarray:
        sid = self.eef_site_id
        pos = self.data.site_xpos[sid].copy()  # (3,)

        # site_xmat: (9,) -> (3,3)
        mat = self.data.site_xmat[sid].reshape(3, 3)

        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, mat.ravel())  # quat = [w, x, y, z] в MuJoCo

        return np.concatenate([pos, quat])  # (7,)

    # def _eef_vel_world(self) -> np.ndarray:
    #     sid = self.eef_site_id
    #     v_lin = self.data.site_xvelp[sid].copy()  # (3,)
    #     v_ang = self.data.site_xvelr[sid].copy()  # (3,)
    #     return np.concatenate([v_lin, v_ang])     # (6,)

    def _eef_vel_world(self) -> np.ndarray:
        sid = self.eef_site_id

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, sid)

        qvel = self.data.qvel.copy()
        v_lin = jacp @ qvel
        v_ang = jacr @ qvel
        return np.concatenate([v_lin, v_ang])  # (6,)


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

    def _stage_onehot(self, stage) -> np.ndarray:
        oh = np.zeros(self.STAGE_SIZE, dtype=np.float32)
        oh[stage] = 1.0
        #oh[self.stage] = 1.0
        return oh
    
    def _one_hot_to_stage(self, one_hot: np.ndarray):
        if one_hot.ndim != 1:
            raise Exception()
        for stage in range(one_hot.shape[0]):
            if one_hot[stage] == 1.0:
                return stage
        raise Exception()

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
        eef_pose = self._eef_pose_world()
        eef_vel = self._eef_vel_world()
 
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
            eef_pose, eef_vel
            
        ], axis=0)

        return obs


    def _achieved_goal_raw(self) -> list[np.ndarray]:
        """Achieved goal includes current stage (as requested) + state features needed for dense HER reward."""
        cube = self._cube_pos().astype(np.float32)
        eef = self._eef_pos().astype(np.float32)
        target = self.target_pos
        #tip_dist = np.float32(self._grip_aperture())
        #v_norm = np.float32(np.linalg.norm(self._cube_linvel()))
        tip_dist = np.array([self._grip_aperture()], dtype=np.float32)
        vel = np.array([np.linalg.norm(self._cube_linvel())], dtype=np.float32)

        contact_l = (self._has_contact_with_cube(self.fing_l_tip_geom_id) or self._has_contact_with_cube(self.fing_l_leg_geom_id))
        contact_r = (self._has_contact_with_cube(self.fing_r_tip_geom_id) or self._has_contact_with_cube(self.fing_r_leg_geom_id))

        stage = self.stage #np.float32(self.stage)
        
        if self.stage in [self.REACH, self.GRASP]:
            pos = eef
        elif self.stage in [self.LIFT, self.MOVE]:
            pos = cube
        elif self.stage in  [self.PLACE, self.RELEASE]:
            pos = cube
            #vel = self._cube_linvel()
        else:
            raise Exception()
        contact = np.array([contact_l, contact_r], dtype=np.float32)

        return [self._stage_onehot(stage), pos, vel, contact, tip_dist, cube, target]


    def _achieved_goal(self) -> np.ndarray:
        r = self._achieved_goal_raw()
        return np.concatenate(r, 0)


    def _desired_goal_raw(self) -> list[np.ndarray] | np.ndarray:
        cube = self._cube_pos().astype(np.float32)
        tip_dist = np.array([self.grip_close_tip_dist], dtype=np.float32)
        vel = np.array([self.stable_vel], dtype=np.float32)
        contact = np.array([1.0, 1.0], dtype=np.float32)
        target = self.target_pos
        
        if self.stage == self.REACH:
            pos = cube
        elif self.stage == self.GRASP:
            pos = cube
            tip_dist = np.array([self.grip_close_tip_dist], dtype=np.float32)
        elif self.stage == self.LIFT:
            pos = cube.copy()
            pos[2] = self.lift_z
        elif self.stage == self.MOVE:
            pos = target.copy()
            pos[2] = self.lift_z 
        elif self.stage == self.PLACE:
            pos = target.copy()
            pos[2] = self.place_z_tol
        elif self.stage == self.RELEASE:
            pos = target.copy()
            pos[2] = self.place_z_tol
            tip_dist = np.array([0.10], dtype=np.float32)
        else:
            raise Exception()
        return [self._stage_onehot(self.RELEASE), pos, vel, contact, tip_dist, cube, target]


    def _desired_goal(self) -> np.ndarray:
        r = self._desired_goal_raw()
        return np.concatenate(r, 0)

    
    def get_offsets(self, arrays) -> list[int]: 
        s = 0
        result = [0]
        for a in arrays:
            s += a.shape[0]
            result.append(s)
        return result[: -1]
    
 
 

    def _compute_metric(self, _a: np.ndarray, _d: np.ndarray, stage) -> tuple[float, bool]:
        if (_a.ndim != 1) or (_d.ndim != 1):
            raise Exception()

        _cube = _a[self._CUBE: self._CUBE + 3]
        _target = _a[self._TARGET: self._TARGET + 3]
        _a_pos = _a[self._POS: self._POS + 3]
        _d_pos = _d[self._POS: self._POS + 3]

        
        stage_d = self._one_hot_to_stage(_d[self._STAGE_ONE_HOT: self._STAGE_ONE_HOT + self.STAGE_SIZE])

        achieved = False

        if stage == self.REACH:
            eef = _a_pos
            if stage == stage_d:
                cube = _d_pos
            else:
                cube = _cube
            dist = np.linalg.norm(eef - cube)
            reward = float(dist)
            if dist < self.reach_tol:
                achieved = True
            return reward, achieved
        

        elif stage == self.GRASP:
            eef = _a_pos
            tip_dist = _a[self._TIP_DIST]
            contact = _a[self._CONTACT: self._CONTACT + 2]
            if stage == stage_d:
                cube = _d_pos
                d_tip_dist = _d[self._TIP_DIST]
                d_contact = _d[self._CONTACT: self._CONTACT + 2]
            else:
                cube = _cube
                d_tip_dist = self.grip_close_tip_dist
                d_contact = [1, 1]
            # хотим: маленький tip_dist + куб около ладони
            reward = float(0.7 * np.linalg.norm(eef - cube) + 0.3 * max(0, tip_dist - d_tip_dist))
            
            achieved = ((contact[0] or (d_contact[0] == 0)) and (contact[1] or (d_contact[1] == 0)) and tip_dist < d_tip_dist)
            return reward, achieved

        elif stage == self.LIFT:
            # хотим поднять по z
            cube = _a_pos
            if stage == stage_d:
                lift_z = _d_pos[2]
            else:
                lift_z = self.lift_z
            reward = float(max(0.0, lift_z - cube[2]))
            achieved = cube[2] > lift_z
            return reward, achieved

        elif stage == self.MOVE:
            cube = _a_pos
            if stage == stage_d:
                dst_xy = _d_pos[: 2]
            else:
                dst_xy = _target[: 2]
            # хотим привести куб над целью (XY), сохраняя поднятие
            dxy = np.linalg.norm(cube[:2] - dst_xy)
            dz = max(0.0, self.lift_z - cube[2])
            reward = float(dxy + 0.5 * dz)
            achieved = (dxy < self.move_tol_xy) and (cube[2] > self.lift_z * 0.8)
            return reward, achieved

        elif stage == self.PLACE:
            # хотим опустить куб в цель (xy близко + z около place_z_tol)
            cube = _a_pos
            vel = _a[self._VEL]
            if stage == stage_d:
                dst_xy = _d_pos[: 2]
                dst_z = _d_pos[2]
                d_vel = _d[self._VEL]
            else:
                dst_xy = _target[: 2]
                dst_z = self.place_z_tol
                d_vel = self.stable_vel
            dxy = np.linalg.norm(cube[:2] - dst_xy)
            dz = max(cube[2] - dst_z, 0)
            reward = float(dxy + 0.5 * dz)
            achieved = (dxy < self.place_tol_xy) and (dz < 0.03) and (vel < d_vel)
            return reward, achieved

        elif stage == self.RELEASE:
            # хотим: раскрыть + стабильность
            aperture = _a[self._TIP_DIST]
            vel = _a[self._VEL]
            if stage == stage_d:
                d_aperture = _d[self._TIP_DIST]
                d_vel = _d[self._VEL]
            else:
                d_aperture = 0.10
                d_vel = 0
            reward = float(max(0.0, (d_aperture - aperture)) + 0.5 * max(vel - d_vel, 0)) 
            contact = _a[self._CONTACT: self._CONTACT + 2]
            dxy = np.linalg.norm(_a_pos[:2] - _d_pos[:2])
            no_contact = not (contact[0] or contact[1])
            opened = aperture > (self.grip_close_tip_dist + 0.02)
            achieved = (dxy < self.place_tol_xy) and no_contact and opened and (vel < self.stable_vel)
            return reward, achieved

        else:
            raise Exception()       



    def compute_reward(self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info):
        if (achieved_goal.ndim != 2) or (desired_goal.ndim != 2):
            raise Exception()
        result = []
        for i in range(achieved_goal.shape[0]):
            _a = achieved_goal[i]
            _d = desired_goal[i]
            _info = info[i]            
            stage = self._one_hot_to_stage(_a[self._STAGE_ONE_HOT: self._STAGE_ONE_HOT + self.STAGE_SIZE])
            rew = self._comp_reward(_a, _d, _info, stage)
            result.append(rew)
        result = np.array(result, dtype=np.float32)
        return result

    def _comp_reward(self, _a, _d, _info, stage, need_info = False):
        _metric, _achieved = self._compute_metric(_a, _d, stage)
        _reward = (_info["prev_metric"] - _metric) * self.progress_scale - _info["action_penalty"]
        if _achieved:
            _reward += self.stage_bonus[stage]
        if need_info:
            return _reward, _metric, _achieved
        return _reward


    def _obs_dict(self, achieved_goal, desired_goal) -> dict:
        return {
            "observation": self._obs(),
            "achieved_goal": achieved_goal,
            "desired_goal": desired_goal,
        }


    def _scale_action(self, a: np.ndarray) -> np.ndarray:
        # a in [-1,1] -> ctrlrange
        a = np.clip(a, -1.0, 1.0)
        mid = 0.5 * (self.ctrl_low + self.ctrl_high)
        half = 0.5 * (self.ctrl_high - self.ctrl_low)
        return (mid + half * a).astype(np.float32)

    # # ----------------- stage logic -----------------
    # def _metric_for_stage(self) -> float:
    #     cube = self._cube_pos()
    #     eef = self._eef_pos()
    #     tip_dist = self._grip_aperture()

    #     if self.stage == self.REACH:
    #         return float(np.linalg.norm(eef - cube))

    #     if self.stage == self.GRASP:
    #         # хотим: маленький tip_dist + куб около ладони
    #         return float(0.7 * np.linalg.norm(eef - cube) + 0.3 * tip_dist)

    #     if self.stage == self.LIFT:
    #         # хотим поднять по z
    #         return float(max(0.0, self.lift_z - cube[2]))

    #     if self.stage == self.MOVE:
    #         # хотим привести куб над целью (XY), сохраняя поднятие
    #         dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
    #         dz = max(0.0, self.lift_z - cube[2])
    #         return float(dxy + 0.5 * dz)

    #     if self.stage == self.PLACE:
    #         # хотим опустить куб в цель (xy близко + z около place_z_tol)
    #         dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
    #         dz = abs(cube[2] - self.place_z_tol)
    #         return float(dxy + 0.5 * dz)

    #     if self.stage == self.RELEASE:
    #         # хотим: раскрыть + стабильность
    #         aperture = tip_dist
    #         v = np.linalg.norm(self._cube_linvel())
    #         return float(max(0.0, (0.10 - aperture)) + 0.5 * v)

    #     return 0.0

    # def _check_stage_done(self) -> bool:
    #     cube = self._cube_pos()
    #     eef = self._eef_pos()
    #     tip_dist = self._grip_aperture()

    #     contact_l = self._has_contact_with_cube(self.fing_l_tip_geom_id) or self._has_contact_with_cube(self.fing_l_leg_geom_id)
    #     contact_r = self._has_contact_with_cube(self.fing_r_tip_geom_id) or self._has_contact_with_cube(self.fing_r_leg_geom_id)

    #     if self.stage == self.REACH:
    #         return np.linalg.norm(eef - cube) < self.reach_tol

    #     if self.stage == self.GRASP:
    #         # простое условие: есть контакты с обеих сторон и "челюсти" не слишком открыты
    #         return (contact_l and contact_r and tip_dist < self.grip_close_tip_dist)

    #     if self.stage == self.LIFT:
    #         return cube[2] > self.lift_z

    #     if self.stage == self.MOVE:
    #         dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
    #         return (dxy < self.move_tol_xy) and (cube[2] > self.lift_z * 0.8)

    #     if self.stage == self.PLACE:
    #         dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
    #         v = np.linalg.norm(self._cube_linvel())
    #         return (dxy < self.place_tol_xy) and (abs(cube[2] - self.place_z_tol) < 0.03) and (v < self.stable_vel)

    #     if self.stage == self.RELEASE:
    #         # раскрылись, контактов с кубом нет, куб стабилен в цели
    #         dxy = np.linalg.norm(cube[:2] - self.target_pos[:2])
    #         v = np.linalg.norm(self._cube_linvel())
    #         no_contact = not (contact_l or contact_r)
    #         opened = tip_dist > (self.grip_close_tip_dist + 0.02)
    #         return (dxy < self.place_tol_xy) and no_contact and opened and (v < self.stable_vel)

    #     return False

    # ----------------- gym api -----------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.steps = 0
        self.stage = self.REACH
        self.prev_metric = None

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

        achieved_goal = self._achieved_goal()
        desired_goal = self._desired_goal()
        metric, achieved = self._compute_metric(achieved_goal, desired_goal, self.stage)
        self.prev_metric = metric

        obs = self._obs_dict(achieved_goal, desired_goal)
        info = {"stage": self.stage, "is_success": False, "target": self.target_pos.copy()}
        return obs, info

    def step(self, action):
        self.steps += 1

        ctrl = self._scale_action(np.asarray(action, dtype=np.float32))
        self.data.ctrl[:] = ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        info = {
            "prev_metric": self.prev_metric,
            "action_penalty": self.action_penalty * np.sum(np.square(action))
        }
        achieved_goal = self._achieved_goal()
        desired_goal = self._desired_goal()


        # progress reward
        reward, metric, achieved = self._comp_reward(achieved_goal, desired_goal, info, self.stage, True)
        
        self.prev_metric = metric

        stage_advanced = False
        # stage transition + bonus
        if achieved:
            stage_advanced = True
            if self.stage < self.RELEASE:
                self.stage += 1
                # reset metric baseline after switch
                achieved_goal = self._achieved_goal()
                desired_goal = self._desired_goal()
                metric, achieved = self._compute_metric(achieved_goal, desired_goal, self.stage)
                self.prev_metric = metric

        terminated = False
        success = (self.stage == self.RELEASE) and achieved
        if success:
            terminated = True

        truncated = (self.steps >= self.max_steps)

        obs = self._obs_dict(achieved_goal, desired_goal)
        info = info | {
            "stage": self.stage,
            "stage_advanced": stage_advanced,
            "is_success": success,
            "target": self.target_pos.copy(),

            "term": terminated,
            "trunc": truncated,
        }

        self.last_step_info = info
        self.last_reward_params = {}

        

        self.last_reward_components = {
            "total": reward, "stage": self.stage,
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