import numpy as np
import gymnasium as gym
from gymnasium import spaces

import mujoco


def _name2id(model, objtype, name: str) -> int:
    return mujoco.mj_name2id(model, objtype, name)


class TouchCubeEnvHerM3(gym.Env):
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
        self.reach_tol = 0.07 #0.05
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

        # --- carry constraint ("carry above table") ---
        self.carry_z_min = self.lift_z * 0.8      # порог "над столом"
        self.carry_min_z = float("inf")           # будет сброшен при начале переноски
        self._carrying_active = False             # внутри текущей переноски?    


        a_offsets = self.get_offsets(self._achieved_goal_raw())
        d_offsets = self.get_offsets(self._desired_goal_raw())
        if len(a_offsets) != len(d_offsets):
            raise Exception()
        for idx in range(len(a_offsets)):
            a = a_offsets[idx]
            d = d_offsets[idx]
            if a != d:
                raise Exception()          


        self._STAGE_ONE_HOT, self._GRIP_POS, self._CUBE_POS, self._CUBE_VEL, self._CONTACT, self._TIP_DIST, self._CARRY_MIN_Z = a_offsets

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

    def _eef_pose_world(self) -> np.ndarray:
        sid = self.eef_site_id
        pos = self.data.site_xpos[sid].copy()  # (3,)

        # site_xmat: (9,) -> (3,3)
        mat = self.data.site_xmat[sid].reshape(3, 3)

        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat, mat.ravel())  # quat = [w, x, y, z] в MuJoCo

        return np.concatenate([pos, quat])  # (7,)


    def _eef_vel_world(self) -> np.ndarray:
        sid = self.eef_site_id

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, sid)

        qvel = self.data.qvel.copy()
        v_lin = jacp @ qvel
        v_ang = jacr @ qvel
        return np.concatenate([v_ang, v_lin])  # (6,)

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

        eef_qpos = self._eef_pose_world()
        eef_qvel = self._eef_vel_world()

        tip_l, tip_r = self._tip_pos()
        tip_l = tip_l.astype(np.float32)
        tip_r = tip_r.astype(np.float32)

        aperture = np.array([self._grip_aperture()], dtype=np.float32)

        obs = np.concatenate([
            qpos, qvel,
            aperture,
            cube_qpos, cube_qvel,
            eef_qpos, eef_qvel, 
            tip_l, tip_r,
            self.target_pos.astype(np.float32),
            self._stage_onehot(self.stage),
        ], axis=0)

        return obs


    def _achieved_goal_raw(self) -> list[np.ndarray]:
        """
        Fixed-semantics achieved_goal for HER:
        [stage_onehot(6), grip_pos(3), cube_pos(3), cube_vel_norm(1), contact(2), tip_dist(1), carry_min_z(1)]
        where:
        - grip_pos = center between finger tips (better than eef site for reach/grasp)
        - carry_min_z = minimal cube z observed while carrying (tracked in env; fallback = current cube z)
        """
        # positions
        cube = self._cube_pos().astype(np.float32)
        tip_l, tip_r = self._tip_pos()
        grip = (0.5 * (tip_l + tip_r)).astype(np.float32)

        # scalar features
        tip_dist = np.array([self._grip_aperture()], dtype=np.float32)
        vel = np.array([np.linalg.norm(self._cube_linvel())], dtype=np.float32)

        # contacts (0/1 floats)
        contact_l = (
            self._has_contact_with_cube(self.fing_l_tip_geom_id)
            or self._has_contact_with_cube(self.fing_l_leg_geom_id)
        )
        contact_r = (
            self._has_contact_with_cube(self.fing_r_tip_geom_id)
            or self._has_contact_with_cube(self.fing_r_leg_geom_id)
        )
        contact = np.array([float(contact_l), float(contact_r)], dtype=np.float32)

        # stage one-hot
        stage = self.stage
        stage_oh = self._stage_onehot(stage)

        # "carry history" feature (must be updated in step(); fallback is current cube z)
        # carry_min_z_val = getattr(self, "carry_min_z", float(cube[2]))
        # carry_min_z = np.array([carry_min_z_val], dtype=np.float32)

        # вместо getattr(...)
        if getattr(self, "_carrying_active", False):
            carry_min_z_val = float(self.carry_min_z)
        else:
            carry_min_z_val = float(cube[2])  # важно: не inf
        carry_min_z = np.array([carry_min_z_val], dtype=np.float32)


        return [stage_oh, grip, cube, vel, contact, tip_dist, carry_min_z]



    def _achieved_goal(self) -> np.ndarray:
        r = self._achieved_goal_raw()
        return np.concatenate(r, 0)


    def _desired_goal_raw(self) -> list[np.ndarray]:
        """
        Default task goal = RELEASE:
        - cube_pos -> target_pos
        - no contact
        - gripper opened
        - low velocity
        - carry_min_z must be >= carry_z_min (so "carried above table" becomes a hard requirement)
        """
        stage_oh = self._stage_onehot(self.RELEASE)

        # grip_pos in desired_goal is not used for RELEASE metric; keep shape consistent
        grip_goal = np.zeros(3, dtype=np.float32)

        cube_goal = self.target_pos.astype(np.float32)

        vel_goal = np.array([self.stable_vel], dtype=np.float32)

        # For RELEASE we require "no contact":
        contact_goal = np.array([0.0, 0.0], dtype=np.float32)

        # For RELEASE we require "opened":
        open_thr = self.grip_close_tip_dist + 0.03  # opened check uses +0.02 in metric
        tip_goal = np.array([open_thr], dtype=np.float32)

        # Carry constraint threshold (set this in __init__, e.g. self.carry_z_min = self.lift_z * 0.8)
        carry_goal = np.array([getattr(self, "carry_z_min", self.lift_z * 0.8)], dtype=np.float32)

        return [stage_oh, grip_goal, cube_goal, vel_goal, contact_goal, tip_goal, carry_goal]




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
 
 

    def _compute_metric(
        self,
        _a: np.ndarray,
        _d: np.ndarray,
        stage_a: int,
        stage_d: int,
        info: dict
    ) -> tuple[int, bool]:
        """
        Returns:
        (first_failed_stage_or_last_checked, achieved_bool)

        Expects fixed goal layout:
        self._STAGE_ONE_HOT
        self._GRIP_POS
        self._CUBE_POS
        self._CUBE_VEL
        self._CONTACT
        self._TIP_DIST
        self._CARRY_MIN_Z

        (You must set these indices from get_offsets() in __init__.)
        """
        if (_a.ndim != 1) or (_d.ndim != 1):
            raise Exception()

        # parse achieved
        a_grip = _a[self._GRIP_POS: self._GRIP_POS + 3]
        a_cube = _a[self._CUBE_POS: self._CUBE_POS + 3]
        a_vel = float(_a[self._CUBE_VEL])  # scalar
        a_contact = _a[self._CONTACT: self._CONTACT + 2]
        a_tip = float(_a[self._TIP_DIST])  # scalar
        a_carry_min_z = float(_a[self._CARRY_MIN_Z])  # scalar

        # parse desired
        d_grip = _d[self._GRIP_POS: self._GRIP_POS + 3]  # usually unused except when stage_d==REACH and you want it
        d_cube = _d[self._CUBE_POS: self._CUBE_POS + 3]
        d_vel = float(_d[self._CUBE_VEL])
        d_contact = _d[self._CONTACT: self._CONTACT + 2]
        d_tip = float(_d[self._TIP_DIST])
        d_carry_min_z = float(_d[self._CARRY_MIN_Z])

        target = info["target"].astype(np.float32)  # constant task target

        def _req_binary(actual01: float, desired01: float) -> bool:
            """If desired==1 -> require actual==1. If desired==0 -> ignore (or require 0 depending on stage)."""
            return (desired01 < 0.5) or (actual01 > 0.5)

        for stage in range(stage_a, stage_d + 1):
            achieved = False

            if stage == self.REACH:
                # Goal for REACH: bring gripper close to cube (or to desired cube pos if stage_d==REACH)
                cube_goal = d_cube if stage_d == self.REACH else a_cube
                dist = np.linalg.norm(a_grip - cube_goal)
                achieved = (dist < self.reach_tol)

            elif stage == self.GRASP:
                # Goal for GRASP: both contacts + sufficiently closed
                if stage_d == self.GRASP:
                    req_contact = d_contact
                    req_tip = d_tip
                else:
                    req_contact = np.array([1.0, 1.0], dtype=np.float32)
                    req_tip = float(self.grip_close_tip_dist)

                contact_ok = _req_binary(a_contact[0], req_contact[0]) and _req_binary(a_contact[1], req_contact[1])
                tip_ok = (a_tip < req_tip)
                achieved = contact_ok and tip_ok

            elif stage == self.LIFT:
                # Goal for LIFT: cube z above threshold (or desired z if stage_d==LIFT)
                lift_z = float(d_cube[2]) if stage_d == self.LIFT else float(self.lift_z)
                achieved = (a_cube[2] > lift_z)

            elif stage == self.MOVE:
                # Goal for MOVE: cube XY near target (or desired XY if stage_d==MOVE) AND "carried above table"
                dst_xy = d_cube[:2] if stage_d == self.MOVE else target[:2]
                dxy = np.linalg.norm(a_cube[:2] - dst_xy)

                carry_z_min = float(getattr(self, "carry_z_min", self.lift_z * 0.8))
                z_ok_now = (a_cube[2] > carry_z_min)
                z_ok_history = (a_carry_min_z >= carry_z_min)  # strict: never dipped below while carrying

                achieved = (dxy < self.move_tol_xy) and z_ok_now and z_ok_history

            elif stage == self.PLACE:
                # Goal for PLACE: cube XY near target, and Z not above desired (drop down), and low velocity
                if stage_d == self.PLACE:
                    dst_xy = d_cube[:2]
                    dst_z = float(d_cube[2])
                    vel_thr = d_vel
                else:
                    dst_xy = target[:2]
                    dst_z = float(self.place_z_tol)
                    vel_thr = float(self.stable_vel)

                dxy = np.linalg.norm(a_cube[:2] - dst_xy)
                dz = max(a_cube[2] - dst_z, 0.0)
                achieved = (dxy < self.place_tol_xy) and (dz < 0.03) and (a_vel < vel_thr)

            elif stage == self.RELEASE:
                # Goal for RELEASE: cube near target XY + no contact + opened + low velocity + carry constraint satisfied
                dxy = np.linalg.norm(a_cube[:2] - d_cube[:2])  # desired cube is the target

                # "no contact" if desired_contact == 0; ignore if desired_contact == 1 (useful for chaining)
                no_contact = True
                if d_contact[0] < 0.5:
                    no_contact = no_contact and (a_contact[0] < 0.5)
                if d_contact[1] < 0.5:
                    no_contact = no_contact and (a_contact[1] < 0.5)

                opened = (a_tip > (self.grip_close_tip_dist + 0.02)) and (a_tip > d_tip - 1e-6)
                stable = (a_vel < d_vel)

                carry_ok = (a_carry_min_z >= d_carry_min_z - 1e-6)

                achieved = (dxy < self.place_tol_xy) and no_contact and opened and stable and carry_ok

            else:
                raise Exception(f"Unknown stage: {stage}")

            if not achieved:
                return stage, False

        return stage_d, True



    def compute_reward(self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info):
        if (achieved_goal.ndim != 2) or (desired_goal.ndim != 2):
            raise Exception()
        result = []
        # if achieved_goal.shape[0] > 1:
        #     print("xxx")
        for i in range(achieved_goal.shape[0]):
            _a = achieved_goal[i]
            _d = desired_goal[i]
            _info = info[i]            
            stage = self._one_hot_to_stage(_a[self._STAGE_ONE_HOT: self._STAGE_ONE_HOT + self.STAGE_SIZE])
            stage_d = self._one_hot_to_stage(_d[self._STAGE_ONE_HOT: self._STAGE_ONE_HOT + self.STAGE_SIZE])
            rew = self._comp_reward(_a, _d, _info, stage, stage_d)
            result.append(rew)
        result = np.array(result, dtype=np.float32)
        return result

    def _comp_reward(self, _a, _d, _info, stage_a, stage_d, need_info = False):
        _stage, _achieved = self._compute_metric(_a, _d, stage_a, stage_d, _info)
        if _achieved:
            _reward = 0
        else:
            _reward = -1
        _reward += -0*_info["action_penalty"]
        if need_info:
            return _reward, _stage, _achieved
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


    # ----------------- gym api -----------------
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.steps = 0
        self.stage = self.REACH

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

        # --- carry constraint ("carry above table") ---
        self.carry_z_min = self.lift_z * 0.8      # порог "над столом"
        self.carry_min_z = float("inf")           # будет сброшен при начале переноски
        self._carrying_active = False             # внутри текущей переноски?            

        achieved_goal = self._achieved_goal()
        self.desired_goal = self._desired_goal()

        obs = self._obs_dict(achieved_goal, self.desired_goal)
        info = {"stage": self.stage, "is_success": False, "target": self.target_pos.copy()}
        return obs, info

    def step(self, action):
        self.steps += 1

        ctrl = self._scale_action(np.asarray(action, dtype=np.float32))
        self.data.ctrl[:] = ctrl

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        info = {
            "target": self.target_pos,
            "eef": self._eef_pos(),
            "cube": self._cube_pos(),            
            "action_penalty": self.action_penalty * np.sum(np.square(action))
        }

        # --- update carry tracking (must happen before achieved_goal is built) ---
        stage_before = self.stage  # stage BEFORE you update it via reward/stage machine

        cube_z = float(self._cube_pos()[2])
        tip_dist = float(self._grip_aperture())

        contact_l = (
            self._has_contact_with_cube(self.fing_l_tip_geom_id)
            or self._has_contact_with_cube(self.fing_l_leg_geom_id)
        )
        contact_r = (
            self._has_contact_with_cube(self.fing_r_tip_geom_id)
            or self._has_contact_with_cube(self.fing_r_leg_geom_id)
        )

        # define "carrying": both contacts + gripper closed enough
        carrying = bool(contact_l and contact_r and (tip_dist < self.grip_close_tip_dist))

        # only care about "carry above table" during transport stages
        track_window = (stage_before in [self.GRASP, self.LIFT, self.MOVE])

        if track_window and carrying:
            if not self._carrying_active:
                # start of carrying segment: reset min to current z
                self._carrying_active = True
                self.carry_min_z = cube_z
            else:
                self.carry_min_z = min(self.carry_min_z, cube_z)

        elif track_window and self._carrying_active and (not carrying):
            # lost grasp during transport -> mark as failed hard (so final carry check cannot pass)
            self._carrying_active = False
            self.carry_min_z = -1e6


        achieved_goal = self._achieved_goal()

        # progress reward
        reward, self.stage, achieved = self._comp_reward(achieved_goal, self.desired_goal, info, self.stage, self.RELEASE, need_info=True)

        if achieved:
            print("achieved", self.stage)

        terminated = False
        success = (self.stage == self.RELEASE) and achieved
        if success:
            terminated = True

        truncated = (self.steps >= self.max_steps)

        obs = self._obs_dict(achieved_goal, self.desired_goal)
        info = info | {
            "stage": self.stage,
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