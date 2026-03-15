import numpy as np
import gymnasium as gym
from gymnasium import spaces

import mujoco
import cv2


def _name2id(model, objtype, name: str) -> int:
    return mujoco.mj_name2id(model, objtype, name)

import geom_aabb
from multi_camera_history import MultiCameraHistory


class PickAndPlaceHerM(gym.Env):
    """
    MuJoCo env для XML: arm_3dof_touch_cube
    - действия: 4D (yaw, pitch, elbow, grip) -> target positions для position actuators
    - dense reward: машина состояний + progress (reach->grasp->lift->move->place->release)
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    STAGE_SIZE = 2
    FINAL = 1


    def __init__(
        self,
        xml_path: str,
        frame_skip: int = 10,
        max_steps: int = 300,
        seed: int | None = None,
        render_mode: str | None = None,
        use_delta_actions = False,
        task = "place",
        use_camera_obs = False,
        cameras_hw=(128,128),
        visualization_hw=(480, 640)
    ):
        super().__init__()
        

        self.xml_path = xml_path
        self.frame_skip = int(frame_skip)
        self.max_steps = int(max_steps)
        self.render_mode = render_mode
        self.use_delta_actions = use_delta_actions
        self.use_camera_obs = use_camera_obs
        self.H, self.W = cameras_hw
        self.task = task

        self.rng = np.random.default_rng(seed)

        # --- Load model ---
        self.model = mujoco.MjModel.from_xml_path(self.xml_path)
        self.data = mujoco.MjData(self.model)

        self.renderer = mujoco.Renderer(self.model, height=self.H, width=self.W)
        self.main_renderer = mujoco.Renderer(self.model, height=visualization_hw[0], width=visualization_hw[1])
        self.cameras = ["camera_top", "camera_side"]
        self.camera_history = MultiCameraHistory(self.cameras, history_sec=2.0)
        self.prev_frame_dt = 0.08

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

        target_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target_mocap")
        self.target_mocap_id = self.model.body_mocapid[target_bid]     
        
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

        if self.use_delta_actions:
            # вместо/вместе с _scale_action
            self.ctrl_target = np.zeros(4, dtype=np.float32)

            # максимальное приращение за один step() (подбирается)
            # для углов (рад) и для грипа (в единицах ctrlrange)
            self.delta_max = 2*np.array([0.04, 0.04, 0.04, 0.06], dtype=np.float32)

        # SB3 обычно удобнее [-1,1] actions
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)


        # stage machine state
        self.steps = 0
        self.target_pos = np.zeros(3, dtype=np.float32)
        self.stage = 0


        # Observation: (arm qpos/qvel) + (grip aperture) + cube pose/vel + eef pos + target pos + stage onehot
        #obs_dim = self._obs().shape[0]
        #self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        # --- Observation spaces (HER-ready) ---
        obs_dim = self._obs().shape[0]
        ag_dim = self._achieved_goal().shape[0]

        if use_camera_obs:
            obs_dim += len(self.cameras)

        obs_space =  {
            "observation": spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32),
            "achieved_goal": spaces.Box(low=-np.inf, high=np.inf, shape=(ag_dim,), dtype=np.float32),
            "desired_goal": spaces.Box(low=-np.inf, high=np.inf, shape=(ag_dim,), dtype=np.float32),


            "privileged_cube_state": spaces.Box(low=-np.inf, high=np.inf, shape=(13,), dtype=np.float32),
        }

        for k in self.cameras:
            obs_space[k] = spaces.Box(low=0, high=255, shape=(3, self.H, self.W), dtype=np.uint8)
            obs_space[k + "_prev"] = spaces.Box(low=0, high=255, shape=(3, self.H, self.W), dtype=np.uint8)
        

        self.observation_space = spaces.Dict(obs_space)        

        # thresholds (подбираются, но эти обычно “заводятся”)
        self.reach_tol = 0.05 #0.05
        self.grip_close_tip_dist = 0.075
        self.lift_z = 0.10
        self.move_tol_xy = 0.06
        self.place_tol_xy = 0.05
        self.place_z_tol = 0.03 #0.055  # центр куба около z~0.05 в твоём xml
        self.stable_vel = 0.15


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

        self._POS, = a_offsets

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

        if not self.use_camera_obs:
            cube_qpos = self._cube_free_qpos().astype(np.float32)   # (x,y,z,qw,qx,qy,qz)
            cube_qvel = self._cube_free_qvel().astype(np.float32)   # (wx,wy,wz,vx,vy,vz)

        eef_qpos = self._eef_pose_world()
        eef_qvel = self._eef_vel_world()

        tip_l, tip_r = self._tip_pos()
        tip_l = tip_l.astype(np.float32)
        tip_r = tip_r.astype(np.float32)

        aperture = np.array([self._grip_aperture()], dtype=np.float32)

        obs = [
            qpos, qvel,
            aperture]
        if not self.use_camera_obs:
            obs = obs + [cube_qpos, cube_qvel]
        obs = obs + [
            eef_qpos, eef_qvel, 
            tip_l, tip_r,
            self.target_pos.astype(np.float32),
            self._stage_onehot(self.stage),
        ]
        obs = np.concatenate(obs, axis=0)

        return obs


    def _achieved_goal_raw(self) -> list[np.ndarray]:
        """Achieved goal includes current stage (as requested) + state features needed for dense HER reward."""
        cube = self._cube_pos().astype(np.float32)        
        return [cube, ]


    def _achieved_goal(self) -> np.ndarray:
        r = self._achieved_goal_raw()
        return np.concatenate(r, 0)


    def _desired_goal_raw(self) -> list[np.ndarray] | np.ndarray:
        return [self.target_pos.copy(), ]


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
 

    def _compute_metric(self, _a: np.ndarray, _d: np.ndarray, info: dict) -> tuple[float, bool]:
        if (_a.ndim != 1) or (_d.ndim != 1):
            raise Exception()

        _a_cube = _a[self._POS: self._POS + 3]
        _d_cube = _d[self._POS: self._POS + 3]
        #dist = np.linalg.norm(_a_cube - _d_cube)
        #achieved = (dist < self.reach_tol)

        #vel = info["velocity"]
        # d_vel = _d[self._VEL]

        # dst_xy = _d_cube[: 2]
        # dst_z = _d_cube[2]
        
        # dxy = np.linalg.norm(_a_cube[:2] - dst_xy)
        # dz = max(_a_cube[2] - dst_z, 0)
        # achieved = (dxy < self.place_tol_xy) and (dz < 0.03) and (vel < self.stable_vel) #(vel - d_vel < self.stable_vel)

        # dist = np.linalg.norm(_a_cube - _d_cube)
        # achieved = (dist < self.reach_tol) and (vel < self.stable_vel)


        dist_xy = np.linalg.norm(_a[:2]-_d[:2])
        if self.task == "place":
            dist_z  = abs(_a[2]-_d[2])
            z_ok = (dist_z < 0.03)
            achieved = (dist_xy < self.place_tol_xy) and  z_ok #and (vel < self.stable_vel)  # или без Z на старте
        elif self.task == "lift":
            eps = 0.001
            #dist_z  = abs(_a[2]-_d[2])
            #z_ok = (dist_z < 0.03) and (info["min_z"] > 1e-3)            
            z_ok = (_a[2] > _d[2] - 0.015) and (_a[2] < _d[2] + 0.1) and (info["min_z"] > 1e-3) and (_a[2] > 0.04)
            achieved = (dist_xy < 0.15) and  z_ok #and (vel < self.stable_vel)  # или без Z на старте
        else:
            raise Exception()
        


        if achieved:
            stage = 1
        else:
            stage = 0
        return stage, achieved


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

            rew = self._comp_reward(_a, _d, _info, 0, 1)
            result.append(rew)
        result = np.array(result, dtype=np.float32)
        return result

    def _comp_reward(self, _a, _d, _info, stage_a, stage_d, need_info = False):
        _stage, _achieved = self._compute_metric(_info["cube"], _d, _info)
        if _achieved:
            _reward = 0
        else:
            _reward = -1
        _reward += -0*_info["action_penalty"]
        if need_info:
            return _reward, _stage, _achieved
        return _reward


    def render_cameras(self, raw_images=False):
        r = {}
        for k in self.cameras:
            self.renderer.update_scene(self.data, camera=k)
            im = self.renderer.render()
            if not raw_images:
                im = np.transpose(im, (2,0,1))   # (3,H,W)
            r[k] = im
        return r


    def _obs_dict(self, achieved_goal, desired_goal) -> dict:
        observation = self._obs()
        obs = {            
            "achieved_goal": achieved_goal,
            "desired_goal": desired_goal,
        }    
        deltas = [] 
        if self.use_camera_obs:
            for k in self.cameras:
                obs[k] = self.camera_history.get_current(k)
                obs[k + "_prev"], d1 = self.camera_history.get_past_frame_and_dt(k, self.prev_frame_dt)
                deltas += [d1]
            observation = np.concatenate([observation, np.array(deltas, dtype=observation.dtype)], -1)
            cube_qpos = self._cube_free_qpos().astype(np.float32)   # (x,y,z,qw,qx,qy,qz)
            cube_qvel = self._cube_free_qvel().astype(np.float32)   # (wx,wy,wz,vx,vy,vz)
            obs["privileged_cube_state"] = np.concatenate([cube_qpos, cube_qvel], -1)   
        obs["observation"] = observation         
        return obs


    def _scale_action(self, a: np.ndarray) -> np.ndarray:
        # a in [-1,1] -> ctrlrange
        a = np.clip(a, -1.0, 1.0)
        mid = 0.5 * (self.ctrl_low + self.ctrl_high)
        half = 0.5 * (self.ctrl_high - self.ctrl_low)
        return (mid + half * a).astype(np.float32)
    
    def save_camera_images_if_need(self):
        if self.use_camera_obs:
            frames = self.render_cameras()
            self.camera_history.push(float(self.data.time), frames)


    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.steps = 0
        mujoco.mj_resetData(self.model, self.data)
        self.camera_history.reset()

        def set_joint(j_id, val):
            adr = self.model.jnt_qposadr[j_id]
            self.data.qpos[adr] = val

        # --- fixed/nominal pose (как у тебя) ---
        set_joint(self.j_yaw, 0.0)
        set_joint(self.j_pitch, -1.17)
        set_joint(self.j_elbow, 1.73)

        # лучше стартовать более открытым хватом (0.35 может быть уже "поджат")
        # если не уверен — просто увеличь чуть-чуть
        set_joint(self.j_finger_l, 0.25)

        mujoco.mj_forward(self.model, self.data)
        self.save_camera_images_if_need()

        # --- spawn cube near eef (ключевой фикс) ---
        eef = self._eef_pos()  # world pos
        cube_adr = self.model.jnt_qposadr[self.j_cube_free]

        # радиус "рядом с рукой": подбери (0.05..0.10 обычно ок)
        r = 0.07
        x = float(self.rng.uniform(eef[0] - r, eef[0] + r))
        y = float(self.rng.uniform(eef[1] - r, eef[1] + r))

        # клип к твоей рабочей зоне (оставил твои границы)
        x = float(np.clip(x, 0.32, 0.48))
        y = float(np.clip(y, -0.10, 0.10))

        if self.task == "place":
            z = 0.03 #0.03/2
        elif self.task == "lift":
            z = 0.03 #/2
        else:
            raise Exception()
        self.data.qpos[cube_adr:cube_adr + 3] = np.array([x, y, z], dtype=np.float64)
        self.data.qpos[cube_adr + 3:cube_adr + 7] = np.array([1, 0, 0, 0], dtype=np.float64)

        cube_dof = self.model.jnt_dofadr[self.j_cube_free]
        self.data.qvel[cube_dof:cube_dof + 6] = 0.0

        # --- spawn target far enough from cube ---
        cube_xy = np.array([x, y], dtype=np.float32)

        # можно сделать чуть мягче, чем 0.12, чтобы задача была проходимее
        min_sep = max(2.0 * self.place_tol_xy, 0.08)

        if self.task == "place":
            tx_low, tx_high = 0.28, 0.55
            ty_low, ty_high = -0.18, 0.18

            for _ in range(200):
                tx = self.rng.uniform(tx_low, tx_high)
                ty = self.rng.uniform(ty_low, ty_high)
                if np.linalg.norm(np.array([tx, ty], dtype=np.float32) - cube_xy) >= min_sep:
                    break
            else:
                tx = float(np.clip(x + min_sep, tx_low, tx_high))
                ty = float(np.clip(y,         ty_low, ty_high))

            tz = 0.03/2 #self.place_z_tol
        elif self.task == "lift":
            tx = x
            ty = y
            tz = self.rng.uniform(0.09, 0.09 + 0.03)
            self.rng
        else:
            raise Exception()
        self.target_pos = np.array([tx, ty, tz], dtype=np.float32)
        self.data.mocap_pos[self.target_mocap_id] = self.target_pos

        mujoco.mj_forward(self.model, self.data)
        self.save_camera_images_if_need()

        if self.use_delta_actions:
            # ctrl для position actuators обычно равен целевым joint position
            self.ctrl_target = np.array([
                self._joint_qpos(self.j_yaw),
                self._joint_qpos(self.j_pitch),
                self._joint_qpos(self.j_elbow),
                self._joint_qpos(self.j_finger_l),
            ], dtype=np.float32)

            self.ctrl_target = np.clip(self.ctrl_target, self.ctrl_low, self.ctrl_high)
            self.data.ctrl[:] = self.ctrl_target            

        self.stage = 0
        achieved_goal = self._achieved_goal()
        self.desired_goal = self._desired_goal()

        self.max_z = self._cube_pos()[2]

        obs = self._obs_dict(achieved_goal, self.desired_goal)
        info = {"stage": self.stage, "is_success": False, "target": self.target_pos.copy()}

       
        return obs, info

    def step(self, action):
        self.steps += 1

        if not self.use_delta_actions:
            ctrl = self._scale_action(np.asarray(action, dtype=np.float32))
            self.data.ctrl[:] = ctrl
            action_penalty = self.action_penalty * np.sum(np.square(action))
        else:
            a = np.asarray(action, dtype=np.float32)
            a = np.clip(a, -1.0, 1.0)

            delta = a * self.delta_max
            #self.ctrl_target = np.clip(self.ctrl_target + delta, self.ctrl_low, self.ctrl_high)
            alpha = 0.2
            self.ctrl_target = (1-alpha)*self.ctrl_target + alpha*np.clip(self.ctrl_target + delta, self.ctrl_low, self.ctrl_high)


            self.data.ctrl[:] = self.ctrl_target            

            action_penalty = self.action_penalty * float(np.sum(delta**2))

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        mn, mx = geom_aabb.geom_aabb_world(self.model, self.data, self.cube_geom_id)

        info = {
            "target": self.target_pos,
            "eef": self._eef_pos(),
            "cube": self._cube_pos(),            
            "action_penalty": action_penalty,
            "min_z": float(mn[2])
            
        }
        achieved_goal = self._achieved_goal()

        # progress reward
        reward, self.stage, achieved = self._comp_reward(achieved_goal, self.desired_goal, info, self.stage, self.FINAL, need_info=True)

        terminated = False
        success = (self.stage == self.FINAL) and achieved
        if success:
            terminated = True

        self.max_z = max(self.max_z, self._cube_pos()[2])    

        truncated = (self.steps >= self.max_steps)

        if truncated:
            pass

        # if truncated:
        #     print("trunc", np.linalg.norm(self._cube_pos() - self.target_pos))
        if achieved and not success:
            print("stage err")

        if np.linalg.norm(self._cube_pos() - self.target_pos) < 0.03 and not success:
            print("ach err")

        self.save_camera_images_if_need()

        obs = self._obs_dict(achieved_goal, self.desired_goal)
        info = info | {
            "stage": self.stage,
            "is_success": success,
            "target": self.target_pos.copy(),
            "term": terminated,
            "trunc": truncated,
            "stats/max_z": self.max_z
        }

        self.last_step_info = info
        self.last_reward_params = {}

        self.last_reward_components = {
            "total": reward, "stage": self.stage,
        }

        return obs, reward, terminated, truncated, info

    def render_with_cameras(self):
        self.main_renderer.update_scene(self.data)
        r = self.main_renderer.render()
        row = [r]
        #camera_imgs = self.render_cameras(raw_images=True)
        for k in self.cameras:
            im = self.camera_history.get_current(k)
            im_prev, dt = self.camera_history.get_past_frame_and_dt(k, self.prev_frame_dt)
            alpha = 0.3
            im = (im.astype(np.float32)*(1 - alpha) + im_prev.astype(np.float32)*alpha)
            im = np.transpose(im, (1,2,0))
            im = im.clip(0, 255).astype(np.uint8)
            h, w, _ = im.shape
            W = int(w*r.shape[0]/h)
            im = cv2.resize(im, (W, r.shape[0]), interpolation=cv2.INTER_AREA)
            row.append(im)
        r = np.concatenate(row, 1)
        return r

    def render(self, render_mode=None):
        # Минимально: если хочешь, можно подключить mujoco.viewer (зависит от окружения)
        # Для обучения рендер обычно выключают.
        if render_mode is None:
            render_mode = self.render_mode
        if render_mode == "human":
            try:
                import mujoco.viewer
                if self._viewer is None:
                    self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
                self._viewer.sync()
            except Exception:
                pass
        elif render_mode == "rgb":
            return self.render_with_cameras()
        else:
            raise NotImplementedError()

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