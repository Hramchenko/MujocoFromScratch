# -*- coding: utf-8 -*-
"""
Grasp–Lift–Hold task wrapper on top of the shared training pipeline.
Depends on: pick_and_place/touch_the_cube_wgripper_base.py
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco  # only for mj_name2id

# импортируем общий пайплайн/аргпарсер/базовую среду
from touch_the_cube_dense_v2_vectorized import (
    TouchCube3DOF,
    train_sac_her, demo_sac_her,
    build_argparser,                   # базовый парсер со всеми общими флагами
)

# ---------- ЗАДАЧНАЯ ОБЁРТКА: GRASP → LIFT → HOLD ----------
class GraspLiftHoldHER(gym.Env):
    """
    GoalEnv-совместимая обёртка:
      observation: base.observation_space
      achieved_goal: текущая позиция КУБА (R^3)
      desired_goal:  позиция цели (x,y — точка спавна куба; z — +lift_delta)
    compute_reward: 0 / -1 по попаданию в XY-окно и порогу по Z
    """
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        base_env: TouchCube3DOF,
        *,
        # геометрия и логика успеха
        lift_delta: float = 0.06,
        hold_steps: int = 15,
        xy_tol: float = 0.07,
        require_pinch: bool = True,
        # потенциал/штрафы (имена совпадают с базовыми, чтобы прокинуть args как есть)
        gamma: float = 0.98,
        w_dist: float = 4.0, dist_cap: float = 0.10,
        w_top: float = 1.6, top_margin: float = 0.03,
        w_elbow: float = 1.0, elbow_margin: float = 0.06,
        act_l2: float = 1e-3, act_rate_l2: float = 5e-3,
        action_smooth: float = 0.85, action_scale_mul: float = 0.95,
        ignore_base_termination: bool = True,
        # добавки к потенциалу, специфичные для этой задачи
        w_lift: float = 1.0, w_pinch: float = 0.3,
        # «прокидываемые» штрафы из base.info
        lambda_posture: float = 1.0, lambda_energy: float = 1.0, lambda_floor: float = 1.0,
        w_push_contact: float = 1.0, w_push_disp: float = 10.0, w_push_vel: float = 0.5,
        lambda_limit: float = 1e-3, limit_width: float = 0.15, time_penalty_scale: float = 1.0,
    ):
        super().__init__()
        self.base = base_env
        self.gamma = float(gamma)

        # базовые потенциалы / параметры
        self.w_dist, self.dist_cap = float(w_dist), float(dist_cap)
        self.w_top, self.top_margin = float(w_top), float(top_margin)
        self.w_elbow, self.elbow_margin = float(w_elbow), float(elbow_margin)

        # управление/регуляризации
        self.act_l2, self.act_rate_l2 = float(act_l2), float(act_rate_l2)
        self.action_smooth, self.action_scale_mul = float(action_smooth), float(action_scale_mul)
        self.ignore_base_termination = bool(ignore_base_termination)

        # веса внешних штрафов
        self.lambda_posture, self.lambda_energy, self.lambda_floor = float(lambda_posture), float(lambda_energy), float(lambda_floor)
        self.w_push_contact, self.w_push_disp, self.w_push_vel = float(w_push_contact), float(w_push_disp), float(w_push_vel)
        self.lambda_limit, self.limit_width = float(lambda_limit), float(limit_width)
        self.time_penalty_scale = float(time_penalty_scale)

        # параметры задачи
        self.lift_delta, self.hold_steps, self.xy_tol = float(lift_delta), int(hold_steps), float(xy_tol)
        self.require_pinch = bool(require_pinch)
        self.w_lift, self.w_pinch = float(w_lift), float(w_pinch)

        # тех. поля
        self._a_prev = np.zeros(self.base.action_space.shape, dtype=np.float64)
        self._hold_streak = 0

        # для вычисления «локтя»
        self.mj = mujoco
        self.elbow_bid = self.mj.mj_name2id(self.base.model, self.mj.mjtObj.mjOBJ_BODY, "elbow")

        # пространства
        self.action_space = self.base.action_space
        self.observation_space = spaces.Dict({
            "observation": self.base.observation_space,
            "achieved_goal": spaces.Box(-np.inf, np.inf, (3,), np.float32),
            "desired_goal":  spaces.Box(-np.inf, np.inf, (3,), np.float32),
        })

    # ---- helpers ----
    def _eef(self): return self.base._eef_pos()
    def _cube(self): return self.base._cube_pos()
    def _errvec(self): return (self._cube() - self._eef()).astype(np.float32)
    def _elbow_z(self): return float(self.base.data.xpos[self.elbow_bid][2])

    def _phi_base(self) -> float:
        # потенциал как в «оригинале»: расстояние (с cap), top, elbow
        dist = min(np.linalg.norm(self._errvec()), self.dist_cap)
        top = max(0.0, (self._cube()[2] + self.top_margin) - self._eef()[2])
        elbow = max(0.0, self.elbow_margin - self._elbow_z())
        return -(self.w_dist*dist + self.w_top*top + self.w_elbow*elbow)

    def _pack(self, obs_vec):
        cube = self._cube().astype(np.float32)
        if self._lift_goal is None:
            # pre-grasp: цель следует за кубом (XY текущее, Z + delta)
            dg = cube.copy(); dg[2] = float(dg[2] + self.lift_delta)
        else:
            dg = self._lift_goal.astype(np.float32)
        return {"observation": obs_vec, "achieved_goal": cube, "desired_goal": dg}


    # ---- GoalEnv API for HER ----
    def compute_reward(self, achieved, desired, info):
        d_xy = np.linalg.norm(achieved[..., :2] - desired[..., :2], axis=-1)
        z_ok = achieved[..., 2] >= desired[..., 2]
        ok = (d_xy < self.xy_tol) & z_ok
        return np.where(ok, 0.0, -1.0).astype(np.float32)

    def set_curriculum_stage(self, stage: int):
        s = int(stage)
        if s <= 0:
            self.lift_delta, self.hold_steps, self.xy_tol = 0.03, 8, 0.09
            self.w_lift, self.w_pinch = 0.6, 0.2
        elif s == 1:
            self.lift_delta, self.hold_steps, self.xy_tol = 0.05, 12, 0.08
            self.w_lift, self.w_pinch = 0.8, 0.25
        else:
            self.lift_delta, self.hold_steps, self.xy_tol = 0.06, 15, 0.07
            self.w_lift, self.w_pinch = 1.0, 0.3

    # ---- Gym API ----
    def reset(self, *, seed=None, options=None):
        obs_vec, info = self.base.reset(seed=seed, options=options)
        # до захвата цель "плавает" за текущим кубом; после захвата - фиксируем
        self._lift_goal = None          # пока не зафиксирована
        self._pinch_debounce = 0        # счётчик подряд-кадров захвата
        self._a_prev.fill(0.0)
        self._hold_streak = 0
        return self._pack(obs_vec), info

    def step(self, action):
        a = np.asarray(action, dtype=np.float64) * self.action_scale_mul
        if self.action_smooth < 1.0:
            beta = float(self.action_smooth)
            a = (1.0 - beta) * self._a_prev + beta * a

        # PBRS: разность потенциала
        phi_prev = self._phi_base()
        obs_vec, _r_base, term_base, trunc, info = self.base.step(a)

        # cube, goal = self._cube(), self._lift_goal
        # pinch = self.base._pinch_both_fingers_on_cube() if self.require_pinch else True
        # geo_ok = (np.linalg.norm(cube[:2] - goal[:2]) < self.xy_tol) and (cube[2] >= goal[2])


        cube = self._cube()
        pinch_now = self.base._pinch_both_fingers_on_cube() if self.require_pinch else True

        # 1) фиксируем цель при устойчивом захвате (например, 2 подряд кадра)
        if self._lift_goal is None:
            self._pinch_debounce = self._pinch_debounce + 1 if pinch_now else 0
            if self._pinch_debounce >= 2:
                self._lift_goal = np.array([cube[0], cube[1], cube[2] + self.lift_delta], dtype=np.float32)

        # 2) вычисляем текущую "рабочую" цель для шага (для compute_reward/HER)
        if self._lift_goal is None:
            goal = np.array([cube[0], cube[1], cube[2] + self.lift_delta], dtype=np.float32)
        else:
            goal = self._lift_goal

        geo_ok = (np.linalg.norm(cube[:2] - goal[:2]) < self.xy_tol) and (cube[2] >= goal[2])


        pinch = pinch_now


        lift_term = self.w_lift * max(0.0, (goal[2] - cube[2])) if self._lift_goal is not None else 0.0
        phi_next = self._phi_base() - lift_term + (self.w_pinch if pinch else 0.0)


        # phi_next = self._phi_base() \
        #            - self.w_lift * max(0.0, (goal[2] - cube[2])) \
        #            + (self.w_pinch if pinch else 0.0)
        shaped = self.gamma * phi_next - phi_prev

        # удержание
        self._hold_streak = (self._hold_streak + 1) if (geo_ok and pinch) else 0
        term_success = (self._hold_streak >= self.hold_steps)

        # HER-совместимая sparse-награда для текущей "рабочей" цели
        r_sparse = float(self.compute_reward(cube, goal, info))

        # регуляризации
        act_pen  = self.act_l2      * float(np.square(a).sum())
        rate_pen = self.act_rate_l2 * float(np.square(a - self._a_prev).sum())

        posture_pen = float(info.get("posture", 0.0))
        energy_pen  = float(info.get("energy", 0.0))
        floor_pen   = self.base.floor_penalty if info.get("touch_floor", False) else 0.0
        push_pen    = (1.0 * float(info.get("bad_touch", False))
                       +10.0 * float(info.get("cube_disp", 0.0))
                       +0.5  * float(info.get("cube_speed", 0.0)))

        limit_pen = 0.0
        if self.lambda_limit > 0.0:
            q = self.base.data.qpos[:3].copy()
            limit_pen = self.lambda_limit * float(np.sum(
                self.base._hinge_penalty(q, self.base.jnt_ranges, width=self.limit_width)
            ))
        time_pen = self.time_penalty_scale * float(self.base.time_penalty)

        r = r_sparse + shaped - act_pen - rate_pen \
            - (self.lambda_posture*posture_pen + self.lambda_energy*energy_pen + self.lambda_floor*floor_pen
               + push_pen + limit_pen + time_pen)

        self._a_prev = a
        term = bool(term_success or (term_base and not self.ignore_base_termination))

        # разложение на HUD/логи
        info = dict(info)
        info["rew_parts"] = {
            "total": float(r), "sparse": float(r_sparse), "shaping": float(shaped),
            "act_l2": -float(act_pen), "rate_l2": -float(rate_pen),
            "posture": -self.lambda_posture*float(posture_pen),
            "energy":  -self.lambda_energy*float(energy_pen),
            "floor":   -self.lambda_floor*float(floor_pen),
            "push":    -float(push_pen), "limit": -float(limit_pen), "time": -float(time_pen),
        }
        info["hold_streak"] = int(self._hold_streak)
        info["goal_locked"] = bool(self._lift_goal is not None)
        info["geo_ok"] = bool(geo_ok)
        info["pinch"]  = bool(pinch)
        info["term_success"] = bool(term_success)
        info["term_base"] = bool(term_base)
        info["truncated"] = bool(trunc)
        if term or trunc:
            info["is_success"] = 1.0 if term_success else 0.0
        else:
            info.pop("is_success", None)

        return self._pack(obs_vec), float(r), term, trunc, info


# ---------- фабрика-обёртка, которую подхватит общий пайплайн ----------
def make_task_wrapper(base_env: TouchCube3DOF, args, train_mode: bool):
    return GraspLiftHoldHER(
        base_env=base_env,
        gamma=args.gamma,
        w_dist=args.w_dist, dist_cap=args.dist_cap,
        w_top=args.w_top, top_margin=args.top_margin,
        w_elbow=args.w_elbow, elbow_margin=args.elbow_margin,
        act_l2=args.act_l2, act_rate_l2=args.act_rate_l2,
        action_smooth=args.action_smooth, action_scale_mul=args.action_scale_mul,
        ignore_base_termination=args.ignore_base_termination if train_mode else False,
        # параметры задачи
        lift_delta=args.lift_delta, hold_steps=args.hold_steps, xy_tol=args.xy_tol,
        require_pinch=(not args.no_pinch),
        w_lift=args.w_lift, w_pinch=args.w_pinch,
        # «прокинутые» штрафы
        lambda_posture=args.lambda_posture, lambda_energy=args.lambda_energy, lambda_floor=args.lambda_floor,
        w_push_contact=args.w_push_contact, w_push_disp=args.w_push_disp, w_push_vel=args.w_push_vel,
        lambda_limit=args.lambda_limit, limit_width=args.limit_width, time_penalty_scale=args.time_penalty_scale,
    )


# ---------- дополняем базовый парсер TОЛЬКО своими флагами ----------
def build_task_argparser():
    p = build_argparser()
    # по умолчанию удобно оставить авто-энтропию
    if not hasattr(p, "_defaults") or "target_entropy" not in p._defaults:
        pass
    # флаги задачи
    p.add_argument("--lift-delta", type=float, default=0.06)
    p.add_argument("--hold-steps", type=int, default=15)
    p.add_argument("--xy-tol", type=float, default=0.07)
    p.add_argument("--no-pinch", action="store_true")
    p.add_argument("--w-lift", type=float, default=1.0)
    p.add_argument("--w-pinch", type=float, default=0.3)
    return p


def main():
    args = build_task_argparser().parse_args()
    if args.train_steps > 0:
        train_sac_her(args, wrapper_fn=make_task_wrapper)
    if args.demo_episodes > 0:
        demo_sac_her(args, wrapper_fn=make_task_wrapper)


if __name__ == "__main__":
    main()
