"""
python unified/manipulator_multitask.py \
  --n-envs 8 --env-type subproc --normalize \
  --train-steps 600000 --curr-boundaries 150000,350000 \
  --ignore-base-termination \
  --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 \
  --action-smooth 0.85 --action-scale-mul 0.95 \
  --ent-coef auto_0.05 --target-entropy -3.5 \
  --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 1 \
   --tasks touch,lift --task-probs 0.6,0.4
"""



# multitask_runner.py
import numpy as np
import argparse
from typing import Callable, NamedTuple

import gymnasium as gym
from gymnasium import spaces


# забираем всё из вашего базового скрипта (алгоритм, callbacks, utils, TouchCube*, TouchCubeHER_Shaped и т.д.)
from touch_the_cube_dense_v2_vectorized import *  # noqa: F401,F403

# =========================
# Реестр задач: имя -> (builder, one_hot)
# =========================
class TaskSpec(NamedTuple):
    builder: Callable[[TouchCube3DOF, "argparse.Namespace", bool], gym.Env]
    one_hot: np.ndarray  # 0/1 вектор одинаковой длины для всех задач запуска

TASK_REGISTRY: dict[str, TaskSpec] = {}

def register_task(name: str, builder: Callable, one_hot: list[float] | np.ndarray):
    key = name.strip().lower()
    assert key not in TASK_REGISTRY, f"Task '{name}' already registered"
    vec = np.asarray(one_hot, dtype=np.float32)
    assert vec.ndim == 1 and np.all((vec == 0.0) | (vec == 1.0)), "one_hot must be 1D 0/1 vector"
    TASK_REGISTRY[key] = TaskSpec(builder=builder, one_hot=vec)

# =========================
# MultiTask диспетчер с one-hot инъекцией
# =========================
class MultiTaskDispatchEnv(gym.Env):
    """
    Делегирует reset/step/compute_reward активной задаче.
    На каждом reset/step дописывает one_hot задачи в obs['observation'].
    compute_reward батчево роутится по info['task'] (copy_info_dict=True в HER!).
    """
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, tasks: list[gym.Env], names: list[str], one_hots: list[np.ndarray],
                 probs: list[float] | None = None, rng: np.random.Generator | None = None):
        super().__init__()
        assert len(tasks) >= 1
        self.tasks = tasks
        self.task_names = [str(n) for n in names]
        self.task_onehots = [np.asarray(v, dtype=np.float32) for v in one_hots]
        self._rng = rng or np.random.default_rng()
        self._probs = None if probs is None else np.asarray(probs, dtype=np.float32)

        if self._probs is not None:
            assert len(self._probs) == len(self.tasks) and np.isclose(self._probs.sum(), 1.0)
        k = len(self.task_onehots[0])
        assert all(len(v) == k for v in self.task_onehots), "all one_hot vectors must have equal length"

        # сверяем и расширяем пространства
        base_obs_space: spaces.Dict = tasks[0].observation_space
        base_act_space = tasks[0].action_space
        for t in tasks[1:]:
            assert t.action_space == base_act_space, "action_space differs across tasks"
            assert t.observation_space["achieved_goal"].shape == base_obs_space["achieved_goal"].shape
            assert t.observation_space["desired_goal"].shape == base_obs_space["desired_goal"].shape

        base_obs_box: spaces.Box = base_obs_space["observation"]
        low_ext  = np.concatenate([np.asarray(base_obs_box.low,  dtype=np.float32), np.zeros(k, dtype=np.float32)], 0)
        high_ext = np.concatenate([np.asarray(base_obs_box.high, dtype=np.float32), np.ones(k,  dtype=np.float32)], 0)
        self.observation_space = spaces.Dict({
            "observation":   spaces.Box(low_ext, high_ext, dtype=np.float32),
            "achieved_goal": base_obs_space["achieved_goal"],
            "desired_goal":  base_obs_space["desired_goal"],
        })
        self.action_space = base_act_space
        self._active_idx = 0

        # В начале __init__ после self.task_names/onehots:
        self._name2idx = {n: i for i, n in enumerate(self.task_names)}
        self.view_task_idx: int | None = None   # <- если не None, фиксируем задачу для визуализации

        
        self._bases = [ unwrap_to_base(t) for t in self.tasks ]  # может содержать None

    def _choose(self):
        if self._probs is None:
            self._active_idx = int(self._rng.integers(low=0, high=len(self.tasks)))
        else:
            self._active_idx = int(self._rng.choice(len(self.tasks), p=self._probs))

    @property
    def _active(self): return self.tasks[self._active_idx]
    @property
    def _active_name(self): return self.task_names[self._active_idx]
    @property
    def _active_onehot(self): return self.task_onehots[self._active_idx]

    def _augment_obs(self, obs: dict, one_hot: np.ndarray):
        out = dict(obs)
        out["observation"] = np.concatenate([obs["observation"].astype(np.float32), one_hot], 0)
        return out

    # --- делегация с инъекцией one_hot и меткой задачи ---
    def reset(self, *, seed=None, options=None):
        self._choose()
        obs, info = self._active.reset(seed=seed, options=options)
        obs = self._augment_obs(obs, self._active_onehot)
        info = dict(info) if info is not None else {}
        info["task"] = self._active_name
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self._active.step(action)
        obs = self._augment_obs(obs, self._active_onehot)
        info = dict(info) if info is not None else {}
        info["task"] = self._active_name
        return obs, r, term, trunc, info

    # HER батчевый роутинг
    def compute_reward(self, achieved: np.ndarray, desired: np.ndarray, infos: list[dict]) -> np.ndarray:
        tasks = [i.get("task") for i in infos]
        if all(t == tasks[0] for t in tasks):
            idx = self.task_names.index(tasks[0]) if tasks[0] in self.task_names else self._active_idx
            return self.tasks[idx].compute_reward(achieved, desired, infos)
        rewards = np.zeros(len(infos), dtype=np.float32)
        for idx, name in enumerate(self.task_names):
            mask = np.array([t == name for t in tasks], dtype=bool)
            if mask.any():
                sel = np.where(mask)[0]
                rewards_ = self.tasks[idx].compute_reward(
                    achieved[mask], desired[mask], [infos[k] for k in sel]
                )
                rewards[mask] = rewards_
        return rewards

    # опциональные прокси
    def set_curriculum_stage(self, stage: int):
        for t in self.tasks:
            if hasattr(t, "set_curriculum_stage"):
                t.set_curriculum_stage(stage)

    def render(self, *a, **k):
        if hasattr(self._active, "render"):
            return self._active.render(*a, **k)

    def close(self):
        for t in self.tasks:
            if hasattr(t, "close"):
                t.close()

    def set_view_task(self, name_or_idx):
        """Зафиксировать задачу для демонстрации (reset/step всегда этой задачи)."""
        if isinstance(name_or_idx, str):
            key = name_or_idx.strip().lower()
            assert key in self._name2idx, f"Unknown task '{name_or_idx}', choices: {self.task_names}"
            self.view_task_idx = self._name2idx[key]
        else:
            idx = int(name_or_idx)
            assert 0 <= idx < len(self.tasks), "view_task index out of range"
            self.view_task_idx = idx

    def clear_view_task(self):
        """Снять фиксацию (вернуть эпизодный случайный выбор)."""
        self.view_task_idx = None

    # --- ИЗМЕНЕНО: выбор активной задачи ---
    def _choose(self):
        if self.view_task_idx is not None:
            self._active_idx = int(self.view_task_idx)
        else:
            if self._probs is None:
                self._active_idx = int(self._rng.integers(low=0, high=len(self.tasks)))
            else:
                self._active_idx = int(self._rng.choice(len(self.tasks), p=self._probs))

    # --- НОВОЕ: свойство .base для viewer (указывает на base активной/зафиксированной задачи) ---
    @property
    def base(self):
        idx = self._active_idx if self.view_task_idx is None else int(self.view_task_idx)
        b = self._bases[idx]
        if b is None:
            raise AttributeError("Selected task does not expose `.base` for viewer")
        return b                

# =========================
# Билдеры и сборка MultiTask
# =========================
def _build_base(args) -> TouchCube3DOF:
    base = TouchCube3DOF(episode_len_sec=6.0, curriculum=not args.no_curriculum)
    if args.base_substeps > 0:
        base.substeps = int(args.base_substeps)
    if args.inner_action_scale_mul != 1.0:
        base.action_scale = np.asarray(base.action_scale, dtype=float) * float(args.inner_action_scale_mul)
    return base

def _build_touch(base_env: TouchCube3DOF, args, train_mode: bool) -> gym.Env:
    env = make_task_wrapper(base_env, args, train_mode)  # используем вашу дефолтную обёртку
    setattr(env, "task_name", "touch")
    return env

# регистрируем «touch» по умолчанию: длина one-hot = 2 (под будущие touch/lift)
register_task("touch", _build_touch, [1, 0])
# пример для будущей задачи:
# from my_pick_and_lift import build_pick_and_lift
# register_task("lift", build_pick_and_lift, [0, 1])



# ========= Pick & Hold (lift) — HER-совместимая обёртка поверх TouchCubeHER_Shaped =========
class PickAndHoldHER_Shaped(TouchCubeHER_Shaped):
    """
    Цель: захватить кубик (pinch) и поднять выше порога z_target, удержать N шагов.
    Интерфейс GoalEnv как у родителя: achieved=eef_xyz, desired=cube_xyz (оба в ABS координатах).
    Высота-цель передаётся через info['z_target'] (HER: copy_info_dict=True обязательно).
    """

    def __init__(self, base_env: TouchCube3DOF, *,
                 lift_h: float = 0.05,          # добавка к стартовой высоте куба
                 hold_steps: int = 5,           # сколько шагов держать выше порога
                 pinch_required: bool = True,   # требовать «щипок» двух пальцев
                 w_lift: float = 1.0,           # PBRS-добавка за прирост высоты куба
                 **kw):
        super().__init__(base_env=base_env, **kw)
        self.lift_h = float(lift_h)
        self.hold_steps = int(hold_steps)
        self.pinch_required = bool(pinch_required)
        self.w_lift = float(w_lift)

        # внутреннее состояние эпизода
        self._z_target = None
        self._hold_streak = 0
        self._ever_success = False  # факт достижения условия в эпизоде

        # NB: пространства те же, что у родителя (совместимость с MultiTaskDispatchEnv)

    # --- переопределяем reset: задаём цель по высоте на эпизод ---
    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)  # это же переспаунит куб
        cube_z = float(self.base._cube_pos()[2])
        self._z_target = cube_z + self.lift_h
        self._hold_streak = 0
        self._ever_success = False
        # отдаём в info для логов/вьюера/и HER (copy_info_dict=True)
        if isinstance(info, dict):
            info = dict(info)
            info["z_target"] = float(self._z_target)
        else:
            info = {"z_target": float(self._z_target)}
        return obs, info

    # --- батчевый reward для HER (использует PBRS родителя + высотную добавку) ---
    def compute_reward(self, achieved, desired, info_list):
        # 1) PBRS как у родителя (тот же φ и «goal-independent» слагаемые из info)
        F = make_dict_of_arrays(info_list, ["eef_prev", "elbow_z_prev", "eef", "elbow_z",
                                            "other_penalty", "cube_z", "cube_z_prev", "z_target", "pinch"])
        d_abs = np.linalg.norm(achieved - desired, axis=-1)

        # успех по lift: (pinch или не обязателен) и cube_z >= z_target
        pinch = F["pinch"].astype(bool)
        z_ok = F["cube_z"] >= F["z_target"]
        lift_ok = (pinch | (~self.pinch_required)) & z_ok
        sparse = np.where(lift_ok, 0.0, -1.0).astype(np.float32)

        # PBRS-потенциал (как у TouchCubeHER_Shaped)
        phi_prev = self.pbrs.phi(desired, F["eef_prev"], F["elbow_z_prev"])
        phi_next = self.pbrs.phi(desired, F["eef"],     F["elbow_z"])
        shaped   = self.pbrs.calc(phi_prev=phi_prev, phi_next=phi_next)  # (B,1) -> суммируем ниже

        # дополнительный «лифт»-терм: рост высоты куба
        dcz = (F["cube_z"] - F["cube_z_prev"]).astype(np.float32)
        lift_term = self.w_lift * dcz  # (B,)
        other = F["other_penalty"]
        if (lift_term.shape[1] != 1) or (other.shape[1] != 1) or (shaped.shape[1] != 1) or (lift_ok.shape[1] != 1):
            raise Exception()
        total = (sparse + shaped + lift_term + other)[:, 0]
        if total.ndim != 1:
            raise Exception
        return total.astype(np.float32)

    # --- step: почти как у родителя, но успех по lift ---
    def step(self, action):
        a = np.asarray(action, dtype=np.float64) * self.action_scale_mul
        if self.action_smooth < 1.0:
            beta = float(self.action_smooth)
            a = (1.0 - beta) * self._a_prev + beta * a

        # пред-снимки
        eef_prev, elbow_z_prev = self._eef(), self._elbow_z()
        cube_z_prev = float(self.base._cube_pos()[2])

        # шаг базовой физики
        obs_vec, _r_base, term_base, trunc, info_base = self.base.step(a)
        eef, elbow_z = self._eef(), self._elbow_z()
        cube_z = float(self.base._cube_pos()[2])
        pinch = bool(self.base._pinch_both_fingers_on_cube()) if self.base.has_gripper else False

        # составляем info для reward (HER будет копировать это в буфер)
        other_penalty = self._compose_other_penalty(a, info_base)  # как у родителя, вынесем ниже
        info_reward = {
            "eef_prev": eef_prev.copy(),
            "elbow_z_prev": np.array([elbow_z_prev], dtype=np.float32),
            "eef": eef.copy(),
            "elbow_z": np.array([elbow_z], dtype=np.float32),
            "other_penalty": np.array([other_penalty], dtype=np.float32),
            "cube_z": np.array([cube_z], dtype=np.float32),
            "cube_z_prev": np.array([cube_z_prev], dtype=np.float32),
            "z_target": np.array([float(self._z_target)], dtype=np.float32),
            "pinch": np.array([1.0 if pinch else 0.0], dtype=np.float32),
        }

        # считаем sparse+PBRS+lift доп. через наш compute_reward
        reward_core = self.compute_reward(self._eef()[None, ...], self._cube()[None, ...], [info_reward]).item()

        # goal-независимые штрафы, которые остаются вне compute_reward (как в родителе)
        push_pen = (self.w_push_contact * float(info_base.get("bad_touch", False))
                    + self.w_push_disp  * float(info_base.get("cube_disp", 0.0))
                    + self.w_push_vel   * float(info_base.get("cube_speed", 0.0)))
        floor_pen = self.lambda_floor * (self.base.floor_penalty if info_base.get("touch_floor", False) else 0.0)
        time_pen  = self.time_penalty_scale * float(self.base.time_penalty)
        r = reward_core - (push_pen + floor_pen + time_pen)

        # логика удержания успеха
        lift_ok = (pinch if self.pinch_required else True) and (cube_z >= float(self._z_target))
        if lift_ok:
            self._hold_streak += 1
        else:
            self._hold_streak = 0
        term_success = (self._hold_streak >= self.hold_steps)
        if term_success:
            self._ever_success = True

        # финализация
        self._a_prev = a
        term = bool(term_success or (term_base and not self.ignore_base_termination))

        info = dict(info_base)
        info["z_target"] = float(self._z_target)
        info["pinch"] = pinch
        info["cube_z"] = cube_z
        info["rew_parts"] = {
            "total": float(r),
            "sparse+shaping+lift": float(reward_core),
            # NB: «other_penalty» уже внутри reward_core (как и у родителя)
            "push": -float(push_pen),
            "floor": -float(floor_pen),
            "time": -float(time_pen),
        }
        info |= info_reward  # чтобы HER видел поля
        info["term_success"] = bool(term_success)
        info["term_base"] = bool(term_base)
        info["truncated"] = bool(trunc)

        done_now = bool(term or trunc)
        if done_now:
            info["is_success"] = 1.0 if self._ever_success else 0.0
        else:
            if "is_success" in info:
                del info["is_success"]

        return self._pack(obs_vec), float(r), term, trunc, info

    # --- утилита: «другие штрафы», как у родителя ---
    def _compose_other_penalty(self, a: np.ndarray, info_base: dict) -> float:
        act_pen  = self.act_l2 * float(np.square(a).sum())
        rate_pen = self.act_rate_l2 * float(np.square(a - self._a_prev).sum())
        posture_pen = self.lambda_posture * float(info_base.get("posture", 0.0))
        energy_pen  = self.lambda_energy  * float(info_base.get("energy", 0.0))
        limit_pen = 0.0
        if self.lambda_limit > 0.0:
            q = self.base.data.qpos[:3].copy()
            limit_pen = self.lambda_limit * float(np.sum(
                self.base._hinge_penalty(q, self.base.jnt_ranges, width=self.limit_width)))
        # NB: floor/push/time остаются вне other_penalty — как и у TouchCubeHER_Shaped
        return - act_pen - rate_pen - (posture_pen + energy_pen + limit_pen)

# --- билдер для pick&hold ---
def build_pick_and_hold(base_env: TouchCube3DOF, args, train_mode: bool) -> gym.Env:
    env = PickAndHoldHER_Shaped(
        base_env=base_env,
        # наследуем все параметры от touch (ваши args):
        her_success_thresh=args.thresh,     # не критично для lift (успех считаем по высоте)
        success_exit=args.success_exit,     # гистерезис можно оставить
        success_hold=args.success_hold,     # в lift используется hold_steps, но пусть останется синхронизированным
        gamma=args.gamma,
        w_dist=args.w_dist,
        w_top=max(args.w_top, 1.6),
        top_margin=max(args.top_margin, 0.04),
        w_elbow=args.w_elbow,
        elbow_margin=max(args.elbow_margin, 0.06),
        dist_cap=args.dist_cap,
        act_l2=args.act_l2,
        act_rate_l2=args.act_rate_l2,
        action_smooth=args.action_smooth,
        action_scale_mul=args.action_scale_mul,
        ignore_base_termination=args.ignore_base_termination if train_mode else False,
        lambda_posture=args.lambda_posture,
        lambda_energy=args.lambda_energy,
        lambda_floor=args.lambda_floor,
        w_push_contact=args.w_push_contact,
        w_push_disp=args.w_push_disp,
        w_push_vel=args.w_push_vel,
        lambda_limit=args.lambda_limit,
        limit_width=args.limit_width,
        time_penalty_scale=args.time_penalty_scale,
        # lift-специфика:
        lift_h=0.05,
        hold_steps=max(5, args.success_hold),
        pinch_required=True,
        w_lift=1.0,
    )
    setattr(env, "task_name", "lift")
    return env

# где у вас регистрируются задачи:
register_task("lift", build_pick_and_hold, [0, 1])  # если touch = [1,0], то lift = [0,1]






def make_tasks_or_dispatch(args, train_mode: bool, wrapper_fn=None) -> gym.Env:
    """Если --tasks пусто → поведение как раньше (одна touch); иначе — MultiTaskDispatchEnv."""
    if not getattr(args, "tasks", ""):
        base = _build_base(args)
        wrap = wrapper_fn or make_task_wrapper
        env = wrap(base, args, train_mode)
        if not hasattr(env, "task_name"):
            setattr(env, "task_name", "touch")
        return env

    task_names = [s.strip().lower() for s in args.tasks.split(",") if s.strip()]
    probs = None
    if getattr(args, "task_probs", ""):
        probs = [float(x) for x in args.task_probs.split(",")]
        assert len(probs) == len(task_names), "--task-probs must match --tasks length"

    tasks, names, one_hots = [], [], []
    oh_len = None
    for name in task_names:
        assert name in TASK_REGISTRY, f"Unknown task '{name}'. Available: {list(TASK_REGISTRY)}"
        spec = TASK_REGISTRY[name]
        base = _build_base(args)
        env = spec.builder(base, args, train_mode)
        setattr(env, "task_name", name)
        if oh_len is None:
            oh_len = len(spec.one_hot)
        else:
            assert len(spec.one_hot) == oh_len, "all one_hot vectors must have equal length"
        tasks.append(env); names.append(name); one_hots.append(spec.one_hot)

    return MultiTaskDispatchEnv(tasks, names=names, one_hots=one_hots, probs=probs)

# =========================
# Переопределяем фабрики векторных сред из базового скрипта
# =========================
def _make_single_env(args, seed_offset: int, train_mode: bool, wrapper_fn=None):
    def _thunk():
        env = make_tasks_or_dispatch(args, train_mode=train_mode, wrapper_fn=wrapper_fn)
        
        # wrap = wrapper_fn or make_task_wrapper
        # env = wrap(env, args, train_mode)
        if hasattr(env, "set_curriculum_stage"):
            env.set_curriculum_stage(0)
        if args.seed is not None:
            env.reset(seed=args.seed + seed_offset)
        return env
    return _thunk

def make_vec_env_train(args, wrapper_fn=None):
    thunks = [_make_single_env(args, i, train_mode=True, wrapper_fn=wrapper_fn) for i in range(args.n_envs)]
    venv = SubprocVecEnv(thunks) if args.env_type == "subproc" and args.n_envs > 1 else DummyVecEnv(thunks)
    if args.normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, norm_obs_keys=["observation"])
    venv = VecMonitor(venv, info_keywords=("is_success", "distance", "task"))
    return venv

# def make_env_demo(args, clone_from=None, wrapper_fn=None):
#     env = _make_single_env(args, seed_offset=0, train_mode=False, wrapper_fn=wrapper_fn)()
#     venv = DummyVecEnv([lambda: env])
#     if args.normalize:
#         venv = DummyVecEnv([lambda: env])
#         if clone_from is not None:
#             venv = clone_vecnorm_stats(clone_from, venv)
#             venv.training = False; venv.norm_reward = False
#         elif os.path.exists(args.vecnorm_path):
#             venv = VecNormalize.load(args.vecnorm_path, venv)
#             venv.training = False; venv.norm_reward = False
#             if isinstance(venv.obs_rms, dict):
#                 venv.norm_obs_keys = (["observation"] if "observation" in venv.obs_rms else list(venv.obs_rms.keys()))
#         else:
#             venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, norm_obs_keys=["observation"])
#             venv.training = False; venv.norm_reward = False
#         venv = VecMonitor(venv, info_keywords=("is_success", "distance", "task"))
#         return venv
#     return Monitor(env, info_keywords=("is_success", "distance", "task"))


def make_env_demo(args, clone_from=None, wrapper_fn=None):
    """
    Собирает одиночную env для демо/вьюера.
    - Если активен мульти-таск и передан args.pv_task, фиксируем тип задачи для показа.
    - Если включена нормализация: оборачиваем в DummyVecEnv -> VecNormalize (clone/load/new, freeze stats) -> VecMonitor.
    - Иначе: обычный Monitor.
    """
    # 1) Создаём "сырую" среду (без VecNormalize/Monitor)
    env = _make_single_env(args, seed_offset=0, train_mode=False, wrapper_fn=wrapper_fn)()

    # 2) Если это MultiTaskDispatchEnv и пользователь задал конкретную задачу для показа — фиксируем её
    pv_task = getattr(args, "pv_task", "")
    try:
        # импорт здесь, чтобы функция не зависела жёстко от порядка импорта модулей
        from multitask_dispatching import MultiTaskDispatchEnv  # или оттуда, где объявлен класс
    except Exception:
        MultiTaskDispatchEnv = None  # fallback: просто пропустим фиксацию

    if pv_task and MultiTaskDispatchEnv is not None and isinstance(env, MultiTaskDispatchEnv):
        env.set_view_task(pv_task)  # теперь reset/step будут всегда этой задачи, и .base станет доступен для viewer

    # 3) Нормализация (если нужна) — всегда через VecEnv-обёртку
    if args.normalize:
        venv = DummyVecEnv([lambda: env])

        if clone_from is not None:
            # Клонируем статы нормализации из тренировочной среды
            venv = clone_vecnorm_stats(clone_from, venv)
            venv.training = False
            venv.norm_reward = False

        elif os.path.exists(args.vecnorm_path):
            # Грузим сохранённые статы
            venv = VecNormalize.load(args.vecnorm_path, venv)
            venv.training = False
            venv.norm_reward = False
            # Для Dict-obs нормализуем только те ключи, для которых есть статы
            if isinstance(venv.obs_rms, dict):
                venv.norm_obs_keys = (["observation"] if "observation" in venv.obs_rms
                                      else list(venv.obs_rms.keys()))
        else:
            # Пустая (замороженная) нормализация
            venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0,
                                norm_obs_keys=["observation"])
            venv.training = False
            venv.norm_reward = False

        # Логируем полезные поля из info (task нужен для per-task success_rate)
        venv = VecMonitor(venv, info_keywords=("is_success", "distance", "task"))
        return venv

    # 4) Без нормализации — одиночный Monitor
    return Monitor(env, info_keywords=("is_success", "distance", "task"))


import os
import touch_the_cube_dense_v2_vectorized as base  # модуль, где лежит train_sac_her

# подменяем фабрики окружений базового раннера
base._make_single_env   = _make_single_env
base.make_vec_env_train = make_vec_env_train
base.make_env_demo      = make_env_demo

# =========================
# CLI: расширяем базовый парсер
# =========================
def build_argparser_multitask():
    p = base.build_argparser()  # из базового файла
    p.add_argument("--tasks", type=str, default="",
                   help="Список задач через запятую, напр.: 'touch,lift'. Пусто = одна touch.")
    p.add_argument("--task-probs", type=str, default="",
                   help="Вероятности выбора задач через запятую (сумма=1), напр.: '0.7,0.3'. Пусто = равномерно.")
    p.add_argument("--pv-task", type=str, default="",
               help="Имя задачи для визуализации (touch/lift/...). Пусто — без фиксации.")

    return p





# =========================
# main
# =========================
def main():

    import shlex
    cmd_string = """ --n-envs 1 --env-type subproc --normalize --train-steps 600000 --curr-boundaries 150000,350000 --ignore-base-termination --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 --action-smooth 0.85 --action-scale-mul 0.95 --ent-coef auto_0.05 --target-entropy -3.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 1 --tasks touch,lift --task-probs 0.6,0.4"""
    args = build_argparser_multitask().parse_args(shlex.split(cmd_string))

    # args = build_argparser_multitask().parse_args()
    if args.train_steps > 0:
        train_sac_her(args)   # используем реализацию из базового файла
    if args.demo_episodes > 0:
        demo_sac_her(args)

if __name__ == "__main__":
    main()
