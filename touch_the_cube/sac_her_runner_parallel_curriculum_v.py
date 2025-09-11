# sac_her_runner_parallel_curriculum_v.py
# ---------------------------------------
# SAC+HER для TouchCube3DOF:
#  • Параллельные среды (Dummy/Subproc VecEnv) + VecMonitor(info_keywords)
#  • Curriculum Learning через колбэк (env_method)
#  • HER (relative goals) + potential-based shaping + EMA/Δaction штрафы
#  • rollout/success_rate в консоли/TensorBoard (через VecMonitor/Monitor)
#  • EvalCallback → eval/success_rate на отдельной env
#  • Периодический показ инференса во время обучения (PeriodicViewerCallback)
#  • Устойчивые reset()/step() для VecEnv/Gymnasium, reset перед каждым viewer-эпизодом
#
# Требования: mujoco>=3, gymnasium, stable-baselines3>=2.0
# python touch_the_cube/sac_her_runner_parallel_curriculum_v.py   --n-envs 8 --env-type subproc --normalize   --train-steps 600000   --curr-boundaries 150000,350000   --ignore-base-termination   --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10   --action-smooth 0.85 --action-scale-mul 0.95   --ent-coef auto_0.05 --target-entropy -2.5 --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3  --pv-stage 1

import argparse
import time
import tempfile
from typing import Optional, List, Tuple, Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.vec_env import (
    DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize, VecMonitor
)
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy

# ваша исходная среда (PPO не ломаем)
from touch_cube_3dof_strict_v3 import TouchCube3DOF


# ======================== Утилиты для единообразного reset/step ========================
def _is_veclike_env(env: Any) -> bool:
    return isinstance(env, (VecEnv, VecNormalize, DummyVecEnv, VecMonitor))

def _reset_robust(env):
    """
    Возвращает obs и не падает на различиях API:
      - VecEnv/VecNormalize/VecMonitor/DummyVecEnv: reset() -> obs
      - Gymnasium одиночная: reset() -> (obs, info)
    """
    out = env.reset()
    if _is_veclike_env(env):
        return out
    if isinstance(out, tuple) and len(out) >= 1:
        return out[0]
    return out

def _step_robust(env, act) -> Tuple[Any, bool]:
    """
    Шаг среды, возвращает (obs, done) для VecEnv и Gymnasium.
    """
    if _is_veclike_env(env):
        obs, rewards, dones, infos = env.step(act)
        done = bool(np.asarray(dones)[0])
        return obs, done
    else:
        obs, r, term, trunc, info = env.step(act)
        return obs, bool(term or trunc)


# ======================== HER-обёртка (relative-goal + shaping) ========================
class TouchCubeHER_Shaped(gym.Env):
    """
    Обёртка поверх TouchCube3DOF для HER:
      • obs = Dict(observation, achieved_goal=(cube-eef), desired_goal=(0,0,0))
      • compute_reward: 0 / -1 по ||cube-eef|| (порог по центрам)
      • step: potential-based shaping + EMA/Δaction штрафы
      • ignore_base_termination: на обучении можно игнорировать ранние терминации базы
      • set_curriculum_stage(stage): меняет «сложность» без пересоздания env (используется env_method)
    """

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        base_env: TouchCube3DOF,
        *,
        her_success_thresh: float = 0.065,
        success_exit: float = 0.075,
        success_hold: int = 5,
        gamma: float = 0.98,
        # shaping:
        w_dist: float = 4.0,
        w_top: float = 1.6,
        top_margin: float = 0.03,
        w_elbow: float = 1.0,
        elbow_margin: float = 0.06,
        dist_cap: float = 0.10,
        # действия:
        act_l2: float = 1e-3,
        act_rate_l2: float = 5e-3,
        action_smooth: float = 0.85,
        action_scale_mul: float = 0.9,
        # исследование:
        ignore_base_termination: bool = True,
    ):
        super().__init__()
        self.base = base_env
        self.thresh_enter = float(her_success_thresh)
        self.thresh_exit = float(success_exit)
        self.success_hold = int(success_hold)
        self.gamma = float(gamma)

        self.w_dist = float(w_dist)
        self.w_top = float(w_top)
        self.top_margin = float(top_margin)
        self.w_elbow = float(w_elbow)
        self.elbow_margin = float(elbow_margin)
        self.dist_cap = float(dist_cap)

        self.act_l2 = float(act_l2)
        self.act_rate_l2 = float(act_rate_l2)
        self.action_smooth = float(action_smooth)
        self.action_scale_mul = float(action_scale_mul)
        self.ignore_base_termination = bool(ignore_base_termination)

        self.action_space = self.base.action_space
        # goal-пространство = вектор ошибки (3,), желаемый = 0
        self.observation_space = spaces.Dict(
            {
                "observation": self.base.observation_space,
                "achieved_goal": spaces.Box(-np.inf, np.inf, (3,), np.float32),  # (cube - eef)
                "desired_goal": spaces.Box(-np.inf, np.inf, (3,), np.float32),   # (0,0,0)
            }
        )

        import mujoco
        self.mj = mujoco
        self.elbow_bid = self.mj.mj_name2id(self.base.model, self.mj.mjtObj.mjOBJ_BODY, "elbow")

        self._a_prev = np.zeros(self.action_space.shape, dtype=np.float64)
        self._succ_streak = 0
        self._ever_success = False  # <- успех «когда-либо в эпизоде»

    # --- Goal API: цель — обнулить (cube-eef) ---
    def compute_reward(self, achieved, desired, info):
        d = np.linalg.norm(achieved - desired, axis=-1)
        return np.where(d < self.thresh_enter, 0.0, -1.0).astype(np.float32)

    # --- утилиты ---
    def _eef(self):  return self.base._eef_pos()
    def _cube(self): return self.base._cube_pos()
    def _errvec(self): return (self._cube() - self._eef()).astype(np.float32)
    def _elbow_z(self): return float(self.base.data.xpos[self.elbow_bid][2])
    def _phi(self) -> float:
        dist = min(np.linalg.norm(self._errvec()), self.dist_cap)
        top  = max(0.0, (self._cube()[2] + self.top_margin) - self._eef()[2])
        elbow= max(0.0, self.elbow_margin - self._elbow_z())
        return -(self.w_dist*dist + self.w_top*top + self.w_elbow*elbow)

    def _pack(self, obs_vec):
        ag = self._errvec()
        dg = np.zeros(3, dtype=np.float32)
        return {"observation": obs_vec, "achieved_goal": ag, "desired_goal": dg}

    # --- Gym API ---
    def reset(self, *, seed=None, options=None):
        obs_vec, info = self.base.reset(seed=seed, options=options)
        self._a_prev.fill(0.0)
        self._succ_streak = 0
        self._ever_success = False
        return self._pack(obs_vec), info

    def step(self, action):
        a = np.asarray(action, dtype=np.float64) * self.action_scale_mul
        if self.action_smooth < 1.0:
            beta = float(self.action_smooth)
            a = (1.0 - beta) * self._a_prev + beta * a

        phi_prev = self._phi()
        obs_vec, _r_base, term_base, trunc, info = self.base.step(a)
        phi_next = self._phi()

        # успех с удержанием+гистерезисом — по ||cube-eef||
        d = float(np.linalg.norm(self._errvec()))
        if d < self.thresh_enter:
            self._succ_streak += 1
        elif d > self.thresh_exit:
            self._succ_streak = 0
        term_success = (self._succ_streak >= self.success_hold)
        if term_success:
            self._ever_success = True  # зафиксировать факт успеха в эпизоде

        # sparse reward для GoalEnv-стиля: 0 (успех) / -1 (иначе)
        r_sparse = float(self.compute_reward(self._errvec(), np.zeros(3, np.float32), info))
        shaped   = self.gamma * phi_next - phi_prev
        act_pen  = self.act_l2 * float(np.square(a).sum())
        rate_pen = self.act_rate_l2 * float(np.square(a - self._a_prev).sum())
        r = r_sparse + shaped - act_pen - rate_pen

        self._a_prev = a
        term = bool(term_success or (term_base and not self.ignore_base_termination))

        # ПУБЛИКУЕМ is_success ТОЛЬКО НА ФИНАЛЬНОМ ШАГЕ (это читает SB3 для success_rate)
        info = dict(info)
        done_now = bool(term or trunc)
        if done_now:
            info["is_success"] = 1.0 if self._ever_success else 0.0
        else:
            if "is_success" in info:
                del info["is_success"]

        return self._pack(obs_vec), float(r), term, trunc, info

    # --- Curriculum API ---
    def set_curriculum_stage(self, stage: int):
        """Мягко меняем «сложность» (вызывается через env_method)."""
        s = int(stage)
        if s <= 0:
            self.thresh_enter, self.thresh_exit, self.success_hold = 0.090, 0.105, 3
            self.w_top, self.elbow_margin = 0.6, 0.04
            self.action_smooth, self.action_scale_mul = 0.90, 1.2
        elif s == 1:
            self.thresh_enter, self.thresh_exit, self.success_hold = 0.075, 0.090, 5
            self.w_top, self.elbow_margin = 1.1, 0.05
            self.action_smooth, self.action_scale_mul = 0.85, 1.0
        else:  # s >= 2
            self.thresh_enter, self.thresh_exit, self.success_hold = 0.065, 0.075, 7
            self.w_top, self.elbow_margin = 1.6, 0.07
            self.action_smooth, self.action_scale_mul = 0.85, 0.9


# ======================== Curriculum Callback ========================
class CurriculumCallback(BaseCallback):
    """Переключает "стадии" по num_timesteps; вызывает set_curriculum_stage(stage) через env_method."""
    def __init__(self, boundaries: List[int]):
        super().__init__()
        self.boundaries = sorted(boundaries)
        self.current_stage = -1

    def _compute_stage(self, t: int) -> int:
        return sum(t >= b for b in self.boundaries)

    def _apply_stage(self, stage: int):
        env = self.training_env
        try:
            env.env_method("set_curriculum_stage", stage)  # штатный способ для VecEnv
        except Exception:
            try:
                if isinstance(env, VecNormalize):
                    for e in env.venv.envs: e.set_curriculum_stage(stage)
                elif isinstance(env, VecEnv):
                    for e in env.envs: e.set_curriculum_stage(stage)
                else:
                    env.set_curriculum_stage(stage)
            except Exception as ex:
                print(f"[curriculum] warning: could not apply stage: {ex}")

    def _on_training_start(self) -> None:
        s = self._compute_stage(self.model.num_timesteps)
        self.current_stage = s
        self._apply_stage(s)

    def _on_step(self) -> bool:
        t = self.model.num_timesteps
        s = self._compute_stage(t)
        if s != self.current_stage:
            self.current_stage = s
            self._apply_stage(s)
            print(f"[curriculum] switch to stage {s} at t={t}")
        return True


# ======================== Success Metrics Callback ========================
class SuccessMetricsCallback(BaseCallback):
    """
    Доп. метрика в TB: custom/min_distance (минимальное distance за окно).
    rolllout/success_rate логируется через VecMonitor/Monitor (is_success @ final step).
    """
    def __init__(self, window:int=100):
        super().__init__()
        self.window = int(window)
        self._dist_window: List[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for inf in infos:
            if isinstance(inf, dict) and "distance" in inf and inf["distance"] is not None:
                self._dist_window.append(float(inf["distance"]))
                if len(self._dist_window) > self.window:
                    self._dist_window.pop(0)
        if self._dist_window:
            self.logger.record("custom/min_distance", float(min(self._dist_window)))
        return True


# ======================== Вспомогательные обёртки/утилиты для VecEnv/Monitor ========================
def _first_inner_env(env):
    """Вернёт (obj, is_vec), где obj — первая внутренняя env (может быть Monitor/VecMonitor)."""
    if isinstance(env, VecNormalize):
        return env.venv.envs[0], True
    if isinstance(env, VecEnv):
        return env.envs[0], True
    return env, False

def _unwrap_to_base(obj):
    """Снять Monitor/TimeLimit и т.п., пока не найдём .base (TouchCubeHER_Shaped), затем вернуть .base (TouchCube3DOF)."""
    cur = obj
    for _ in range(32):
        if hasattr(cur, "base"):
            return cur.base
        if hasattr(cur, "env"):
            cur = cur.env
            continue
        break
    raise AttributeError("Cannot find `.base` inside wrapped environment (unwrap failed)")


# ======================== VecEnv фабрики ========================
def _make_single_env(args, seed_offset: int, train_mode: bool):
    def _thunk():
        base = TouchCube3DOF(episode_len_sec=6.0, curriculum=not args.no_curriculum)
        # «ускорители» без правки исходной среды
        if args.base_substeps > 0:
            base.substeps = int(args.base_substeps)
        if args.inner_action_scale_mul != 1.0:
            base.action_scale = np.asarray(base.action_scale, dtype=float) * float(args.inner_action_scale_mul)

        env = TouchCubeHER_Shaped(
            base_env=base,
            her_success_thresh=args.thresh,
            success_exit=args.success_exit,
            success_hold=args.success_hold,
            gamma=args.gamma,
            w_dist=args.w_dist,
            w_top=args.w_top,
            top_margin=args.top_margin,
            w_elbow=args.w_elbow,
            elbow_margin=args.elbow_margin,
            dist_cap=args.dist_cap,
            act_l2=args.act_l2,
            act_rate_l2=args.act_rate_l2,
            action_smooth=args.action_smooth,
            action_scale_mul=args.action_scale_mul,
            ignore_base_termination=args.ignore_base_termination if train_mode else False,
        )
        env.set_curriculum_stage(0)
        # Оборачиваем в Monitor → rollout/success_rate и distance (для одиночной env)
        env = Monitor(env, info_keywords=("is_success", "distance"))
        if args.seed is not None:
            env.reset(seed=args.seed + seed_offset)
        return env
    return _thunk


def make_vec_env_train(args):
    thunks = [_make_single_env(args, i, train_mode=True) for i in range(args.n_envs)]
    venv = SubprocVecEnv(thunks) if args.env_type == "subproc" and args.n_envs > 1 else DummyVecEnv(thunks)
    if args.normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)
    # ВАЖНО: VecMonitor для векторной среды (иначе success_rate будет 0)
    venv = VecMonitor(venv, info_keywords=("is_success", "distance"))
    return venv


def make_env_demo(args):
    env = _make_single_env(args, seed_offset=0, train_mode=False)()
    # Для демо/оценки — поддержим VecNormalize + VecMonitor
    if args.normalize:
        venv = DummyVecEnv([lambda: env])
        venv = VecNormalize.load(args.vecnorm_path, venv)
        venv.training = False
        venv.norm_reward = False
        venv = VecMonitor(venv, info_keywords=("is_success", "distance"))
        return venv
    else:
        # одиночная env уже в Monitor
        return env


# ======================== Вспомогательное: длина эпизода ========================
def _get_max_ep_len_from_any(env) -> int:
    try:
        if isinstance(env, VecNormalize):
            shaped = env.venv.envs[0]
            return shaped.base.max_steps
    except Exception:
        pass
    try:
        if isinstance(env, VecEnv):
            return env.envs[0].base.max_steps
    except Exception:
        pass
    try:
        return env.base.max_steps
    except Exception:
        return 1000


# ======================== Периодический viewer во время обучения ========================
import mujoco
import mujoco.viewer

class PeriodicViewerCallback(BaseCallback):
    """
    Раз в pv_every шагов показывает инференс в MuJoCo viewer на pv_episodes эпизодов.
    - Создаёт отдельную одиночную env с теми же настройками и теми же VecNormalize-статами.
    - Выставляет curriculum-стадию для демо (pv_stage).
    - Предсказывает детерминированно (deterministic=True).
    Обучение на время показа блокируется (нормально для мониторинга).
    """
    def __init__(self, make_single_env_fn, *, pv_every=10_000, pv_episodes=2, pv_slowdown=3.0,
                 pv_stage=0, normalize: bool=False, log_name="periodic_view"):
        super().__init__()
        self.make_single_env_fn = make_single_env_fn
        self.pv_every = int(pv_every)
        self.pv_episodes = int(pv_episodes)
        self.pv_slowdown = float(pv_slowdown)
        self.pv_stage = int(pv_stage)
        self.normalize = bool(normalize)
        self._next_tick = self.pv_every
        self.log_name = log_name

    def _clone_vecnorm_stats(self, train_env, eval_venv):
        """Клон статистик VecNormalize без записи модели на диск (через временный файл)."""
        if not isinstance(train_env, VecNormalize):
            return eval_venv
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=True) as tmp:
            train_env.save(tmp.name)
            eval_venv = VecNormalize.load(tmp.name, eval_venv)
        eval_venv.training = False
        eval_venv.norm_reward = False
        return eval_venv

    def _run_viewer_once(self):
        # 1) одиночная демо-среда (с Monitor внутри)
        base_single = self.make_single_env_fn(train_mode=False)()
        # 2) при необходимости подключаем VecNormalize со статами тренировки
        if self.normalize and isinstance(self.training_env, VecNormalize):
            demo_env = DummyVecEnv([lambda: base_single])
            demo_env = self._clone_vecnorm_stats(self.training_env, demo_env)
            demo_env = VecMonitor(demo_env, info_keywords=("is_success", "distance"))
            env_for_policy = demo_env
            inner, _ = _first_inner_env(demo_env)
        else:
            env_for_policy = base_single
            inner = base_single

        # 3) выставим стадию куррикулама
        try:
            if _is_veclike_env(env_for_policy):
                env_for_policy.env_method("set_curriculum_stage", self.pv_stage)
            else:
                target = inner.env if hasattr(inner, "env") else inner
                if hasattr(target, "set_curriculum_stage"):
                    target.set_curriculum_stage(self.pv_stage)
        except Exception:
            pass

        # 4) достанем базовую модель для viewer
        base = _unwrap_to_base(inner)
        step_wall = self.pv_slowdown * (base.dt * base.substeps)

        with mujoco.viewer.launch_passive(base.model, base.data,
                                          show_left_ui=False, show_right_ui=False) as viewer:
            for ep in range(self.pv_episodes):
                # ОБЯЗАТЕЛЬНО: reset перед КАЖДЫМ эпизодом (иначе Monitor бросит "needs reset").
                obs = _reset_robust(env_for_policy)
                done = False
                while viewer.is_running() and not done:
                    t0 = time.perf_counter()
                    act, _ = self.model.predict(obs, deterministic=True)
                    obs, done = _step_robust(env_for_policy, act)
                    viewer.sync()
                    dtw = time.perf_counter() - t0
                    if step_wall > dtw:
                        time.sleep(step_wall - dtw)

        # 5) отметки в логи
        self.logger.record(f"{self.log_name}/last_step", float(self.model.num_timesteps))
        self.logger.record(f"{self.log_name}/episodes_shown", float(self.pv_episodes))

    def _on_step(self) -> bool:
        # В VecEnv timesteps приходят пачками → триггерим по ">= next_tick"
        t = self.model.num_timesteps
        if self.pv_every > 0 and t >= self._next_tick:
            print(f"[PeriodicViewer] t={t}: launching viewer for {self.pv_episodes} episode(s) at stage {self.pv_stage}")
            self._run_viewer_once()
            self._next_tick += self.pv_every
        return True


# ======================== ТРЕНИРОВКА / ДЕМО ========================
def train_sac_her(args):
    env = make_vec_env_train(args)

    # HER-буфер: можно сэмплировать только после конца 1-го эпизода → задержим старт
    max_ep_len = _get_max_ep_len_from_any(env)
    learning_starts = max(args.learning_starts, max_ep_len + 1)

    # Совместимо с n_envs>1: step-based обновления
    train_freq_steps = args.train_freq_steps if args.train_freq_steps > 0 else max_ep_len
    train_freq = (train_freq_steps, "step")
    gradient_steps = args.gradient_steps  # -1 → столько же градиентных шагов, сколько собрано

    model = SAC(
        policy="MultiInputPolicy",            # Dict-obs (GoalEnv) — необходимо для HER
        env=env,
        replay_buffer_class=HerReplayBuffer,  # HER как буфер (SB3)
        replay_buffer_kwargs=dict(
            n_sampled_goal=args.n_sampled_goal,
            goal_selection_strategy=args.goal_strategy,
        ),
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        gamma=args.gamma,
        learning_rate=args.lr,
        ent_coef=args.ent_coef,
        target_entropy=args.target_entropy,
        learning_starts=learning_starts,
        train_freq=train_freq,
        gradient_steps=gradient_steps,
        verbose=1,
        device="auto",
        tensorboard_log=args.tb_log,
        stats_window_size=args.stats_window_size,  # сглаживание mean-метрик в консоли
    )
    print(f"[train] n_envs={args.n_envs}, max_ep_len={max_ep_len}, "
          f"learning_starts={learning_starts}, train_freq={train_freq}, gradient_steps={gradient_steps}")

    # Колбэки: куррикулам + метрика + (опц.) периодический viewer + EvalCallback
    boundaries = [int(x) for x in args.curr_boundaries.split(",")] if args.curr_boundaries else [100_000, 200_000]
    callback_list: List[BaseCallback] = [
        CurriculumCallback(boundaries=boundaries),
        SuccessMetricsCallback(window=args.stats_window_size),
    ]

    # Периодический viewer
    def _single_env_factory_for_viewer(train_mode=False):
        return _make_single_env(args, seed_offset=12345, train_mode=train_mode)
    if args.pv_enabled:
        pv_cb = PeriodicViewerCallback(
            make_single_env_fn=_single_env_factory_for_viewer,
            pv_every=args.pv_every,
            pv_episodes=args.pv_episodes,
            pv_slowdown=args.pv_slowdown,
            pv_stage=args.pv_stage,
            normalize=args.normalize,
        )
        callback_list.append(pv_cb)

    # Оценка/валидация: отдельная env с теми же VecNormalize статами; логирует eval/success_rate.
    eval_env = make_env_demo(args)
    eval_cb = EvalCallback(
        eval_env=eval_env,
        n_eval_episodes=10,
        eval_freq=max(10_000, train_freq_steps),
        deterministic=True,
        render=False,
        verbose=1
    )
    callback_list.append(eval_cb)

    # log_interval — для off-policy: "эпизодов между логами" (реже печатать таблицу).
    model.learn(total_timesteps=args.train_steps,
                tb_log_name=args.tb_name,
                callback=callback_list,
                log_interval=args.log_interval)
    model.save(args.model_path)
    print(f"[train] saved model: {args.model_path}")

    if args.normalize and isinstance(env, VecNormalize):
        env.save(args.vecnorm_path)
        print(f"[train] saved VecNormalize: {args.vecnorm_path}")

    if args.save_replay_buffer:
        rb_path = args.replay_buffer_path
        model.save_replay_buffer(rb_path)
        print(f"[train] saved replay buffer: {rb_path}")


def demo_sac_her(args):
    env = make_env_demo(args)
    model = SAC.load(args.model_path, env=env)  # для HER грузим с env

    # корректное извлечение базовой среды для viewer
    inner, is_vec = _first_inner_env(env)     # может быть Monitor/VecMonitor
    base = _unwrap_to_base(inner)             # снимаем обёртки → TouchCube3DOF

    step_wall = args.slowdown * (base.dt * base.substeps)

    with mujoco.viewer.launch_passive(base.model, base.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        for ep in range(args.demo_episodes):
            obs = _reset_robust(env)          # ОБЯЗАТЕЛЬНО reset перед каждым эпизодом
            done = False
            while viewer.is_running() and not done:
                t0 = time.perf_counter()
                act, _ = model.predict(obs, deterministic=True)
                obs, done = _step_robust(env, act)
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw:
                    time.sleep(step_wall - dtw)
        print("[demo] finished")


# ======================== CLI ========================
def build_argparser():
    p = argparse.ArgumentParser(description="SAC+HER (parallel + curriculum + periodic viewer + eval) for TouchCube3DOF")

    # Режимы
    p.add_argument("--train-steps", type=int, default=0)
    p.add_argument("--demo-episodes", type=int, default=0)
    p.add_argument("--model-path", type=str, default="sac_her_touchcube_parallel.zip")
    p.add_argument("--slowdown", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=None)

    # Параллельные среды
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--env-type", type=str, default="subproc", choices=["dummy", "subproc"])

    # HER / геометрия успеха
    p.add_argument("--thresh", type=float, default=0.065)
    p.add_argument("--success-exit", type=float, default=0.075)
    p.add_argument("--success-hold", type=int, default=5)
    p.add_argument("--gamma", type=float, default=0.98)

    # Shaping
    p.add_argument("--w-dist", type=float, default=4.0)
    p.add_argument("--w-top", type=float, default=1.6)
    p.add_argument("--top-margin", type=float, default=0.03)
    p.add_argument("--w-elbow", type=float, default=1.0)
    p.add_argument("--elbow-margin", type=float, default=0.06)
    p.add_argument("--dist-cap", type=float, default=0.10)

    # Действия
    p.add_argument("--act-l2", type=float, default=1e-3)
    p.add_argument("--act-rate-l2", type=float, default=5e-3)
    p.add_argument("--action-smooth", type=float, default=0.85)
    p.add_argument("--action-scale-mul", type=float, default=0.9)
    p.add_argument("--ignore-base-termination", action="store_true")

    # «ускорители» без правки исходника
    p.add_argument("--base-substeps", type=int, default=0)
    p.add_argument("--inner-action-scale-mul", type=float, default=1.0)

    # HER / SAC гиперпараметры
    p.add_argument("--n-sampled-goal", type=int, default=4)
    p.add_argument("--goal-strategy", type=str, default="future", choices=["future", "final", "episode"])
    p.add_argument("--buffer-size", type=int, default=600_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", default="auto_0.05")
    p.add_argument("--target-entropy", type=float, default=-2.5)
    p.add_argument("--learning-starts", type=int, default=0,
                   help="если 0 — автоматически max_ep_len+1; иначе использовать заданное значение")

    # Step-based обучение (совместимо с n_envs>1)
    p.add_argument("--train-freq-steps", type=int, default=0,
                   help="K для train_freq=(K,'step'); 0 → автоматически = max_ep_len")
    p.add_argument("--gradient-steps", type=int, default=-1,
                   help="-1 → столько же шагов градиента, сколько собрано в rollout")

    # Логи/нормализация
    p.add_argument("--tb-log", type=str, default="./tb_logs")
    p.add_argument("--tb-name", type=str, default="SAC_HER_TouchCube_ParCurr")
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--vecnorm-path", type=str, default="vecnormalize_touchcube_parallel.pkl")
    p.add_argument("--stats-window-size", type=int, default=100,
                   help="окно усреднения метрик rollout/* (успех/длина/награда) в консоли/TB")
    p.add_argument("--log-interval", type=int, default=50,
                   help="для off-policy: кол-во эпизодов между логами (реже печатать таблицу)")

    # Replay buffer
    p.add_argument("--save-replay-buffer", action="store_true")
    p.add_argument("--load-replay-buffer", action="store_true")
    p.add_argument("--replay-buffer-path", type=str, default="replay_buffer_touchcube_parallel.pkl")

    # Curriculum
    p.add_argument("--curr-boundaries", type=str, default="150000,350000")
    p.add_argument("--no-curriculum", action="store_true")

    # Periodic viewer во время обучения
    p.add_argument("--pv-enabled", action="store_true",
                   help="Показывать MuJoCo viewer во время обучения")
    p.add_argument("--pv-every", type=int, default=10000,
                   help="Период (в шагах обучения) между показами viewer")
    p.add_argument("--pv-episodes", type=int, default=2,
                   help="Сколько эпизодов показывать в каждом запуске viewer")
    p.add_argument("--pv-slowdown", type=float, default=3.0,
                   help="Коэффициент замедления анимации в viewer")
    p.add_argument("--pv-stage", type=int, default=0,
                   help="Curriculum-стадия для демо viewer (0 = лёгкая)")

    return p


def main():
    args = build_argparser().parse_args()
    if args.train_steps > 0:
        train_sac_her(args)
    if args.demo_episodes > 0:
        demo_sac_her(args)


if __name__ == "__main__":
    main()
