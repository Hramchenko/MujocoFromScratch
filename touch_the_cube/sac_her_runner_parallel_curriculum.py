# sac_her_runner_parallel_curriculum.py
# -------------------------------------
# SAC+HER для TouchCube3DOF:
#  • Параллельные среды (Dummy/Subproc VecEnv)
#  • Curriculum Learning через колбэк (env_method)
#  • HER (relative goals) + potential-based shaping + EMA/Δaction штрафы
#  • rollout/success_rate в КОНСОЛИ и TENSORBOARD через Monitor(info_keywords)
#  • Доп. метрика custom/min_distance в TB через кастомный Callback
#  • Совместимо с n_envs>1: train_freq=(K, "step"), learning_starts > max_ep_len
#
# Требования: mujoco>=3, gymnasium, stable-baselines3>=2.0

# python touch_the_cube/sac_her_runner_parallel_curriculum.py   --n-envs 8 --env-type subproc --normalize   --train-steps 600000   --curr-boundaries 150000,350000   --ignore-base-termination   --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10   --action-smooth 0.85 --action-scale-mul 0.95   --ent-coef auto_0.05 --target-entropy -2.5

import argparse
import time
from typing import Optional, List

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor  # <-- для rollout/success_rate

# ВАЖНО: замените при необходимости имя файла/класса на ваш
from touch_cube_3dof_strict_v3 import TouchCube3DOF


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

        # sparse reward для GoalEnv-стиля: 0 (успех) / -1 (иначе)
        r_sparse = float(self.compute_reward(self._errvec(), np.zeros(3, np.float32), info))
        shaped   = self.gamma * phi_next - phi_prev
        act_pen  = self.act_l2 * float(np.square(a).sum())
        rate_pen = self.act_rate_l2 * float(np.square(a - self._a_prev).sum())
        r = r_sparse + shaped - act_pen - rate_pen

        self._a_prev = a
        term = bool(term_success or (term_base and not self.ignore_base_termination))

        # ВАЖНО: добавляем is_success, чтобы SB3 логировал rollout/success_rate через Monitor
        info = dict(info)
        info["is_success"] = bool(term_success)

        return self._pack(obs_vec), float(r), term, trunc, info

    # --- Curriculum API ---
    def set_curriculum_stage(self, stage: int):
        """Мягко меняем «сложность» (использует колбэк через env_method)."""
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
    """
    Переключает "стадии" по num_timesteps.
    Применяет set_curriculum_stage(stage) ко всем параллельным средам через env_method.
    """
    def __init__(self, boundaries: List[int]):
        super().__init__()
        self.boundaries = sorted(boundaries)
        self.current_stage = -1

    def _compute_stage(self, t: int) -> int:
        return sum(t >= b for b in self.boundaries)

    def _apply_stage(self, stage: int):
        env = self.training_env
        try:
            env.env_method("set_curriculum_stage", stage)  # каноничный способ для VecEnv
        except Exception:
            # Фолбэк
            try:
                if isinstance(env, VecNormalize):
                    for e in env.venv.envs: e.set_curriculum_stage(stage)
                elif isinstance(env, VecEnv):
                    for e in env.envs: e.set_curriculum_stage(stage)
                else:
                    env.set_curriculum_stage(stage)
            except Exception as ex:
                print(f"[curriculum] warning: could not apply stage via fallback: {ex}")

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
    Собирает простые метрики успеха из infos (VecEnv) и пишет:
      • rollout/success_rate — делает SB3 сам через Monitor(info_keywords), этот колбэк не обязателен
      • custom/min_distance — произвольная метрика в TB (минимальная distance за окно)
    """
    def __init__(self, window:int=100):
        super().__init__()
        self.window = int(window)
        self._dist_window: List[float] = []

    def _on_step(self) -> bool:
        # В VecEnv infos = список словарей (по числу сред)
        infos = self.locals.get("infos", [])
        for inf in infos:
            if not isinstance(inf, dict): 
                continue
            # расстояние прокидывает базовая среда; держим простую метрику
            if "distance" in inf and inf["distance"] is not None:
                self._dist_window.append(float(inf["distance"]))
                if len(self._dist_window) > self.window:
                    self._dist_window.pop(0)

        if self._dist_window:
            self.logger.record("custom/min_distance", float(min(self._dist_window)))
        return True


# ======================== Helpers: VecEnv фабрики ========================
def _make_single_env(args, seed_offset: int, train_mode: bool):
    def _thunk():
        base = TouchCube3DOF(episode_len_sec=6.0, curriculum=not args.no_curriculum)
        # Ускорители без правки исходника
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
        # ВАЖНО: оборачиваем в Monitor с info_keywords -> SB3 будет логировать rollout/success_rate и distance
        env = Monitor(env, info_keywords=("is_success", "distance"))
        if args.seed is not None:
            env.reset(seed=args.seed + seed_offset)
        return env
    return _thunk


def make_vec_env_train(args):
    thunks = [_make_single_env(args, i, train_mode=True) for i in range(args.n_envs)]
    if args.env_type == "subproc" and args.n_envs > 1:
        venv = SubprocVecEnv(thunks)  # мультипроцесс для тяжёлых env
    else:
        venv = DummyVecEnv(thunks)    # часто быстрее для лёгких env
    if args.normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)
    return venv


def make_env_demo(args):
    env = _make_single_env(args, seed_offset=0, train_mode=False)()
    if args.normalize:
        venv = DummyVecEnv([lambda: env])
        venv = VecNormalize.load(args.vecnorm_path, venv)
        venv.training = False
        venv.norm_reward = False
        return venv
    return env


# ======================== Длина эпизода (для learning_starts) ========================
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


# ======================== ТРЕНИРОВКА / ДЕМО ========================
def train_sac_her(args):
    env = make_vec_env_train(args)

    # HER-буфер может сэмплировать только после конца 1-го эпизода → задержим старт
    max_ep_len = _get_max_ep_len_from_any(env)
    learning_starts = max(args.learning_starts, max_ep_len + 1)

    # Совместимо с n_envs>1: step-based обновления
    train_freq_steps = args.train_freq_steps if args.train_freq_steps > 0 else max_ep_len
    train_freq = (train_freq_steps, "step")
    gradient_steps = args.gradient_steps  # -1 → столько же градиентных шагов, сколько собрали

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

    # Curriculum по timesteps
    boundaries = [int(x) for x in args.curr_boundaries.split(",")] if args.curr_boundaries else [100_000, 200_000]
    callback = CurriculumCallback(boundaries=boundaries)
    # Доп. TB метрика (min_distance)
    success_cb = SuccessMetricsCallback(window=args.stats_window_size)

    # ВНИМАНИЕ: log_interval — "кол-во эпизодов между логами" для off-policy (реже печатает таблицу)
    model.learn(total_timesteps=args.train_steps,
                tb_log_name=args.tb_name,
                callback=[callback, success_cb],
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


# ДОБАВЬ куда-нибудь выше demo_sac_her:
from stable_baselines3.common.vec_env import VecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor

def _first_inner_env(env):
    """Возвращает (obj, is_vec), где obj — первая «внутренняя» среда (может быть Monitor)."""
    if isinstance(env, VecNormalize):
        return env.venv.envs[0], True
    if isinstance(env, VecEnv):
        return env.envs[0], True
    return env, False

def _unwrap_to_base(obj):
    """Снимаем Monitor/прочие обёртки, пока не найдём .base (наш TouchCubeHER_Shaped)."""
    cur = obj
    # распаковываем .env, пока не встретим атрибут .base
    # (Monitor, TimeLimit и т.п. имеют .env)
    for _ in range(20):  # защита от бесконечного цикла
        if hasattr(cur, "base"):
            return cur.base
        if hasattr(cur, "env"):
            cur = cur.env
            continue
        break
    raise AttributeError("Cannot find `.base` inside wrapped environment (unwrap failed)")


# ЗАМЕНИ тело demo_sac_her на это:
def demo_sac_her(args):
    import mujoco
    import mujoco.viewer

    env = make_env_demo(args)
    model = SAC.load(args.model_path, env=env)  # для HER загружаем с env (релэйблинг в буфере)

    env.env_method("set_curriculum_stage", 2)

    # правильное извлечение базовой среды для viewer
    inner, is_vec = _first_inner_env(env)     # может вернуть Monitor
    base = _unwrap_to_base(inner)             # снимаем Monitor и получаем TouchCube3DOF

    step_wall = args.slowdown * (base.dt * base.substeps)

    with mujoco.viewer.launch_passive(base.model, base.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        # reset: у VecEnv API reset() -> только obs, у одиночной Gymnasium -> (obs, info)
        if is_vec:
            obs = env.reset()                 # SB3 VecEnv API: только obs, info в reset_infos. :contentReference[oaicite:2]{index=2}
        else:
            obs, _ = env.reset()

        for ep in range(args.demo_episodes):
            done = False
            while viewer.is_running() and not done:
                t0 = time.perf_counter()
                act, _ = model.predict(obs, deterministic=True)

                if is_vec:
                    # SB3 VecEnv: step() -> (obs, rewards, dones, infos)
                    obs, rewards, dones, infos = env.step(act)
                    done = bool(np.asarray(dones)[0])
                else:
                    # Gymnasium: step() -> (obs, reward, terminated, truncated, info)
                    obs, r, term, trunc, info = env.step(act)
                    done = bool(term or trunc)

                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw:
                    time.sleep(step_wall - dtw)
        print("[demo] finished")

# ======================== CLI ========================
def build_argparser():
    p = argparse.ArgumentParser(description="SAC+HER (parallel + curriculum) runner for TouchCube3DOF")

    # Режимы
    p.add_argument("--train-steps", type=int, default=0)
    p.add_argument("--demo-episodes", type=int, default=0)
    p.add_argument("--model-path", type=str, default="sac_her_touchcube_parallel.zip")
    p.add_argument("--slowdown", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=None)

    # Параллельные среды
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--env-type", type=str, default="dummy", choices=["dummy", "subproc"])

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

    # Ускорители без правки исходника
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

    # Логи и нормализация
    p.add_argument("--tb-log", type=str, default="./tb_logs")
    p.add_argument("--tb-name", type=str, default="SAC_HER_TouchCube_ParCurr")
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--vecnorm-path", type=str, default="vecnormalize_touchcube_parallel.pkl")
    p.add_argument("--stats-window-size", type=int, default=100,
                   help="окно усреднения метрик rollout/* (успех/длина/награда) в консоли/TB")
    p.add_argument("--log-interval", type=int, default=50,
                   help="для off-policy: кол-во эпизодов между логами (реже печатает таблицу)")

    # Replay buffer
    p.add_argument("--save-replay-buffer", action="store_true")
    p.add_argument("--load-replay-buffer", action="store_true")
    p.add_argument("--replay-buffer-path", type=str, default="replay_buffer_touchcube_parallel.pkl")

    # Curriculum
    p.add_argument("--curr-boundaries", type=str, default="150000,350000")
    p.add_argument("--no-curriculum", action="store_true")

    return p


def main():
    args = build_argparser().parse_args()
    if args.train_steps > 0:
        train_sac_her(args)
    if args.demo_episodes > 0:
        demo_sac_her(args)


if __name__ == "__main__":
    main()
