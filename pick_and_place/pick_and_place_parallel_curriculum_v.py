# touch_the_cube/sac_her_runner_parallel_curriculum_v.py
# -------------------------------------------------------
import argparse, os, time, tempfile
from typing import List, Tuple, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

import mujoco, mujoco.viewer

from pick_place_3dof_gripper_v1 import PickPlace3DOF_Gripper, ShapingCfg

# touch_the_cube/sac_her_runner_parallel_curriculum_v.py
# -------------------------------------------------------
import argparse, os, time, tempfile
from typing import List, Tuple, Any
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

import mujoco, mujoco.viewer

from pick_place_3dof_gripper_v1 import PickPlace3DOF_Gripper, ShapingCfg

# --- (вспомогательные функции) ---
def _is_veclike_env(env: Any) -> bool:
    return isinstance(env, (VecEnv, VecNormalize, DummyVecEnv, VecMonitor))

def _reset_robust(env):
    out = env.reset()
    if _is_veclike_env(env): return out
    if isinstance(out, tuple) and len(out)>=1: return out[0]
    return out

def _step_robust(env, act) -> Tuple[Any, bool]:
    if _is_veclike_env(env):
        obs, rewards, dones, infos = env.step(act)
        done = bool(np.asarray(dones)[0])
        return obs, done
    else:
        obs, r, term, trunc, info = env.step(act)
        return obs, bool(term or trunc)

# --- HER-обёртка ---
class PickPlaceHER_Shaped(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 60}
    def __init__(self, base_env: PickPlace3DOF_Gripper, *,
                 thresh_enter: float = 0.05, thresh_exit: float = 0.06, success_hold: int = 8,
                 gamma: float = 0.98, w_dist: float = 4.0, w_top: float = 1.6, w_lift: float = 1.0,
                 dist_cap: float = 0.10, place_cap: float = 0.15, lift_h: float = 0.12,
                 act_l2: float = 1e-3, act_rate_l2: float = 5e-3,
                 action_smooth: float = 0.85, action_scale_mul: float = 0.9,
                 ignore_base_termination: bool = True):
        super().__init__()
        self.base = base_env
        self.thresh_enter, self.thresh_exit, self.success_hold = float(thresh_enter), float(thresh_exit), int(success_hold)
        self.gamma = float(gamma)
        self.w_reach, self.w_place, self.w_lift = float(w_dist), float(w_top), float(w_lift)
        self.dist_cap, self.place_cap, self.lift_h = float(dist_cap), float(place_cap), float(lift_h)
        self.act_l2, self.act_rate_l2 = float(act_l2), float(act_rate_l2)
        self.action_smooth, self.action_scale_mul = float(action_smooth), float(action_scale_mul)
        self.ignore_base_termination = bool(ignore_base_termination)

        self.action_space = self.base.action_space
        base_obs = self.base.observation_space  # Box(25,)
        self.observation_space = spaces.Dict({
            "observation": base_obs,
            "achieved_goal": spaces.Box(-np.inf, np.inf, (3,), np.float32),
            "desired_goal":  spaces.Box(-np.inf, np.inf, (3,), np.float32),
        })
        self._a_prev = np.zeros(self.action_space.shape, dtype=np.float64)
        self._succ_streak = 0
        self._ever_success = False

    def _eef(self):   return self.base._eef_pos()
    def _cube(self):  return self.base._cube_pos()
    def _goal(self):  return self.base._goal_pos()
    def _ag(self):    return self._cube().astype(np.float32)
    def _dg(self):    return self._goal().astype(np.float32)

    # vectorized compute_reward (как требует HER)
    def compute_reward(self, achieved, desired, info):
        d = np.linalg.norm(achieved - desired, axis=-1)
        return np.where(d < self.thresh_enter, 0.0, -1.0).astype(np.float32)

    def _phi(self) -> float:
        d_reach = min(np.linalg.norm(self._cube() - self._eef()), self.dist_cap)
        d_place = min(np.linalg.norm(self._goal() - self._cube()), self.place_cap)
        lift    = max(0.0, self.lift_h - float(self._cube()[2]))
        return -( self.w_reach*d_reach + self.w_lift*lift + self.w_place*d_place )

    def _pack(self, obs_vec):
        return {"observation": obs_vec, "achieved_goal": self._ag(), "desired_goal": self._dg()}

    def reset(self, *, seed=None, options=None):
        obs, info = self.base.reset(seed=seed, options=options)
        self._a_prev.fill(0.0); self._succ_streak = 0; self._ever_success = False
        return self._pack(obs), info

    def step(self, action):
        a = np.asarray(action, dtype=np.float64) * self.action_scale_mul
        if self.action_smooth < 1.0:
            beta = float(self.action_smooth)
            a = (1.0 - beta) * self._a_prev + beta * a

        phi_prev = self._phi()
        obs_vec, _r_base, term_base, trunc, info = self.base.step(a)
        phi_next = self._phi()

        d = float(np.linalg.norm(self._ag() - self._dg()))
        if d < self.thresh_enter: self._succ_streak += 1
        elif d > self.thresh_exit: self._succ_streak = 0
        term_success = self._succ_streak >= self.success_hold
        if term_success: self._ever_success = True

        r_sparse = float(self.compute_reward(self._ag(), self._dg(), info))
        shaped   = self.gamma * phi_next - phi_prev
        act_pen  = self.act_l2 * float(np.square(a).sum())
        rate_pen = self.act_rate_l2 * float(np.square(a - self._a_prev).sum())
        r = r_sparse + shaped - act_pen - rate_pen

        self._a_prev = a
        term = bool(term_success or (term_base and not self.ignore_base_termination))
        info = dict(info)
        if bool(term or trunc): info["is_success"] = 1.0 if self._ever_success else 0.0
        else: info.pop("is_success", None)

        return self._pack(obs_vec), float(r), term, trunc, info

    def set_curriculum_stage(self, stage: int):
        s = int(stage)
        if s <= 0:
            self.thresh_enter, self.thresh_exit, self.success_hold = 0.07, 0.09, 5
        elif s == 1:
            self.thresh_enter, self.thresh_exit, self.success_hold = 0.06, 0.08, 6
        else:
            self.thresh_enter, self.thresh_exit, self.success_hold = 0.05, 0.06, 8

# --- остальной код (векторизация/коллбеки/обучение/демо) без изменений ---
# ... (оставь твой файл как в предыдущей версии, он уже исправлен)


# ---------- callbacks ----------
class CurriculumCallback(BaseCallback):
    def __init__(self, boundaries: List[int]):
        super().__init__(); self.boundaries = sorted(boundaries); self.current_stage = -1
    def _compute_stage(self, t: int) -> int: return sum(t>=b for b in self.boundaries)
    def _apply_stage(self, stage: int):
        env = self.training_env
        try: env.env_method("set_curriculum_stage", stage)
        except Exception:
            try:
                if isinstance(env, VecNormalize):
                    for e in env.venv.envs: e.set_curriculum_stage(stage)
                elif isinstance(env, VecEnv):
                    for e in env.envs: e.set_curriculum_stage(stage)
                else: env.set_curriculum_stage(stage)
            except Exception as ex:
                print(f"[curriculum] warn: {ex}")
    def _on_training_start(self) -> None:
        s = self._compute_stage(self.model.num_timesteps); self.current_stage = s; self._apply_stage(s)
    def _on_step(self) -> bool:
        t = self.model.num_timesteps; s = self._compute_stage(t)
        if s != self.current_stage:
            self.current_stage = s; self._apply_stage(s); print(f"[curriculum] stage {s} @ t={t}")
        return True

class SuccessMetricsCallback(BaseCallback):
    def __init__(self, window:int=100): super().__init__(); self.window=int(window); self._dist=[]
    def _on_step(self) -> bool:
        for inf in self.locals.get("infos", []):
            if isinstance(inf, dict) and "distance" in inf and inf["distance"] is not None:
                self._dist.append(float(inf["distance"]))
                if len(self._dist) > self.window: self._dist.pop(0)
        if self._dist: self.logger.record("custom/min_distance", float(min(self._dist)))
        return True

def _first_inner_env(env):
    if isinstance(env, VecNormalize): return env.venv.envs[0], True
    if isinstance(env, VecEnv): return env.envs[0], True
    return env, False

def _unwrap_to_base(obj):
    cur = obj
    for _ in range(32):
        if hasattr(cur, "base"): return cur.base
        if hasattr(cur, "env"): cur = cur.env; continue
        break
    raise AttributeError("Cannot find `.base` inside wrapped environment")

# ---------- vec env factories ----------
def _make_single_env(args, seed_offset: int, train_mode: bool):
    def _thunk():
        base = PickPlace3DOF_Gripper(
            episode_len_sec=8.0,
            curriculum=not args.no_curriculum,
            shaping=ShapingCfg(
                w_reach=args.w_dist, w_place=args.w_top, w_lift=args.w_lift,
                elbow_margin=args.elbow_margin, dist_cap=args.dist_cap,
                lift_h=0.12, place_cap=0.15,
            )
        )
        if args.base_substeps > 0: base.substeps = int(args.base_substeps)
        if args.inner_action_scale_mul != 1.0:
            base.action_scale = np.asarray(base.action_scale, dtype=float) * float(args.inner_action_scale_mul)

        env = PickPlaceHER_Shaped(
            base_env=base,
            thresh_enter=args.thresh, thresh_exit=args.success_exit, success_hold=args.success_hold,
            gamma=args.gamma, w_dist=args.w_dist, w_top=args.w_top, w_lift=args.w_lift,
            dist_cap=args.dist_cap, place_cap=args.place_cap, lift_h=0.12,
            act_l2=args.act_l2, act_rate_l2=args.act_rate_l2,
            action_smooth=args.action_smooth, action_scale_mul=args.action_scale_mul,
            ignore_base_termination=args.ignore_base_termination if train_mode else False,
        )
        env.set_curriculum_stage(0)
        env = Monitor(env, info_keywords=("is_success","distance","place_dist"))  # Monitor: логирование info_keys :contentReference[oaicite:2]{index=2}
        if args.seed is not None: env.reset(seed=args.seed + seed_offset)
        return env
    return _thunk

def make_vec_env_train(args):
    thunks = [_make_single_env(args, i, train_mode=True) for i in range(args.n_envs)]
    venv = SubprocVecEnv(thunks) if args.env_type=="subproc" and args.n_envs>1 else DummyVecEnv(thunks)
    if args.normalize:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0)  # VecNormalize сохраняется отдельно :contentReference[oaicite:3]{index=3}
    venv = VecMonitor(venv, info_keywords=("is_success","distance","place_dist"))  # VecMonitor для векторизованной среды :contentReference[oaicite:4]{index=4}
    return venv

def make_env_demo(args):
    """Единичная среда для демо/оценки (поддерживает normalize, с подгрузкой статы при наличии файла)."""
    base_single = _make_single_env(args, seed_offset=0, train_mode=False)()
    if not args.normalize:
        return base_single

    # ВАЖНО: никакого .save() на DummyVecEnv! Мы либо загружаем существующую статику VecNormalize,
    # либо создаём новую и переводим в режим eval. :contentReference[oaicite:5]{index=5}
    vec = DummyVecEnv([lambda: base_single])
    if os.path.exists(args.vecnorm_path):
        vec = VecNormalize.load(args.vecnorm_path, vec)  # загрузка статы с обучения
        vec.training = False; vec.norm_reward = False
    else:
        vec = VecNormalize(vec, norm_obs=True, norm_reward=False, clip_obs=10.0)
        vec.training = False; vec.norm_reward = False
    vec = VecMonitor(vec, info_keywords=("is_success","distance","place_dist"))
    return vec

def _get_max_ep_len_from_any(env) -> int:
    try:
        if isinstance(env, VecMonitor) and isinstance(env.venv, VecNormalize):
            return env.venv.venv.envs[0].base.max_steps
    except Exception: pass
    try:
        if isinstance(env, VecNormalize): return env.venv.envs[0].base.max_steps
    except Exception: pass
    try:
        if isinstance(env, VecEnv): return env.envs[0].base.max_steps
    except Exception: pass
    try:
        return env.base.max_steps
    except Exception:
        return 1000

# ---------- periodic viewer ----------
class PeriodicViewerCallback(BaseCallback):
    def __init__(self, make_single_env_fn, *, pv_every=10_000, pv_episodes=2, pv_slowdown=3.0,
                 pv_stage=0, normalize: bool=False, log_name="periodic_view"):
        super().__init__()
        self.make_single_env_fn = make_single_env_fn
        self.pv_every=int(pv_every); self.pv_episodes=int(pv_episodes)
        self.pv_slowdown=float(pv_slowdown); self.pv_stage=int(pv_stage)
        self.normalize=bool(normalize); self._next_tick=self.pv_every; self.log_name=log_name

    def _clone_vecnorm_stats(self, train_env, eval_venv):
        # <-- ИСПРАВЛЕНО: сохраняем/грузим ИМЕННО VecNormalize, не DummyVecEnv -->
        if not isinstance(train_env, VecNormalize):
            return eval_venv
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
            train_env.save(tmp.name)                      # save stats from training VecNormalize :contentReference[oaicite:6]{index=6}
            eval_venv = VecNormalize.load(tmp.name, eval_venv)
        eval_venv.training=False; eval_venv.norm_reward=False
        return eval_venv

    def _run_viewer_once(self):
        base_single = self.make_single_env_fn(train_mode=False)()
        if self.normalize and isinstance(self.training_env, VecNormalize):
            demo_env = DummyVecEnv([lambda: base_single])
            demo_env = self._clone_vecnorm_stats(self.training_env, demo_env)
            demo_env = VecMonitor(demo_env, info_keywords=("is_success","distance","place_dist"))
            env_for_policy = demo_env
            inner, _ = _first_inner_env(demo_env)
        else:
            env_for_policy = base_single
            inner = base_single

        try:
            if _is_veclike_env(env_for_policy):
                env_for_policy.env_method("set_curriculum_stage", self.pv_stage)
            else:
                target = inner.env if hasattr(inner,"env") else inner
                if hasattr(target,"set_curriculum_stage"):
                    target.set_curriculum_stage(self.pv_stage)
        except Exception: pass

        base = _unwrap_to_base(inner)
        step_wall = self.pv_slowdown * (base.dt * base.substeps)
        with mujoco.viewer.launch_passive(base.model, base.data, show_left_ui=False, show_right_ui=False) as viewer:
            for _ in range(self.pv_episodes):
                obs = _reset_robust(env_for_policy); done=False
                while viewer.is_running() and not done:
                    t0 = time.perf_counter()
                    act, _ = self.model.predict(obs, deterministic=True)
                    obs, done = _step_robust(env_for_policy, act)
                    viewer.sync()
                    dtw = time.perf_counter() - t0
                    if step_wall > dtw: time.sleep(step_wall - dtw)
        self.logger.record(f"{self.log_name}/last_step", float(self.model.num_timesteps))
        self.logger.record(f"{self.log_name}/episodes_shown", float(self.pv_episodes))

    def _on_step(self) -> bool:
        t = self.model.num_timesteps
        if self.pv_every>0 and t >= self._next_tick:
            print(f"[PeriodicViewer] t={t}: viewer x{self.pv_episodes} at stage {self.pv_stage}")
            self._run_viewer_once()
            self._next_tick += self.pv_every
        return True

# ---------- train / demo ----------
def train_sac_her(args):
    env = make_vec_env_train(args)
    max_ep_len = _get_max_ep_len_from_any(env)
    learning_starts = max(args.learning_starts if args.learning_starts>0 else 0, max_ep_len+1)
    train_freq_steps = args.train_freq_steps if args.train_freq_steps>0 else max_ep_len
    train_freq = (train_freq_steps, "step")
    gradient_steps = args.gradient_steps

    model = SAC(
        policy="MultiInputPolicy",
        env=env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=args.n_sampled_goal, goal_selection_strategy=args.goal_strategy),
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
        stats_window_size=args.stats_window_size,
    )
    print(f"[train] n_envs={args.n_envs}, max_ep_len={max_ep_len}, learning_starts={learning_starts}, train_freq={train_freq}, gradient_steps={gradient_steps}")

    boundaries = [int(x) for x in args.curr_boundaries.split(",")] if args.curr_boundaries else [150_000, 350_000]
    cbs: List[BaseCallback] = [CurriculumCallback(boundaries), SuccessMetricsCallback(window=args.stats_window_size)]

    def _single_env_factory_for_viewer(train_mode=False):
        return _make_single_env(args, seed_offset=12345, train_mode=train_mode)
    if args.pv_enabled:
        cbs.append(PeriodicViewerCallback(
            make_single_env_fn=_single_env_factory_for_viewer,
            pv_every=args.pv_every, pv_episodes=args.pv_episodes, pv_slowdown=args.pv_slowdown,
            pv_stage=args.pv_stage, normalize=args.normalize
        ))

    eval_env = make_env_demo(args)
    cbs.append(EvalCallback(eval_env, n_eval_episodes=10, eval_freq=max(10_000, train_freq_steps),
                            deterministic=True, render=False, verbose=1))

    model.learn(total_timesteps=args.train_steps, tb_log_name=args.tb_name, callback=cbs, log_interval=args.log_interval)
    model.save(args.model_path); print(f"[train] saved model: {args.model_path}")

    # <-- ИСПРАВЛЕНО: сохраняем статы корректно, даже если сверху обёрнут VecMonitor -->
    if args.normalize:
        vec = env.venv if isinstance(env, VecMonitor) else env
        if isinstance(vec, VecNormalize):
            vec.save(args.vecnorm_path)
            print(f"[train] saved VecNormalize: {args.vecnorm_path}")

    if args.save_replay_buffer:
        model.save_replay_buffer(args.replay_buffer_path)
        print(f"[train] saved replay buffer: {args.replay_buffer_path}")

def demo_sac_her(args):
    env = make_env_demo(args)
    model = SAC.load(args.model_path, env=env)
    inner, _ = _first_inner_env(env)
    base = _unwrap_to_base(inner)
    step_wall = args.slowdown * (base.dt * base.substeps)
    with mujoco.viewer.launch_passive(base.model, base.data, show_left_ui=False, show_right_ui=False) as viewer:
        for _ in range(args.demo_episodes):
            obs = _reset_robust(env); done=False
            while viewer.is_running() and not done:
                t0 = time.perf_counter()
                act, _ = model.predict(obs, deterministic=True)
                obs, done = _step_robust(env, act)
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw: time.sleep(step_wall - dtw)
    print("[demo] finished")

# ---------- CLI ----------
def build_argparser():
    p = argparse.ArgumentParser(description="SAC+HER (parallel+curriculum) for Pick&Place (3DoF arm + gripper)")
    p.add_argument("--train-steps", type=int, default=0)
    p.add_argument("--demo-episodes", type=int, default=0)
    p.add_argument("--model-path", type=str, default="sac_her_pickplace_parallel.zip")
    p.add_argument("--slowdown", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--env-type", type=str, default="subproc", choices=["dummy","subproc"])
    p.add_argument("--thresh", type=float, default=0.05)
    p.add_argument("--success-exit", type=float, default=0.06)
    p.add_argument("--success-hold", type=int, default=8)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--w-dist", type=float, default=4.0)
    p.add_argument("--w-top", type=float, default=1.6)
    p.add_argument("--w-lift", type=float, default=1.0)
    p.add_argument("--elbow-margin", type=float, default=0.06)
    p.add_argument("--dist-cap", type=float, default=0.10)
    p.add_argument("--place-cap", type=float, default=0.15)
    p.add_argument("--act-l2", type=float, default=1e-3)
    p.add_argument("--act-rate-l2", type=float, default=5e-3)
    p.add_argument("--action-smooth", type=float, default=0.85)
    p.add_argument("--action-scale-mul", type=float, default=0.9)
    p.add_argument("--ignore-base-termination", action="store_true")
    p.add_argument("--base-substeps", type=int, default=0)
    p.add_argument("--inner-action-scale-mul", type=float, default=1.0)
    p.add_argument("--n-sampled-goal", type=int, default=4)
    p.add_argument("--goal-strategy", type=str, default="future", choices=["future","final","episode"])  # HER future strategy note :contentReference[oaicite:7]{index=7}
    p.add_argument("--buffer-size", type=int, default=600_000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", default="auto_0.05")
    p.add_argument("--target-entropy", type=float, default=-2.5)
    p.add_argument("--learning-starts", type=int, default=0)
    p.add_argument("--train-freq-steps", type=int, default=0)
    p.add_argument("--gradient-steps", type=int, default=-1)
    p.add_argument("--tb-log", type=str, default="./tb_logs")
    p.add_argument("--tb-name", type=str, default="SAC_HER_PickPlace_ParCurr")
    p.add_argument("--normalize", action="store_true")
    p.add_argument("--vecnorm-path", type=str, default="vecnormalize_pickplace_parallel.pkl")
    p.add_argument("--stats-window-size", type=int, default=100)
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--save-replay-buffer", action="store_true")
    p.add_argument("--load-replay-buffer", action="store_true")
    p.add_argument("--replay-buffer-path", type=str, default="replay_buffer_pickplace_parallel.pkl")
    p.add_argument("--curr-boundaries", type=str, default="150000,350000")
    p.add_argument("--no-curriculum", action="store_true")
    p.add_argument("--pv-enabled", action="store_true")
    p.add_argument("--pv-every", type=int, default=10000)
    p.add_argument("--pv-episodes", type=int, default=3)
    p.add_argument("--pv-slowdown", type=float, default=3.0)
    p.add_argument("--pv-stage", type=int, default=0)
    return p

def main():
    args = build_argparser().parse_args()
    if args.train_steps > 0: train_sac_her(args)
    if args.demo_episodes > 0: demo_sac_her(args)

if __name__ == "__main__":
    main()
