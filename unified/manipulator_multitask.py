"""
python unified/manipulator_multitask.py \
  --n-envs 8 --env-type subproc --normalize \
  --train-steps 600000 --curr-boundaries 150000,350000 \
  --ignore-base-termination \
  --w-dist 4.0 --w-top 1.6 --elbow-margin 0.06 --dist-cap 0.10 \
  --action-smooth 0.85 --action-scale-mul 0.95 \
  --ent-coef auto_0.05 --target-entropy -3.5 \
  --pv-enabled --pv-every 5000 --pv-episodes 3 --pv-slowdown 3 --pv-stage 1
  --tasks touch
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
                rewards[sel] = self.tasks[idx].compute_reward(
                    achieved[mask], desired[mask], [infos[k] for k in sel]
                )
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

def make_env_demo(args, clone_from=None, wrapper_fn=None):
    env = _make_single_env(args, seed_offset=0, train_mode=False, wrapper_fn=wrapper_fn)()
    if args.normalize:
        venv = DummyVecEnv([lambda: env])
        if clone_from is not None:
            venv = clone_vecnorm_stats(clone_from, venv)
            venv.training = False; venv.norm_reward = False
        elif os.path.exists(args.vecnorm_path):
            venv = VecNormalize.load(args.vecnorm_path, venv)
            venv.training = False; venv.norm_reward = False
            if isinstance(venv.obs_rms, dict):
                venv.norm_obs_keys = (["observation"] if "observation" in venv.obs_rms else list(venv.obs_rms.keys()))
        else:
            venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, norm_obs_keys=["observation"])
            venv.training = False; venv.norm_reward = False
        venv = VecMonitor(venv, info_keywords=("is_success", "distance", "task"))
        return venv
    return Monitor(env, info_keywords=("is_success", "distance", "task"))

# =========================
# CLI: расширяем базовый парсер
# =========================
def build_argparser_multitask():
    p = build_argparser()  # из базового файла
    p.add_argument("--tasks", type=str, default="",
                   help="Список задач через запятую, напр.: 'touch,lift'. Пусто = одна touch.")
    p.add_argument("--task-probs", type=str, default="",
                   help="Вероятности выбора задач через запятую (сумма=1), напр.: '0.7,0.3'. Пусто = равномерно.")
    return p

# =========================
# main
# =========================
def main():
    args = build_argparser_multitask().parse_args()
    if args.train_steps > 0:
        train_sac_her(args)   # используем реализацию из базового файла
    if args.demo_episodes > 0:
        demo_sac_her(args)

if __name__ == "__main__":
    main()
