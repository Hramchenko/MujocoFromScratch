# run_sac_her_touchcube.py
# ------------------------
# HER+SAC без изменения исходной среды/MJCF.
# PPO по-прежнему использует оригинальную TouchCube3DOF.

import time
import argparse
import numpy as np
import gymnasium as gym

from stable_baselines3 import SAC, HerReplayBuffer

# импортируем твою среду как есть
from touch_cube_3dof_strict_v3 import TouchCube3DOF, SLOWDOWN

# --- Обёртка GoalEnv для HER (Dict-obs + свой compute_reward) ---
from gymnasium import spaces

class TouchCube_HER_Wrapper(gym.Env):
    """
    Тонкая обёртка над TouchCube3DOF:
    - action_space = как у базы
    - observation_space = Dict(observation, achieved_goal, desired_goal)
    - compute_reward(): 0 (успех) / -1 иначе, по дистанции EEF↔cube с корректным порогом
    """
    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, base_env: TouchCube3DOF, her_success_thresh: float = 0.065):
        super().__init__()
        self.base = base_env
        self.her_success_thresh = float(her_success_thresh)

        self.action_space = self.base.action_space
        self.observation_space = spaces.Dict({
            "observation":   self.base.observation_space,
            "achieved_goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            "desired_goal":  spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
        })

    # --- Goal API ---
    def compute_reward(self, achieved, desired, info):
        # d: ||EEF - cube|| по батчу
        d = np.linalg.norm(achieved - desired, axis=-1)
        # Sparse стиль HER: 0 за успех, -1 иначе
        return np.where(d < self.her_success_thresh, 0.0, -1.0).astype(np.float32)

    # --- обычный Gym API проксируем в base ---
    def reset(self, *, seed=None, options=None):
        obs_vec, info = self.base.reset(seed=seed, options=options)
        ag = self._eef_pos().astype(np.float32)
        dg = self._cube_pos().astype(np.float32)
        return {"observation": obs_vec, "achieved_goal": ag, "desired_goal": dg}, info

    def step(self, action):
        # возьмём награду из базовой среды (dense+shaping) — она всё равно будет переопределена HER при семплинге
        obs_vec, r_env, terminated, truncated, info = self.base.step(action)
        ag = self._eef_pos().astype(np.float32)
        dg = self._cube_pos().astype(np.float32)
        return {"observation": obs_vec, "achieved_goal": ag, "desired_goal": dg}, float(r_env), terminated, truncated, info

    # вспомогательные читатели позиций из базовой среды
    def _eef_pos(self):  return self.base._eef_pos()
    def _cube_pos(self): return self.base._cube_pos()

# --- Тренировка SAC+HER (актуальная схема SB3 2.x) ---
def train_sac_her(total_steps=300_000):
    """
    HER = HerReplayBuffer + MultiInputPolicy, compute_reward берём из обёртки.
    Смотри оф. доку SB3: HerReplayBuffer, MultiInputPolicy, replay_buffer_kwargs. 
    """
    # базовую среду НЕ меняем
    base_env = TouchCube3DOF(episode_len_sec=6.0, curriculum=True)
    env = TouchCube_HER_Wrapper(base_env, her_success_thresh=0.065)

    model = SAC(
        policy="MultiInputPolicy",              # Dict-obs поддержка
        env=env,
        replay_buffer_class=HerReplayBuffer,    # включаем HER
        replay_buffer_kwargs=dict(
            n_sampled_goal=4,
            goal_selection_strategy="future",   # классика HER
            # copy_info_dict=True,              # не требуется, т.к. reward по дистанции
        ),
        buffer_size=300_000,
        batch_size=256,
        gamma=0.98,
        learning_rate=3e-4,
        ent_coef="auto_0.2",                    # авто-энтропия, чуть активнее исследование
        verbose=1,
    )
    model.learn(total_timesteps=total_steps)
    model.save("sac_her_touch_cube.zip")
    print("[train HER+SAC] saved model")

def demo_sac_her(episodes=3, deterministic=True):
    base_env = TouchCube3DOF(episode_len_sec=6.0, curriculum=False)
    env = TouchCube_HER_Wrapper(base_env, her_success_thresh=0.065)

    # ВАЖНО: для HER модель нужно грузить С УКАЗАНИЕМ env
    model = SAC.load("sac_her_touch_cube.zip", env=env)

    import mujoco, mujoco.viewer
    with mujoco.viewer.launch_passive(env.base.model, env.base.data,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        step_wall = SLOWDOWN * (env.base.dt * env.base.substeps)
        for ep in range(episodes):
            obs, _ = env.reset()
            done = False
            while viewer.is_running() and not done:
                t0 = time.perf_counter()
                act, _ = model.predict(obs, deterministic=deterministic)
                obs, r, term, trunc, info = env.step(act)
                done = bool(term or trunc)
                viewer.sync()
                dtw = time.perf_counter() - t0
                if step_wall > dtw:
                    time.sleep(step_wall - dtw)
        print("[demo HER] finished")

# --- CLI: запускаем только HER-часть, PPO оставляем из твоего файла ---
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-steps", type=int, default=0)
    ap.add_argument("--demo-episodes", type=int, default=0)
    args = ap.parse_args()

    if args.train_steps > 0:
        train_sac_her(args.train_steps)
    if args.demo_episodes > 0:
        demo_sac_her(args.demo_episodes)

if __name__ == "__main__":
    main()
