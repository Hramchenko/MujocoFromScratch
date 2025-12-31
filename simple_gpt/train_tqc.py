import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import imageio.v2 as imageio

import mujoco

from sb3_contrib import TQC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, sync_envs_normalization
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

from simple_gpt_env import TouchCubeEnv


# ---------- Video callback ----------
class TimedTrajectoryVideoCallback(BaseCallback):
    """
    Каждые interval_sec секунд записывает один эпизод (траекторию) в mp4.
    Работает с VecNormalize: синхронизирует статистики из train_env в eval_env.
    """
    def __init__(
        self,
        eval_env,
        video_dir: str = "videos",
        interval_sec: int = 600,   # 10 минут
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        deterministic: bool = True,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.video_dir = Path(video_dir)
        self.video_dir.mkdir(parents=True, exist_ok=True)

        self.interval_sec = int(interval_sec)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.deterministic = deterministic

        self._last_time = None

    def _init_callback(self) -> None:
        self._last_time = time.time()

    def _on_step(self) -> bool:
        now = time.time()
        if (now - self._last_time) < self.interval_sec:
            return True

        self._last_time = now
        self._record_one_episode()
        return True

    def _record_one_episode(self) -> None:
        # 1) синхронизируем нормализацию (если есть VecNormalize)
        try:
            sync_envs_normalization(self.training_env, self.eval_env)
        except Exception:
            pass

        # 2) достаем базовый (не-векторный) env для доступа к model/data
        # eval_env: VecNormalize(DummyVecEnv([Monitor(Env)]))
        base_env = self.eval_env.venv.envs[0]
        base_env_unwrapped = base_env.unwrapped

        # 3) создаем offscreen renderer
        renderer = mujoco.Renderer(base_env_unwrapped.model, height=self.height, width=self.width)

        # 4) запускаем эпизод и пишем кадры
        obs = self.eval_env.reset()
        frames = []
        ep_return = 0.0
        ep_len = 0

        # первый кадр
        renderer.update_scene(base_env_unwrapped.data)
        frames.append(renderer.render())

        while True:
            action, _ = self.model.predict(obs, deterministic=self.deterministic)
            obs, reward, done, info = self.eval_env.step(action)
            ep_return += float(reward)
            ep_len += 1

            renderer.update_scene(base_env_unwrapped.data)
            frames.append(renderer.render())

            if bool(done):
                break

        # 5) сохраняем mp4
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fname = f"traj_step_{self.num_timesteps}_{ts}_R{ep_return:.2f}_L{ep_len}.mp4"
        out_path = self.video_dir / fname

        with imageio.get_writer(out_path, fps=self.fps, codec="libx264", quality=8) as w:
            for fr in frames:
                w.append_data(fr)

        if self.verbose:
            print(f"[video] saved: {out_path} | return={ep_return:.2f} len={ep_len}")


# ---------- env factory ----------
def make_env(xml_path: str, seed: int = 0):
    def _thunk():
        env = TouchCubeEnv(
            xml_path=xml_path,
            frame_skip=10,
            max_steps=300,
        )
        env = Monitor(env)
        env.reset(seed=seed)
        return env
    return _thunk


if __name__ == "__main__":
    xml_path = "/home/user/ML/Robotics/MujocoFromScratch/unified/model.xml"  # положи рядом

    # ---- TRAIN ENV ----
    n_envs = 8
    train_env = DummyVecEnv([make_env(xml_path, seed=i) for i in range(n_envs)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    # ---- EVAL ENV (1 env) for видео ----
    eval_env = DummyVecEnv([make_env(xml_path, seed=12345)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

    # callback: 1 trajectory every ~10 minutes
    video_cb = TimedTrajectoryVideoCallback(
        eval_env=eval_env,
        video_dir="videos",
        interval_sec=600,  # 10 min
        width=640,
        height=480,
        fps=30,
        deterministic=True,
        verbose=1,
    )

    model = TQC(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        buffer_size=1_000_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[256, 256]),
        verbose=1,
    )

    model.learn(total_timesteps=2_000_000, callback=video_cb)

    os.makedirs("checkpoints/simple_gpt/", exist_ok=True)
    model.save("checkpoints/simple_gpt/tqc_touch_cube")
    train_env.save("checkpoints/simple_gpt/vecnormalize.pkl")
