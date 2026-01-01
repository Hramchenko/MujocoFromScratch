import time
from datetime import datetime
from pathlib import Path

import imageio.v2 as imageio

import mujoco

from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, sync_envs_normalization
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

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