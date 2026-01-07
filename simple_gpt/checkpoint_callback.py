import os
import time
from datetime import datetime
from stable_baselines3.common.callbacks import BaseCallback

class PeriodicCheckpointCallback(BaseCallback):
    """
    Periodically saves:
      - model (e.g. tqc_touch_cube.zip)
      - replay buffer (replay_buffer.pkl)
      - VecNormalize stats (vecnormalize.pkl)
    into unique subfolders so they can be used as pretrained later.
    """

    def __init__(
        self,
        base_save_dir: str,
        vecnormalize_env,          # your train_env (VecNormalize)
        interval_sec: int = 30 * 60,
        name_prefix: str = "tqc_touch_cube",
        tag_prefix: str = "",
        save_replay_buffer: bool = True,
        save_vecnormalize: bool = True,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.base_save_dir = base_save_dir
        self.vec_env = vecnormalize_env
        self.interval_sec = int(interval_sec)
        self.name_prefix = name_prefix
        self.tag_prefix = tag_prefix.strip("_")
        self.save_replay_buffer = save_replay_buffer
        self.save_vecnormalize = save_vecnormalize

        self._last_save_time = None

    def _make_tag(self) -> str:
        # Example: simple_v5_nodepth__2026-01-04_14-32-10__steps_1234567
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        steps = int(getattr(self.model, "num_timesteps", 0))
        base = f"{ts}__steps_{steps}"
        if self.tag_prefix:
            return f"{self.tag_prefix}__{base}"
        return base

    def _save_now(self, reason: str = ""):
        os.makedirs(self.base_save_dir, exist_ok=True)

        tag = self._make_tag()
        subdir = os.path.join(self.base_save_dir, tag)
        os.makedirs(subdir, exist_ok=True)

        # 1) model
        model_path = os.path.join(subdir, self.name_prefix)
        self.model.save(model_path)

        # 2) replay buffer
        if self.save_replay_buffer and hasattr(self.model, "save_replay_buffer"):
            rb_path = os.path.join(subdir, "replay_buffer.pkl")
            self.model.save_replay_buffer(rb_path)

        # 3) VecNormalize stats
        if self.save_vecnormalize and self.vec_env is not None and hasattr(self.vec_env, "save"):
            vn_path = os.path.join(subdir, "vecnormalize.pkl")
            self.vec_env.save(vn_path)

        if self.verbose > 0:
            msg = f"[checkpoint] saved to: {subdir}"
            if reason:
                msg += f" ({reason})"
            print(msg)

    def _on_training_start(self) -> None:
        self._last_save_time = time.time()

    def _on_step(self) -> bool:
        now = time.time()
        if self._last_save_time is None:
            self._last_save_time = now

        if (now - self._last_save_time) >= self.interval_sec:
            self._save_now(reason=f"every {self.interval_sec}s")
            self._last_save_time = now
        return True

    def _on_training_end(self) -> None:
        # final save
        self._save_now(reason="training_end")
