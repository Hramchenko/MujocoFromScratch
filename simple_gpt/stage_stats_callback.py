from collections import deque
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

class StageRunningPctCallback(BaseCallback):
    """
    Бегущее среднее (по окну из последних N эпизодов) процентов эпизодов,
    завершившихся на каждой стадии.
    """
    def __init__(self, stage_names, window_size=100, verbose=0):
        super().__init__(verbose)
        self.stage_names = list(stage_names)
        self.window_size = int(window_size)
        self._stage_buf = deque(maxlen=self.window_size)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        # VecEnv: по одному info/done на каждую параллельную среду
        for info, done in zip(infos, dones):
            if not done:
                continue
            stage = info.get("stage", None)
            if stage is None:
                continue
            self._stage_buf.append(int(stage))

        if len(self._stage_buf) > 0:
            counts = np.bincount(
                np.asarray(self._stage_buf, dtype=np.int64),
                minlength=len(self.stage_names),
            )
            total = float(len(self._stage_buf))
            for i, name in enumerate(self.stage_names):
                self.logger.record(f"rollout/stage {i}({name})", 100.0 * counts[i] / total)
            self.logger.record("rollout/stage_window", len(self._stage_buf))

        return True


class StatsPrintingCallback(BaseCallback):
    """
    Бегущее среднее (по окну из последних N эпизодов) процентов эпизодов,
    завершившихся на каждой стадии.
    """
    def __init__(self, window_size=100, verbose=0):
        super().__init__(verbose)
        self.window_size = int(window_size)
        self._stage_buf = {}

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        # VecEnv: по одному info/done на каждую параллельную среду
        for info, done in zip(infos, dones):
            if not done:
                continue
            for k in info:
                if k.startswith("stats/"):
                    if k not in self._stage_buf:
                        self._stage_buf[k] = deque(maxlen=self.window_size)
                    val = float(info[k])
                    self._stage_buf[k].append(val)
            
        for k in self._stage_buf:
            if len(self._stage_buf[k]) > 0:
                arr = np.asarray(self._stage_buf[k], dtype=np.float32)
                self.logger.record(f"{k}", f"{arr.mean():.3e}±{2*arr.std()/abs(arr.mean()):.2f}%")

        return True