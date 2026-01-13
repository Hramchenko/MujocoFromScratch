from stable_baselines3.common.callbacks import BaseCallback
from collections import defaultdict, deque
import numpy as np

class StageCurriculumCallback(BaseCallback):
    def __init__(self, n_stages: int, window: int = 200, verbose: int = 0):
        super().__init__(verbose)
        self.n_stages = n_stages
        self.window = window
        self.buf = {s: deque(maxlen=window) for s in range(n_stages)}

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", None)

        if dones is None:
            return True

        for i, done in enumerate(dones):
            if not done:
                continue
            info = infos[i]
            if "stage_id" in info and "is_success" in info:
                s = int(info["stage_id"])
                self.buf[s].append(float(info["is_success"]))

        # раз в несколько шагов можно пересчитать
        if self.n_calls % 1000 == 0:
            sr = np.array([
                (np.mean(self.buf[s]) if len(self.buf[s]) > 0 else 0.0)
                for s in range(self.n_stages)
            ], dtype=np.float64)

            # простой пример: если стадия s освоена (sr>0.8), даём больше веса s+1
            probs = np.ones(self.n_stages, dtype=np.float64) * 0.05
            probs[0] += 0.2  # базово не забываем stage0
            for s in range(self.n_stages - 1):
                if sr[s] > 0.8:
                    probs[s + 1] += 1.0

            # прокидываем в env (в VecEnv обычно через env_method)
            self.training_env.env_method("set_stage_probs", probs)

            # лог
            for s in range(self.n_stages):
                self.logger.record(f"stage/success_{s}", sr[s])

        return True
