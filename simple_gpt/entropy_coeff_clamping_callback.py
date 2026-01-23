import math
from typing import Optional

import torch as th
from stable_baselines3.common.callbacks import BaseCallback


class EntropyCoeffClampingCallback(BaseCallback):
    """
    Keeps entropy coefficient (alpha) within [min_ent_coef, max_ent_coef] for algorithms with ent_coef='auto_*'
    (e.g., SAC, TQC in SB3-contrib), by clamping model.log_ent_coef.

    - Set min_ent_coef to prevent exploration collapse.
    - Optionally set max_ent_coef to prevent too much randomness.
    - start_timesteps lets alpha learn freely at the beginning, then clamp later.
    """

    def __init__(
        self,
        min_ent_coef: float = 1e-3,
        max_ent_coef: Optional[float] = None,
        check_freq: int = 1000,
        start_timesteps: int = 0,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        assert min_ent_coef > 0.0
        if max_ent_coef is not None:
            assert max_ent_coef > 0.0
            assert max_ent_coef >= min_ent_coef
        assert check_freq >= 1
        assert start_timesteps >= 0

        self.min_ent_coef = float(min_ent_coef)
        self.max_ent_coef = None if max_ent_coef is None else float(max_ent_coef)
        self.check_freq = int(check_freq)
        self.start_timesteps = int(start_timesteps)

        self._min_log = math.log(self.min_ent_coef)
        self._max_log = None if self.max_ent_coef is None else math.log(self.max_ent_coef)

    def _on_step(self) -> bool:
        # Do it редко, чтобы не тормозить обучение
        if (self.num_timesteps < self.start_timesteps) or (self.n_calls % self.check_freq != 0):
            return True

        model = self.model

        # Works for SAC/TQC-like implementations that have log_ent_coef as a torch parameter
        if not hasattr(model, "log_ent_coef") or model.log_ent_coef is None:
            if self.verbose > 0 and self.n_calls % (self.check_freq * 10) == 0:
                print("[EntropyCoeffClampingCallback] model.log_ent_coef not found; nothing to clamp.")
            return True

        with th.no_grad():
            old_log = float(model.log_ent_coef.item())
            new_log = old_log

            if new_log < self._min_log:
                new_log = self._min_log
            if self._max_log is not None and new_log > self._max_log:
                new_log = self._max_log

            if new_log != old_log:
                model.log_ent_coef.data.fill_(new_log)
                if self.verbose > 0:
                    old_alpha = math.exp(old_log)
                    new_alpha = math.exp(new_log)
                    print(
                        f"[EntropyCoeffClampingCallback] Clamped ent_coef: {old_alpha:.3e} -> {new_alpha:.3e} "
                        f"at t={self.num_timesteps}"
                    )

        return True
