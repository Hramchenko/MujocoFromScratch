import numpy as np
import gymnasium as gym


class GripperJitterWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        grip_idx: int = -1,
        X: int = 100,
        p_base: float = 0.2,
        period: int = 10,
        pulse_len: int = 20,
        mag: float = 1.0,
        # новое:
        high_thr: float = 0.9,       # порог "уверенной" команды
        high_scale: float = 1/3,     # во сколько раз уменьшить p при |a_grip|>=high_thr
        seed: int | None = None,
    ):
        super().__init__(env)
        self.grip_idx = grip_idx
        self.X = int(X)
        self.p_base = float(p_base)
        self.period = int(period)
        self.pulse_len = int(pulse_len)
        self.mag = float(mag)

        self.high_thr = float(high_thr)
        self.high_scale = float(high_scale)

        self._rng = np.random.default_rng(seed)
        self._t = 0
        self._pulse_remaining = 0
        self._pulse_value = 0.0

        assert isinstance(self.action_space, gym.spaces.Box)

    def reset(self, **kwargs):
        self._t = 0
        self._pulse_remaining = 0
        self._pulse_value = 0.0
        return self.env.reset(**kwargs)

    def _get_idx(self, a: np.ndarray) -> int:
        idx = self.grip_idx
        if idx < 0:
            idx = a.shape[0] + idx
        return idx

    def step(self, action):
        a = np.asarray(action, dtype=np.float32).copy()
        idx = self._get_idx(a)

        # --- вероятность зависит от текущей команды политики по gripper
        a_grip = float(a[idx])
        p_eff = self.p_base
        if abs(a_grip) >= self.high_thr:
            p_eff *= self.high_scale   # например /3

        # --- запускаем импульс
        if self._t < self.X and self._pulse_remaining <= 0:
            if (self.period > 0) and (self._t % self.period == 0):
                if self._rng.random() < p_eff:
                    sign = -1.0 if self._rng.random() < 0.5 else 1.0
                    self._pulse_value = sign * self.mag
                    self._pulse_remaining = self.pulse_len

        # --- применяем импульс
        if self._pulse_remaining > 0:
            a[idx] = np.clip(self._pulse_value, -1.0, 1.0)
            self._pulse_remaining -= 1

        self._t += 1
        return self.env.step(a)


    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()


    def get_debug_snapshot(self):
        return self.env.get_debug_snapshot()    
    
    def compute_reward(self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info):
        return self.env.compute_reward(achieved_goal, desired_goal, info)