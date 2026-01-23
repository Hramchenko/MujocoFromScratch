import numpy as np
import gymnasium as gym


class GripperJitterWrapper(gym.Wrapper):
    """
    На первых X шагах эпизода иногда подменяет ТОЛЬКО gripper-компоненту action
    на импульс +mag или -mag (в терминах [-1,1]).

    Работает и для delta-actions: вы подаете дельту, а wrapper временами
    добавляет исследовательский "пинок" только по gripper-координате.
    """

    def __init__(
        self,
        env: gym.Env,
        grip_idx: int = -1,     # индекс gripper-компоненты в action
        X: int = 100,            # первые X шагов эпизода активны
        p: float = 0.2,         # вероятность запустить импульс в момент проверки
        period: int = 10,       # проверяем каждые period шагов
        pulse_len: int = 20,     # длительность импульса (шагов)
        mag: float = 1.0,       # величина подмены в [-1,1]
        seed: int | None = None,
    ):
        super().__init__(env)
        self.grip_idx = grip_idx
        self.X = int(X)
        self.p = float(p)
        self.period = int(period)
        self.pulse_len = int(pulse_len)
        self.mag = float(mag)

        self._rng = np.random.default_rng(seed)
        self._t = 0
        self._pulse_remaining = 0
        self._pulse_value = 0.0

        # sanity: action space должен быть Box
        assert isinstance(self.action_space, gym.spaces.Box)
        assert self.action_space.shape is not None

    def reset(self, **kwargs):
        self._t = 0
        self._pulse_remaining = 0
        self._pulse_value = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        a = np.asarray(action, dtype=np.float32).copy()

        # --- решаем, запускать ли новый импульс
        if self._t < self.X and self._pulse_remaining <= 0:
            if (self.period > 0) and (self._t % self.period == 0):
                if self._rng.random() < self.p:
                    sign = -1.0 if self._rng.random() < 0.5 else 1.0
                    self._pulse_value = sign * self.mag
                    self._pulse_remaining = self.pulse_len

        # --- если импульс активен: подменяем только gripper-компоненту
        if self._pulse_remaining > 0:
            idx = self.grip_idx
            # поддержка отрицательного индекса
            if idx < 0:
                idx = a.shape[0] + idx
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