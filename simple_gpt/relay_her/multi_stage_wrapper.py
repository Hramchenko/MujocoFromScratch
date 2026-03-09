import numpy as np
import gymnasium as gym
from gymnasium import spaces

class StageSampler:
    def __init__(self, n_stages: int, probs=None, rng=None):
        self.n_stages = n_stages
        self.probs = np.ones(n_stages, dtype=np.float64) / n_stages if probs is None else np.array(probs, dtype=np.float64)
        self.rng = np.random.default_rng() if rng is None else rng

    def sample(self) -> int:
        self.probs = self.probs / self.probs.sum()
        return int(self.rng.choice(self.n_stages, p=self.probs))

    def set_probs(self, probs):
        probs = np.array(probs, dtype=np.float64)
        probs = np.clip(probs, 1e-6, None)
        self.probs = probs / probs.sum()


class MultiStageGoalWrapper(gym.Wrapper):
    """
    Делает GoalEnv-интерфейс SB3-HER:
    obs = {"observation": ..., "achieved_goal": ..., "desired_goal": ...}
    + vectorized compute_reward()
    """
    def __init__(self, env: gym.Env, n_stages: int, goal_feat_dim: int, sampler: StageSampler):
        super().__init__(env)
        self.n_stages = n_stages
        self.goal_feat_dim = goal_feat_dim
        self.sampler = sampler

        # stage one-hot + goal features (общий размер фиксированный)
        self.goal_dim = n_stages + goal_feat_dim

        # observation: оставь как есть (Box), или сам собери вектор
        assert isinstance(env.observation_space, spaces.Box), "Для примера ожидаю Box, адаптируй под себя."
        self.observation_space = spaces.Dict({
            "observation": env.observation_space,
            "achieved_goal": spaces.Box(-np.inf, np.inf, shape=(self.goal_dim,), dtype=np.float32),
            "desired_goal": spaces.Box(-np.inf, np.inf, shape=(self.goal_dim,), dtype=np.float32),
        })

        self._stage_id = 0
        self._desired_feat = np.zeros((self.goal_feat_dim,), dtype=np.float32)

    # --- ТЕБЕ НАДО РЕАЛИЗОВАТЬ 2 ФУНКЦИИ ПОД СВОЮ СРЕДУ ---

    def _extract_achieved_features(self) -> np.ndarray:
        """
        Верни вектор длины goal_feat_dim, который отражает текущее достигнутое состояние
        (eef pos, cube pos, grasp flag, ...).
        """
        raise NotImplementedError

    def _sample_desired_features(self, stage_id: int) -> np.ndarray:
        """
        Верни вектор длины goal_feat_dim — "цель" для данной стадии.
        Важный момент: компоненты, не относящиеся к стадии, просто оставляй 0.
        """
        raise NotImplementedError

    def _stage_success(self, stage_id: int, achieved_feat: np.ndarray, desired_feat: np.ndarray) -> bool:
        """
        Логика успеха для стадии stage_id.
        Для sparse-reward обычно достаточно success->True/False.
        """
        raise NotImplementedError

    # --- СЛУЖЕБНОЕ ---

    def set_stage_probs(self, probs):
        self.sampler.set_probs(probs)

    def _pack_goal(self, stage_id: int, feat: np.ndarray) -> np.ndarray:
        g = np.zeros((self.goal_dim,), dtype=np.float32)
        g[stage_id] = 1.0  # one-hot
        g[self.n_stages:] = feat.astype(np.float32, copy=False)
        return g

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._stage_id = self.sampler.sample()
        self._desired_feat = self._sample_desired_features(self._stage_id)

        achieved = self._extract_achieved_features()
        out = {
            "observation": obs,
            "achieved_goal": self._pack_goal(self._stage_id, achieved),
            "desired_goal": self._pack_goal(self._stage_id, self._desired_feat),
        }
        info = dict(info)
        info["stage_id"] = self._stage_id
        return out, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        achieved = self._extract_achieved_features()
        success = self._stage_success(self._stage_id, achieved, self._desired_feat)

        # обычно для HER в robotics: reward = 0 если success else -1 (sparse)
        reward = 0.0 if success else -1.0

        out = {
            "observation": obs,
            "achieved_goal": self._pack_goal(self._stage_id, achieved),
            "desired_goal": self._pack_goal(self._stage_id, self._desired_feat),
        }

        info = dict(info)
        info["is_success"] = float(success)
        info["stage_id"] = self._stage_id
        return out, reward, terminated, truncated, info

    def compute_reward(self, achieved_goal, desired_goal, info):
        """
        Векторизованный reward нужен SB3-HER. :contentReference[oaicite:3]{index=3}
        """
        ag = np.atleast_2d(achieved_goal).astype(np.float32)
        dg = np.atleast_2d(desired_goal).astype(np.float32)

        stage = np.argmax(dg[:, :self.n_stages], axis=1)
        ag_feat = ag[:, self.n_stages:]
        dg_feat = dg[:, self.n_stages:]

        r = np.empty((ag.shape[0],), dtype=np.float32)
        for i in range(ag.shape[0]):
            ok = self._stage_success(int(stage[i]), ag_feat[i], dg_feat[i])
            r[i] = 0.0 if ok else -1.0

        return r if np.ndim(achieved_goal) > 1 else float(r[0])
