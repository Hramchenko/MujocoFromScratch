import numpy as np
import gym




class MultiTaskDispatchEnv(gym.Env):
    """
    Полная делегация: reset/step/compute_reward/render/... -> активная задача.
    НИКАКИХ изменений структур данных тут нет — task_id и расширения делаются в задачах.
    """
    def __init__(self, task_envs, *, p=None, seeded_choice=True):
        """
        task_envs: List[BaseTaskGoalEnv]   (например, [TouchTaskEnv(...), PickLiftTaskEnv(...)])
        p: вероятности выбора задач (len=p == len(task_envs)), по умолчанию равномерно
        """
        super().__init__()
        assert len(task_envs) >= 2
        self.tasks = task_envs
        self.p = np.array(p, dtype=np.float32) if p is not None else None
        self._active = self.tasks[0]  # временно
        # пространства берём у первой задачи; остальные задачи обязаны совпадать
        self.action_space = self._active.action_space
        self.observation_space = self._active.observation_space
        self._rng = np.random.RandomState() if seeded_choice else np.random

        # sanity-check совпадения пространств
        for t in self.tasks[1:]:
            assert t.action_space == self.action_space, "action_space differs across tasks"
            assert t.observation_space == self.observation_space, "observation_space differs across tasks"

    def _choose(self):
        idx = (self._rng.choice(len(self.tasks), p=self.p) if self.p is not None
               else self._rng.randint(len(self.tasks)))
        self._active = self.tasks[idx]

    # --- Полная делегация: ---
    def reset(self, *, seed=None, options=None):
        self._choose()
        # делегируем reset выбранной задаче:
        return self._active.reset(seed=seed, options=options)

    def step(self, action):
        obs, rew, term, trunc, info = self._active.step(action)
        obs_aug = np.concatenate([obs["observation"], self._active.task_onehot], 0)
        info["task_id"] = self._active.task_id
        return  {"observation": obs_aug, "achieved_goal": obs["achieved_goal"], "desired_goal": obs["desired_goal"]}, rew, term, trunc, info

    # нужно для HER (SB3 вызывает compute_reward напрямую)
    def compute_reward(self, achieved: np.ndarray, desired: np.ndarray, infos: list[dict]) -> np.ndarray:
        # infos пришли из буфера (copy_info_dict=True)
        tasks = np.array([i.get("task_id") for i in infos])
        r = np.zeros(len(infos), dtype=np.float32)

        for task_idx, task in enumerate(self.tasks):
            mask = (tasks == task_idx)
            if mask.any():
                r[mask] = self.tasks[task_idx].compute_reward(
                    achieved[mask], desired[mask], [infos[k] for k in np.where(mask)[0]]
                )
        return r

    # опционально пробрасываем рендер/seed/close и т.п.
    def render(self): 
        if hasattr(self._active, "render"):
            return self._active.render()

    def close(self):
        for t in self.tasks:
            if hasattr(t, "close"):
                t.close()


