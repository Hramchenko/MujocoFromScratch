import argparse
import time
import tempfile
from typing import Optional, List, Tuple, Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.vec_env import (
    DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize, VecMonitor
)
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.evaluation import evaluate_policy

import math
import time
import argparse
from dataclasses import dataclass
from typing import Any, Dict
import mujoco
import numpy as np

# ======================== Curriculum Callback ========================
class CurriculumCallback(BaseCallback):
    """Переключает "стадии" по num_timesteps; вызывает set_curriculum_stage(stage) через env_method."""
    def __init__(self, boundaries: List[int]):
        super().__init__()
        self.boundaries = sorted(boundaries)
        self.current_stage = -1

    def _compute_stage(self, t: int) -> int:
        return sum(t >= b for b in self.boundaries)

    def _apply_stage(self, stage: int):
        env = self.training_env
        try:
            env.env_method("set_curriculum_stage", stage)  # штатный способ для VecEnv
        except Exception:
            try:
                if isinstance(env, VecNormalize):
                    for e in env.venv.envs: e.set_curriculum_stage(stage)
                elif isinstance(env, VecEnv):
                    for e in env.envs: e.set_curriculum_stage(stage)
                else:
                    env.set_curriculum_stage(stage)
            except Exception as ex:
                print(f"[curriculum] warning: could not apply stage: {ex}")

    def _on_training_start(self) -> None:
        s = self._compute_stage(self.model.num_timesteps)
        self.current_stage = s
        self._apply_stage(s)

    def _on_step(self) -> bool:
        t = self.model.num_timesteps
        s = self._compute_stage(t)
        if s != self.current_stage:
            self.current_stage = s
            self._apply_stage(s)
            print(f"[curriculum] switch to stage {s} at t={t}")
        return True


# ======================== Success Metrics Callback ========================
class SuccessMetricsCallback(BaseCallback):
    """
    Доп. метрика в TB: custom/min_distance (минимальное distance за окно).
    rolllout/success_rate логируется через VecMonitor/Monitor (is_success @ final step).
    """
    def __init__(self, window:int=100):
        super().__init__()
        self.window = int(window)
        self._dist_window: List[float] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for inf in infos:
            if isinstance(inf, dict) and "distance" in inf and inf["distance"] is not None:
                self._dist_window.append(float(inf["distance"]))
                if len(self._dist_window) > self.window:
                    self._dist_window.pop(0)
        if self._dist_window:
            self.logger.record("custom/min_distance", float(min(self._dist_window)))
        return True


# === NEW: success_rate по задачам (rolling) ===
from collections import defaultdict, deque

class MultiTaskSuccessCallback(BaseCallback):
    """
    Логирует success_rate отдельно для каждого task (по info['task']).
    Требование: VecMonitor должен прокидывать 'is_success' и 'task' (вы уже добавили).
    - window: длина скользящего окна по эпизодам
    - print_every: печатать в stdout каждые N завершённых эпизодов (0 = не печатать)
    """
    def __init__(self, window: int = 100, print_every: int = 0, verbose: int = 0):
        super().__init__(verbose)
        self.window = max(1, int(window))
        self.print_every = int(print_every)
        self._buffers = defaultdict(lambda: deque(maxlen=self.window))
        self._curriculum_stages = defaultdict(lambda: 0)
        self._ep_counter = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos")
        dones = self.locals.get("dones")
        if infos is None or dones is None:
            return True

        # сбор завершённых эпизодов (батч по числу сред)
        for i, done in enumerate(dones):
            if not bool(done):
                continue
            info = infos[i] if isinstance(infos, (list, tuple)) else infos
            task = str(info.get("task", "unknown"))
            is_success = info.get("is_success", None)
            if is_success is None:
                continue
            stage = info["stage"]
            if self._curriculum_stages[task] != stage:
                self._buffers[task].clear()
                self._curriculum_stages[task] = stage
            self._buffers[task].append(1 if bool(is_success) else 0)
            self._ep_counter += 1

        # запись в logger (TensorBoard/консоль SB3)
        for task, buf in self._buffers.items():
            if len(buf) > 0:
                mean_val = sum(buf) / len(buf)
                self.logger.record(f"rollout/success_rate/{task}", float(mean_val))
                self.logger.record(f"rollout/episodes/{task}", len(buf))

        # опционально печатаем в stdout раз в N эпизодов
        if self.print_every > 0 and (self._ep_counter % self.print_every == 0) and self._ep_counter > 0:
            parts = []
            for task, buf in self._buffers.items():
                mean_val = (sum(buf) / len(buf)) if len(buf) else 0.0
                parts.append(f"{task}: {mean_val:.3f} (n={len(buf)})")
            if parts:
                print("[MultiTaskSuccess] " + " | ".join(parts))
        return True

from collections import defaultdict, deque
from typing import Optional, Literal
from stable_baselines3.common.callbacks import BaseCallback

# =========================
# 3) AdaptiveCurriculumCallback
# =========================
class AdaptiveCurriculumCallback(BaseCallback):
    """
    Адаптивно меняет curriculum stage по success_rate в окне завершённых эпизодов.
    Работает и «как есть» (общая метрика), и через TaskRoutedCallback (пер- тасково).
    Параметры:
      window               — длина окна в эпизодах
      threshold            — порог для повышения стадии
      lower_threshold      — порог для понижения (или None)
      min_stage, max_stage — границы стадий
      cooldown_episodes    — сколько завершённых эпизодов ждать между изменениями
    """
    def __init__(
        self,
        window: int = 100,
        threshold: float = 0.7,
        lower_threshold: Optional[float] = None,
        min_stage: int = 0,
        max_stage: Optional[int] = None,
        cooldown_episodes: int = 100,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.window = int(window)
        self.threshold = float(threshold)
        self.lower_threshold = None if lower_threshold is None else float(lower_threshold)
        self.min_stage = int(min_stage)
        self.max_stage = None if max_stage is None else int(max_stage)
        self.cooldown_episodes = int(cooldown_episodes)

        self._buf = deque(maxlen=self.window)  # 0/1 по завершённым эпизодам
        self._stage = self.min_stage
        self._since = 0

    def _apply_stage(self, new_stage: int, task_kwargs):
        new_stage = int(new_stage)
        # # разнести по воркерам
        # try:
        #     self.training_env.env_method("set_curriculum_stage", new_stage)
        # except Exception:
        #     env = self.training_env
        #     if hasattr(env, "set_curriculum_stage"):
        #         env.set_curriculum_stage(new_stage)
        self._stage = new_stage
        self.training_env.env_method("set_curriculum_stage", new_stage, **task_kwargs)
        self._since = 0
        if self.verbose:
            print(f"[AdaptiveCurriculum] stage -> {self._stage}")

    def _on_training_start(self, task_kwargs={}) -> None:
        self._apply_stage(self._stage, task_kwargs)

    def _on_step(self, task_kwargs={}) -> bool:
        infos = self.locals.get("infos")
        dones = self.locals.get("dones")
        if infos is None or dones is None:
            return True

        # собрать завершённые эпизоды
        for i, done in enumerate(dones):
            if not bool(done):
                continue
            info = infos[i] if isinstance(infos, (list, tuple)) else infos
            is_success = info.get("is_success")
            if is_success is None:
                continue
            self._buf.append(1 if bool(is_success) else 0)
            self._since += 1

        # лог
        if len(self._buf):
            sr = sum(self._buf) / len(self._buf)
            self.logger.record("curriculum/stage", float(self._stage))
            self.logger.record("curriculum/success_rate_window", float(sr))

        # менять стадию не чаще, чем раз в cooldown_episodes
        if self._since < self.cooldown_episodes or len(self._buf) < max(1, self.window // 4):
            return True

        sr = (sum(self._buf) / len(self._buf)) if len(self._buf) else 0.0
        # апгрейд
        if sr >= self.threshold:
            next_stage = self._stage + 1
            if (self.max_stage is None) or (next_stage <= self.max_stage):
                self._apply_stage(next_stage, task_kwargs)
            return True
        # даунгрейд
        if (self.lower_threshold is not None) and (sr < self.lower_threshold):
            next_stage = max(self.min_stage, self._stage - 1)
            if next_stage != self._stage:
                self._apply_stage(next_stage, task_kwargs)
        return True



from typing import Dict, Optional, List
from collections import defaultdict
from stable_baselines3.common.callbacks import BaseCallback





class TaskRoutedCallback(BaseCallback):
    """
    Роутит события по info['task'] в заданные колбэки.
    - Можно передать default_callback для задач без явного ключа.
    Пример:
        routed = TaskRoutedCallback(
            task_callbacks={
                "touch": cb_touch,
                "lift":  cb_lift,
            },
            default_callback=cb_all,      # опционально
            route_steps=True,
        )
    """
    def __init__(
        self,
        task_callbacks: Dict[str, BaseCallback],
        default_callback: Optional[BaseCallback] = None,
        verbose: int = 0,
        only_dones = False
    ):
        super().__init__(verbose)
        self.task_callbacks = dict(task_callbacks)
        self.default_callback = default_callback
        self.only_dones = only_dones


    # корректная инициализация детей
    def init_callback(self, model) -> None:
        super().init_callback(model)
        for cb in list(self.task_callbacks.values()) + ([self.default_callback] if self.default_callback else []):
            if cb is None: 
                continue
            cb.init_callback(model)

    # проброс жизненных хуков
    def on_training_start(self, locals_: dict[str, Any], globals_: dict[str, Any]) -> None:
        for cb in self._children(): cb.on_training_start(locals_, globals_)
    def on_rollout_start(self) -> None:
        for cb in self._children(): cb.on_rollout_start()
    def on_rollout_end(self) -> None:
        for cb in self._children(): cb.on_rollout_end()
    def on_training_end(self) -> None:
        for cb in self._children(): cb.on_training_end()

    def _children(self) -> List[BaseCallback]:
        kids = list(self.task_callbacks.values())
        if self.default_callback is not None:
            kids.append(self.default_callback)
        return kids

    def _route_to_child(self, child: BaseCallback, infos, dones) -> bool:
        """Подменяем child.locals на отфильтрованный батч и зовём _on_step()."""
        saved_locals = child.locals
        child.locals = dict(self.locals)
        child.locals["infos"] = infos
        child.locals["dones"] = dones
        try:
            ok = child._on_step()
            return (ok is not False)
        finally:
            child.locals = saved_locals

    def _on_step(self) -> bool:
        infos = self.locals.get("infos")
        dones = self.locals.get("dones")
        if infos is None or dones is None:
            return True

        # -------- per-step роутинг (все транзиции) --------

        per_task_step = defaultdict(lambda: {"infos": [], "dones": []})
        for i, info in enumerate(infos):
            task = str((info or {}).get("task", ""))
            done = bool(dones[i]) if isinstance(dones, (list, tuple, np.ndarray)) else bool(dones)
            if (not self.only_dones) or done:
                per_task_step[task]["infos"].append(info)
                per_task_step[task]["dones"].append(done)

        result = True
        for task, pack in per_task_step.items():
            child = self.task_callbacks.get(task, self.default_callback)
            if child is None:
                continue
            if not self._route_to_child(child, pack["infos"], pack["dones"]):
                result = False
        return result

from typing import List

class SequentialCallback(BaseCallback):
    """Вызывает список колбэков по очереди; если кто-то вернул False — останавливаемся."""
    def __init__(self, callbacks: List[BaseCallback], verbose: int = 0):
        super().__init__(verbose)
        self.callbacks = list(callbacks)

    def init_callback(self, model) -> None:
        super().init_callback(model)
        for cb in self.callbacks:
            cb.init_callback(model)

    def on_training_start(self, locals_: dict[str, Any], globals_: dict[str, Any]) -> None:
        for cb in self.callbacks:
            cb.on_training_start(locals_, globals_)

    def on_rollout_start(self) -> None:
        for cb in self.callbacks:
            cb.on_rollout_start()

    def on_rollout_end(self) -> None:
        for cb in self.callbacks:
            cb.on_rollout_end()

    def on_training_end(self) -> None:
        for cb in self.callbacks:
            cb.on_training_end()

    def on_step(self) -> bool:
        for cb in self.callbacks:
            if cb._on_step() is False:
                return False
        return True

import os
import json

class CheckpointEverythingCallback(BaseCallback):
    """
    Раз в N шагов сохраняет:
      - model.zip (SAC+HER)
      - vecnormalize.pkl (если есть VecNormalize)
      - replay_buffer.pkl (если включён save_buffer)
      - meta.json (curriculum stage, timestamp)
    """
    def __init__(self, save_model_fn, ckpt_dir: str, save_every: int, verbose: int = 1):
        super().__init__(verbose)
        self.save_model = save_model_fn
        self.ckpt_dir = ckpt_dir
        self.save_every = int(save_every)

    def _on_step(self) -> bool:
        if self.save_every <= 0:
            return True
        os.makedirs(self.ckpt_dir, exist_ok=True)
        n_steps = self.model.num_timesteps
        if n_steps > 0 and n_steps % self.save_every == 0:
            ckpt_dir = os.path.join(self.ckpt_dir, f"{n_steps:07d}")
            os.makedirs(ckpt_dir, exist_ok=True)
            self.save_model(ckpt_dir)
            if self.verbose:
                print(f"[ckpt] saved at {n_steps}: {ckpt_dir}")
        return True


def latest_ckpt(ckpt_dir: str):
    if not os.path.isdir(ckpt_dir):
        return None
    zips = [f for f in os.listdir(ckpt_dir) if f.startswith("model_step_") and f.endswith(".zip")]
    if not zips:
        return None
    # сортируем по шагам
    def step_of(name):  # model_step_123456.zip
        try:
            return int(name.split("model_step_")[1].split(".zip")[0])
        except Exception:
            return -1
    zips.sort(key=step_of)
    return os.path.join(ckpt_dir, zips[-1])

def load_vecnorm_if_any(env, vecnorm_candidate_path: str):
    # Если рядом с моделью есть соответствующий vecnormalize_*.pkl — загрузим
    from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
    if not isinstance(env, (DummyVecEnv, VecNormalize)):
        return env  # на всякий случай
    base = os.path.basename(vecnorm_candidate_path)
    if not os.path.exists(vecnorm_candidate_path):
        return env
    v = VecNormalize.load(vecnorm_candidate_path, env)
    v.training = True   # мы продолжаем обучение
    v.norm_reward = False
    # если Dict-obs: нормализуем только observation
    if isinstance(v.obs_rms, dict):
        v.norm_obs_keys = (["observation"] if "observation" in v.obs_rms else list(v.obs_rms.keys()))
    return v

from stable_baselines3.common.callbacks import EventCallback, Union










###########################
class EvalCallbackOrig(EventCallback):
    """
    Callback for evaluating an agent.

    .. warning::

      When using multiple environments, each call to  ``env.step()``
      will effectively correspond to ``n_envs`` steps.
      To account for that, you can use ``eval_freq = max(eval_freq // n_envs, 1)``

    :param eval_env: The environment used for initialization
    :param callback_on_new_best: Callback to trigger
        when there is a new best model according to the ``mean_reward``
    :param callback_after_eval: Callback to trigger after every evaluation
    :param n_eval_episodes: The number of episodes to test the agent
    :param eval_freq: Evaluate the agent every ``eval_freq`` call of the callback.
    :param log_path: Path to a folder where the evaluations (``evaluations.npz``)
        will be saved. It will be updated at each evaluation.
    :param best_model_save_path: Path to a folder where the best model
        according to performance on the eval env will be saved.
    :param deterministic: Whether the evaluation should
        use a stochastic or deterministic actions.
    :param render: Whether to render or not the environment during evaluation
    :param verbose: Verbosity level: 0 for no output, 1 for indicating information about evaluation results
    :param warn: Passed to ``evaluate_policy`` (warns if ``eval_env`` has not been
        wrapped with a Monitor wrapper)
    """

    def __init__(
        self,
        eval_env: Union[gym.Env, VecEnv],
        callback_on_new_best: Optional[BaseCallback] = None,
        callback_after_eval: Optional[BaseCallback] = None,
        n_eval_episodes: int = 5,
        eval_freq: int = 10000,
        log_path: Optional[str] = None,
        best_model_save_path: Optional[str] = None,
        deterministic: bool = True,
        render: bool = False,
        verbose: int = 1,
        warn: bool = True,
        use_normalization = True
    ):
        super().__init__(callback_after_eval, verbose=verbose)

        self.callback_on_new_best = callback_on_new_best
        if self.callback_on_new_best is not None:
            # Give access to the parent
            self.callback_on_new_best.parent = self

        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.best_mean_reward = -np.inf
        self.last_mean_reward = -np.inf
        self.deterministic = deterministic
        self.render = render
        self.warn = warn

        if eval_env is None:
            raise Exception()

        # Convert to VecEnv for consistency
        if not isinstance(eval_env, VecEnv):
            eval_env = DummyVecEnv([lambda: eval_env])  # type: ignore[list-item, return-value]

        self.eval_env = eval_env
        self.best_model_save_path = best_model_save_path
        # Logs will be written in ``evaluations.npz``
        if log_path is not None:
            log_path = os.path.join(log_path, "evaluations")
        self.log_path = log_path
        self.evaluations_results: list[list[float]] = []
        self.evaluations_timesteps: list[int] = []
        self.evaluations_length: list[list[int]] = []
        # For computing success rate
        self._is_success_buffer: list[bool] = []
        self.evaluations_successes: list[list[bool]] = []
        self.use_normalization = use_normalization

    def _init_callback(self) -> None:
        # Does not work in some corner cases, where the wrapper is not the same
        if not isinstance(self.training_env, type(self.eval_env)):
            warnings.warn("Training and eval env are not of the same type" f"{self.training_env} != {self.eval_env}")

        # Create folders if needed
        if self.best_model_save_path is not None:
            os.makedirs(self.best_model_save_path, exist_ok=True)
        if self.log_path is not None:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

        # Init callback called on new best model
        if self.callback_on_new_best is not None:
            self.callback_on_new_best.init_callback(self.model)

    def _log_success_callback(self, locals_: dict[str, Any], globals_: dict[str, Any]) -> None:
        """
        Callback passed to the  ``evaluate_policy`` function
        in order to log the success rate (when applicable),
        for instance when using HER.

        :param locals_:
        :param globals_:
        """
        info = locals_["info"]

        if locals_["done"]:
            maybe_is_success = info.get("is_success")
            if maybe_is_success is not None:
                self._is_success_buffer.append(maybe_is_success)

    def _on_step(self) -> bool:
        continue_training = True

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # Sync training and eval env if there is VecNormalize
            # if self.model.get_vec_normalize_env() is not None:
            #     try:
            #         sync_envs_normalization(self.training_env, self.eval_env)
            #     except AttributeError as e:
            #         raise AssertionError(
            #             "Training and eval env are not wrapped the same way, "
            #             "see https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html#evalcallback "
            #             "and warning above."
            #         ) from e

            from mujoco_common import clone_vecnorm_stats

            if self.use_normalization:
                clone_vecnorm_stats(self.training_env, self.eval_env, freeze_stats=True)

            curriculum_stage = self.training_env.env_method("get_curriculum_stage")
            from mujoco_common import clone_vecnorm_stats, is_veclike_env
            if is_veclike_env(self.training_env):
                curriculum_stage = curriculum_stage[0]
            self.eval_env.env_method("set_curriculum_stage", curriculum_stage)
            # Reset success rate buffer
            self._is_success_buffer = []

            episode_rewards, episode_lengths = evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                render=self.render,
                deterministic=self.deterministic,
                return_episode_rewards=True,
                warn=self.warn,
                callback=self._log_success_callback,
            )

            if self.log_path is not None:
                assert isinstance(episode_rewards, list)
                assert isinstance(episode_lengths, list)
                self.evaluations_timesteps.append(self.num_timesteps)
                self.evaluations_results.append(episode_rewards)
                self.evaluations_length.append(episode_lengths)

                kwargs = {}
                # Save success log if present
                if len(self._is_success_buffer) > 0:
                    self.evaluations_successes.append(self._is_success_buffer)
                    kwargs = dict(successes=self.evaluations_successes)

                np.savez(
                    self.log_path,
                    timesteps=self.evaluations_timesteps,
                    results=self.evaluations_results,
                    ep_lengths=self.evaluations_length,
                    **kwargs,  # type: ignore[arg-type]
                )

            mean_reward, std_reward = np.mean(episode_rewards), np.std(episode_rewards)
            mean_ep_length, std_ep_length = np.mean(episode_lengths), np.std(episode_lengths)
            self.last_mean_reward = float(mean_reward)

            if self.verbose >= 1:
                print(f"Eval num_timesteps={self.num_timesteps}, " f"episode_reward={mean_reward:.2f} +/- {std_reward:.2f}")
                print(f"Episode length: {mean_ep_length:.2f} +/- {std_ep_length:.2f}")
            # Add to current Logger
            self.logger.record("eval/curriculum", curriculum_stage)
            self.logger.record("eval/mean_reward", float(mean_reward))
            self.logger.record("eval/mean_ep_length", mean_ep_length)

            if len(self._is_success_buffer) > 0:
                success_rate = np.mean(self._is_success_buffer)
                if self.verbose >= 1:
                    print(f"Success rate: {100 * success_rate:.2f}%")
                self.logger.record("eval/success_rate", success_rate)

            # Dump log so the evaluation results are printed with the correct timestep
            self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
            self.logger.dump(self.num_timesteps)

            if mean_reward > self.best_mean_reward:
                if self.verbose >= 1:
                    print("New best mean reward!")
                if self.best_model_save_path is not None:
                    self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                self.best_mean_reward = float(mean_reward)
                # Trigger callback on new best model, if needed
                if self.callback_on_new_best is not None:
                    continue_training = self.callback_on_new_best.on_step()

            # Trigger callback after every evaluation, if needed
            if self.callback is not None:
                continue_training = continue_training and self._on_event()

        return continue_training

    def update_child_locals(self, locals_: dict[str, Any]) -> None:
        """
        Update the references to the local variables.

        :param locals_: the local variables during rollout collection
        """
        if self.callback:
            self.callback.update_locals(locals_)
            


































class EvalCallbackMy(EventCallback):
    """
    Callback for evaluating an agent.

    .. warning::

      When using multiple environments, each call to  ``env.step()``
      will effectively correspond to ``n_envs`` steps.
      To account for that, you can use ``eval_freq = max(eval_freq // n_envs, 1)``

    :param eval_env: The environment used for initialization
    :param callback_on_new_best: Callback to trigger
        when there is a new best model according to the ``mean_reward``
    :param callback_after_eval: Callback to trigger after every evaluation
    :param n_eval_episodes: The number of episodes to test the agent
    :param eval_freq: Evaluate the agent every ``eval_freq`` call of the callback.
    :param log_path: Path to a folder where the evaluations (``evaluations.npz``)
        will be saved. It will be updated at each evaluation.
    :param best_model_save_path: Path to a folder where the best model
        according to performance on the eval env will be saved.
    :param deterministic: Whether the evaluation should
        use a stochastic or deterministic actions.
    :param render: Whether to render or not the environment during evaluation
    :param verbose: Verbosity level: 0 for no output, 1 for indicating information about evaluation results
    :param warn: Passed to ``evaluate_policy`` (warns if ``eval_env`` has not been
        wrapped with a Monitor wrapper)
    """

    def __init__(
        self,
        make_single_env_fn,
        use_normalization: bool,
        callback_on_new_best: Optional[BaseCallback] = None,
        callback_after_eval: Optional[BaseCallback] = None,
        n_eval_episodes: int = 5,
        eval_freq: int = 10000,
        log_path: Optional[str] = None,
        best_model_save_path: Optional[str] = None,
        deterministic: bool = True,
        render: bool = False,
        verbose: int = 1,
        warn: bool = True,
    ):
        super().__init__(callback_after_eval, verbose=verbose)

        self.callback_on_new_best = callback_on_new_best
        if self.callback_on_new_best is not None:
            # Give access to the parent
            self.callback_on_new_best.parent = self

        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.best_mean_reward = -np.inf
        self.last_mean_reward = -np.inf
        self.deterministic = deterministic
        self.render = render
        self.warn = warn

        self.make_single_env_fn = make_single_env_fn

        self.best_model_save_path = best_model_save_path
        # Logs will be written in ``evaluations.npz``
        if log_path is not None:
            log_path = os.path.join(log_path, "evaluations")
        self.log_path = log_path
        self.evaluations_results: list[list[float]] = []
        self.evaluations_timesteps: list[int] = []
        self.evaluations_length: list[list[int]] = []
        # For computing success rate
        self._is_success_buffer: list[bool] = []
        self.evaluations_successes: list[list[bool]] = []
        self.use_normalization = use_normalization
        # self.N = 0

    def _init_callback(self) -> None:
        # Create folders if needed
        if self.best_model_save_path is not None:
            os.makedirs(self.best_model_save_path, exist_ok=True)
        if self.log_path is not None:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

        # Init callback called on new best model
        if self.callback_on_new_best is not None:
            self.callback_on_new_best.init_callback(self.model)

    def _log_success_callback(self, locals_: dict[str, Any], globals_: dict[str, Any]) -> None:
        """
        Callback passed to the  ``evaluate_policy`` function
        in order to log the success rate (when applicable),
        for instance when using HER.

        :param locals_:
        :param globals_:
        """
        info = locals_["info"]

        if locals_["done"]:
            maybe_is_success = info.get("is_success")
            if maybe_is_success is not None:
                self._is_success_buffer.append(maybe_is_success)

    def _on_step(self) -> bool:
        continue_training = True

        # self.N += 1
        # print("N", self.n_calls, self.N)

        if self.eval_freq > 0 and (self.n_calls + 1) % self.eval_freq == 0:
            #print(f"Evaluation on {self.n_calls}...")
            from mujoco_common import clone_vecnorm_stats, is_veclike_env

            base_single = self.make_single_env_fn(train_mode=False)()
            # 2) при необходимости подключаем VecNormalize со статами тренировки
            if self.use_normalization:
                # eval_env = DummyVecEnv([lambda: base_single])
                # eval_env = clone_vecnorm_stats(self.training_env, eval_env, freeze_stats=True)

                #eval_env = DummyVecEnv([lambda: base_single])
                eval_env = base_single
                # Convert to VecEnv for consistency
                # if not isinstance(eval_env, VecEnv):
                #     eval_env = DummyVecEnv([lambda: eval_env])  # type: ignore[list-item, return-value]

                # Sync training and eval env if there is VecNormalize
                if self.model.get_vec_normalize_env() is not None:
                    try:
                        sync_envs_normalization(self.training_env, self.eval_env)
                    except AttributeError as e:
                        raise AssertionError(
                            "Training and eval env are not wrapped the same way, "
                            "see https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html#evalcallback "
                            "and warning above."
                        ) from e


            else:
                eval_env = base_single





            curriculum_stage = self.training_env.env_method("get_curriculum_stage")
            if is_veclike_env(self.training_env):
                curriculum_stage = curriculum_stage[0]
            eval_env.env_method("set_curriculum_stage", curriculum_stage)
            #curriculum_stage_eval = self.training_env.env_method("get_curriculum_stage")
            #print(f"Curriculum {curriculum_stage}")

 
            # Reset success rate buffer
            self._is_success_buffer = []

            episode_rewards, episode_lengths = evaluate_policy(
                self.model,
                eval_env,
                n_eval_episodes=self.n_eval_episodes,
                render=self.render,
                deterministic=self.deterministic,
                return_episode_rewards=True,
                warn=self.warn,
                callback=self._log_success_callback,
            )

            if self.log_path is not None:
                assert isinstance(episode_rewards, list)
                assert isinstance(episode_lengths, list)
                self.evaluations_timesteps.append(self.num_timesteps)
                self.evaluations_results.append(episode_rewards)
                self.evaluations_length.append(episode_lengths)

                kwargs = {}
                # Save success log if present
                if len(self._is_success_buffer) > 0:
                    self.evaluations_successes.append(self._is_success_buffer)
                    kwargs = dict(successes=self.evaluations_successes)

                np.savez(
                    self.log_path,
                    timesteps=self.evaluations_timesteps,
                    results=self.evaluations_results,
                    ep_lengths=self.evaluations_length,
                    **kwargs,  # type: ignore[arg-type]
                )

            mean_reward, std_reward = np.mean(episode_rewards), np.std(episode_rewards)
            mean_ep_length, std_ep_length = np.mean(episode_lengths), np.std(episode_lengths)
            self.last_mean_reward = float(mean_reward)

            if self.verbose >= 1:
                print(f"Eval n_calls={self.n_calls} curr={curriculum_stage} num_timesteps={self.num_timesteps}, " f"episode_reward={mean_reward:.2f} +/- {std_reward:.2f}")
                print(f"Episode length: {mean_ep_length:.2f} +/- {std_ep_length:.2f}")
            # Add to current Logger
            self.logger.record("eval/n_calls", self.n_calls)
            self.logger.record("eval/curriculum", curriculum_stage)
            #self.logger.record("eval/curriculum_ev", curriculum_stage_eval)
            self.logger.record("eval/mean_reward", float(mean_reward))
            self.logger.record("eval/mean_ep_length", mean_ep_length)

            if len(self._is_success_buffer) > 0:
                success_rate = np.mean(self._is_success_buffer)
                if self.verbose >= 1:
                    print(f"Success rate: {100 * success_rate:.2f}%")
                self.logger.record("eval/success_rate", success_rate)

            # Dump log so the evaluation results are printed with the correct timestep
            self.logger.record("time/total_timesteps", self.num_timesteps, exclude="tensorboard")
            self.logger.dump(self.num_timesteps)

            if mean_reward > self.best_mean_reward:
                if self.verbose >= 1:
                    print("New best mean reward!")
                if self.best_model_save_path is not None:
                    self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                self.best_mean_reward = float(mean_reward)
                # Trigger callback on new best model, if needed
                if self.callback_on_new_best is not None:
                    continue_training = self.callback_on_new_best.on_step()

            # Trigger callback after every evaluation, if needed
            if self.callback is not None:
                continue_training = continue_training and self._on_event()

        #return continue_training
        return True

    def update_child_locals(self, locals_: dict[str, Any]) -> None:
        """
        Update the references to the local variables.

        :param locals_: the local variables during rollout collection
        """
        if self.callback:
            self.callback.update_locals(locals_)
