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
    def __init__(self, ckpt_dir: str, save_every: int, save_buffer: bool = True, verbose: int = 1):
        super().__init__(verbose)
        self.ckpt_dir = ckpt_dir
        self.save_every = int(save_every)
        self.save_buffer = bool(save_buffer)
        os.makedirs(self.ckpt_dir, exist_ok=True)

    def _get_vecnorm(self):
        # пытаемся найти VecNormalize-обёртку
        try:
            from stable_baselines3.common.vec_env import VecNormalize
            env = self.training_env
            return env if isinstance(env, VecNormalize) else None
        except Exception:
            return None

    def _curriculum_stage_snapshot(self):
        # пытаемся спросить стадии у всех воркеров
        stages = None
        try:
            stages = self.training_env.env_method("get_curriculum_stage")
        except Exception:
            # ок, может только у корневой среды
            env = self.training_env
            if hasattr(env, "get_curriculum_stage"):
                stages = [env.get_curriculum_stage()]
        return stages

    def _on_step(self) -> bool:
        if self.save_every <= 0:
            return True
        # глобальный счётчик шагов (суммарно)
        n_steps = self.num_timesteps
        if n_steps > 0 and n_steps % self.save_every == 0:
            tag = f"step_{n_steps}"
            stamp = time.strftime("%Y%m%d_%H%M%S")

            model_path   = os.path.join(self.ckpt_dir, f"model_{tag}.zip")
            vecnorm_path = os.path.join(self.ckpt_dir, f"vecnormalize_{tag}.pkl")
            rb_path      = os.path.join(self.ckpt_dir, f"replay_buffer_{tag}.pkl")
            meta_path    = os.path.join(self.ckpt_dir, f"meta_{tag}.json")

            # 1) модель
            self.model.save(model_path)
            # 2) VecNormalize статы
            vn = self._get_vecnorm()
            if vn is not None:
                vn.save(vecnorm_path)
            # 3) реплей буфер
            if self.save_buffer:
                try:
                    self.model.save_replay_buffer(rb_path)
                except Exception as e:
                    if self.verbose:
                        print(f"[ckpt] replay buffer save failed: {e}")
            # 4) мета
            meta = {
                "timestamp": stamp,
                "num_timesteps": int(n_steps),
                "curriculum_stage": self._curriculum_stage_snapshot(),
            }
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

            if self.verbose:
                print(f"[ckpt] saved at {n_steps}: {model_path}")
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



