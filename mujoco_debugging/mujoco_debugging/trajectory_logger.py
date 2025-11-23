# trajectory_logger.py
from pathlib import Path
import os, json, numpy as np
from stable_baselines3.common.callbacks import BaseCallback
import pickle

"""
    # Добавь эти методы в env

    def _ensure_ids(self):
        if not hasattr(self, "_eef_site_id"):
            self._eef_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_center_site")  # поменяйте имя


    # Возвращает словарь numpy-массивов/чисел для логгинга.
    def get_debug_snapshot(self):
        
        self._ensure_ids()
        m, d = self.model, self.data

        snap = {
            "t": float(d.time),
            "qpos": d.qpos.copy(),                       # (nq,)
            "qvel": d.qvel.copy(),                       # (nv,)
            "ctrl": d.ctrl.copy(),                       # (nu,)
            "qfrc_actuator": d.qfrc_actuator.copy(),     # (nv,) крутящие моменты/силы в DOF от актуаторов
            "actuator_force": d.actuator_force.copy(),   # (nu,) сила/момент в каждом актуаторе
            "qfrc_constraint": d.qfrc_constraint.copy(), # (nv,) контакты/ограничения
            "cfrc_ext": d.cfrc_ext.copy().reshape(m.nbody, 6),  # (nbody, 6) внешн. сила/момент на каждом теле (мировые координаты)
            "eef_xyz": d.site_xpos[self._eef_site_id].copy(),   # (3,)
        }
        # Если цель храните в среде:
        if hasattr(self, "target_xyz"):
            snap["target_xyz"] = np.array(self.target_xyz, dtype=float)
            snap["to_target"] = snap["target_xyz"] - snap["eef_xyz"]
        # (опционально) последняя награда/компоненты
        if hasattr(self, "last_reward"):
            snap["reward"] = float(self.last_reward)

        return snap

"""

from datetime import datetime

class TrajectoryLoggerCallback(BaseCallback):
    def __init__(self, save_dir="logs/traj", store_every=1):
        super().__init__()
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.store_every = int(store_every)
        self._saving_time = None

    def _on_training_start(self) -> None:
        n = self.training_env.num_envs
        self._buffers = [[] for _ in range(n)]
        self._param_buffers = [[] for _ in range(n)]
        self._last_step_info = [None for _ in range(n)]
        if self._saving_time is None:
            now = datetime.now()
            self._saving_time = [now for _ in range(n)]
        self._ep_id = [0] * n

    
    def _stack_and_save_fin(self, env_idx):
        self._ep_id[env_idx] += 1
        self._buffers[env_idx].clear()
        self._param_buffers[env_idx].clear()
        
    
    def _stack_and_save(self, env_idx):
        time_delta = (datetime.now() - self._saving_time[env_idx]).seconds
        if time_delta < self.store_every:
            self._stack_and_save_fin(env_idx)
            return
        snaps = self._buffers[env_idx]
        if not snaps:
            return
        # превратим список словарей в словарь массивов вида (T, ...)
        keys = snaps[0].keys()
        ep = {}
        for k in keys:
            v0 = snaps[0][k]
            if isinstance(v0, np.ndarray):
                ep[k] = np.stack([s[k] for s in snaps], axis=0)
            else:
                ep[k] = np.array([s[k] for s in snaps])
        last_step_info = self._last_step_info[env_idx]
        meta = {
            "env_idx": env_idx,
            "episode_id": self._ep_id[env_idx],
            "T": len(snaps),
            "last_step_info": last_step_info
        }
        if not (last_step_info["term"] or last_step_info["trunc"]):
            raise Exception()
        bname = f"{self.save_dir}/env{env_idx:02d}_ep{self._ep_id[env_idx]:05d}"
        fname = f"{bname}.npz"
        np.savez_compressed(fname, **ep, __meta__=json.dumps(meta))

        param_snaps = self._param_buffers[env_idx]
        fname = f"{bname}_rew_params.pkl"
        with open(fname, "wb") as f:
            pickle.dump(param_snaps, f)
        
        self._stack_and_save_fin(env_idx)
        self._saving_time[env_idx] = datetime.now()

    def _on_step(self) -> bool:
        # Получаем снимки с каждого воркера
        full_snaps = self.training_env.env_method("get_debug_snapshot")
        dones = self.locals["dones"]  # np.ndarray shape (n_envs,)
        step_idx = int(self.num_timesteps)

        for i, full_snap in enumerate(full_snaps):
            snap, rew_params, info = full_snap
            self._last_step_info[i] = info
            if True: #step_idx % self.store_every == 0:
                self._buffers[i].append(snap)
                self._param_buffers[i].append(rew_params)
            if dones[i]:
                self._stack_and_save(i)
        return True

    def _on_training_end(self) -> None:
        # Сохраняем хвосты незакрытых эпизодов
        for i in range(self.training_env.num_envs):
            self._stack_and_save(i)
