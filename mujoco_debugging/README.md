## Установка

```
pip install -e .
```

## Запуск просмотрщика

```
python mujoco_debugging/mujoco_debugging/log_viewer/log_viewer_flask.py --xml unified/model.xml   --traj checkpoints/experiment_37/logs/traj/env05_ep00000.npz
```

## Использование

Добавь эти методы в env

```python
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
```        
