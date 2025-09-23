import mujoco
import mujoco.viewer
from mujoco_common import *


class PeriodicViewerCallback(BaseCallback):
    """
    Раз в pv_every шагов показывает инференс в MuJoCo viewer на pv_episodes эпизодов.
    - Создаёт отдельную одиночную env с теми же настройками и теми же VecNormalize-статами.
    - Выставляет curriculum-стадию для демо (pv_stage).
    - Предсказывает детерминированно (deterministic=True).
    Обучение на время показа блокируется (нормально для мониторинга).
    """
    def __init__(self, make_single_env_fn, *, pv_every=10_000, pv_episodes=2, pv_slowdown=3.0,
                 pv_stage=0, normalize: bool=False, log_name="periodic_view"):
        super().__init__()
        self.make_single_env_fn = make_single_env_fn
        self.pv_every = int(pv_every)
        self.pv_episodes = int(pv_episodes)
        self.pv_slowdown = float(pv_slowdown)
        self.pv_stage = int(pv_stage)
        self.normalize = bool(normalize)
        self._next_tick = self.pv_every
        self.log_name = log_name

    def _run_viewer_once(self):
        # 1) одиночная демо-среда (с Monitor внутри)
        base_single = self.make_single_env_fn(train_mode=False)()
        # 2) при необходимости подключаем VecNormalize со статами тренировки
        if self.normalize and isinstance(self.training_env, VecNormalize):
            demo_env = DummyVecEnv([lambda: base_single])
            #demo_env = self._clone_vecnorm_stats(self.training_env, demo_env)
            demo_env = clone_vecnorm_stats(self.training_env, demo_env)
            demo_env = VecMonitor(demo_env, info_keywords=("is_success", "distance"))
            env_for_policy = demo_env
            inner, _ = first_inner_env(demo_env)
        else:
            env_for_policy = base_single
            inner = base_single

        # 3) выставим стадию куррикулама
        try:
            if is_veclike_env(env_for_policy):
                env_for_policy.env_method("set_curriculum_stage", self.pv_stage)
            else:
                target = inner.env if hasattr(inner, "env") else inner
                if hasattr(target, "set_curriculum_stage"):
                    target.set_curriculum_stage(self.pv_stage)
        except Exception:
            pass

        # 4) достанем базовую модель для viewer
        base = unwrap_to_base(inner)
        step_wall = self.pv_slowdown * (base.dt * base.substeps)


        import matplotlib.pyplot as plt
        plt.ion()
        fig, ax = plt.subplots(figsize=(4, 6))
        ax.axis("off")
        txt = ax.text(0.0, 1.0, "", va="top", family="monospace", transform=ax.transAxes)
        fig.canvas.manager.set_window_title("Reward HUD")        

        with mujoco.viewer.launch_passive(base.model, base.data,
                                          show_left_ui=False, show_right_ui=False) as viewer:
            for ep in range(self.pv_episodes):
                # ОБЯЗАТЕЛЬНО: reset перед КАЖДЫМ эпизодом (иначе Monitor бросит "needs reset").
                obs = reset_robust(env_for_policy)
                done = False
                while viewer.is_running() and not done:
                    t0 = time.perf_counter()
                    act, _ = self.model.predict(obs, deterministic=True)
                    obs, info, done = step_robust(env_for_policy, act)

                    def _fmt(info: dict) -> str:
                        rp = info.get("rew_parts", {})
                        lines = []
                        if rp:
                            lines += [
                                f"r_total:  {rp.get('total', 0): .3f}",
                                f"  sparse: {rp.get('sparse', 0): .3f}",
                                f"  shape:  {rp.get('shaping', 0): .3f}",
                                f"  act:    {rp.get('act_l2', 0): .3f}",
                                f"  rate:   {rp.get('rate_l2', 0): .3f}",
                                f"  post:   {rp.get('posture', 0): .3f}",
                                f"  energy: {rp.get('energy', 0): .3f}",
                                f"  floor:  {rp.get('floor', 0): .3f}",
                                f"  push:   {rp.get('push', 0): .3f}",
                                f"  limit:  {rp.get('limit', 0): .3f}",
                                f"  time:   {rp.get('time', 0): .3f}",
                            ]
                        lines += [
                            "",
                            f"hold_streak: {info.get('hold_streak', 0)}",
                            f"pinch/geoOK: {int(info.get('pinch', False))}/{int(info.get('geo_ok', False))}",
                            f"terminated:  {int(info.get('term_success', False) or info.get('term_base', False))}",
                            f"truncated:   {int(info.get('truncated', False))}",
                        ]
                        return "\n".join(lines)

                    # …после obs, info, done = _step_robust(...)
                    txt.set_text(_fmt(info))
                    fig.canvas.draw_idle()
                    fig.canvas.flush_events()

                    viewer.sync()
                    dtw = time.perf_counter() - t0
                    if step_wall > dtw:
                        time.sleep(step_wall - dtw)

        plt.close(fig)
        plt.ioff()
        
        # 5) отметки в логи
        self.logger.record(f"{self.log_name}/last_step", float(self.model.num_timesteps))
        self.logger.record(f"{self.log_name}/episodes_shown", float(self.pv_episodes))

    def _on_step(self) -> bool:
        # В VecEnv timesteps приходят пачками → триггерим по ">= next_tick"
        t = self.model.num_timesteps
        if self.pv_every > 0 and t >= self._next_tick:
            print(f"[PeriodicViewer] t={t}: launching viewer for {self.pv_episodes} episode(s) at stage {self.pv_stage}")
            self._run_viewer_once()
            self._next_tick += self.pv_every
        return True
