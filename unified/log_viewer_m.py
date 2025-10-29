# view_log_with_mj.py
import argparse, json, numpy as np, matplotlib
# убедитесь, что у вас интерактивный backend (TkAgg/QtAgg)
# matplotlib.use("TkAgg")  # раскомментируйте при необходимости
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import mujoco, mujoco.viewer

def load_npz(path):
    data = np.load(path, allow_pickle=True)
    meta = json.loads(str(data["__meta__"])) if "__meta__" in data.files else {}
    return data, meta

def view_log_with_mj(m, d, npz_path):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Slider
    import mujoco

    # --- загрузка записи ---
    Z, meta = load_npz(npz_path)
    t = np.asarray(Z["t"], dtype=float).ravel()
    qpos = Z["qpos"]; qvel = Z["qvel"]
    eef = Z["eef_xyz"]
    to_target = Z["to_target"] if "to_target" in Z.files else None
    ctrl = Z["ctrl"]; qfrc = Z["qfrc_actuator"]

    # (опционально) награда
    reward = None
    if "last_reward" in Z.files:
        reward = Z["last_reward"]
    elif "reward" in Z.files:
        reward = Z["reward"]

    # --- запускаем viewer в пассивном режиме ---
    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as v:
        # === Matplotlib UI ===
        fig = plt.figure(figsize=(12, 8))
        ax1 = fig.add_axes([0.07, 0.62, 0.90, 0.30])  # EEF / dist
        ax2 = fig.add_axes([0.07, 0.39, 0.90, 0.18], sharex=ax1)  # ctrl/τ
        if reward is not None:
            axR = fig.add_axes([0.07, 0.23, 0.90, 0.10], sharex=ax1)  # reward
            axS = fig.add_axes([0.07, 0.08, 0.90, 0.08])              # slider
        else:
            axR = None
            axS = fig.add_axes([0.07, 0.12, 0.90, 0.08])              # slider без графика награды

        # --- верхний график: расстояние/EEF ---
        if to_target is not None:
            dist = np.linalg.norm(to_target, axis=1)
            ax1.plot(t, dist, label="‖to_target‖")
        ax1.plot(t, eef[:, 0], label="eef_x")
        ax1.plot(t, eef[:, 1], label="eef_y")
        ax1.plot(t, eef[:, 2], label="eef_z")
        ax1.set_ylabel("EEF / dist"); ax1.grid(True); ax1.legend(loc="upper right", fontsize=9)

        # --- средний график: действия и моменты ---
        nu = ctrl.shape[1]; nv = qfrc.shape[1]
        for i in range(min(6, nu)):
            ax2.plot(t, ctrl[:, i], label=f"ctrl[{i}]")
        for i in range(min(3, nv)):
            ax2.plot(t, qfrc[:, i], linestyle="--", label=f"τ[{i}]")
        ax2.set_ylabel("ctrl / τ"); ax2.grid(True); ax2.legend(ncol=4, fontsize=8)

        # --- график награды (если есть) ---
        if axR is not None:
            axR.plot(t, reward, label="reward")
            axR.set_ylabel("R"); axR.grid(True); axR.legend(loc="upper right", fontsize=8)

        # --- курсоры (вертикальные линии) ---
        v1 = ax1.axvline(t[0], color="k", alpha=0.6)
        v2 = ax2.axvline(t[0], color="k", alpha=0.6)
        vR = axR.axvline(t[0], color="k", alpha=0.6) if axR is not None else None

        # --- подпись статуса ---
        txt = fig.text(0.02, 0.97, "", ha="left", va="top", fontsize=10)

        # --- слайдер времени ---
        slider = Slider(axS, "time", float(t[0]), float(t[-1]), valinit=float(t[0]))
        axS.set_facecolor((0, 0, 0, 0))  # прозрачно

        # --- helper: отрисовать состояние во viewer ---
        def push_to_viewer(i: int):
            with v.lock():
                d.qpos[:] = qpos[i]
                d.qvel[:] = qvel[i]
                mujoco.mj_forward(m, d)  # пересчёт геометрии/кинематики
            # быстрый sync: переносит только состояние, затем mj_forward в GUI-потоке
            v.sync(state_only=True)

        # --- обработчик слайдера ---
        def on_slide(val):
            # ближайший индекс по времени (t монотонный)
            i = int(np.abs(t - val).argmin())
            # Важно: для axvline/Line2D передаём "последовательность", а не скаляр
            xpair = [t[i], t[i]]
            v1.set_xdata(xpair); v2.set_xdata(xpair)
            if vR is not None:
                vR.set_xdata(xpair)

            rows = [f"t={t[i]:.3f}s",
                    f"eef=({eef[i,0]:+.3f}, {eef[i,1]:+.3f}, {eef[i,2]:+.3f})"]
            if to_target is not None:
                rows.append(f"|to_target|={np.linalg.norm(to_target[i]):.3f} m")
            rows.append("ctrl[0:4]=[" + ", ".join(f"{v:+.3f}" for v in ctrl[i, :min(4, nu)]) + "]")
            rows.append("tau[0:4]=[" + ", ".join(f"{v:+.3f}" for v in qfrc[i, :min(4, nv)]) + "]")
            if reward is not None:
                rows.append(f"R={float(reward[i]):+.3f}")
            txt.set_text("   ".join(rows))
            fig.canvas.draw_idle()
            push_to_viewer(i)

        slider.on_changed(on_slide)

        # --- таймер: периодически пингуем viewer, чтобы он жил и обрабатывал ввод ---
        timer = fig.canvas.new_timer(interval=33)  # ~30 Гц
        def tick():
            if v.is_running():
                v.sync(state_only=True)
            else:
                try:
                    timer.stop()
                    plt.close(fig)
                except Exception:
                    pass
        timer.add_callback(tick)
        timer.start()

        # инициализация
        on_slide(float(t[0]))
        plt.show()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--traj", required=True)
    args = ap.parse_args()
    view_log_with_mj(args.xml, args.traj)
