import argparse
import io
import json

import numpy as np
from flask import Flask, jsonify, render_template, current_app, request, Response
import mujoco
from PIL import Image


def load_npz(path):
    """Загрузка npz + поля __meta__."""
    data = np.load(path, allow_pickle=True)
    meta = json.loads(str(data["__meta__"])) if "__meta__" in data.files else {}
    return data, meta


app = Flask(__name__)


@app.route("/")
def index():
    """Рендерим HTML-шаблон."""
    meta = current_app.config.get("META", {})
    meta_json = json.dumps(meta, ensure_ascii=False, indent=2)
    return render_template("index.html", meta_json=meta_json)


@app.route("/data")
def data_api():
    """Отдаём траекторию и meta в JSON для фронта."""
    Z = current_app.config.get("TRAJ")
    meta = current_app.config.get("META", {})
    if Z is None:
        return jsonify({"error": "траектория не загружена на сервере"}), 500

    def arr_or_none(name):
        if name in Z.files:
            return np.asarray(Z[name]).tolist()
        return None

    t = np.asarray(Z["t"], dtype=float).ravel()
    eef = np.asarray(Z["eef_xyz"], dtype=float)
    ctrl = np.asarray(Z["ctrl"], dtype=float)
    qfrc = np.asarray(Z["qfrc_actuator"], dtype=float)

    if "last_reward" in Z.files:
        reward = np.asarray(Z["last_reward"], dtype=float).ravel().tolist()
    elif "reward" in Z.files:
        reward = np.asarray(Z["reward"], dtype=float).ravel().tolist()
    else:
        reward = None

    payload = {
        "t": t.tolist(),
        "eef": eef.tolist(),
        "to_target": arr_or_none("to_target"),
        "ctrl": ctrl.tolist(),
        "qfrc": qfrc.tolist(),
        "reward": reward,
        "meta": meta,
    }
    return jsonify(payload)


@app.route("/frame")
def frame_api():
    """
    Рендер одного кадра MuJoCo по индексу i.
    Возвращаем PNG-картинку.
    """
    Z = current_app.config.get("TRAJ")
    model = current_app.config.get("MJ_MODEL")
    data = current_app.config.get("MJ_DATA")
    
    width = current_app.config.get("MJ_WIDTH", 640)
    height = current_app.config.get("MJ_HEIGHT", 480)


    if Z is None or model is None or data is None:
        return jsonify({"error": "рендерер не инициализирован"}), 500

    qpos = np.asarray(Z["qpos"], dtype=float)
    N = qpos.shape[0]
    idx_str = request.args.get("i", "0")
    try:
        i = int(idx_str)
    except ValueError:
        i = 0
    i = max(0, min(i, N - 1))

    # Восстанавливаем состояние
    data.qpos[:] = qpos[i]
    if "qvel" in Z.files:
        qvel = np.asarray(Z["qvel"], dtype=float)
        data.qvel[:] = qvel[i]
    else:
        data.qvel[:] = 0
    mujoco.mj_forward(model, data)

    # Рендер
    renderer = mujoco.Renderer(model, width=width, height=height)
    renderer.update_scene(data)
    img = renderer.render()  # np.array(h, w, 3) uint8

    img_pil = Image.fromarray(img)
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    buf.seek(0)
    return Response(buf.getvalue(), mimetype="image/png")


def main():
    parser = argparse.ArgumentParser(
        description="Flask viewer for MuJoCo trajectory (.npz) with 3D render."
    )
    parser.add_argument("--xml", required=True, help="путь к MuJoCo XML модели")
    parser.add_argument("--traj", required=True, help="путь к .npz с логом")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--width", type=int, default=640, help="ширина кадра MuJoCo")
    parser.add_argument("--height", type=int, default=480, help="высота кадра MuJoCo")
    args = parser.parse_args()

    Z, meta = load_npz(args.traj)
    app.config["TRAJ"] = Z
    app.config["META"] = meta

    model = mujoco.MjModel.from_xml_path(args.xml)
    data = mujoco.MjData(model)
    #renderer = mujoco.Renderer(model, width=args.width, height=args.height)

    app.config["MJ_MODEL"] = model
    app.config["MJ_DATA"] = data
    #app.config["MJ_RENDERER"] = renderer

    app.run(host=args.host, port=args.port, threaded=False, debug=args.debug)


if __name__ == "__main__":
    main()
