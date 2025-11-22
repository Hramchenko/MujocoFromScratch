import argparse
import io
import json

import numpy as np
from flask import Flask, jsonify, render_template_string, current_app, request, Response

import mujoco


# ==== загрузка npz ====

def load_npz(path):
    data = np.load(path, allow_pickle=True)
    meta = json.loads(str(data["__meta__"])) if "__meta__" in data.files else {}
    return data, meta


app = Flask(__name__)


@app.route("/")
def index():
    meta = current_app.config.get("META", {})
    meta_json = json.dumps(meta, ensure_ascii=False, indent=2)

    html = f"""
<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8">
  <title>Log viewer (Flask + MuJoCo)</title>
  <style>
    * {{
      box-sizing: border-box;
    }}
    body {{
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 0;
      padding: 0;
      background: #f3f4f6;
      color: #111827;
    }}
    header {{
      padding: 12px 20px;
      background: #111827;
      color: #f9fafb;
      display: flex;
      align-items: center;
      justify-content: space-between;
    }}
    header h1 {{
      margin: 0;
      font-size: 18px;
      font-weight: 600;
    }}
    header span {{
      font-size: 12px;
      opacity: 0.8;
    }}
    main {{
      padding: 16px 20px 32px 20px;
    }}
    #layout {{
      display: flex;
      flex-wrap: wrap;
      gap: 16px;
    }}
    #left-column {{
      flex: 2 1 520px;
      min-width: 0;
    }}
    #right-column {{
      flex: 1 1 320px;
      min-width: 0;
    }}
    .card {{
      background: #ffffff;
      padding: 12px 14px;
      border-radius: 10px;
      box-shadow: 0 1px 3px rgba(0,0,0,0.06);
      margin-bottom: 12px;
    }}
    .card h3 {{
      margin: 0 0 8px 0;
      font-size: 14px;
      font-weight: 600;
      color: #111827;
    }}
    .meta-toggle {{
      cursor: pointer;
      font-size: 12px;
      color: #2563eb;
      border: none;
      background: none;
      padding: 0;
    }}
    #meta-box {{
      white-space: pre-wrap;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      background: #f9fafb;
      padding: 8px;
      border-radius: 6px;
      max-height: 200px;
      overflow-y: auto;
      font-size: 11px;
      margin-top: 8px;
    }}
    canvas.chart-canvas {{
      width: 100% !important;
      height: 260px !important;
    }}
    #mj_canvas {{
      width: 100%;
      max-width: 600px;
      border-radius: 10px;
      background: #020617;
      display: block;
      margin-top: 4px;
    }}
    #timeSlider {{
      width: 100%;
    }}
    #status {{
      margin-top: 6px;
      font-family: ui-monospace, monospace;
      font-size: 11px;
      white-space: pre-wrap;
      color: #374151;
    }}
    .row-inline {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .pill {{
      font-size: 11px;
      padding: 2px 6px;
      border-radius: 999px;
      background: #e5e7eb;
      color: #4b5563;
    }}
    @media (max-width: 900px) {{
      #layout {{
        flex-direction: column;
      }}
    }}
  </style>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
</head>
<body>
  <header>
    <div>
      <h1>MuJoCo Log Viewer</h1>
      <span>Flask · Canvas · 3D</span>
    </div>
    <div class="pill" id="meta-short"></div>
  </header>

  <main>
    <div id="layout">
      <div id="left-column">
        <div class="card">
          <div class="row-inline">
            <h3>Meta</h3>
            <button class="meta-toggle" onclick="toggleMeta()">показать / скрыть</button>
          </div>
          <div id="meta-box" style="display:none;">{meta_json}</div>
        </div>

        <div class="card">
          <h3>EEF и расстояние до цели</h3>
          <canvas id="canvas_eef" class="chart-canvas"></canvas>
        </div>

        <div class="card">
          <h3>Действия (ctrl) и моменты (τ)</h3>
          <canvas id="canvas_ctrl" class="chart-canvas"></canvas>
        </div>

        <div class="card">
          <h3>Reward</h3>
          <canvas id="canvas_reward" class="chart-canvas"></canvas>
        </div>

        <div class="card">
          <h3>Таймстеп</h3>
          <input id="timeSlider" type="range" min="0" max="0" value="0" step="1">
          <div id="status"></div>
        </div>
      </div>

      <div id="right-column">
        <div class="card">
          <div class="row-inline">
            <h3>MuJoCo 3D вид</h3>
            <span style="font-size:11px;color:#6b7280;">кадр рендерится на сервере</span>
          </div>
          <canvas id="mj_canvas" width="512" height="384"></canvas>
        </div>
      </div>
    </div>
  </main>

  <script>
    let globalData = null;
    let charts = {{}};

    function toggleMeta() {{
      const box = document.getElementById('meta-box');
      box.style.display = (box.style.display === 'none' || box.style.display === '') ? 'block' : 'none';
    }}

    function createCharts(data) {{
      const t = data.t;
      const eef = data.eef;
      const to_target = data.to_target;
      const ctrl = data.ctrl;
      const qfrc = data.qfrc;
      const reward = data.reward;

      const labels = t;
      const eef_x = eef.map(row => row[0]);
      const eef_y = eef.map(row => row[1]);
      const eef_z = eef.map(row => row[2]);

      let dist = null;
      if (to_target) {{
        dist = to_target.map(row => Math.hypot(row[0], row[1], row[2]));
      }}

      const ctx_eef = document.getElementById('canvas_eef').getContext('2d');
      const eefDatasets = [
        {{ label: 'eef_x', data: eef_x, borderWidth: 1, fill: false }},
        {{ label: 'eef_y', data: eef_y, borderWidth: 1, fill: false }},
        {{ label: 'eef_z', data: eef_z, borderWidth: 1, fill: false }},
      ];
      if (dist) {{
        eefDatasets.unshift({{ label: '|to_target|', data: dist, borderWidth: 1, fill: false }});
      }}

      charts.eef = new Chart(ctx_eef, {{
        type: 'line',
        data: {{
          labels: labels,
          datasets: eefDatasets
        }},
        options: {{
          responsive: true,
          animation: false,
          scales: {{
            x: {{ title: {{ display: true, text: 't, s' }} }},
            y: {{ title: {{ display: true, text: 'EEF / dist' }} }}
          }},
          plugins: {{
            legend: {{ display: true, position: 'bottom' }}
          }}
        }}
      }});

      const ctx_ctrl = document.getElementById('canvas_ctrl').getContext('2d');
      const nu = ctrl[0].length;
      const nv = qfrc[0].length;

      const ctrlDatasets = [];
      for (let i = 0; i < Math.min(6, nu); i++) {{
        ctrlDatasets.push({{
          label: 'ctrl[' + i + ']',
          data: ctrl.map(row => row[i]),
          borderWidth: 1,
          fill: false
        }});
      }}
      for (let i = 0; i < Math.min(3, nv); i++) {{
        ctrlDatasets.push({{
          label: 'tau[' + i + ']',
          data: qfrc.map(row => row[i]),
          borderWidth: 1,
          fill: false,
          borderDash: [5, 5]
        }});
      }}

      charts.ctrl = new Chart(ctx_ctrl, {{
        type: 'line',
        data: {{
          labels: labels,
          datasets: ctrlDatasets
        }},
        options: {{
          responsive: true,
          animation: false,
          scales: {{
            x: {{ title: {{ display: true, text: 't, s' }} }},
            y: {{ title: {{ display: true, text: 'ctrl / tau' }} }}
          }},
          plugins: {{
            legend: {{ display: true, position: 'bottom' }}
          }}
        }}
      }});

      const ctx_reward = document.getElementById('canvas_reward').getContext('2d');
      const rewardData = reward || new Array(t.length).fill(0.0);

      charts.reward = new Chart(ctx_reward, {{
        type: 'line',
        data: {{
          labels: labels,
          datasets: [{{
            label: 'reward',
            data: rewardData,
            borderWidth: 1,
            fill: false
          }}]
        }},
        options: {{
          responsive: true,
          animation: false,
          scales: {{
            x: {{ title: {{ display: true, text: 't, s' }} }},
            y: {{ title: {{ display: true, text: 'R' }} }}
          }},
          plugins: {{
            legend: {{ display: false }}
          }}
        }}
      }});

      const slider = document.getElementById('timeSlider');
      slider.max = t.length - 1;
      slider.value = 0;

      const status = document.getElementById('status');

      function updateStatus(i) {{
        i = Math.max(0, Math.min(i, t.length - 1));
        const ti = t[i];
        const eefi = eef[i];
        const ctrli = ctrl[i];
        const qfrci = qfrc[i];
        const Ri = reward ? reward[i] : null;
        const disti = to_target ? Math.hypot(
            to_target[i][0], to_target[i][1], to_target[i][2]
        ) : null;

        const head = `i = ${{i}} / ${{t.length - 1}},  t = ${{ti.toFixed(3)}} s`;
        const eefStr = `EEF = (${{eefi[0].toFixed(3)}}, ${{eefi[1].toFixed(3)}}, ${{eefi[2].toFixed(3)}})`;
        const distStr = disti !== null ? `|to_target| = ${{disti.toFixed(3)}}` : '';
        const ctrlStr = 'ctrl[0:4] = [' + ctrli.slice(0, 4).map(v => v.toFixed(3)).join(', ') + ']';
        const tauStr = 'tau[0:4] = [' + qfrci.slice(0, 4).map(v => v.toFixed(3)).join(', ') + ']';
        const rStr = Ri !== null ? `R = ${{Ri.toFixed(3)}}` : '';

        status.textContent = [head, eefStr, distStr, ctrlStr, tauStr, rStr]
          .filter(s => s.length > 0)
          .join('\\n');

        updateMjFrame(i);
      }}

      slider.addEventListener('input', (e) => {{
        const idx = parseInt(e.target.value);
        updateStatus(idx);
      }});

      updateStatus(0);
    }}

    function updateMjFrame(i) {{
      const canvas = document.getElementById('mj_canvas');
      const ctx = canvas.getContext('2d');
      const img = new Image();
      img.onload = function() {{
        const scale = Math.min(canvas.clientWidth / img.width, canvas.clientHeight / img.height, 1.0);
        const w = img.width * scale;
        const h = img.height * scale;
        canvas.width = canvas.clientWidth;
        canvas.height = canvas.clientHeight;
        const x = (canvas.width - w) / 2;
        const y = (canvas.height - h) / 2;
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, x, y, w, h);
      }};
      img.src = '/frame?i=' + i + '&_=' + Date.now();  // cache bust
    }}

    function updateMetaShort(meta) {{
      const el = document.getElementById('meta-short');
      if (!meta || Object.keys(meta).length === 0) {{
        el.textContent = 'без meta';
        return;
      }}
      const parts = [];
      if (meta.env_id) parts.push(meta.env_id);
      if (meta.seed !== undefined) parts.push('seed=' + meta.seed);
      if (meta.algo) parts.push(meta.algo);
      el.textContent = parts.join(' · ') || 'meta';
    }}

    fetch('/data')
      .then(resp => resp.json())
      .then(data => {{
        if (data.error) {{
          document.body.innerHTML = '<h2 style="padding:16px;">Error: ' + data.error + '</h2>';
          return;
        }}
        globalData = data;
        createCharts(data);
        updateMetaShort(data.meta || null);
      }})
      .catch(err => {{
        console.error('Error loading data:', err);
      }});
  </script>
</body>
</html>
    """
    return render_template_string(html)


@app.route("/data")
def data_api():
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
    Z = current_app.config.get("TRAJ")
    model = current_app.config.get("MJ_MODEL")
    data = current_app.config.get("MJ_DATA")
    renderer = current_app.config.get("MJ_RENDERER")

    if Z is None or model is None or data is None or renderer is None:
        return jsonify({"error": "рендерер не инициализирован"}), 500

    qpos = np.asarray(Z["qpos"], dtype=float)
    N = qpos.shape[0]
    idx_str = request.args.get("i", "0")
    try:
        i = int(idx_str)
    except ValueError:
        i = 0
    i = max(0, min(i, N - 1))

    data.qpos[:] = qpos[i]
    if "qvel" in Z.files:
        qvel = np.asarray(Z["qvel"], dtype=float)
        data.qvel[:] = qvel[i]
    else:
        data.qvel[:] = 0
    mujoco.mj_forward(model, data)

    renderer.update_scene(data)
    img = renderer.render()

    from PIL import Image
    img_pil = Image.fromarray(img)
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    buf.seek(0)
    return Response(buf.getvalue(), mimetype="image/png")


def main():
    parser = argparse.ArgumentParser(description="Flask viewer for MuJoCo trajectory (.npz) with 3D render.")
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
    renderer = mujoco.Renderer(model, args.width, args.height)

    app.config["MJ_MODEL"] = model
    app.config["MJ_DATA"] = data
    app.config["MJ_RENDERER"] = renderer

    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
