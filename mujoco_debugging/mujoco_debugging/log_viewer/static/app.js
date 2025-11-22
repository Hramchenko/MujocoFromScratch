let globalData = null;
let charts = {};

function toggleMeta() {
  const box = document.getElementById('meta-box');
  if (!box) return;
  box.style.display =
    box.style.display === 'none' || box.style.display === '' ? 'block' : 'none';
}

function updateMjFrame(i) {
  const canvas = document.getElementById('mj_canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const img = new Image();
  img.onload = function () {
    const scale = Math.min(
      canvas.clientWidth / img.width,
      canvas.clientHeight / img.height,
      1.0
    );
    const w = img.width * scale;
    const h = img.height * scale;
    canvas.width = canvas.clientWidth;
    canvas.height = canvas.clientHeight;
    const x = (canvas.width - w) / 2;
    const y = (canvas.height - h) / 2;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, x, y, w, h);
  };
  img.src = '/frame?i=' + i + '&_=' + Date.now(); // cache bust
}

function createCharts(data) {
  const t = data.t;
  const eef = data.eef;
  const to_target = data.to_target;
  const ctrl = data.ctrl;
  const qfrc = data.qfrc;
  const reward = data.reward;

  const labels = t;
  const eef_x = eef.map((row) => row[0]);
  const eef_y = eef.map((row) => row[1]);
  const eef_z = eef.map((row) => row[2]);

  let dist = null;
  if (to_target) {
    dist = to_target.map((row) => Math.hypot(row[0], row[1], row[2]));
  }

  // EEF + dist
  const ctx_eef = document.getElementById('canvas_eef').getContext('2d');
  const eefDatasets = [
    { label: 'eef_x', data: eef_x, borderWidth: 1, fill: false },
    { label: 'eef_y', data: eef_y, borderWidth: 1, fill: false },
    { label: 'eef_z', data: eef_z, borderWidth: 1, fill: false }
  ];
  if (dist) {
    eefDatasets.unshift({
      label: '|to_target|',
      data: dist,
      borderWidth: 1,
      fill: false
    });
  }

  charts.eef = new Chart(ctx_eef, {
    type: 'line',
    data: {
      labels: labels,
      datasets: eefDatasets
    },
    options: {
      responsive: true,
      animation: false,
      scales: {
        x: { title: { display: true, text: 't, s' } },
        y: { title: { display: true, text: 'EEF / dist' } }
      },
      plugins: {
        legend: { display: true, position: 'bottom' }
      }
    }
  });

  // ctrl + tau
  const ctx_ctrl = document.getElementById('canvas_ctrl').getContext('2d');
  const nu = ctrl[0].length;
  const nv = qfrc[0].length;

  const ctrlDatasets = [];
  for (let i = 0; i < Math.min(6, nu); i++) {
    ctrlDatasets.push({
      label: 'ctrl[' + i + ']',
      data: ctrl.map((row) => row[i]),
      borderWidth: 1,
      fill: false
    });
  }
  for (let i = 0; i < Math.min(3, nv); i++) {
    ctrlDatasets.push({
      label: 'tau[' + i + ']',
      data: qfrc.map((row) => row[i]),
      borderWidth: 1,
      fill: false,
      borderDash: [5, 5]
    });
  }

  charts.ctrl = new Chart(ctx_ctrl, {
    type: 'line',
    data: {
      labels: labels,
      datasets: ctrlDatasets
    },
    options: {
      responsive: true,
      animation: false,
      scales: {
        x: { title: { display: true, text: 't, s' } },
        y: { title: { display: true, text: 'ctrl / tau' } }
      },
      plugins: {
        legend: { display: true, position: 'bottom' }
      }
    }
  });

  // reward
  const ctx_reward = document
    .getElementById('canvas_reward')
    .getContext('2d');
  const rewardData = reward || new Array(t.length).fill(0.0);

  charts.reward = new Chart(ctx_reward, {
    type: 'line',
    data: {
      labels: labels,
      datasets: [
        {
          label: 'reward',
          data: rewardData,
          borderWidth: 1,
          fill: false
        }
      ]
    },
    options: {
      responsive: true,
      animation: false,
      scales: {
        x: { title: { display: true, text: 't, s' } },
        y: { title: { display: true, text: 'R' } }
      },
      plugins: {
        legend: { display: false }
      }
    }
  });

  // slider + статус
  const slider = document.getElementById('timeSlider');
  const status = document.getElementById('status');
  slider.max = t.length - 1;
  slider.value = 0;

  function updateStatus(i) {
    i = Math.max(0, Math.min(i, t.length - 1));
    const ti = t[i];
    const eefi = eef[i];
    const ctrli = ctrl[i];
    const qfrci = qfrc[i];
    const Ri = reward ? reward[i] : null;
    const disti = to_target
      ? Math.hypot(to_target[i][0], to_target[i][1], to_target[i][2])
      : null;

    const head = `i = ${i} / ${t.length - 1},  t = ${ti.toFixed(3)} s`;
    const eefStr = `EEF = (${eefi[0].toFixed(3)}, ${eefi[1].toFixed(
      3
    )}, ${eefi[2].toFixed(3)})`;
    const distStr = disti !== null ? `|to_target| = ${disti.toFixed(3)}` : '';
    const ctrlStr =
      'ctrl[0:4] = [' +
      ctrli
        .slice(0, 4)
        .map((v) => v.toFixed(3))
        .join(', ') +
      ']';
    const tauStr =
      'tau[0:4] = [' +
      qfrci
        .slice(0, 4)
        .map((v) => v.toFixed(3))
        .join(', ') +
      ']';
    const rStr = Ri !== null ? `R = ${Ri.toFixed(3)}` : '';

    status.textContent = [head, eefStr, distStr, ctrlStr, tauStr, rStr]
      .filter((s) => s.length > 0)
      .join('\n');

    updateMjFrame(i);
  }

  slider.addEventListener('input', (e) => {
    const idx = parseInt(e.target.value);
    updateStatus(idx);
  });

  updateStatus(0);
}

function updateMetaShort(meta) {
  const el = document.getElementById('meta-short');
  if (!el) return;
  if (!meta || Object.keys(meta).length === 0) {
    el.textContent = 'без meta';
    return;
  }
  const parts = [];
  if (meta.env_id) parts.push(meta.env_id);
  if (meta.seed !== undefined) parts.push('seed=' + meta.seed);
  if (meta.algo) parts.push(meta.algo);
  el.textContent = parts.join(' · ') || 'meta';
}

document.addEventListener('DOMContentLoaded', () => {
  const metaToggleBtn = document.getElementById('meta-toggle-btn');
  if (metaToggleBtn) {
    metaToggleBtn.addEventListener('click', toggleMeta);
  }

  fetch('/data')
    .then((resp) => resp.json())
    .then((data) => {
      if (data.error) {
        document.body.innerHTML =
          '<h2 style="padding:16px;">Error: ' + data.error + '</h2>';
        return;
      }
      globalData = data;
      createCharts(data);
      updateMetaShort(data.meta || null);
    })
    .catch((err) => {
      console.error('Error loading data:', err);
    });
});
