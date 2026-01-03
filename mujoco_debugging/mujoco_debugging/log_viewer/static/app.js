let globalData = null;
let charts = {};

// очередь кадров (как раньше)
let isFrameLoading = false;
let nextFrameIndex = null;

// состояние камеры (az, el, dist, lookat)
let camera = null;

// график компонент награды
let rewardComponentsChart = null;

// ----------------- утилиты -----------------

function toggleMeta() {
  const box = document.getElementById("meta-box");
  if (!box) return;
  box.style.display =
    box.style.display === "none" || box.style.display === "" ? "block" : "none";
}

// планируем кадр для индекса i
function requestFrame(i) {
  nextFrameIndex = i;
  if (!isFrameLoading) {
    const idx = nextFrameIndex;
    nextFrameIndex = null;
    loadFrame(idx);
  }
}

// реальная загрузка кадра (одна за раз)
function loadFrame(i) {
  isFrameLoading = true;

  const canvas = document.getElementById("mj_canvas");
  if (!canvas) {
    isFrameLoading = false;
    return;
  }
  const ctx = canvas.getContext("2d");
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

    isFrameLoading = false;
    if (nextFrameIndex !== null && nextFrameIndex !== i) {
      const next = nextFrameIndex;
      nextFrameIndex = null;
      loadFrame(next);
    }
  };

  img.onerror = function () {
    isFrameLoading = false;
  };

  // собираем query-параметры (индекс + камера)
  const params = new URLSearchParams();
  params.set("i", i.toString());
  if (camera) {
    params.set("az", camera.azimuth.toString());
    params.set("el", camera.elevation.toString());
    params.set("dist", camera.distance.toString());
    params.set("lx", camera.lookat.x.toString());
    params.set("ly", camera.lookat.y.toString());
    params.set("lz", camera.lookat.z.toString());
  }
  params.set("_", Date.now().toString()); // cache bust

  img.src = "/frame?" + params.toString();
}

// ----------------- камера на клиенте -----------------

function initCamera(camData) {
  if (camData && camData.lookat && camData.lookat.length === 3) {
    camera = {
      azimuth: camData.azimuth,
      elevation: camData.elevation,
      distance: camData.distance,
      lookat: {
        x: camData.lookat[0],
        y: camData.lookat[1],
        z: camData.lookat[2],
      },
    };
  } else {
    // запасной дефолт
    camera = {
      azimuth: 90.0,
      elevation: -30.0,
      distance: 1.5,
      lookat: { x: 0.0, y: 0.0, z: 0.5 },
    };
  }
}

function setupCanvasControls() {
  const canvas = document.getElementById("mj_canvas");
  if (!canvas) return;

  let isDragging = false;
  let lastX = 0;
  let lastY = 0;
  let dragButton = 0;

  // отключаем контекстное меню на ПКМ
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  canvas.addEventListener("mousedown", (e) => {
    e.preventDefault();
    isDragging = true;
    dragButton = e.button; // 0 - ЛКМ, 1 - колесо, 2 - ПКМ
    lastX = e.clientX;
    lastY = e.clientY;
  });

  window.addEventListener("mouseup", () => {
    isDragging = false;
  });

  canvas.addEventListener("mouseleave", () => {
    isDragging = false;
  });

  canvas.addEventListener("mousemove", (e) => {
    if (!isDragging || !camera) return;

    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;

    const slider = document.getElementById("timeSlider");
    const idx = slider ? parseInt(slider.value) : 0;

    // --- ЛКМ: вращение ---
    if (dragButton === 0) {
      const rotateSpeed = 0.3; // градусов на пиксель
      camera.azimuth -= dx * rotateSpeed;
      camera.elevation -= dy * rotateSpeed;

      // не даём камере перевернуться
      if (camera.elevation > 89) camera.elevation = 89;
      if (camera.elevation < -89) camera.elevation = -89;

      requestFrame(idx);
    }

    // --- ПКМ: панорамирование (сдвиг сцены) ---
    if (dragButton === 2) {
      // скорость панорамирования: масштабируем от расстояния
      const panSpeed = camera.distance * 0.002;

      // азимут в радианах
      const azRad = (camera.azimuth * Math.PI) / 180.0;

      // вектор "вправо" в горизонтальной плоскости (XY)
      const rightX = Math.sin(azRad);
      const rightY = -Math.cos(azRad);

      // горизонтальный сдвиг: двигаем lookat вдоль right-вектора
      // знак подобран так, чтобы сцена двигалась примерно в сторону мыши
      camera.lookat.x += -dx * panSpeed * rightX;
      camera.lookat.y += -dx * panSpeed * rightY;

      // вертикальный сдвиг: по мировому Z
      camera.lookat.z -= dy * panSpeed;

      requestFrame(idx);
    }
  });

  // колесо мыши — зум
  canvas.addEventListener(
    "wheel",
    (e) => {
      if (!camera) return;
      e.preventDefault();

      const zoomFactor = Math.exp(e.deltaY * 0.0015);
      camera.distance *= zoomFactor;

      const minDist = 0.05;
      const maxDist = 20.0;
      if (camera.distance < minDist) camera.distance = minDist;
      if (camera.distance > maxDist) camera.distance = maxDist;

      const slider = document.getElementById("timeSlider");
      const idx = slider ? parseInt(slider.value) : 0;
      requestFrame(idx);
    },
    { passive: false }
  );
}

// форматируем подписи времени по оси X
function makeTimeTicksFormatter(tArray) {
  return function (value, index) {
    const v = tArray[index];
    if (typeof v === "number") {
      return v.toFixed(2); // например, 0.02, 1.53, 4.97
    }
    const num = Number(v);
    if (!Number.isNaN(num)) {
      return num.toFixed(2);
    }
    return v;
  };
}

// ----------------- построение графиков -----------------

function createCharts(data) {
  const t = data.t;
  // const eef = data.eef;
  const to_target = data.to_target;
  const ctrl = data.ctrl;
  const qfrc = data.qfrc;
  const reward = data.reward;
  const default_aspect_ratio = 7;

  const rewardComponents = data.reward_components || {};
  const rewardComponentNames = Object.keys(rewardComponents);

  const timeTicksFormatter = makeTimeTicksFormatter(t);  

  // инициализируем камеру до первого кадра
  initCamera(data.camera || null);

  const labels = t;
  // const eef_x = eef.map((row) => row[0]);
  // const eef_y = eef.map((row) => row[1]);
  // const eef_z = eef.map((row) => row[2]);

  let dist = null;
  if (to_target) {
    dist = to_target.map((row) => Math.hypot(row[0], row[1], row[2]));
  }

  // // --- EEF + dist ---
  // const ctx_eef = document.getElementById("canvas_eef").getContext("2d");
  // const eefDatasets = [
  //   { label: "eef_x", data: eef_x, borderWidth: 1, fill: false },
  //   { label: "eef_y", data: eef_y, borderWidth: 1, fill: false },
  //   { label: "eef_z", data: eef_z, borderWidth: 1, fill: false },
  // ];
  // if (dist) {
  //   eefDatasets.unshift({
  //     label: "|to_target|",
  //     data: dist,
  //     borderWidth: 1,
  //     fill: false,
  //   });
  // }

  // charts.eef = new Chart(ctx_eef, {
  //   type: "line",
  //   data: {
  //     labels: labels,
  //     datasets: eefDatasets,
  //   },
  // options: {
  //   responsive: true,
  //   animation: false,
  //   aspectRatio: default_aspect_ratio,
  //   elements: {
  //     point: {
  //       radius: 0, // убираем точки, только линии
  //     },
  //   },
  //   scales: {
  //     x: {
  //       title: { display: true, text: "t, s" },
  //       ticks: {
  //         autoSkip: true,
  //         maxTicksLimit: 8,      // максимум ~8 подписей
  //         maxRotation: 0,
  //         minRotation: 0,
  //         callback: timeTicksFormatter,
  //       },
  //     },
  //     y: {
  //       title: { display: true, text: "EEF / dist" },
  //     },
  //   },
  //   plugins: {
  //     legend: { display: true, position: "bottom" },
  //   },
  // },
  // });

  // --- ctrl + tau ---
  const ctx_ctrl = document.getElementById("canvas_ctrl").getContext("2d");
  const nu = ctrl[0].length;
  const nv = qfrc[0].length;

  const ctrlDatasets = [];
  for (let i = 0; i < Math.min(6, nu); i++) {
    ctrlDatasets.push({
      label: "ctrl[" + i + "]",
      data: ctrl.map((row) => row[i]),
      borderWidth: 1,
      fill: false,
    });
  }
  for (let i = 0; i < Math.min(3, nv); i++) {
    ctrlDatasets.push({
      label: "tau[" + i + "]",
      data: qfrc.map((row) => row[i]),
      borderWidth: 1,
      fill: false,
      borderDash: [5, 5],
    });
  }

  charts.ctrl = new Chart(ctx_ctrl, {
    type: "line",
    data: {
      labels: labels,
      datasets: ctrlDatasets,
    },
  options: {
    responsive: true,
    animation: false,
    aspectRatio: default_aspect_ratio,
    elements: {
      point: {
        radius: 0,
      },
    },
    scales: {
      x: {
        title: { display: true, text: "t, s" },
        ticks: {
          autoSkip: true,
          maxTicksLimit: 8,
          maxRotation: 0,
          minRotation: 0,
          callback: timeTicksFormatter,
        },
      },
      y: {
        title: { display: true, text: "ctrl / tau" },
      },
    },
    plugins: {
      legend: { display: true, position: "bottom" },
    },
  },

  });

  // --- reward ---
  const ctx_reward = document
    .getElementById("canvas_reward")
    .getContext("2d");
  const rewardData = reward || new Array(t.length).fill(0.0);

  charts.reward = new Chart(ctx_reward, {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        {
          label: "reward",
          data: rewardData,
          borderWidth: 1,
          fill: false,
        },
      ],
    },
  options: {
    responsive: true,
    animation: false,
    aspectRatio: default_aspect_ratio,
    elements: {
      point: {
        radius: 0,
      },
    },
    scales: {
      x: {
        title: { display: true, text: "t, s" },
        ticks: {
          autoSkip: true,
          maxTicksLimit: 8,
          maxRotation: 0,
          minRotation: 0,
          callback: timeTicksFormatter,
        },
      },
      y: {
        title: { display: true, text: "R" },
      },
    },
    plugins: {
      legend: { display: false },
    },
  },

  });


  // ---------- ГРАФИК КОМПОНЕНТ НАГРАДЫ ----------
  const compNames = Object.keys(rewardComponents).sort();
  const rcCanvas = document.getElementById("canvas_reward_components");
  const rcToggles = document.getElementById("reward-components-toggles");

  if (rcCanvas && rcToggles && compNames.length > 0) {
    const ctx_rc = rcCanvas.getContext("2d");
    const datasets = [];
    rcToggles.innerHTML = ""; // очистим, если что-то было

    compNames.forEach((name, idx) => {
      const values = rewardComponents[name] || [];
      // читаем предыдущее состояние из localStorage
      const storageKey = "rewardComponentVisible." + name;
      const stored = window.localStorage.getItem(storageKey);
      const visible = stored === null ? true : stored === "1";

      datasets.push({
        label: name,
        data: values,
        borderWidth: 1,
        fill: false,
        hidden: !visible, // Chart.js скроет неактивную серию
      });

      // создаём переключатель
      const labelEl = document.createElement("label");
      labelEl.className = "reward-comp-toggle";

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = visible;
      checkbox.dataset.index = idx.toString();

      const span = document.createElement("span");
      span.textContent = name;

      labelEl.appendChild(checkbox);
      labelEl.appendChild(span);
      rcToggles.appendChild(labelEl);

      checkbox.addEventListener("change", () => {
        const checked = checkbox.checked;
        const datasetIndex = parseInt(checkbox.dataset.index);
        // переключаем видимость у dataset
        rewardComponentsChart.data.datasets[datasetIndex].hidden = !checked;
        rewardComponentsChart.update();
        // сохраняем состояние
        window.localStorage.setItem(storageKey, checked ? "1" : "0");
      });
    });

    rewardComponentsChart = new Chart(ctx_rc, {
      type: "line",
      data: {
        labels: labels,
        datasets: datasets,
      },
      options: {
        responsive: true,
        animation: false,
        aspectRatio: 2,
        elements: {
          point: { radius: 0 },
        },

        // как ведёт себя интеракция
        interaction: {
          mode: "index",   // собираем все серии под одним x
          intersect: false,
        },

        scales: {
          x: {
            title: { display: true, text: "t, s" },
            ticks: {
              autoSkip: true,
              maxTicksLimit: 8,
              maxRotation: 0,
              minRotation: 0,
              callback: timeTicksFormatter,
            },
          },
          y: {
            title: { display: true, text: "reward components" },
          },
        },

        plugins: {
          legend: { display: true, position: "bottom" },

          // ----- НОВОЕ: кастомные tooltips -----
          tooltip: {
            // тоже говорим работать по всем сериям в этом x
            mode: "index",
            intersect: false,

            callbacks: {
              // заголовок тултипа: время t
              title: (items) => {
                if (!items.length) return "";
                const idx = items[0].dataIndex;
                const tVal = t[idx]; // массив t есть в замыкании createCharts
                if (typeof tVal === "number") {
                  return "t = " + tVal.toFixed(3) + " s";
                }
                const num = Number(tVal);
                return "t = " + (Number.isNaN(num) ? tVal : num.toFixed(3)) + " s";
              },

              // строка на каждую компоненту
              label: (item) => {
                const label = item.dataset.label || "";
                const val = item.parsed.y; // текущее значение компоненты
                if (val === null || typeof val === "undefined") return label;
                return `${label}: ${val.toFixed(4)}`;
              },
            },
          },
        },
      },

    });
  } else if (rcToggles) {
    // на всякий случай, если нет компонент — пишем заглушку
    rcToggles.innerHTML = "<span style='font-size:11px;color:#6b7280;'>нет компонент награды</span>";
  }


  // --- slider + статус ---
  const slider = document.getElementById("timeSlider");
  const status = document.getElementById("status");
  slider.max = t.length - 1;
  slider.value = 0;

  function updateStatus(i) {
    i = Math.max(0, Math.min(i, t.length - 1));
    const ti = t[i];
    // const eefi = eef[i];
    const ctrli = ctrl[i];
    const qfrci = qfrc[i];
    const Ri = reward ? reward[i] : null;
    const disti = to_target
      ? Math.hypot(to_target[i][0], to_target[i][1], to_target[i][2])
      : null;

    const head = `i = ${i} / ${t.length - 1},  t = ${ti.toFixed(3)} s`;
    // const eefStr = `EEF = (${eefi[0].toFixed(3)}, ${eefi[1].toFixed(
    //   3
    // )}, ${eefi[2].toFixed(3)})`;
    const eefStr = "";
    const distStr = disti !== null ? `|to_target| = ${disti.toFixed(3)}` : "";
    const ctrlStr =
      "ctrl[0:4] = [" +
      ctrli
        .slice(0, 4)
        .map((v) => v.toFixed(3))
        .join(", ") +
      "]";
    const tauStr =
      "tau[0:4] = [" +
      qfrci
        .slice(0, 4)
        .map((v) => v.toFixed(3))
        .join(", ") +
      "]";
    const rStr = Ri !== null ? `R = ${Ri.toFixed(3)}` : "";

    const rcLines = [];
    for (const name of rewardComponentNames) {
      const arr = rewardComponents[name];
      if (!arr || arr.length <= i) continue;
      const v = arr[i];
      rcLines.push(`  ${name} = ${v.toFixed(4)}`);
    }
    const rcStr =
      rcLines.length > 0
        ? "R components:\n" + rcLines.join("\n")
        : "";

    status.textContent = [head, eefStr, distStr, ctrlStr, tauStr, rStr, rcStr]
      .filter((s) => s.length > 0)
      .join("\n");

    requestFrame(i);
  }

  slider.addEventListener("input", (e) => {
    const idx = parseInt(e.target.value);
    updateStatus(idx);
  });

  // стартуем с нулевого шага
  updateStatus(0);
}

// короткая строка meta вверху
function updateMetaShort(meta) {
  const el = document.getElementById("meta-short");
  if (!el) return;
  if (!meta || Object.keys(meta).length === 0) {
    el.textContent = "без meta";
    return;
  }
  const parts = [];
  if (meta.env_id) parts.push(meta.env_id);
  if (meta.seed !== undefined) parts.push("seed=" + meta.seed);
  if (meta.algo) parts.push(meta.algo);
  el.textContent = parts.join(" · ") || "meta";
}

// ----------------- init -----------------

document.addEventListener("DOMContentLoaded", () => {
  const metaToggleBtn = document.getElementById("meta-toggle-btn");
  if (metaToggleBtn) {
    metaToggleBtn.addEventListener("click", toggleMeta);
  }

  // повесим управление мышкой на canvas
  setupCanvasControls();

  fetch("/data")
    .then((resp) => resp.json())
    .then((data) => {
      if (data.error) {
        document.body.innerHTML =
          '<h2 style="padding:16px;">Error: ' + data.error + "</h2>";
        return;
      }
      globalData = data;
      createCharts(data);
      updateMetaShort(data.meta || null);
    })
    .catch((err) => {
      console.error("Error loading data:", err);
    });
});
