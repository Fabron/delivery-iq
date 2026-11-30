const $ = (id) => document.getElementById(id);

const features = [
  ["hour_of_day", "Hour of day", 0, 23, 1, ""],
  ["day_of_week", "Day (Mon=0, Sun=6)", 0, 6, 1, ""],
  ["order_demand", "Order demand", 0, 250, 5, " orders"],
  ["available_couriers", "Available couriers", 10, 150, 5, ""],
  ["traffic_index", "Traffic intensity", 0.6, 2, 0.05, "x"],
  ["estimated_prep_minutes", "Restaurant prep time", 5, 45, 1, " min"],
  ["estimated_collect_distance_km", "Collection distance", 0.2, 8, 0.1, " km"],
  ["delivery_distance_km", "Delivery distance", 0.5, 15, 0.5, " km"]
];

const presets = {
  offpeak: [11, 1, 50, 80, 0.9, 12, 1.5, 3],
  dinner: [18, 4, 140, 55, 1.25, 15, 2.5, 4.5],
  shortage: [18, 5, 180, 25, 1.5, 20, 4, 6],
  traffic: [17, 4, 140, 55, 1.95, 15, 3.5, 7]
};

let baseline = null;
let current = null;
let currentPayload = null;
let sequence = 0;

const makePayload = () => Object.fromEntries(
  features.map(([key]) => [key, Number($(key).value)])
);

function updatePressure() {
  const p = makePayload();
  $("pressure").textContent =
    (p.order_demand / p.available_couriers).toFixed(2);
}

function refreshControls() {
  for (const [key, , , , , unit] of features) {
    $(key + "-value").textContent = $(key).value + unit;
  }

  updatePressure();
}

function applyPreset(name) {
  features.forEach(([key], i) => {
    $(key).value = presets[name][i];
  });

  refreshControls();
  predict();
}

function initializeControls() {
  for (const [key, label, min, max, step] of features) {
    const row = document.createElement("div");
    row.className = "control";

    row.innerHTML = `
      <div class="control-heading">
        <label for="${key}">${label}</label>
        <output id="${key}-value"></output>
      </div>
      <input type="range"
             id="${key}"
             min="${min}"
             max="${max}"
             step="${step}">
    `;

    $("controls").appendChild(row);

    $(key).addEventListener("input", () => {
      refreshControls();
      $("message").textContent =
        "Inputs changed. Run prediction to update the ETA.";
    });
  }
}

async function requestPrediction(payload) {
  const response = await fetch("/predict", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload)
  });

  if (!response.ok) {
    throw new Error("Prediction failed: HTTP " + response.status);
  }

  return response.json();
}

function updateComparison() {
  $("current-eta").textContent =
    current === null ? "--" : current.toFixed(1) + " min";

  $("baseline-eta").textContent =
    baseline === null ? "--" : baseline.toFixed(1) + " min";

  if (current !== null && baseline !== null) {
    const delta = current - baseline;

    $("difference").textContent =
      (delta > 0 ? "+" : "") + delta.toFixed(1) + " min";

    $("difference").style.color =
      delta > 0 ? "#f87171" : "#38d9a9";
  }
}

async function predict() {
  const requestSequence = ++sequence;
  const payload = makePayload();

  $("predict").disabled = true;
  $("baseline").disabled = true;
  $("message").textContent = "Running model inference...";

  try {
    const result = await requestPrediction(payload);

    if (requestSequence !== sequence) return;

    current = result.predicted_eta_minutes;
    currentPayload = {...payload};

    $("eta").textContent = current.toFixed(1);
    $("latency").textContent =
      result.inference_time_ms.toFixed(2);
    $("version").textContent = result.model_version;

    updateComparison();

    const changed = JSON.stringify(makePayload()) !==
                    JSON.stringify(payload);

    $("message").textContent = changed
      ? "Inputs changed. Displayed ETA is from the previous scenario."
      : "Prediction complete · " + result.request_id.slice(0, 8);

  } catch (error) {
    if (requestSequence === sequence) {
      $("message").textContent = error.message;
    }
  } finally {
    if (requestSequence === sequence) {
      $("predict").disabled = false;
      $("baseline").disabled = false;
    }
  }
}

async function loadModelInfo() {
  try {
    const response = await fetch("/model/info");

    if (!response.ok) throw new Error("Model unavailable");

    const info = await response.json();
    const metrics = info.test_metrics.ml_model;

    $("version").textContent = info.model_version;
    $("model-name").textContent =
      info.model_name.toUpperCase() + " · Synthetic data";

    $("mae").textContent = metrics.mae.toFixed(2) + " min";
    $("rmse").textContent = metrics.rmse.toFixed(2) + " min";
    $("r2").textContent = metrics.r2.toFixed(3);

  } catch (error) {
    $("model-name").textContent = error.message;
  }
}

async function checkHealth() {
  try {
    const response = await fetch("/ready");

    if (!response.ok) throw new Error("Not ready");

    $("health").textContent = "● Model ready";
    $("health").className = "status ready";

  } catch {
    $("health").textContent = "● Model unavailable";
    $("health").className = "status unavailable";
  }
}

function renderChart(points, label) {
  const width = 600;
  const height = 300;
  const left = 55;
  const right = 25;
  const top = 25;
  const bottom = 55;

  const minX = points[0].x;
  const maxX = points[points.length - 1].x;

  const minY = Math.max(
    0, Math.floor(Math.min(...points.map(p => p.y)) - 2)
  );

  const maxY = Math.ceil(
    Math.max(...points.map(p => p.y)) + 2
  );

  const x = value =>
    left + (value - minX) / (maxX - minX)
      * (width - left - right);

  const y = value =>
    height - bottom - (value - minY) / (maxY - minY)
      * (height - top - bottom);

  let svg = "";

  for (let i = 0; i <= 5; i++) {
    const value = minY + i * (maxY - minY) / 5;

    svg += `
      <line x1="${left}" y1="${y(value)}"
            x2="${width-right}" y2="${y(value)}"
            stroke="#29374b"/>
      <text x="${left-8}" y="${y(value)+4}"
            fill="#94a3b8" font-size="11"
            text-anchor="end">${value.toFixed(1)}</text>
    `;
  }

  const line = points.map(
    p => `${x(p.x)},${y(p.y)}`
  ).join(" ");

  svg += `
    <polyline points="${line}"
              fill="none"
              stroke="#38d9a9"
              stroke-width="3"/>
  `;

  points.forEach((p, i) => {
    svg += `
      <circle cx="${x(p.x)}" cy="${y(p.y)}"
              r="4" fill="#38d9a9">
        <title>${label}: ${p.x}, ETA: ${p.y} min</title>
      </circle>
    `;

    if (i % 2 === 0 || i === points.length - 1) {
      svg += `
        <text x="${x(p.x)}" y="${height-bottom+20}"
              fill="#94a3b8" font-size="10"
              text-anchor="middle">${p.x}</text>
      `;
    }
  });

  svg += `
    <text x="${width/2}" y="${height-8}"
          fill="#94a3b8" font-size="12"
          text-anchor="middle">${label}</text>
    <text x="12" y="14" fill="#94a3b8"
          font-size="11">ETA (min)</text>
  `;

  $("chart").innerHTML = svg;
}

async function sensitivityAnalysis() {
  const key = $("sensitivity-feature").value;

  const [, label, min, max, step] =
    features.find(f => f[0] === key);

  const base = makePayload();
  const points = [];

  $("sensitivity").disabled = true;
  $("chart-note").textContent = "Running 11 model predictions...";

  try {
    for (let i = 0; i <= 10; i++) {
      const raw = min + (max - min) * i / 10;

      const value = Number(
        Math.min(max, Math.max(min,
          min + Math.round((raw - min) / step) * step
        )).toFixed(2)
      );

      const result = await requestPrediction({
        ...base,
        [key]: value
      });

      points.push({
        x: value,
        y: result.predicted_eta_minutes
      });
    }

    renderChart(points, label);

    $("chart-note").textContent =
      "11 live predictions. Other features held constant.";

  } catch (error) {
    $("chart-note").textContent = error.message;
  } finally {
    $("sensitivity").disabled = false;
  }
}

initializeControls();

document.querySelectorAll("[data-preset]").forEach(button => {
  button.addEventListener("click", () => {
    applyPreset(button.dataset.preset);
  });
});

$("predict").addEventListener("click", predict);

$("baseline").addEventListener("click", () => {
  if (current === null) return;

  if (JSON.stringify(makePayload()) !==
      JSON.stringify(currentPayload)) {
    $("message").textContent =
      "Run a new prediction before saving this scenario.";
    return;
  }

  baseline = current;
  updateComparison();
  $("message").textContent = "Baseline saved.";
});

$("sensitivity").addEventListener("click", sensitivityAnalysis);

checkHealth();
loadModelInfo();
applyPreset("dinner");

setInterval(checkHealth, 15000);
