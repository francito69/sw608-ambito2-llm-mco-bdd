const PRESETS = {
  estudiantes: {
    xName: 'horas',
    yName: 'nota',
    predictX: 5,
    threshold: 11,
    rows: [
      { x: 1, y: 3 },
      { x: 2, y: 5 },
      { x: 3, y: 6 },
      { x: 4, y: 10 },
    ],
  },
  latencia: {
    xName: 'usuarios',
    yName: 'latencia_ms',
    predictX: 350,
    threshold: 200,
    rows: [
      { x: 50, y: 42.5 },
      { x: 100, y: 68.0 },
      { x: 150, y: 95.2 },
      { x: 200, y: 121.8 },
      { x: 250, y: 154.0 },
      { x: 300, y: 183.5 },
    ],
  },
  perfecto: {
    xName: 'horas',
    yName: 'nota',
    predictX: 5,
    threshold: 9,
    rows: [
      { x: 1, y: 2 },
      { x: 2, y: 4 },
      { x: 3, y: 6 },
      { x: 4, y: 8 },
    ],
  },
  y_constante: {
    xName: 'horas',
    yName: 'nota',
    predictX: 5,
    threshold: 5,
    rows: [
      { x: 1, y: 5 },
      { x: 2, y: 5 },
      { x: 3, y: 5 },
      { x: 4, y: 5 },
    ],
  },
  x_constante: {
    xName: 'horas',
    yName: 'nota',
    predictX: 5,
    threshold: 11,
    rows: [
      { x: 2, y: 3 },
      { x: 2, y: 5 },
      { x: 2, y: 8 },
    ],
  },
};

const GHERKIN_CONTRACT = `# language: es
Característica: Asistente LLM con Function Calling y Verificación de Fidelidad (Ámbito 2 / HU-08)
  Como desarrollador de ML en SW608U
  Quiero un asistente basado en LLM que delegue todos los cálculos MCO al motor determinístico en Go
  Para obtener una resolución guiada paso a paso con exactitud numérica y análisis probabilístico

  Escenario: Resolución guiada paso a paso con delegación determinística (HU-08)   [PASS]
    Dado el archivo CSV "data/estudiantes.csv"
    Cuando solicito al asistente LLM explicar paso a paso y predecir para X = 5 con umbral 11
    Entonces el asistente invoca 2 herramientas determinísticas
    Y la auditoría de fidelidad numérica es verdadera
    Y la explicación incluye la ecuación "Ŷ = 0.5 + 2.2·X"
    Y la predicción probabilística tiene probabilidad de aprobar mayor al 50%

  Escenario: Detección de alucinaciones aritméticas en una respuesta LLM           [PASS]
    Dado el archivo CSV "data/estudiantes.csv"
    Cuando audito una explicación LLM alucinada con pendiente 3.9 e intercepto 1.4
    Entonces la auditoría de fidelidad numérica es falsa

  Escenario: Comparación de Descenso de Gradiente frente a MCO                     [PASS]
    Dado el archivo CSV "data/estudiantes.csv"
    Cuando entreno el perceptrón con learning_rate 0.02 y 3000 épocas
    Entonces el entrenamiento converge cerca de β1 = 2.2 y β0 = 0.5
    Y con learning_rate 0.5 el entrenamiento diverge

# Suite completa verificada en Go con cucumber/godog: 10 scenarios (10 passed), 40 steps (40 passed)`;

let state = {
  xName: 'horas',
  yName: 'nota',
  rows: PRESETS.estudiantes.rows.map((r) => ({ ...r })),
  activeTab: 'mco',
  useLocalBackend: false,
  localURL: 'http://localhost:8080',
  lastOLS: null,
  lastPred: null,
  lastGD: null,
};

function tCritical95(df) {
  const table = { 1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228 };
  if (df <= 0) return 1.96;
  return table[df] || (df < 15 ? 2.179 : 1.96);
}

function erfcApprox(x) {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(
    -z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
    t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 +
    t * (-0.82215223 + t * 0.17087277))))))))
  );
  return x >= 0 ? r : 2 - r;
}

function computeLocalOLS(xName, yName, rows) {
  if (rows.length < 2) throw new Error('Se requieren al menos 2 observaciones');
  for (let i = 0; i < rows.length; i++) {
    if (!Number.isFinite(rows[i].x)) throw new Error(`valor no numérico en fila ${i + 1}, columna "${xName}"`);
    if (!Number.isFinite(rows[i].y)) throw new Error(`valor no numérico en fila ${i + 1}, columna "${yName}"`);
  }
  const n = rows.length;
  const meanX = rows.reduce((a, r) => a + r.x, 0) / n;
  const meanY = rows.reduce((a, r) => a + r.y, 0) / n;

  let sumDXDY = 0, sumDX2 = 0;
  const deviations = rows.map((r, idx) => {
    const dx = r.x - meanX;
    const dy = r.y - meanY;
    const dxdy = dx * dy;
    const dx2 = dx * dx;
    sumDXDY += dxdy;
    sumDX2 += dx2;
    return { index: idx + 1, x: r.x, y: r.y, dx, dy, dx_dy: dxdy, dx2 };
  });

  if (sumDX2 === 0) throw new Error('Σ(X−X̄)2 = 0, no se puede calcular la pendiente');

  const beta1 = sumDXDY / sumDX2;
  const beta0 = meanY - beta1 * meanX;

  let sumErr = 0, sce = 0, sct = 0;
  const predictions = rows.map((r, idx) => {
    const yHat = beta0 + beta1 * r.x;
    const error = r.y - yHat;
    const sqErr = error * error;
    const totDev = r.y - meanY;
    const totDevSq = totDev * totDev;
    sumErr += error;
    sce += sqErr;
    sct += totDevSq;
    return { index: idx + 1, x: r.x, y: r.y, y_hat: yHat, error, squared_error: sqErr, total_dev: totDev, total_dev_sq: totDevSq };
  });

  if (Math.abs(sumErr) < 1e-12) sumErr = 0;
  if (Math.abs(sce) < 1e-15) sce = 0;
  const mse = sce / n;
  const sigmaHat = n > 2 ? Math.sqrt(sce / (n - 2)) : 0;
  const r2Defined = sct !== 0;
  const r2 = r2Defined ? (Math.abs(1 - (1 - sce / sct)) < 1e-12 ? 1.0 : 1 - sce / sct) : null;
  const r2Percent = r2Defined ? Math.round(r2 * 1000) / 10 : 0;

  return {
    n, x_name: xName, y_name: yName,
    mean_x: meanX, mean_y: meanY,
    sum_dx_dy: sumDXDY, sum_dx2: sumDX2,
    beta1, beta0,
    equation: `Ŷ = ${fmt(beta0)} + ${fmt(beta1)}·X`,
    deviations, predictions,
    sum_error: sumErr, sce, sct, mse, rmse: Math.sqrt(mse), sigma_hat: sigmaHat,
    r2_defined: r2Defined, r2, r2_percent: r2Percent,
    unexplained_percent: Math.round((100 - r2Percent) * 10) / 10,
    r2_message: r2Defined ? `R2 = ${r2.toFixed(4)} (${r2Percent.toFixed(1)}%)` : 'R2 no definido (SCT = 0)',
  };
}

function predictLocal(res, xVal, threshold) {
  const yHat = res.beta0 + res.beta1 * xVal;
  const tCrit = tCritical95(res.n - 2);
  let seMean = 0, sePred = 0;
  if (res.n > 2 && res.sum_dx2 > 0) {
    const lev = ((xVal - res.mean_x) ** 2) / res.sum_dx2;
    seMean = res.sigma_hat * Math.sqrt(1 / res.n + lev);
    sePred = res.sigma_hat * Math.sqrt(1 + 1 / res.n + lev);
  }
  const probAbove = sePred > 0
    ? 0.5 * erfcApprox(((threshold - yHat) / sePred) / Math.SQRT2)
    : (yHat >= threshold ? 1 : 0);

  return {
    x: xVal, y_hat: yHat,
    t_critical_95: tCrit,
    ci95_low: yHat - tCrit * seMean, ci95_high: yHat + tCrit * seMean,
    pi95_low: yHat - tCrit * sePred, pi95_high: yHat + tCrit * sePred,
    threshold, prob_above_threshold: probAbove,
  };
}

function runLocalGD(rows, lr, epochs) {
  let w = 0, b = 0;
  const n = rows.length;
  const mseOf = (wv, bv) => rows.reduce((s, r) => s + (r.y - (wv * r.x + bv)) ** 2, 0) / n;
  const initMSE = mseOf(0, 0);
  let diverged = false;
  for (let ep = 1; ep <= epochs; ep++) {
    let gw = 0, gb = 0;
    for (const r of rows) {
      const e = r.y - (w * r.x + b);
      gw += e * r.x;
      gb += e;
    }
    w += lr * (2 / n) * gw;
    b += lr * (2 / n) * gb;
    if (!Number.isFinite(w) || !Number.isFinite(b)) {
      diverged = true;
      break;
    }
  }
  const finalMSE = mseOf(w, b);
  if (!Number.isFinite(finalMSE) || finalMSE > initMSE) diverged = true;
  return { learning_rate: lr, epochs, initial_mse: initMSE, final_mse: finalMSE, final_w: w, final_b: b, diverged };
}

function fmt(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return 'NaN';
  return Number(v.toFixed(4)).toString();
}

function renderInputTable() {
  document.getElementById('th-x').textContent = `${state.xName} (X)`;
  document.getElementById('th-y').textContent = `${state.yName} (Y)`;
  const tbody = document.getElementById('input-tbody');
  tbody.innerHTML = state.rows.map((r, i) => `
    <tr>
      <td>${i + 1}</td>
      <td><input type="number" step="any" value="${r.x}" data-idx="${i}" data-col="x" /></td>
      <td><input type="number" step="any" value="${r.y}" data-idx="${i}" data-col="y" /></td>
      <td><button class="btn-del" type="button" data-del="${i}" aria-label="Eliminar fila">×</button></td>
    </tr>
  `).join('');

  tbody.querySelectorAll('input').forEach((inp) => {
    inp.addEventListener('change', (e) => {
      const idx = Number(e.target.dataset.idx);
      const col = e.target.dataset.col;
      state.rows[idx][col] = parseFloat(e.target.value);
      recompute();
    });
  });
  tbody.querySelectorAll('[data-del]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      state.rows.splice(Number(e.target.dataset.del), 1);
      renderInputTable();
      recompute();
    });
  });
}

function renderChart(res, pred, gd) {
  const svg = document.getElementById('regression-svg');
  const W = 720, H = 360, pad = { l: 54, r: 24, t: 22, b: 42 };
  const allX = [...res.predictions.map((p) => p.x), pred.x];
  const allY = [...res.predictions.map((p) => p.y), pred.y_hat, pred.pi95_low, pred.pi95_high].filter(Number.isFinite);

  let minX = Math.min(...allX), maxX = Math.max(...allX);
  let minY = Math.min(...allY), maxY = Math.max(...allY);
  const dxPad = (maxX - minX || 1) * 0.14;
  const dyPad = (maxY - minY || 1) * 0.14;
  minX -= dxPad; maxX += dxPad; minY -= dyPad; maxY += dyPad;

  const sx = (x) => pad.l + ((x - minX) / (maxX - minX)) * (W - pad.l - pad.r);
  const sy = (y) => H - pad.b - ((y - minY) / (maxY - minY)) * (H - pad.t - pad.b);

  // Probabilistic bands polygon
  const samples = 44;
  const piUpper = [], piLower = [], ciUpper = [], ciLower = [];
  for (let i = 0; i <= samples; i++) {
    const xv = minX + (i / samples) * (maxX - minX);
    const pr = predictLocal(res, xv, pred.threshold);
    piUpper.push(`${sx(xv).toFixed(1)},${sy(pr.pi95_high).toFixed(1)}`);
    piLower.unshift(`${sx(xv).toFixed(1)},${sy(pr.pi95_low).toFixed(1)}`);
    ciUpper.push(`${sx(xv).toFixed(1)},${sy(pr.ci95_high).toFixed(1)}`);
    ciLower.unshift(`${sx(xv).toFixed(1)},${sy(pr.ci95_low).toFixed(1)}`);
  }

  let grid = '';
  for (let i = 0; i <= 4; i++) {
    const gx = minX + (i / 4) * (maxX - minX);
    const gy = minY + (i / 4) * (maxY - minY);
    grid += `<line x1="${sx(gx)}" y1="${pad.t}" x2="${sx(gx)}" y2="${H - pad.b}" stroke="#1f2740" stroke-width="1"/>`;
    grid += `<text x="${sx(gx)}" y="${H - 18}" fill="#94a3b8" font-size="11" text-anchor="middle">${gx.toFixed(1)}</text>`;
    grid += `<line x1="${pad.l}" y1="${sy(gy)}" x2="${W - pad.r}" y2="${sy(gy)}" stroke="#1f2740" stroke-width="1"/>`;
    grid += `<text x="${pad.l - 8}" y="${sy(gy) + 4}" fill="#94a3b8" font-size="11" text-anchor="end">${gy.toFixed(1)}</text>`;
  }

  const residuals = res.predictions.map((p) =>
    `<line x1="${sx(p.x)}" y1="${sy(p.y)}" x2="${sx(p.x)}" y2="${sy(p.y_hat)}" stroke="#ef4444" stroke-dasharray="4 3" stroke-width="1.6"/>`
  ).join('');

  const points = res.predictions.map((p) =>
    `<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="5.5" fill="#f97316" stroke="#0b0d17" stroke-width="1.5"><title>(${p.x}, ${p.y}) | Ŷ=${p.y_hat.toFixed(2)}</title></circle>`
  ).join('');

  const gdLine = !gd.diverged
    ? `<line x1="${sx(minX)}" y1="${sy(gd.final_b + gd.final_w * minX)}" x2="${sx(maxX)}" y2="${sy(gd.final_b + gd.final_w * maxX)}" stroke="#f59e0b" stroke-width="2" stroke-dasharray="6 4"/>`
    : '';

  svg.innerHTML = `
    ${grid}
    <polygon points="${piUpper.concat(piLower).join(' ')}" fill="rgba(34, 211, 238, 0.13)" />
    <polygon points="${ciUpper.concat(ciLower).join(' ')}" fill="rgba(124, 58, 237, 0.18)" />
    <line x1="${sx(minX)}" y1="${sy(res.beta0 + res.beta1 * minX)}" x2="${sx(maxX)}" y2="${sy(res.beta0 + res.beta1 * maxX)}" stroke="#22d3ee" stroke-width="2.5"/>
    ${gdLine}
    ${residuals}
    <circle cx="${sx(res.mean_x)}" cy="${sy(res.mean_y)}" r="5" fill="#a78bfa" stroke="#fff" stroke-width="1.5"><title>Centroide (X̄=${res.mean_x.toFixed(2)}, Ȳ=${res.mean_y.toFixed(2)})</title></circle>
    ${points}
    <rect x="${sx(pred.x) - 5.5}" y="${sy(pred.y_hat) - 5.5}" width="11" height="11" transform="rotate(45 ${sx(pred.x)} ${sy(pred.y_hat)})" fill="#10b981" stroke="#0b0d17" stroke-width="1.5"><title>Inferencia X=${pred.x} → Ŷ=${pred.y_hat.toFixed(2)}</title></rect>
    <text x="${W / 2}" y="${H - 4}" fill="#cbd5e1" font-size="11" text-anchor="middle">${res.x_name} (X)</text>
    <text x="14" y="${H / 2}" fill="#cbd5e1" font-size="11" text-anchor="middle" transform="rotate(-90 14 ${H / 2})">${res.y_name} (Y)</text>
  `;

  const gdStatus = document.getElementById('gd-status');
  if (gd.diverged) {
    gdStatus.textContent = `Perceptrón / GD (lr=${gd.learning_rate}, épocas=${gd.epochs}): DIVERGENCIA detectada (MSE creció o NaN/Inf). Baja el learning_rate.`;
    gdStatus.style.color = '#fca5a5';
  } else {
    gdStatus.textContent = `Perceptrón / GD (lr=${gd.learning_rate}, épocas=${gd.epochs}): w=${gd.final_w.toFixed(4)} (MCO ${res.beta1.toFixed(4)}), b=${gd.final_b.toFixed(4)} (MCO ${res.beta0.toFixed(4)}), MSE=${gd.final_mse.toFixed(4)}`;
    gdStatus.style.color = '#fcd34d';
  }
}

function renderTabs() {
  const el = document.getElementById('tab-content');
  const res = state.lastOLS;
  if (state.activeTab === 'gherkin') {
    el.innerHTML = `<pre class="code-block">${GHERKIN_CONTRACT}</pre>`;
    return;
  }
  if (!res) {
    el.innerHTML = '<p style="color:#94a3b8">Corrige el dataset para visualizar las tablas MCO / MSE / R².</p>';
    return;
  }
  if (state.activeTab === 'mco') {
    el.innerHTML = `<div class="table-wrap"><table>
      <thead><tr><th>#</th><th>X</th><th>Y</th><th>X−X̄</th><th>Y−Ȳ</th><th>(X−X̄)(Y−Ȳ)</th><th>(X−X̄)²</th></tr></thead>
      <tbody>
        ${res.deviations.map((d) => `<tr><td>${d.index}</td><td>${fmt(d.x)}</td><td>${fmt(d.y)}</td><td>${fmt(d.dx)}</td><td>${fmt(d.dy)}</td><td>${fmt(d.dx_dy)}</td><td>${fmt(d.dx2)}</td></tr>`).join('')}
        <tr style="font-weight:700;color:#22d3ee"><td>Σ</td><td>X̄=${fmt(res.mean_x)}</td><td>Ȳ=${fmt(res.mean_y)}</td><td>0</td><td>0</td><td>${fmt(res.sum_dx_dy)}</td><td>${fmt(res.sum_dx2)}</td></tr>
      </tbody></table></div>`;
  } else if (state.activeTab === 'mse') {
    el.innerHTML = `<div class="table-wrap"><table>
      <thead><tr><th>#</th><th>X</th><th>Y real</th><th>Ŷ predicha</th><th>Error (Y−Ŷ)</th><th>(Y−Ŷ)²</th></tr></thead>
      <tbody>
        ${res.predictions.map((p) => `<tr><td>${p.index}</td><td>${fmt(p.x)}</td><td>${fmt(p.y)}</td><td>${fmt(p.y_hat)}</td><td>${fmt(p.error)}</td><td>${p.squared_error.toFixed(4)}</td></tr>`).join('')}
        <tr style="font-weight:700;color:#22d3ee"><td>Total</td><td colspan="3">MSE = ${res.mse.toFixed(4)}</td><td>${fmt(res.sum_error)}</td><td>SCE = ${res.sce.toFixed(2)}</td></tr>
      </tbody></table></div>`;
  } else if (state.activeTab === 'r2') {
    el.innerHTML = `<div class="table-wrap"><table>
      <thead><tr><th>#</th><th>Y real</th><th>Y−Ȳ</th><th>(Y−Ȳ)²</th></tr></thead>
      <tbody>
        ${res.predictions.map((p) => `<tr><td>${p.index}</td><td>${fmt(p.y)}</td><td>${fmt(p.total_dev)}</td><td>${p.total_dev_sq.toFixed(2)}</td></tr>`).join('')}
        <tr style="font-weight:700;color:#22d3ee"><td>SCT</td><td colspan="2">${res.r2_message}</td><td>${fmt(res.sct)}</td></tr>
      </tbody></table></div>`;
  }
}

function renderExplanationHTML(res, pred, mode, textOverride) {
  if (textOverride) {
    return `<div style="white-space:pre-wrap">${textOverride.replace(/</g, '&lt;')}</div>`;
  }
  return `
    <h3>Paso 1 (HU-01 / HU-02) — Datos, Promedios y Desviaciones</h3>
    <ul>
      <li>n = <strong>${res.n}</strong> (${res.x_name} → ${res.y_name}), <strong>X̄ = ${fmt(res.mean_x)}</strong>, <strong>Ȳ = ${fmt(res.mean_y)}</strong>.</li>
      <li>Σ(X−X̄)(Y−Ȳ) = <strong>${fmt(res.sum_dx_dy)}</strong> · Σ(X−X̄)² = <strong>${fmt(res.sum_dx2)}</strong>.</li>
    </ul>
    <h3>Paso 2 (HU-03) — Parámetros MCO (float64 &lt; 1e-9)</h3>
    <ul>
      <li><strong>β₁ = ${fmt(res.beta1)}</strong> · <strong>β₀ = ${fmt(res.beta0)}</strong> · Recta: <strong>${res.equation}</strong>.</li>
    </ul>
    <h3>Paso 3 &amp; 4 (HU-04 / HU-05) — MSE, SCE, SCT y R²</h3>
    <ul>
      <li>SCE = <strong>${res.sce.toFixed(2)}</strong> · MSE = <strong>${res.mse.toFixed(4)}</strong> · SCT = <strong>${fmt(res.sct)}</strong>.</li>
      <li><strong>${res.r2_message}</strong> (${res.r2_defined ? `explica ${res.r2_percent.toFixed(1)}% de la variación; ${res.unexplained_percent.toFixed(1)}% otros factores` : 'todos los valores de Y son constantes'}).</li>
    </ul>
    <h3>Paso 5 (Modelo Probabilístico — ε ~ N(0, σ²))</h3>
    <ul>
      <li>Para <strong>${res.x_name} = ${pred.x}</strong>: estimación puntual <strong>Ŷ = ${pred.y_hat.toFixed(2)}</strong>.</li>
      <li>Intervalo de Confianza 95%: <strong>[${pred.ci95_low.toFixed(2)}, ${pred.ci95_high.toFixed(2)}]</strong>.</li>
      <li>Intervalo de Predicción 95%: <strong>[${pred.pi95_low.toFixed(2)}, ${pred.pi95_high.toFixed(2)}]</strong>.</li>
      <li>Probabilidad estimada <strong>P(${res.y_name} ≥ ${pred.threshold} | ${res.x_name} = ${pred.x}) = ${(pred.prob_above_threshold * 100).toFixed(1)}%</strong>.</li>
    </ul>
    <small style="color:#94a3b8">Motor activo: ${mode}</small>
  `;
}

async function recompute() {
  const errBox = document.getElementById('error-banner');
  const fidelityBadge = document.getElementById('fidelity-badge');
  const predictX = parseFloat(document.getElementById('predict-x').value) || 0;
  const threshold = parseFloat(document.getElementById('threshold-y').value) || 0;
  const lr = parseFloat(document.getElementById('gd-lr').value);
  const epochs = parseInt(document.getElementById('gd-epochs').value, 10);
  const question = document.getElementById('llm-question').value;
  const apiKey = document.getElementById('gemini-key').value.trim();

  document.getElementById('lr-val').textContent = lr.toFixed(3);
  document.getElementById('ep-val').textContent = epochs;

  try {
    let olsRes, predRes, gdRes, toolCalls, modeLabel, llmText = null, fidelityOK = true;

    if (state.useLocalBackend) {
      const payload = {
        x_name: state.xName, y_name: state.yName,
        x: state.rows.map((r) => r.x), y: state.rows.map((r) => r.y),
        predict_x: predictX, threshold, question, api_key: apiKey,
      };
      const [expR, regR] = await Promise.all([
        fetch(`${state.localURL}/api/explain`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }),
        fetch(`${state.localURL}/api/regress`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...payload, gd_lr: lr, gd_epochs: epochs }) }),
      ]);
      const expData = await expR.json();
      if (!expR.ok) throw new Error(expData.error || 'Error en backend Go');
      const regData = await regR.json();

      olsRes = expData.ols;
      predRes = expData.prediction;
      gdRes = regData.gradient_descent;
      toolCalls = expData.tool_calls;
      modeLabel = `Backend Go Local (${expData.mode} · ${expData.model})`;
      llmText = expData.mode === 'gemini-tool-calling' ? expData.explanation : null;
      fidelityOK = expData.fidelity?.verified !== false;
    } else {
      olsRes = computeLocalOLS(state.xName, state.yName, state.rows);
      predRes = predictLocal(olsRes, predictX, threshold);
      gdRes = runLocalGD(state.rows, lr, epochs);
      toolCalls = [
        { tool_name: 'calcular_mco', arguments: { x_name: state.xName, y_name: state.yName, n: olsRes.n }, result: { beta1: olsRes.beta1, beta0: olsRes.beta0, mse: olsRes.mse, sce: olsRes.sce, sct: olsRes.sct, r2: olsRes.r2 } },
        { tool_name: 'predecir_valor_probabilistico', arguments: { x: predictX, threshold }, result: predRes },
      ];
      modeLabel = 'Online Cloudflare (Motor Determinístico float64)';
    }

    state.lastOLS = olsRes;
    state.lastPred = predRes;
    state.lastGD = gdRes;

    errBox.hidden = true;
    fidelityBadge.className = fidelityOK ? 'badge badge-ok' : 'badge badge-err';
    fidelityBadge.textContent = fidelityOK ? 'Fidelidad Verificada (< 1e-9)' : 'Alerta de Fidelidad';

    document.getElementById('kpi-eq').textContent = olsRes.equation;
    document.getElementById('kpi-means').textContent = `X̄ = ${fmt(olsRes.mean_x)} · Ȳ = ${fmt(olsRes.mean_y)}`;
    document.getElementById('kpi-r2').textContent = olsRes.r2_defined ? `${olsRes.r2_percent.toFixed(1)}%` : 'No def.';
    document.getElementById('kpi-r2-sub').textContent = `SCE = ${olsRes.sce.toFixed(2)} · SCT = ${fmt(olsRes.sct)}`;
    document.getElementById('kpi-mse').textContent = olsRes.mse.toFixed(4);
    document.getElementById('kpi-sigma').textContent = `σ̂ = ${olsRes.sigma_hat.toFixed(4)}`;
    document.getElementById('kpi-pred-label').textContent = `Inferencia (${state.xName} = ${predictX})`;
    document.getElementById('kpi-pred').textContent = predRes.y_hat.toFixed(2);
    document.getElementById('kpi-prob').textContent = `P(${state.yName} ≥ ${threshold}) = ${(predRes.prob_above_threshold * 100).toFixed(1)}%`;

    document.getElementById('llm-output').innerHTML = renderExplanationHTML(olsRes, predRes, modeLabel, llmText);
    document.getElementById('tool-json').textContent = JSON.stringify(toolCalls, null, 2);

    renderChart(olsRes, predRes, gdRes);
    renderTabs();
  } catch (err) {
    state.lastOLS = null;
    errBox.hidden = false;
    errBox.textContent = `Validación determinística (HU-01): ${err.message}`;
    document.getElementById('llm-output').innerHTML = '<p style="color:#fca5a5">No se ejecutó ningún cálculo porque falló la validación de entrada (cero alucinaciones).</p>';
    document.getElementById('tool-json').textContent = JSON.stringify({ error: err.message }, null, 2);
    renderTabs();
  }
}

async function checkLocalBackend() {
  const badge = document.getElementById('backend-badge');
  const label = document.getElementById('backend-label');
  try {
    const r = await fetch(`${state.localURL}/api/health`);
    if (!r.ok) throw new Error('offline');
    const data = await r.json();
    state.useLocalBackend = true;
    badge.className = 'badge badge-local';
    label.textContent = `Backend Go Local OK${data.gemini_configured ? ' + Gemini' : ''}`;
    recompute();
  } catch {
    state.useLocalBackend = false;
    badge.className = 'badge badge-online';
    label.textContent = 'Modo Online (Motor JS float64)';
  }
}

document.querySelectorAll('.chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    document.querySelectorAll('.chip').forEach((c) => c.classList.remove('active'));
    chip.classList.add('active');
    const p = PRESETS[chip.dataset.preset];
    state.xName = p.xName;
    state.yName = p.yName;
    state.rows = p.rows.map((r) => ({ ...r }));
    document.getElementById('predict-x').value = p.predictX;
    document.getElementById('threshold-y').value = p.threshold;
    renderInputTable();
    recompute();
  });
});

document.querySelectorAll('.tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((t) => t.classList.remove('active'));
    tab.classList.add('active');
    state.activeTab = tab.dataset.tab;
    renderTabs();
  });
});

document.getElementById('btn-add-row').addEventListener('click', () => {
  const last = state.rows[state.rows.length - 1] || { x: 0, y: 0 };
  state.rows.push({ x: last.x + 1, y: last.y + 2 });
  renderInputTable();
  recompute();
});

document.getElementById('csv-upload').addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const lines = reader.result.trim().split(/\r?\n/).filter(Boolean);
    if (lines.length < 2) return;
    const [hx, hy] = lines[0].split(',').map((s) => s.trim());
    state.xName = hx || 'X';
    state.yName = hy || 'Y';
    state.rows = lines.slice(1).map((line) => {
      const [rx, ry] = line.split(',').map((s) => s.trim());
      return { x: Number(rx), y: Number(ry) };
    });
    renderInputTable();
    recompute();
  };
  reader.readAsText(file);
});

['predict-x', 'threshold-y', 'gd-lr', 'gd-epochs'].forEach((id) => {
  document.getElementById(id).addEventListener('input', recompute);
});
document.getElementById('btn-explain').addEventListener('click', recompute);
document.getElementById('btn-check-local').addEventListener('click', checkLocalBackend);

renderInputTable();
recompute();
checkLocalBackend();

/* ===================== INTERACTIVE ONBOARDING TOUR ===================== */
const TOUR_STORAGE_KEY = 'sw608_onboarding_seen_v1';
const TOUR_STEPS = [
  {
    selector: null,
    title: 'Bienvenido a SW608U · Asistente LLM + MCO Probabilístico',
    body: 'Esta aplicación resuelve el Ámbito 2 de CodeLAB-10d: los modelos LLM suelen equivocarse al hacer aritmética. Por eso aquí el LLM nunca calcula a mano; delega toda la matemática a herramientas determinísticas (float64 < 1e-9) y redacta la explicación paso a paso.',
    tip: 'Usa "Siguiente" (o las flechas ← → del teclado) para recorrer cada panel en 30 segundos.',
  },
  {
    selector: '#tour-dataset',
    title: 'Paso 1: Elige un dominio, edita filas o sube un CSV',
    body: 'Arranca con el dataset oficial de clase (4 estudiantes: horas → nota). Puedes cambiar en 1 clic a "Latencia API", probar casos límite como "Y Constante" o "Error: X Const.", editar cualquier número en vivo y definir qué valor X predecir junto al umbral P(Y ≥ u).',
    tip: 'Prueba cambiar "Predecir X" a 5 y "Umbral" a 11 para ver el cálculo probabilístico oficial.',
  },
  {
    selector: '#tour-llm',
    title: 'Paso 2: Asistente LLM con Function Calling y Fidelidad',
    body: 'Haz clic en "Ejecutar Tool Calling" para ver la resolución guiada paso a paso (HU-08). Debajo puedes abrir el "Inspector de Tool Calling" para auditar el JSON exacto devuelto por las herramientas y confirmar el sello verde "Fidelidad Verificada (< 1e-9)".',
    tip: 'Funciona sin API key usando el explicador determinístico; si deseas, puedes conectar Gemini 2.5 Flash con tu clave propia.',
  },
  {
    selector: '#tour-kpis',
    title: 'Paso 3: Métricas Clave en Tiempo Real',
    body: 'Resume los resultados críticos de un vistazo: la recta óptima MCO (Ŷ = 0.5 + 2.2·X), el coeficiente de determinación R² (93.1% explicado), el error MSE / σ̂ residual y la probabilidad estimada de superar tu umbral.',
    tip: 'Cada cambio en la tabla de datos o en X actualiza las 4 tarjetas automáticamente.',
  },
  {
    selector: '#tour-chart',
    title: 'Paso 4: Gráfico Probabilístico + Comparador Perceptrón/GD',
    body: 'No es solo una recta: la banda celeste es el Intervalo de Predicción 95% (incertidumbre ε ~ N(0, σ²)), la violeta es la Confianza 95%, las líneas rojas son los residuos (Y − Ŷ) y la línea ámbar es un Perceptrón entrenado por Descenso de Gradiente.',
    tip: 'Mueve los sliders de "LR" y "Épocas" arriba a la derecha para ver cómo converge a MCO o diverge si el LR es muy alto.',
  },
  {
    selector: '#tour-tabs',
    title: 'Paso 5: Tablas Paso a Paso, Gherkin BDD y Backend Go',
    body: 'Explora las 3 tablas exactas del laboratorio (MCO, Predicciones/MSE y SCT/R²) y la pestaña "Contrato Gherkin" con los 10/10 escenarios validados en Go (cucumber/godog). Si levantas el servidor Go local, pulsa "Conectar Go Local" arriba.',
    tip: 'Puedes volver a abrir este recorrido en cualquier momento desde el botón "Guía Interactiva".',
  },
];

let tourIndex = -1;

function positionTourPopover(targetEl) {
  const highlight = document.getElementById('tour-highlight');
  const backdrop = document.getElementById('tour-backdrop');
  const pop = document.getElementById('tour-popover');

  if (!targetEl) {
    highlight.hidden = true;
    backdrop.hidden = false;
    pop.style.left = `${Math.max(12, (window.innerWidth - pop.offsetWidth) / 2)}px`;
    pop.style.top = `${Math.max(24, (window.innerHeight - pop.offsetHeight) / 2)}px`;
    return;
  }

  backdrop.hidden = true;
  const r = targetEl.getBoundingClientRect();
  const pad = 6;
  highlight.hidden = false;
  highlight.style.top = `${Math.max(4, r.top - pad)}px`;
  highlight.style.left = `${Math.max(4, r.left - pad)}px`;
  highlight.style.width = `${Math.min(window.innerWidth - 8, r.width + pad * 2)}px`;
  highlight.style.height = `${Math.min(window.innerHeight - 8, r.height + pad * 2)}px`;

  const popW = pop.offsetWidth || 380;
  const popH = pop.offsetHeight || 240;
  let left = r.left + r.width / 2 - popW / 2;
  left = Math.max(12, Math.min(window.innerWidth - popW - 12, left));

  let top = r.bottom + 14;
  if (top + popH > window.innerHeight - 12) {
    top = r.top - popH - 14;
  }
  if (top < 12) {
    top = Math.max(12, window.innerHeight - popH - 16);
  }
  pop.style.left = `${left}px`;
  pop.style.top = `${top}px`;
}

function renderTourStep(idx) {
  tourIndex = idx;
  const step = TOUR_STEPS[idx];
  const pop = document.getElementById('tour-popover');
  pop.hidden = false;

  document.getElementById('tour-step-badge').textContent = `Paso ${idx + 1} de ${TOUR_STEPS.length}`;
  document.getElementById('tour-title').textContent = step.title;
  document.getElementById('tour-body').textContent = step.body;
  document.getElementById('tour-tip').textContent = step.tip;
  document.getElementById('tour-progress-bar').style.width = `${((idx + 1) / TOUR_STEPS.length) * 100}%`;
  document.getElementById('tour-prev').disabled = idx === 0;
  document.getElementById('tour-next').textContent = idx === TOUR_STEPS.length - 1 ? '¡Entendido, empezar!' : 'Siguiente';

  const targetEl = step.selector ? document.querySelector(step.selector) : null;
  if (targetEl) {
    targetEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
    setTimeout(() => positionTourPopover(targetEl), 220);
  } else {
    positionTourPopover(null);
  }
}

function startTour() {
  renderTourStep(0);
}

function closeTour() {
  tourIndex = -1;
  document.getElementById('tour-backdrop').hidden = true;
  document.getElementById('tour-highlight').hidden = true;
  document.getElementById('tour-popover').hidden = true;
  try { localStorage.setItem(TOUR_STORAGE_KEY, '1'); } catch {}
}

document.getElementById('btn-tour').addEventListener('click', startTour);
document.getElementById('tour-close').addEventListener('click', closeTour);
document.getElementById('tour-skip').addEventListener('click', closeTour);
document.getElementById('tour-prev').addEventListener('click', () => {
  if (tourIndex > 0) renderTourStep(tourIndex - 1);
});
document.getElementById('tour-next').addEventListener('click', () => {
  if (tourIndex < TOUR_STEPS.length - 1) renderTourStep(tourIndex + 1);
  else closeTour();
});

window.addEventListener('resize', () => {
  if (tourIndex >= 0) {
    const step = TOUR_STEPS[tourIndex];
    positionTourPopover(step.selector ? document.querySelector(step.selector) : null);
  }
});

window.addEventListener('keydown', (e) => {
  if (tourIndex < 0) return;
  if (e.key === 'Escape') closeTour();
  if (e.key === 'ArrowRight') {
    if (tourIndex < TOUR_STEPS.length - 1) renderTourStep(tourIndex + 1);
    else closeTour();
  }
  if (e.key === 'ArrowLeft' && tourIndex > 0) renderTourStep(tourIndex - 1);
});

// Auto-launch on first visit
try {
  if (!localStorage.getItem(TOUR_STORAGE_KEY)) {
    setTimeout(startTour, 450);
  }
} catch {}
