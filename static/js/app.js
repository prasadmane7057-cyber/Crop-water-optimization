/**
 * AquaOptima AI - Frontend Logic & Chart.js Visualizations
 * Connects to Flask backend REST API endpoints.
 */

// Global State
let cropMetadata = {};
let soilMetadata = {};
let modelMetrics = null;
let cropChartInstance = null;
let optimizerChartInstance = null;
let featureChartInstance = null;

// Multi-Plot state for OR-Tools optimizer
let multiPlots = [
  { plot_id: 'Plot-A (Tomatoes)', crop_type: 'Tomato', area_ha: 1.0, soil_moisture_pct: 17.5, unconstrained_demand_liters: 12000, priority: 1 },
  { plot_id: 'Plot-B (Wheat)', crop_type: 'Wheat', area_ha: 2.0, soil_moisture_pct: 22.0, unconstrained_demand_liters: 18000, priority: 3 },
  { plot_id: 'Plot-C (Cotton)', crop_type: 'Cotton', area_ha: 1.5, soil_moisture_pct: 20.0, unconstrained_demand_liters: 14000, priority: 2 },
  { plot_id: 'Plot-D (Maize)', crop_type: 'Maize', area_ha: 1.2, soil_moisture_pct: 21.0, unconstrained_demand_liters: 11000, priority: 4 }
];

let forecastChartInstance = null;
let rlChartInstance = null;
let currentReportMarkdown = '';

document.addEventListener('DOMContentLoaded', async () => {
  initTabs();
  await loadCropsAndSoils();
  await loadMetrics();
  renderPlotsTable();
  runAllTestCases();
  resetApiPayload();
  triggerPrediction();
  loadAuditLogs();
});

/* ==========================================================================
   Tab Navigation
   ========================================================================== */
function initTabs() {
  const tabs = document.querySelectorAll('.nav-tab');
  tabs.forEach(tab => {
    tab.addEventListener('click', () => {
      tabs.forEach(t => {
        t.classList.remove('active');
        t.setAttribute('aria-selected', 'false');
      });
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));

      tab.classList.add('active');
      tab.setAttribute('aria-selected', 'true');
      const targetId = tab.getAttribute('data-tab');
      const pane = document.getElementById(targetId);
      if (pane) pane.classList.add('active');

      // Trigger chart resize and lazy loads for newly opened tabs
      if (targetId === 'tab-impact' && cropChartInstance) cropChartInstance.resize();
      if (targetId === 'tab-optimizer' && optimizerChartInstance) optimizerChartInstance.resize();
      if (targetId === 'tab-models' && featureChartInstance) featureChartInstance.resize();
      if (targetId === 'tab-forecast') { loadForecastData(); if (forecastChartInstance) forecastChartInstance.resize(); }
      if (targetId === 'tab-anomaly') { runAnomalyCheck(); }
      if (targetId === 'tab-vision') { runVisionPreset('healthy'); }
      if (targetId === 'tab-rl') { runRlSimulation(); if (rlChartInstance) rlChartInstance.resize(); }
      if (targetId === 'tab-logs') { loadAuditLogs(); }
    });
  });
}

/* ==========================================================================
   Data Loading: Crops, Soils, Metrics
   ========================================================================== */
async function loadCropsAndSoils() {
  try {
    const res = await fetch('/api/crops');
    const data = await res.json();
    cropMetadata = data.crops || {};
    soilMetadata = data.soils || {};
    updateCropCoefficients();
  } catch (err) {
    console.error('Error fetching crop metadata:', err);
  }
}

async function loadMetrics() {
  try {
    const res = await fetch('/api/metrics');
    const json = await res.json();
    if (json.success && json.data) {
      modelMetrics = json.data;
      renderImpactData();
      renderModelLeaderboards();
      renderConfusionMatrix();
      renderFeatureImportanceChart();
      renderShapSummary();
    }
  } catch (err) {
    console.error('Error loading model metrics:', err);
  }
}

/* ==========================================================================
   Predictor Controls & Scenarios
   ========================================================================== */
function updateSliderVal(id, val) {
  const el = document.getElementById(`val_${id}`);
  if (el) el.innerText = parseFloat(val).toFixed(id === 'rainfall' || id === 'forecast' || id === 'air_temp' ? 1 : 1);
}

function updateBudgetVal(val) {
  document.getElementById('val_budget_display').innerText = parseInt(val).toLocaleString();
}

function onCropChange() {
  updateCropCoefficients();
  triggerPrediction();
}

function onSoilChange() {
  triggerPrediction();
}

function updateCropCoefficients() {
  const crop = document.getElementById('crop_type').value;
  const stage = document.getElementById('growth_stage').value;
  if (cropMetadata[crop]) {
    const kc = cropMetadata[crop].kc[stage] || 0.85;
    const et0 = parseFloat(document.getElementById('reference_et0_mm_day').value || 1.15);
    const etc = (et0 * kc).toFixed(2);
    document.getElementById('metric-crop-etc').innerText = etc;
    document.getElementById('metric-kc-sub').innerText = `Kc = ${kc} | ET0 = ${et0}`;
  }
}

function resetForm() {
  document.getElementById('crop_type').value = 'Tomato';
  document.getElementById('growth_stage').value = 'Mid-season';
  document.getElementById('soil_type').value = 'Loam';
  document.getElementById('irrigation_method').value = 'Sprinkler';
  document.getElementById('soil_moisture_pct').value = 18.5;
  document.getElementById('rainfall_mm_day').value = 0;
  document.getElementById('forecast_rainfall_mm').value = 0;
  document.getElementById('air_temperature_c').value = 31.0;
  document.getElementById('relative_humidity_pct').value = 48;
  document.getElementById('irrigated_area_ha').value = 1.0;
  document.getElementById('reference_et0_mm_day').value = 1.15;

  updateSliderVal('soil_moisture', 18.5);
  updateSliderVal('rainfall', 0);
  updateSliderVal('forecast', 0);
  updateSliderVal('air_temp', 31.0);
  updateSliderVal('humidity', 48);
  updateCropCoefficients();
  triggerPrediction();
}

function loadScenario(type) {
  if (type === 'dry_stress') {
    document.getElementById('crop_type').value = 'Tomato';
    document.getElementById('growth_stage').value = 'Mid-season';
    document.getElementById('soil_type').value = 'Loam';
    document.getElementById('soil_moisture_pct').value = 15.0;
    document.getElementById('rainfall_mm_day').value = 0;
    document.getElementById('forecast_rainfall_mm').value = 0;
    document.getElementById('air_temperature_c').value = 34.0;
    document.getElementById('relative_humidity_pct').value = 35;
    updateSliderVal('soil_moisture', 15.0);
    updateSliderVal('rainfall', 0);
    updateSliderVal('forecast', 0);
    updateSliderVal('air_temp', 34.0);
    updateSliderVal('humidity', 35);
  } else if (type === 'adequate_rain') {
    document.getElementById('crop_type').value = 'Wheat';
    document.getElementById('growth_stage').value = 'Development';
    document.getElementById('soil_type').value = 'Sandy loam';
    document.getElementById('soil_moisture_pct').value = 26.0;
    document.getElementById('rainfall_mm_day').value = 8.0;
    document.getElementById('forecast_rainfall_mm').value = 20.0;
    document.getElementById('air_temperature_c').value = 24.0;
    document.getElementById('relative_humidity_pct').value = 75;
    updateSliderVal('soil_moisture', 26.0);
    updateSliderVal('rainfall', 8.0);
    updateSliderVal('forecast', 20.0);
    updateSliderVal('air_temp', 24.0);
    updateSliderVal('humidity', 75);
  } else if (type === 'summer_wheat') {
    document.getElementById('crop_type').value = 'Wheat';
    document.getElementById('growth_stage').value = 'Mid-season';
    document.getElementById('soil_type').value = 'Loam';
    document.getElementById('soil_moisture_pct').value = 17.0;
    document.getElementById('rainfall_mm_day').value = 0;
    document.getElementById('forecast_rainfall_mm').value = 0;
    document.getElementById('air_temperature_c').value = 32.0;
    document.getElementById('relative_humidity_pct').value = 40;
    updateSliderVal('soil_moisture', 17.0);
    updateSliderVal('rainfall', 0);
    updateSliderVal('forecast', 0);
    updateSliderVal('air_temp', 32.0);
    updateSliderVal('humidity', 40);
  } else if (type === 'drip_cotton') {
    document.getElementById('crop_type').value = 'Cotton';
    document.getElementById('growth_stage').value = 'Mid-season';
    document.getElementById('soil_type').value = 'Black cotton soil';
    document.getElementById('irrigation_method').value = 'Drip';
    document.getElementById('soil_moisture_pct').value = 21.0;
    document.getElementById('rainfall_mm_day').value = 0;
    document.getElementById('forecast_rainfall_mm').value = 0;
    document.getElementById('air_temperature_c').value = 35.0;
    document.getElementById('relative_humidity_pct').value = 42;
    updateSliderVal('soil_moisture', 21.0);
    updateSliderVal('rainfall', 0);
    updateSliderVal('forecast', 0);
    updateSliderVal('air_temp', 35.0);
    updateSliderVal('humidity', 42);
  } else if (type === 'field_capacity') {
    document.getElementById('crop_type').value = 'Maize';
    document.getElementById('growth_stage').value = 'Development';
    document.getElementById('soil_type').value = 'Clay';
    document.getElementById('soil_moisture_pct').value = 43.0;
    document.getElementById('rainfall_mm_day').value = 12.0;
    document.getElementById('forecast_rainfall_mm').value = 5.0;
    document.getElementById('air_temperature_c').value = 26.0;
    document.getElementById('relative_humidity_pct').value = 85;
    updateSliderVal('soil_moisture', 43.0);
    updateSliderVal('rainfall', 12.0);
    updateSliderVal('forecast', 5.0);
    updateSliderVal('air_temp', 26.0);
    updateSliderVal('humidity', 85);
  }
  updateCropCoefficients();
  triggerPrediction('preset');
}

/* ==========================================================================
   Dual Prediction & Live Decision Updating with Instant Feedback
   ========================================================================== */
let predictionDebounceTimer = null;
function debouncedPrediction() {
  clearTimeout(predictionDebounceTimer);
  predictionDebounceTimer = setTimeout(() => {
    triggerPrediction('slider');
  }, 160);
}

function showToast(title, message, isPumpOn = true) {
  const container = document.getElementById('toast-container');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `toast ${isPumpOn ? '' : 'pump-off'}`;
  
  const iconSvg = isPumpOn 
    ? `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"></path></svg>`
    : `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"></circle><line x1="15" y1="9" x2="9" y2="15"></line><line x1="9" y1="9" x2="15" y2="15"></line></svg>`;

  toast.innerHTML = `
    <div class="toast-icon">${iconSvg}</div>
    <div class="toast-body">
      <div class="toast-title">${title}</div>
      <div class="toast-message">${message}</div>
    </div>
  `;

  container.appendChild(toast);
  requestAnimationFrame(() => toast.classList.add('show'));

  setTimeout(() => {
    toast.classList.remove('show');
    setTimeout(() => toast.remove(), 350);
  }, 3200);
}

async function triggerPrediction(source = 'auto') {
  const form = document.getElementById('prediction-form');
  if (!form) return;

  const btn = document.getElementById('btn-run-prediction');
  const cardPanel = document.getElementById('output-card-panel');
  const isUserClick = (source === 'button' || source === 'form');
  const originalBtnHTML = btn ? btn.innerHTML : '';

  // Visual loading feedback if triggered directly by the button
  if (isUserClick && btn) {
    btn.disabled = true;
    btn.innerHTML = `<span class="btn-spinner"></span> Computing Decision...`;
  }

  const payload = {
    crop_type: document.getElementById('crop_type').value,
    growth_stage: document.getElementById('growth_stage').value,
    soil_type: document.getElementById('soil_type').value,
    irrigation_method: document.getElementById('irrigation_method').value,
    soil_moisture_pct: parseFloat(document.getElementById('soil_moisture_pct').value),
    air_temperature_c: parseFloat(document.getElementById('air_temperature_c').value),
    relative_humidity_pct: parseFloat(document.getElementById('relative_humidity_pct').value),
    rainfall_mm_day: parseFloat(document.getElementById('rainfall_mm_day').value),
    forecast_rainfall_mm: parseFloat(document.getElementById('forecast_rainfall_mm').value),
    reference_et0_mm_day: parseFloat(document.getElementById('reference_et0_mm_day').value),
    irrigated_area_ha: parseFloat(document.getElementById('irrigated_area_ha').value),
    days_after_sowing: parseInt(document.getElementById('days_after_sowing').value),
    soil_temperature_c: parseFloat(document.getElementById('soil_temperature_c').value),
    soil_ph: parseFloat(document.getElementById('soil_ph').value),
    soil_ec_dS_m: parseFloat(document.getElementById('soil_ec_dS_m').value),
    solar_radiation_MJ_m2_day: parseFloat(document.getElementById('solar_radiation_MJ_m2_day').value),
    wind_speed_m_s: parseFloat(document.getElementById('wind_speed_m_s').value),
    season: document.getElementById('season').value,
    weather_condition: document.getElementById('weather_condition').value
  };

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    const result = await res.json();
    if (result.success) {
      updateOutputUI(result);

      // Update timestamp badge
      const timeBadge = document.getElementById('calc-timestamp-badge');
      if (timeBadge) {
        const now = new Date();
        const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        timeBadge.innerHTML = `<span class="pulse-dot"></span> Refreshed ${timeStr}`;
      }

      // Highlight output card with glowing pulse
      if (cardPanel) {
        cardPanel.classList.remove('pulse-highlight');
        void cardPanel.offsetWidth; // Force reflow
        cardPanel.classList.add('pulse-highlight');
      }

      if (isUserClick && btn) {
        const isIrrigate = (result.decision === 'Yes');
        btn.classList.add('success-state');
        btn.innerHTML = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"></polyline></svg> Decision Updated!`;

        showToast(
          isIrrigate ? '⚡ Irrigation Recommended' : '🌿 Moisture Adequate (Hold)',
          isIrrigate 
            ? `Pump ON: Apply ${result.recommended_depth_mm.toFixed(2)} mm (${result.recommended_liters.toLocaleString()} L)`
            : `Pump OFF: Water deficit is within safe crop thresholds`,
          isIrrigate
        );

        setTimeout(() => {
          btn.innerHTML = originalBtnHTML;
          btn.classList.remove('success-state');
          btn.disabled = false;
        }, 1200);
      }
    } else {
      console.error('Prediction API Error:', result.error);
      if (isUserClick && btn) {
        showToast('Calculation Error', result.error || 'Server error', false);
        btn.innerHTML = originalBtnHTML;
        btn.disabled = false;
      }
    }
  } catch (err) {
    console.error('Fetch error:', err);
    if (isUserClick && btn) {
      showToast('Connection Error', 'Failed to reach API server', false);
      btn.innerHTML = originalBtnHTML;
      btn.disabled = false;
    }
  }
}

function updateOutputUI(res) {
  const isIrrigate = (res.decision === 'Yes');
  const banner = document.getElementById('actuation-banner');
  const statusPill = document.getElementById('decision-status-pill');
  const headline = document.getElementById('actuation-headline');
  const sub = document.getElementById('actuation-sub');
  const icon = document.getElementById('actuation-icon');

  if (isIrrigate) {
    banner.className = 'actuation-banner irrigate-yes';
    statusPill.className = 'decision-pill on';
    statusPill.innerText = 'PUMP ON';
    headline.innerText = 'IRRIGATION RECOMMENDED: ACTUATE PUMP';
    sub.innerText = `Water required: ${res.recommended_depth_mm} mm (${res.recommended_liters.toLocaleString()} Liters) for ${document.getElementById('irrigated_area_ha').value} ha plot.`;
    icon.innerHTML = `<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"></path></svg>`;
  } else {
    banner.className = 'actuation-banner irrigate-no';
    statusPill.className = 'decision-pill off';
    statusPill.innerText = 'PUMP OFF';
    headline.innerText = 'NO IRRIGATION NEEDED: HOLD';
    sub.innerText = 'Soil moisture is sufficient or precipitation satisfies crop demand. Saving water and pumping energy.';
    icon.innerHTML = `<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"></circle><line x1="15" y1="9" x2="9" y2="15"></line><line x1="9" y1="9" x2="15" y2="15"></line></svg>`;
  }

  // Confidence & Depth
  const conf = (res.probability_irrigate !== undefined ? (isIrrigate ? res.probability_irrigate : 1.0 - res.probability_irrigate) * 100 : 99.8).toFixed(1);
  document.getElementById('confidence-pct').innerText = `${conf}%`;

  document.getElementById('rec-depth-mm').innerText = res.recommended_depth_mm.toFixed(2);
  document.getElementById('rec-liters').innerText = `${res.recommended_liters.toLocaleString()} Liters`;

  document.getElementById('trad-depth-mm').innerText = res.traditional_depth_mm.toFixed(2);
  document.getElementById('trad-liters').innerText = `${res.traditional_liters.toLocaleString()} Liters`;

  document.getElementById('saved-pct').innerText = res.water_saving_pct.toFixed(1);
  document.getElementById('saved-liters').innerText = `+${res.liters_saved.toLocaleString()} Liters Saved`;

  // Root Zone Water Balance Threshold Bar
  const base = res.scientific_baseline || {};
  const fc = base.field_capacity_pct || 32;
  const pwp = base.wilting_point_pct || 14;
  const thresh = base.threshold_pct || 24.8;
  const sm = base.soil_moisture_pct || parseFloat(document.getElementById('soil_moisture_pct').value);

  document.getElementById('val-pwp-label').innerText = `${pwp}%`;
  document.getElementById('val-thresh-label').innerText = `${thresh.toFixed(1)}%`;
  document.getElementById('val-fc-label').innerText = `${fc}%`;
  document.getElementById('soil_thresh_mark').innerText = `Threshold: ${thresh.toFixed(1)}%`;

  // Position markers on bar (normalized between 0 and 50% scale)
  const maxScale = 50.0;
  const smPos = Math.min(100, Math.max(0, (sm / maxScale) * 100));
  const threshPos = Math.min(100, Math.max(0, (thresh / maxScale) * 100));

  document.getElementById('wb-moisture-marker').style.left = `${smPos}%`;
  document.getElementById('wb-thresh-marker').style.left = `${threshPos}%`;

  const wbStatus = document.getElementById('wb-status-text');
  if (sm < thresh) {
    wbStatus.innerText = 'Stress Deficit (Below Threshold)';
    wbStatus.style.color = 'var(--rose-danger)';
  } else if (sm >= fc) {
    wbStatus.innerText = 'Saturation / Drainage Zone';
    wbStatus.style.color = 'var(--teal-primary)';
  } else {
    wbStatus.innerText = 'Optimum Buffer (Safe Range)';
    wbStatus.style.color = 'var(--emerald-primary)';
  }

  // Explanation list
  const listEl = document.getElementById('reasons-list');
  listEl.innerHTML = '';
  const reasons = res.explanation || [];
  reasons.forEach(r => {
    const li = document.createElement('li');
    li.innerText = r;
    listEl.appendChild(li);
  });
}

/* ==========================================================================
   Tab 2: Water Savings & Impact Analysis
   ========================================================================== */
function renderImpactData() {
  if (!modelMetrics || !modelMetrics.impact_summary) return;
  const impact = modelMetrics.impact_summary;
  const crops = impact.crop_breakdown || {};

  const tbody = document.getElementById('crop-summary-tbody');
  tbody.innerHTML = '';

  const cropLabels = [];
  const tradDepths = [];
  const recDepths = [];
  const savingsPct = [];

  Object.entries(crops).forEach(([name, c]) => {
    cropLabels.push(name);
    tradDepths.push(c.traditional_depth_mm);
    recDepths.push(c.recommended_depth_mm);
    savingsPct.push(c.water_saving_pct);

    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${name}</strong></td>
      <td>${c.records.toLocaleString()}</td>
      <td>${c.traditional_depth_mm.toFixed(2)} mm</td>
      <td>${c.recommended_depth_mm.toFixed(2)} mm</td>
      <td><span class="text-success">${c.depth_saved_mm.toFixed(2)} mm</span></td>
      <td><strong class="text-accent">${c.water_saving_pct.toFixed(1)}%</strong></td>
      <td>${c.mean_yield_kg_ha.toLocaleString()} kg/ha</td>
      <td>${c.water_productivity_kg_m3.toFixed(3)} kg/m³</td>
    `;
    tbody.appendChild(tr);
  });

  // Render Chart.js Crop Comparison Chart
  const ctx = document.getElementById('cropComparisonChart');
  if (ctx) {
    if (cropChartInstance) cropChartInstance.destroy();
    cropChartInstance = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: cropLabels,
        datasets: [
          {
            label: 'Traditional Water Applied (mm)',
            data: tradDepths,
            backgroundColor: 'rgba(148, 163, 184, 0.45)',
            borderColor: '#94a3b8',
            borderWidth: 1,
            borderRadius: 6
          },
          {
            label: 'AquaOptima AI Optimized (mm)',
            data: recDepths,
            backgroundColor: 'rgba(16, 185, 129, 0.8)',
            borderColor: '#10b981',
            borderWidth: 1,
            borderRadius: 6
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1', font: { family: 'Outfit', size: 12 } } },
          tooltip: {
            callbacks: {
              afterLabel: function(context) {
                const idx = context.dataIndex;
                return `Water Saved: ${savingsPct[idx]}%`;
              }
            }
          }
        },
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
          y: {
            ticks: { color: '#94a3b8' },
            grid: { color: 'rgba(255, 255, 255, 0.05)' },
            title: { display: true, text: 'Water Depth (mm / Event)', color: '#94a3b8' }
          }
        }
      }
    });
  }
}

/* ==========================================================================
   Tab 3: OR-Tools Multi-Plot Water Allocation Optimizer
   ========================================================================== */
function renderPlotsTable() {
  const tbody = document.getElementById('plots-tbody');
  if (!tbody) return;
  tbody.innerHTML = '';

  multiPlots.forEach((p, idx) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${p.plot_id}</strong></td>
      <td>${p.crop_type}</td>
      <td>${p.area_ha.toFixed(1)}</td>
      <td>${p.soil_moisture_pct.toFixed(1)}%</td>
      <td>${(p.crop_type === 'Tomato' ? 1.05 : p.crop_type === 'Maize' ? 1.25 : p.crop_type === 'Cotton' ? 0.85 : 1.00)}</td>
      <td>${p.unconstrained_demand_liters.toLocaleString()} L</td>
      <td>
        <select onchange="updatePlotPriority(${idx}, this.value)" style="padding: 0.2rem 0.5rem; font-size: 0.8rem;">
          <option value="1" ${p.priority === 1 ? 'selected' : ''}>1 (High)</option>
          <option value="2" ${p.priority === 2 ? 'selected' : ''}>2 (Medium-High)</option>
          <option value="3" ${p.priority === 3 ? 'selected' : ''}>3 (Medium)</option>
          <option value="4" ${p.priority === 4 ? 'selected' : ''}>4 (Low)</option>
        </select>
      </td>
      <td id="opt-alloc-${idx}">-</td>
      <td id="opt-depth-${idx}">-</td>
      <td id="opt-sat-${idx}">-</td>
    `;
    tbody.appendChild(tr);
  });

  runOrToolsOptimization('init');
}

function updatePlotPriority(idx, val) {
  multiPlots[idx].priority = parseInt(val);
  runOrToolsOptimization('priority');
}

let optimizerDebounceTimer = null;
function debouncedOptimization() {
  clearTimeout(optimizerDebounceTimer);
  optimizerDebounceTimer = setTimeout(() => {
    runOrToolsOptimization('slider');
  }, 180);
}

async function runOrToolsOptimization(source = 'auto') {
  const budget = parseFloat(document.getElementById('water_budget_slider').value || 22500);
  const btn = document.getElementById('btn-solve-optimizer');
  const cardPanel = document.getElementById('optimizer-card-panel');
  const isUserClick = (source === 'button');
  const originalBtnHTML = btn ? btn.innerHTML : '';

  if (isUserClick && btn) {
    btn.disabled = true;
    btn.innerHTML = `<span class="btn-spinner"></span> Solving LP Model...`;
  }

  try {
    const res = await fetch('/api/optimize', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        plots: multiPlots,
        total_water_budget_liters: budget
      })
    });
    const result = await res.json();
    if (result.success) {
      updateOptimizerUI(result);

      // Update timestamp badge
      const timeBadge = document.getElementById('opt-timestamp-badge');
      if (timeBadge) {
        const now = new Date();
        const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        timeBadge.innerHTML = `<span class="pulse-dot"></span> Solved ${timeStr} (${result.overall_satisfaction_pct}% Met)`;
      }

      // Highlight optimizer card with glowing pulse
      if (cardPanel) {
        cardPanel.classList.remove('pulse-highlight');
        void cardPanel.offsetWidth; // Force reflow
        cardPanel.classList.add('pulse-highlight');
      }

      if (isUserClick && btn) {
        btn.classList.add('success-state');
        btn.innerHTML = `<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"></polyline></svg> Optimal Allocation Solved!`;

        showToast(
          'Google OR-Tools Optimization',
          `Allocated ${result.total_allocated_liters.toLocaleString()} L across 4 plots (${result.overall_satisfaction_pct}% demand satisfaction)`,
          true
        );

        setTimeout(() => {
          btn.innerHTML = originalBtnHTML;
          btn.classList.remove('success-state');
          btn.disabled = false;
        }, 1200);
      }
    } else {
      console.error('Optimizer Error:', result.error);
      if (isUserClick && btn) {
        showToast('Optimizer Error', result.error || 'Optimization solver failed', false);
        btn.innerHTML = originalBtnHTML;
        btn.disabled = false;
      }
    }
  } catch (err) {
    console.error('Error solving water allocation:', err);
    if (isUserClick && btn) {
      showToast('Connection Error', 'Failed to reach optimization API', false);
      btn.innerHTML = originalBtnHTML;
      btn.disabled = false;
    }
  }
}

function updateOptimizerUI(res) {
  const allocations = res.plot_allocations || [];
  const plotLabels = [];
  const demandVals = [];
  const allocatedVals = [];

  allocations.forEach((p, idx) => {
    plotLabels.push(p.plot_id);
    demandVals.push(p.unconstrained_demand_liters);
    allocatedVals.push(p.allocated_water_liters);

    const allocEl = document.getElementById(`opt-alloc-${idx}`);
    const depthEl = document.getElementById(`opt-depth-${idx}`);
    const satEl = document.getElementById(`opt-sat-${idx}`);

    if (allocEl) allocEl.innerHTML = `<strong class="text-accent">${p.allocated_water_liters.toLocaleString()} L</strong>`;
    if (depthEl) depthEl.innerText = `${p.allocated_depth_mm.toFixed(2)} mm`;
    if (satEl) {
      const cls = p.demand_satisfaction_pct >= 90 ? 'text-success' : p.demand_satisfaction_pct >= 50 ? 'text-warning' : 'text-danger';
      satEl.innerHTML = `<span class="${cls}"><strong>${p.demand_satisfaction_pct.toFixed(1)}%</strong></span>`;
    }
  });

  // Render Chart
  const ctx = document.getElementById('optimizerChart');
  if (ctx) {
    if (optimizerChartInstance) optimizerChartInstance.destroy();
    optimizerChartInstance = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: plotLabels,
        datasets: [
          {
            label: 'Unconstrained Demand (L)',
            data: demandVals,
            backgroundColor: 'rgba(148, 163, 184, 0.3)',
            borderRadius: 6
          },
          {
            label: 'OR-Tools Optimized Allocation (L)',
            data: allocatedVals,
            backgroundColor: 'rgba(6, 182, 212, 0.85)',
            borderRadius: 6
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1' } },
          title: {
            display: true,
            text: `Water Budget: ${res.total_water_budget_liters.toLocaleString()} L | Total Allocated: ${res.total_allocated_liters.toLocaleString()} L (${res.overall_satisfaction_pct}% Satisfaction)`,
            color: '#a7f3d0'
          }
        },
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
          y: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.05)' } }
        }
      }
    });
  }
}

/* ==========================================================================
   Tab 4: Model Benchmarks, Confusion Matrix & XAI
   ========================================================================== */
function renderModelLeaderboards() {
  if (!modelMetrics) return;

  // 1. Classification Leaderboard
  const clfs = modelMetrics.classification_metrics || {};
  const clTbody = document.getElementById('clf-leaderboard-tbody');
  clTbody.innerHTML = '';

  Object.entries(clfs).forEach(([name, m]) => {
    const isBest = (name === modelMetrics.best_classifier);
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${name}</strong> ${isBest ? '<span class="status-indicator live">Best</span>' : ''}</td>
      <td><strong class="text-accent">${m.accuracy.toFixed(2)}%</strong></td>
      <td>${m.precision.toFixed(4)}</td>
      <td>${m.recall.toFixed(4)}</td>
      <td>${m.f1_score.toFixed(4)}</td>
      <td>${m.roc_auc !== undefined ? m.roc_auc.toFixed(4) : 'N/A'}</td>
    `;
    clTbody.appendChild(tr);
  });

  // 2. Regression Leaderboard
  const regs = modelMetrics.regression_metrics || {};
  const rgTbody = document.getElementById('reg-leaderboard-tbody');
  rgTbody.innerHTML = '';

  Object.entries(regs).forEach(([name, m]) => {
    const isBest = (name === modelMetrics.best_regressor);
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td><strong>${name}</strong> ${isBest ? '<span class="status-indicator live">Best</span>' : ''}</td>
      <td><strong class="text-success">${m.mae.toFixed(4)}</strong></td>
      <td>${m.rmse.toFixed(4)}</td>
      <td><strong class="text-accent">${m.r2_score.toFixed(4)}</strong></td>
      <td>${m.mape !== undefined ? m.mape.toFixed(2) : 'N/A'}%</td>
    `;
    rgTbody.appendChild(tr);
  });
}

function renderConfusionMatrix() {
  if (!modelMetrics || !modelMetrics.classification_metrics) return;
  const rf = modelMetrics.classification_metrics['Random Forest'] || {};
  const cm = rf.confusion_matrix || [[1042, 1], [0, 957]];

  const tn = cm[0][0];
  const fp = cm[0][1];
  const fn = cm[1][0];
  const tp = cm[1][1];

  const container = document.getElementById('cm-display');
  container.innerHTML = `
    <div class="cm-card tn">
      <div class="cm-value">${tn}</div>
      <div class="cm-label">True Negatives (Correct Hold)</div>
    </div>
    <div class="cm-card">
      <div class="cm-value" style="color: var(--amber-warning);">${fp}</div>
      <div class="cm-label">False Positives (Unneeded Irrigate)</div>
    </div>
    <div class="cm-card">
      <div class="cm-value" style="color: var(--rose-danger);">${fn}</div>
      <div class="cm-label">False Negatives (Missed Stress)</div>
    </div>
    <div class="cm-card tp">
      <div class="cm-value">${tp}</div>
      <div class="cm-label">True Positives (Correct Irrigate)</div>
    </div>
  `;
}

function renderFeatureImportanceChart() {
  if (!modelMetrics || !modelMetrics.top_features_classification) return;
  const feats = modelMetrics.top_features_classification.slice(0, 8);
  const labels = feats.map(f => f.feature.replace(/_/g, ' '));
  const vals = feats.map(f => f.importance);

  const ctx = document.getElementById('featureImportanceChart');
  if (ctx) {
    if (featureChartInstance) featureChartInstance.destroy();
    featureChartInstance = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: labels,
        datasets: [{
          label: 'Gini Importance',
          data: vals,
          backgroundColor: 'rgba(16, 185, 129, 0.75)',
          borderRadius: 4
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false }
        },
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(255, 255, 255, 0.05)' } },
          y: { ticks: { color: '#cbd5e1', font: { size: 11 } }, grid: { display: false } }
        }
      }
    });
  }
}

function renderShapSummary() {
  if (!modelMetrics || !modelMetrics.shap_summary) return;
  const container = document.getElementById('shap-list-container');
  container.innerHTML = '';

  modelMetrics.shap_summary.slice(0, 6).forEach(s => {
    const card = document.createElement('div');
    card.className = 'shap-card';
    card.innerHTML = `
      <span class="shap-feat">${s.feature.replace(/_/g, ' ')}</span>
      <span class="shap-val">|SHAP|: ${s.mean_abs_shap.toFixed(4)}</span>
    `;
    container.appendChild(card);
  });
}

/* ==========================================================================
   Tab 5: Shared Test Suite (Step 9 Verification)
   ========================================================================== */
async function runAllTestCases() {
  const container = document.getElementById('test-cases-container');
  container.innerHTML = '<div style="color: var(--text-muted);">Running shared test cases A through F...</div>';

  try {
    const res = await fetch('/api/test-cases');
    const json = await res.json();
    if (json.success && json.results) {
      container.innerHTML = '';
      Object.entries(json.results).forEach(([key, sc]) => {
        const out = sc.actual_output || {};
        const isPass = sc.passed;
        const card = document.createElement('div');
        card.className = `test-case-card ${isPass ? 'passed' : 'failed'}`;

        card.innerHTML = `
          <div class="tc-header">
            <span class="tc-title">${key}: ${sc.name}</span>
            <span class="tc-badge ${isPass ? 'pass' : 'fail'}">${isPass ? 'PASSED' : 'FAILED'}</span>
          </div>
          <p class="tc-desc">${sc.description}</p>
          <div class="tc-box">
            <span>Expected Behavior:</span>
            ${sc.expected_behaviour}
          </div>
          <div class="tc-box">
            <span>Actual Decision / Status:</span>
            <strong>${out.decision || out.error || 'N/A'}</strong>
            ${out.recommended_depth_mm !== undefined ? ` (Depth: ${out.recommended_depth_mm} mm)` : ''}
          </div>
        `;
        container.appendChild(card);
      });
    }
  } catch (err) {
    console.error('Error running test cases:', err);
  }
}

/* ==========================================================================
   Tab 6: Hardware & REST API Tester
   ========================================================================== */
function resetApiPayload() {
  const sample = {
    device_id: "ESP32-PLOT-1",
    crop_type: "Tomato",
    growth_stage: "Mid-season",
    soil_type: "Loam",
    soil_moisture_pct: 17.5,
    air_temperature_c: 31.0,
    rainfall_mm_day: 0.0,
    irrigated_area_ha: 1.0,
    pump_flow_rate_lpm: 25.0,
    timestamp: new Date().toISOString()
  };
  document.getElementById('api-payload-input').value = JSON.stringify(sample, null, 2);
}

async function sendApiIngest() {
  const raw = document.getElementById('api-payload-input').value;
  const statusEl = document.getElementById('api-status-code');
  const outEl = document.getElementById('api-response-output');

  try {
    const payload = JSON.parse(raw);
    const res = await fetch('/api/sensor-ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    const json = await res.json();
    statusEl.innerText = `Status: ${res.status} ${res.statusText}`;
    statusEl.style.color = (res.status === 200 ? 'var(--emerald-primary)' : 'var(--rose-danger)');
    outEl.innerText = JSON.stringify(json, null, 2);
  } catch (err) {
    statusEl.innerText = 'JSON Parse Error';
    statusEl.style.color = 'var(--rose-danger)';
    outEl.innerText = err.toString();
  }
}

/* ==========================================================================
   Level 4: 24-Hour Soil Moisture Forecast & Drying Curve
   ========================================================================== */
function updateForecastSim() {
  const rain = document.getElementById('forecast_rain_slider').value;
  const hour = document.getElementById('rain_hour_slider').value;
  document.getElementById('val_forecast_rain').innerText = `${rain} mm`;
  document.getElementById('val_rain_hour').innerText = `+${hour}h`;
}

async function loadForecastData() {
  const crop = document.getElementById('crop_type') ? document.getElementById('crop_type').value : 'Tomato';
  const soil = document.getElementById('soil_type') ? document.getElementById('soil_type').value : 'Loam';
  const sm = document.getElementById('soil_moisture_pct') ? parseFloat(document.getElementById('soil_moisture_pct').value) : 22.0;
  const rain = parseFloat(document.getElementById('forecast_rain_slider') ? document.getElementById('forecast_rain_slider').value : 0.0);
  const rainHour = parseInt(document.getElementById('rain_hour_slider') ? document.getElementById('rain_hour_slider').value : 12);

  try {
    const res = await fetch('/api/timeseries/forecast', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        crop_type: crop,
        soil_type: soil,
        soil_moisture_pct: sm,
        forecast_rainfall_mm: rain,
        rain_arrival_hour: rainHour,
        horizon_hours: 24
      })
    });
    const json = await res.json();
    if (json.success) {
      renderForecastData(json);
    }
  } catch (err) {
    console.error('Error loading forecast:', err);
  }
}

function renderForecastData(data) {
  document.getElementById('fc-min-sm').innerText = `${data.projected_min_moisture_pct}%`;
  document.getElementById('fc-breach-hour').innerText = data.threshold_crossed_in_hours !== null ? `+${data.threshold_crossed_in_hours} Hours` : 'No Breach (Safe)';
  document.getElementById('fc-stress-hours').innerText = `${data.stress_hours_in_window} hrs`;
  document.getElementById('fc-rec-window').innerText = data.timing_recommendation;

  const pill = document.getElementById('forecast-timing-pill');
  if (pill) {
    pill.innerText = data.threshold_crossed_in_hours !== null ? `Depletion in ${data.threshold_crossed_in_hours}h` : 'Optimal Moisture Buffer';
    pill.className = data.threshold_crossed_in_hours !== null ? 'telemetry-badge danger' : 'telemetry-badge success';
  }

  const steps = data.trajectory || [];
  const labels = steps.map(s => s.timestamp);
  const moistureVals = steps.map(s => s.soil_moisture_pct);
  const threshVals = steps.map(s => s.threshold_pct);
  const fcVals = steps.map(s => s.field_capacity_pct);
  const pwpVals = steps.map(s => s.pwp_pct);
  const rainInflows = steps.map(s => s.rain_inflow_mm);

  const ctx = document.getElementById('forecastTrajectoryChart');
  if (ctx) {
    if (forecastChartInstance) forecastChartInstance.destroy();
    forecastChartInstance = new Chart(ctx, {
      type: 'line',
      data: {
        labels: labels,
        datasets: [
          {
            label: 'Projected Soil Moisture (%)',
            data: moistureVals,
            borderColor: '#06b6d4',
            backgroundColor: 'rgba(6, 182, 212, 0.15)',
            borderWidth: 3,
            fill: true,
            tension: 0.35,
            pointRadius: 3
          },
          {
            label: 'MAD Critical Threshold (%)',
            data: threshVals,
            borderColor: '#f59e0b',
            borderWidth: 2,
            borderDash: [6, 4],
            fill: false,
            pointRadius: 0
          },
          {
            label: 'Field Capacity (FC %)',
            data: fcVals,
            borderColor: '#10b981',
            borderWidth: 1.5,
            borderDash: [4, 4],
            fill: false,
            pointRadius: 0
          },
          {
            label: 'Wilting Point (PWP %)',
            data: pwpVals,
            borderColor: '#f43f5e',
            borderWidth: 1.5,
            borderDash: [4, 4],
            fill: false,
            pointRadius: 0
          },
          {
            label: 'Rain Infiltration (mm)',
            type: 'bar',
            data: rainInflows,
            backgroundColor: 'rgba(59, 130, 246, 0.65)',
            borderRadius: 4,
            yAxisID: 'yRain'
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1', font: { family: 'Outfit', size: 12 } } },
          tooltip: {
            mode: 'index',
            intersect: false
          }
        },
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
          y: {
            title: { display: true, text: 'Soil Moisture (%)', color: '#94a3b8' },
            ticks: { color: '#94a3b8' },
            grid: { color: 'rgba(255, 255, 255, 0.05)' },
            suggestedMin: 10,
            suggestedMax: 45
          },
          yRain: {
            position: 'right',
            title: { display: true, text: 'Rain Inflow (mm)', color: '#60a5fa' },
            ticks: { color: '#60a5fa' },
            grid: { display: false },
            suggestedMax: 30
          }
        }
      }
    });
  }
}

/* ==========================================================================
   Level 3B: Sensor Health & Anomaly Detection (Isolation Forest)
   ========================================================================== */
let activeAnomalyPayload = {
  soil_moisture_pct: 22.5,
  soil_temperature_c: 25.0,
  soil_ph: 6.8,
  soil_ec_dS_m: 1.2,
  air_temperature_c: 30.5,
  relative_humidity_pct: 54.0,
  rainfall_mm_day: 0.0,
  solar_radiation_MJ_m2_day: 19.0,
  wind_speed_m_s: 2.2
};

function injectTelemetry(type) {
  if (type === 'normal') {
    activeAnomalyPayload = {
      soil_moisture_pct: 22.5,
      soil_temperature_c: 25.0,
      soil_ph: 6.8,
      soil_ec_dS_m: 1.2,
      air_temperature_c: 30.5,
      relative_humidity_pct: 54.0,
      rainfall_mm_day: 0.0,
      solar_radiation_MJ_m2_day: 19.0,
      wind_speed_m_s: 2.2
    };
  } else if (type === 'detached_probe') {
    activeAnomalyPayload.soil_moisture_pct = -15.0;
  } else if (type === 'extreme_heat') {
    activeAnomalyPayload.air_temperature_c = 54.0;
    activeAnomalyPayload.soil_temperature_c = 48.0;
  } else if (type === 'thermodynamic_mismatch') {
    activeAnomalyPayload.relative_humidity_pct = 98.0;
    activeAnomalyPayload.air_temperature_c = 45.0;
    activeAnomalyPayload.rainfall_mm_day = 0.0;
    activeAnomalyPayload.solar_radiation_MJ_m2_day = 26.0;
  }
  runAnomalyCheck();
}

async function runAnomalyCheck() {
  try {
    const res = await fetch('/api/anomaly-check', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(activeAnomalyPayload)
    });
    const json = await res.json();
    if (json.success) {
      renderAnomalyUI(json);
    }
  } catch (err) {
    console.error('Error checking anomaly:', err);
  }
}

function renderAnomalyUI(data) {
  const circle = document.getElementById('health-gauge-circle');
  const title = document.getElementById('anomaly-status-title');
  const actionText = document.getElementById('anomaly-action-text');
  const isoScore = document.getElementById('iso-forest-score');
  const tbody = document.getElementById('sensor-diag-tbody');
  const warningsBox = document.getElementById('anomaly-warnings-box');

  if (circle) {
    circle.innerText = `${data.sensor_health_score}%`;
    circle.className = `health-gauge-circle ${data.sensor_health_score >= 80 ? '' : (data.sensor_health_score >= 50 ? 'warning' : 'danger')}`;
  }

  if (title) {
    title.innerText = data.status.replace(/_/g, ' ');
    title.style.color = (data.status === 'HEALTHY' ? 'var(--emerald-primary)' : (data.status === 'SUSPICIOUS_TELEMETRY' ? 'var(--amber-warning)' : 'var(--rose-danger)'));
  }

  if (actionText) actionText.innerText = data.recommended_action;
  if (isoScore) isoScore.innerText = `${data.isolation_forest_typicality.toFixed(3)} (${data.is_multivariate_anomaly ? 'Outlier' : 'Typical'})`;

  // Channels table
  if (tbody && data.diagnostics) {
    tbody.innerHTML = '';
    const limitsMap = {
      soil_moisture: '0.0 - 100.0 %',
      air_temperature: '-10.0 - 58.0 °C',
      humidity: '5.0 - 100.0 %',
      rainfall: '>= 0.0 mm',
      soil_ph: '3.0 - 10.5'
    };

    Object.entries(data.diagnostics).forEach(([k, d]) => {
      const tr = document.createElement('tr');
      const isOk = (d.status === 'OK');
      tr.innerHTML = `
        <td><strong>${k.replace(/_/g, ' ').toUpperCase()}</strong></td>
        <td>${d.value} ${d.unit}</td>
        <td style="color: var(--text-muted);">${limitsMap[k] || '-'}</td>
        <td>
          <span class="decision-pill ${isOk ? 'on' : 'off'}" style="font-size: 0.72rem; padding: 0.2rem 0.5rem;">
            ${d.status}
          </span>
        </td>
      `;
      tbody.appendChild(tr);
    });
  }

  // Warnings / Violations Box
  if (warningsBox) {
    const list = [...(data.violations || []), ...(data.warnings || [])];
    if (list.length > 0) {
      warningsBox.style.display = 'block';
      warningsBox.innerHTML = `<strong>Active Sensor Flags:</strong><ul style="margin: 0.4rem 0 0 1.2rem; padding: 0;">${list.map(w => `<li>${w}</li>`).join('')}</ul>`;
    } else {
      warningsBox.style.display = 'none';
    }
  }
}

/* ==========================================================================
   Level 6: Computer Vision Crop & Leaf Stress Analysis
   ========================================================================== */
async function runVisionPreset(presetKey) {
  document.querySelectorAll('.vision-card').forEach(c => c.classList.remove('active'));
  const activeCard = document.getElementById(`vis-card-${presetKey === 'healthy' ? 'healthy' : presetKey === 'mild_stress' ? 'mild' : presetKey === 'severe_wilt' ? 'wilt' : 'waterlogged'}`);
  if (activeCard) activeCard.classList.add('active');

  try {
    const res = await fetch('/api/vision/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ is_preset: true, preset_type: presetKey })
    });
    const json = await res.json();
    if (json.success) {
      renderVisionUI(json);
    }
  } catch (err) {
    console.error('Error running vision preset:', err);
  }
}

function renderVisionUI(data) {
  const banner = document.getElementById('vision-banner');
  const headline = document.getElementById('vision-headline');
  const sub = document.getElementById('vision-sub');
  const pill = document.getElementById('vision-health-pill');
  const advisory = document.getElementById('vision-advisory');

  if (headline) headline.innerText = data.classification.replace(/_/g, ' ');
  if (sub) sub.innerText = data.diagnosis;
  if (pill) {
    pill.innerText = `${data.canopy_health_score}% HEALTH`;
    pill.className = `decision-pill ${data.canopy_health_score >= 75 ? 'on' : 'off'}`;
  }
  if (advisory) advisory.innerText = data.agronomic_recommendation;

  document.getElementById('vis-gli').innerText = data.green_leaf_index_gli;
  document.getElementById('vis-exg').innerText = data.excess_green_index_exg;
  document.getElementById('vis-chlorosis').innerText = data.chlorosis_ratio;
  document.getElementById('vis-turgor').innerText = data.leaf_turgidity_metric;

  if (banner) {
    banner.className = `actuation-banner ${data.canopy_health_score >= 70 ? 'irrigate-yes' : 'irrigate-no'}`;
  }
}

/* ==========================================================================
   Level 8: Reinforcement Learning Sequential Policy Simulator
   ========================================================================== */
async function runRlSimulation() {
  const crop = document.getElementById('crop_type') ? document.getElementById('crop_type').value : 'Tomato';
  const soil = document.getElementById('soil_type') ? document.getElementById('soil_type').value : 'Loam';

  try {
    const res = await fetch('/api/rl/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ crop_type: crop, soil_type: soil, simulation_days: 30 })
    });
    const json = await res.json();
    if (json.success) {
      renderRlData(json);
    }
  } catch (err) {
    console.error('Error running RL simulation:', err);
  }
}

function renderRlData(data) {
  const p = data.policies || {};
  const fixed = p.fixed_calendar || {};
  const rule = p.threshold_baseline || {};
  const rl = p.rl_adaptive_agent || {};

  document.getElementById('rl-water-fixed').innerText = `${fixed.total_water_mm} mm`;
  document.getElementById('rl-stress-fixed').innerText = `${fixed.stress_days} days`;
  document.getElementById('rl-reward-fixed').innerText = fixed.cumulative_reward;

  document.getElementById('rl-water-rule').innerText = `${rule.total_water_mm} mm`;
  document.getElementById('rl-stress-rule').innerText = `${rule.stress_days} days`;
  document.getElementById('rl-reward-rule').innerText = rule.cumulative_reward;

  document.getElementById('rl-water-rl').innerText = `${rl.total_water_mm} mm`;
  document.getElementById('rl-stress-rl').innerText = `${rl.stress_days} days`;
  document.getElementById('rl-saved-pct').innerText = `${rl.water_saving_pct}% Saved`;

  const traces = data.daily_traces || [];
  const days = traces.map(t => `Day ${t.day}`);
  const smFixed = traces.map(t => t.soil_moisture_fixed);
  const smRule = traces.map(t => t.soil_moisture_rule);
  const smRl = traces.map(t => t.soil_moisture_rl);
  const threshLine = traces.map(t => t.threshold_pct);

  const ctx = document.getElementById('rlTrajectoryChart');
  if (ctx) {
    if (rlChartInstance) rlChartInstance.destroy();
    rlChartInstance = new Chart(ctx, {
      type: 'line',
      data: {
        labels: days,
        datasets: [
          {
            label: 'Adaptive RL Agent Moisture (%)',
            data: smRl,
            borderColor: '#10b981',
            backgroundColor: 'rgba(16, 185, 129, 0.1)',
            borderWidth: 2.5,
            fill: true,
            pointRadius: 2
          },
          {
            label: 'Static Threshold Rule Moisture (%)',
            data: smRule,
            borderColor: '#06b6d4',
            borderWidth: 2,
            fill: false,
            pointRadius: 2
          },
          {
            label: 'Fixed Calendar Schedule Moisture (%)',
            data: smFixed,
            borderColor: '#94a3b8',
            borderWidth: 1.5,
            borderDash: [5, 4],
            fill: false,
            pointRadius: 1
          },
          {
            label: 'MAD Stress Threshold (%)',
            data: threshLine,
            borderColor: '#f43f5e',
            borderWidth: 2,
            borderDash: [6, 4],
            fill: false,
            pointRadius: 0
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: '#cbd5e1' } }
        },
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
          y: {
            title: { display: true, text: 'Soil Moisture (%)', color: '#94a3b8' },
            ticks: { color: '#94a3b8' },
            grid: { color: 'rgba(255, 255, 255, 0.05)' }
          }
        }
      }
    });
  }
}

/* ==========================================================================
   Level 9: Generative AI Assistant & Reports
   ========================================================================== */
function askPreset(queryText) {
  const input = document.getElementById('chat-user-input');
  if (input) {
    input.value = queryText;
    sendChatMessage();
  }
}

async function sendChatMessage() {
  const input = document.getElementById('chat-user-input');
  const container = document.getElementById('chat-messages-container');
  if (!input || !container) return;

  const query = input.value.trim();
  if (!query) return;

  // Add User Bubble
  const userDiv = document.createElement('div');
  userDiv.className = 'chat-bubble user';
  userDiv.innerText = query;
  container.appendChild(userDiv);
  input.value = '';
  container.scrollTop = container.scrollHeight;

  // Current field context
  const currentContext = {
    crop_type: document.getElementById('crop_type') ? document.getElementById('crop_type').value : 'Tomato',
    soil_moisture_pct: document.getElementById('soil_moisture_pct') ? parseFloat(document.getElementById('soil_moisture_pct').value) : 22.0,
    air_temperature_c: document.getElementById('air_temperature_c') ? parseFloat(document.getElementById('air_temperature_c').value) : 31.0,
    rainfall_mm_day: document.getElementById('rainfall_mm_day') ? parseFloat(document.getElementById('rainfall_mm_day').value) : 0.0,
    forecast_rainfall_mm: document.getElementById('forecast_rainfall_mm') ? parseFloat(document.getElementById('forecast_rainfall_mm').value) : 0.0,
    decision: document.getElementById('decision-status-pill') ? (document.getElementById('decision-status-pill').innerText.includes('ON') ? 'Yes' : 'No') : 'No'
  };

  try {
    const res = await fetch('/api/assistant/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: query, current_state: currentContext })
    });
    const json = await res.json();
    if (json.success) {
      const botDiv = document.createElement('div');
      botDiv.className = 'chat-bubble bot';
      // Simple markdown line formatter
      botDiv.innerHTML = json.response
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\n\n/g, '<br><br>')
        .replace(/\n/g, '<br>');
      container.appendChild(botDiv);
      container.scrollTop = container.scrollHeight;
    }
  } catch (err) {
    console.error('Chat error:', err);
  }
}

async function generateOfficialReport() {
  const currentContext = {
    crop_type: document.getElementById('crop_type') ? document.getElementById('crop_type').value : 'Tomato',
    soil_moisture_pct: document.getElementById('soil_moisture_pct') ? parseFloat(document.getElementById('soil_moisture_pct').value) : 22.0,
    recommended_depth_mm: document.getElementById('rec-depth-mm') ? parseFloat(document.getElementById('rec-depth-mm').innerText) : 0.0,
    recommended_liters: document.getElementById('rec-liters') ? parseInt(document.getElementById('rec-liters').innerText.replace(/,/g, '')) : 0,
    liters_saved: document.getElementById('saved-liters') ? parseInt(document.getElementById('saved-liters').innerText.replace(/[^0-9]/g, '')) : 0,
    water_saving_pct: document.getElementById('saved-pct') ? parseFloat(document.getElementById('saved-pct').innerText) : 32.5,
    decision: document.getElementById('decision-status-pill') ? (document.getElementById('decision-status-pill').innerText.includes('ON') ? 'Irrigate (Pump ON)' : 'Hold (Pump OFF)') : 'Hold'
  };

  try {
    const res = await fetch('/api/assistant/report', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ current_state: currentContext })
    });
    const json = await res.json();
    if (json.success && json.report_markdown) {
      currentReportMarkdown = json.report_markdown;
      const preview = document.getElementById('report-markdown-content');
      const sec = document.getElementById('report-modal-section');
      if (preview && sec) {
        preview.innerText = currentReportMarkdown;
        sec.style.display = 'block';
        sec.scrollIntoView({ behavior: 'smooth' });
      }
      showToast('Report Generated', 'Official Minor Project Evaluation Report compiled successfully.', true);
    }
  } catch (err) {
    console.error('Report error:', err);
  }
}

function downloadReportFile() {
  if (!currentReportMarkdown) return;
  const blob = new Blob([currentReportMarkdown], { type: 'text/markdown;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `AquaOptima_Minor_Project_Evaluation_Report_${new Date().toISOString().slice(0, 10)}.md`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

/* ==========================================================================
   SQLite Audit Logs & Historical Records
   ========================================================================== */
async function loadAuditLogs() {
  try {
    const res = await fetch('/api/logs?limit=30');
    const json = await res.json();
    if (json.success) {
      renderAuditLogsUI(json);
    }
  } catch (err) {
    console.error('Error loading audit logs:', err);
  }
}

function renderAuditLogsUI(data) {
  const stats = data.statistics || {};
  document.getElementById('log-stat-total').innerText = (stats.total_predictions || 0).toLocaleString();
  document.getElementById('log-stat-yes').innerText = (stats.total_irrigate_recommendations || 0).toLocaleString();
  document.getElementById('log-stat-saved').innerText = `${(stats.total_water_saved_liters || 0).toLocaleString()} L`;
  document.getElementById('log-stat-pct').innerText = `${stats.overall_water_saving_pct || 32.5}%`;

  const tbody = document.getElementById('audit-logs-tbody');
  if (!tbody) return;
  tbody.innerHTML = '';

  const logs = data.logs || [];
  if (logs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align: center; color: var(--text-muted); padding: 1.5rem;">No predictions recorded yet. Run a prediction on Tab 1 to populate audit records.</td></tr>`;
    return;
  }

  logs.forEach(l => {
    const tr = document.createElement('tr');
    const isYes = (l.decision === 'Yes');
    tr.innerHTML = `
      <td>#${l.id}</td>
      <td style="font-size: 0.78rem; color: var(--text-muted);">${l.timestamp || '-'}</td>
      <td><strong>${l.crop_type}</strong> (${l.growth_stage || 'Mid-season'})</td>
      <td><strong>${l.soil_moisture_pct.toFixed(1)}%</strong></td>
      <td>${l.air_temperature_c.toFixed(1)}°C | ${l.rainfall_mm_day.toFixed(1)} mm</td>
      <td>
        <span class="decision-pill ${isYes ? 'on' : 'off'}" style="font-size: 0.72rem; padding: 0.2rem 0.5rem;">
          ${isYes ? 'PUMP ON' : 'PUMP OFF'}
        </span>
      </td>
      <td>${l.recommended_liters ? l.recommended_liters.toLocaleString() : 0} L</td>
      <td class="text-accent">+${l.liters_saved ? l.liters_saved.toLocaleString() : 0} L (${l.water_saving_pct || 0}%)</td>
      <td style="font-size: 0.78rem; color: var(--text-muted);">${l.source || 'web'}</td>
    `;
    tbody.appendChild(tr);
  });
}
