/* aqindia site: reads the JSON files written by the daily job. No keys, no server. ﹏𓊝﹏ */
"use strict";

const BREAKS = {
  aod: [0.1, 0.25, 0.5, 0.75, 1.0, 1.5],
  fires_50km: [1, 3, 10, 30, 100, 300],
  fires_cell: [1, 2, 5, 10, 20, 50],
  t2m: [5, 10, 15, 20, 25, 30],
  rh: [20, 35, 50, 65, 80, 90],
  wind_speed: [1, 2, 3, 4, 6, 8],
  blh_mean: [200, 400, 600, 900, 1300, 2000],
  precip: [0.1, 1, 5, 10, 25, 50],
};
const ZERO_IS_EMPTY = new Set(["fires_50km", "fires_cell", "precip"]);

const state = { region: null, index: null, date: null, layer: "aod", days: {}, showFlagged: true };
let map, cellLayer, stationLayer, rects = [];

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

async function getJSON(path) {
  const r = await fetch(path, { cache: "no-cache" });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

function readHash() {
  const p = new URLSearchParams(location.hash.slice(1));
  return { region: p.get("region"), date: p.get("date"), layer: p.get("layer"), tab: p.get("tab") };
}
function writeHash(tab) {
  const p = new URLSearchParams();
  p.set("region", state.region);
  if (state.date) p.set("date", state.date);
  p.set("layer", state.layer);
  p.set("tab", tab || currentTab());
  history.replaceState(null, "", "#" + p.toString());
}
const currentTab = () => document.querySelector('.tabs [aria-selected="true"]').dataset.tab;

/* ---------- bands and colours ---------- */
function bin(value, breaks) {
  let i = 0;
  while (i < breaks.length && value >= breaks[i]) i++;
  return i; // 0..breaks.length
}
const seqColor = (i) => css(`--seq-${i}`);
function naqiBand(pm) {
  const limits = state.index.naqi.map((x) => x[0]);
  const r = Math.round(pm);
  for (let i = 0; i < limits.length; i++) if (limits[i] === null || r <= limits[i]) return i;
  return limits.length - 1;
}
const pmColor = (pm) => css(`--pm-${naqiBand(pm)}`);
const fmt = (v, unit) => (v === null || v === undefined ? "no data" : `${v}${unit ? " " + unit : ""}`);

/* ---------- map ---------- */
function setupMap() {
  const [w, s, e, n] = state.index.bbox;
  if (!map) {
    map = L.map("map", { preferCanvas: true, zoomSnap: 0.25 });
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 13,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    }).addTo(map);
    map.on("mousemove", onHover);
    map.on("mouseout", () => ($("hover").hidden = true));
    // Touch screens have no hover: a tap shows the same readout for a few seconds.
    map.on("click", (e) => { onHover(e); clearTimeout(state.tapTimer); state.tapTimer = setTimeout(() => ($("hover").hidden = true), 4000); });
  }
  map.fitBounds([[s, w], [n, e]], { padding: [10, 10] });
  if (cellLayer) cellLayer.remove();
  if (stationLayer) stationLayer.remove();
  cellLayer = L.layerGroup().addTo(map);
  stationLayer = L.layerGroup().addTo(map);
  rects = [];
  const { nx, ny, step } = state.index;
  for (let r = 0; r < ny; r++) {
    for (let c = 0; c < nx; c++) {
      const b = [[s + r * step, w + c * step], [s + (r + 1) * step, w + (c + 1) * step]];
      rects.push(L.rectangle(b, { stroke: false, fillOpacity: 0, interactive: false }).addTo(cellLayer));
    }
  }
}

const IS_PM = (layer) => layer === "pm25_est"; // coloured by the national bands, like the stations
const nearWords = (km) => km === null || km === undefined
  ? "No monitor reading within reach that day: model alone"
  : km < 1 ? "Shifted towards that day's monitors; one is in this cell"
  : `Shifted towards that day's monitors; nearest ${esc(km)} km`;
const VARIANT_WORDS = { 3: "all inputs", 2: "no boundary layer height yet", 1: "satellite haze, no weather yet" };

function drawCells(day) {
  const values = (day.layers || {})[state.layer] || [];
  const breaks = BREAKS[state.layer] || [];
  rects.forEach((rect, i) => {
    const v = values[i];
    const empty = v === null || v === undefined || (ZERO_IS_EMPTY.has(state.layer) && v === 0);
    const fill = empty ? null : IS_PM(state.layer) ? pmColor(v) : seqColor(bin(v, breaks));
    rect.setStyle(empty ? { fillOpacity: 0 } : { fillColor: fill, fillOpacity: IS_PM(state.layer) ? 0.5 : 0.62 });
  });
}

function drawStations(day) {
  stationLayer.clearLayers();
  const ring = css("--surface");
  for (const s of day.stations || []) {
    if (s.lat === null || s.lon === null) continue;
    const flagged = s.flags.length > 0 && s.hours > 0;
    const silent = s.hours === 0;
    if (flagged && !state.showFlagged) continue;
    let style;
    if (silent) style = { radius: 5, color: css("--line"), weight: 1.5, fillColor: ring, fillOpacity: 1 };
    else if (flagged) style = { radius: 7, color: css("--flag"), weight: 2.5, fillOpacity: 0, dashArray: "3 2" };
    else style = { radius: 7, color: css("--pm-ring"), weight: 1.5, fillColor: pmColor(s.pm25), fillOpacity: 1 };
    const m = L.circleMarker([s.lat, s.lon], { ...style, bubblingMouseEvents: false }).addTo(stationLayer);
    m.bindPopup(stationPopup(s));
    m.bindTooltip(`${esc(s.name)}: ${s.pm25 === null ? "no data" : Math.round(s.pm25) + " µg/m³"}`, { direction: "top" });
  }
}

function stationPopup(s) {
  const words = state.check ? state.check.flag_words : {};
  let html = `<b>${esc(s.name)}</b><br>`;
  if (s.hours === 0) return html + "Sent no data this day.";
  const cat = state.index.naqi[naqiBand(s.pm25)][1];
  html += `Daily mean PM2.5: <b>${s.pm25 === null ? "no valid hours" : Math.round(s.pm25) + " µg/m³"}</b>`;
  if (s.pm25 !== null) html += ` (${esc(cat)})`;
  html += `<br>Valid hours: ${s.hours} of 24`;
  if (s.flags.length) {
    html += `<br><b>Flagged, not used:</b><ul class="popup-flags">` +
      s.flags.map((f) => `<li>${esc(words[f] || f)}</li>`).join("") + "</ul>";
  }
  return html;
}

function onHover(e) {
  const day = state.days[state.date];
  if (!day) return;
  const { bbox, nx, ny, step } = state.index;
  const c = Math.floor((e.latlng.lng - bbox[0]) / step);
  const r = Math.floor((e.latlng.lat - bbox[1]) / step);
  const box = $("hover");
  if (c < 0 || r < 0 || c >= nx || r >= ny) { box.hidden = true; return; }
  const meta = state.index.layers[state.layer];
  const v = ((day.layers || {})[state.layer] || [])[r * nx + c];
  let extra = "";
  const est = day.estimate;
  if (IS_PM(state.layer) && est && v !== null && v !== undefined) {
    const i = r * nx + c;
    const band = state.index.naqi[naqiBand(v)][1];
    const lo = est.lo[i], hi = est.hi[i];
    const range = lo === null || lo === undefined || hi === null || hi === undefined ? "" : `; likely ${esc(lo)} to ${esc(hi)} µg/m³`;
    extra = `<br>${esc(band)}${range}` +
      `<br><span class="muted">Model inputs: ${esc(VARIANT_WORDS[est.variant[i]] || "unknown")}</span>` +
      `<br><span class="muted">${nearWords(est.near ? est.near[i] : null)}</span>` +
      (est.note ? `<br><span class="warn">Less reliable: ${esc(est.note)}</span>` : "");
  }
  box.innerHTML = `${esc(meta.label)}: <b>${esc(fmt(v, meta.unit))}</b>${extra}<br><span class="muted">${e.latlng.lat.toFixed(2)}° N, ${e.latlng.lng.toFixed(2)}° E</span>`;
  const p = e.containerPoint, mapEl = $("map");
  box.style.left = `${mapEl.offsetLeft + p.x + 14}px`;
  box.style.top = `${mapEl.offsetTop + p.y + 14}px`;
  box.hidden = false;
}

/* ---------- panel ---------- */
function buildLayerList() {
  const el = $("layers");
  el.innerHTML = "";
  for (const [key, meta] of Object.entries(state.index.layers)) {
    const id = `layer-${key}`;
    el.insertAdjacentHTML("beforeend",
      `<label for="${id}"><input type="radio" name="layer" id="${id}" value="${key}" ${key === state.layer ? "checked" : ""}>
       <span>${esc(meta.label)}${meta.unit ? ` <span class="unit">(${esc(meta.unit)})</span>` : ""}</span></label>`);
  }
  el.onchange = (e) => { state.layer = e.target.value; render(); };
}

function drawLegend() {
  const breaks = BREAKS[state.layer] || [];
  const meta = state.index.layers[state.layer];
  const bands = state.index.naqi.map(([lim, name], i) => {
    const lo = i === 0 ? 0 : state.index.naqi[i - 1][0] + 1;
    const range = lim === null ? `over ${state.index.naqi[i - 1][0]}` : `${lo} to ${lim}`;
    return `<div class="key-row"><span class="dot" style="background:${css(`--pm-${i}`)}"></span>${esc(name)} <span class="muted">(${range} µg/m³)</span></div>`;
  }).join("");
  if (IS_PM(state.layer)) {
    const m = state.index.model || {};
    const report = m.report ? ` <a href="#" id="to-model-report">How accurate is it?</a>` : "";
    $("legend").innerHTML = `<div class="muted">Model estimate of the day's PM2.5 (its middle value), shifted towards monitors near a cell; national bands</div>${bands}
      <div class="key-row"><span class="swatch-nodata"></span>Unshaded: inputs missing</div>
      <p class="muted small">Trained on ${esc(m.rows ?? "?")} checked station-days from ${esc(m.sites ?? "?")} sites
      (${esc(m.data_from ?? "?")} to ${esc(m.data_to ?? "?")}). An estimate, not a measurement.${report}</p>`;
    const link = $("to-model-report");
    if (link) link.onclick = (e) => { e.preventDefault(); showTab("about"); $("model-report").scrollIntoView(); };
  } else {
    const swatches = Array.from({ length: breaks.length + 1 }, (_, i) => `<span style="background:${seqColor(i)}"></span>`).join("");
    const zero = ZERO_IS_EMPTY.has(state.layer) ? "Unshaded: none, or no data" : "Unshaded: no data";
    $("legend").innerHTML =
      `<div class="ramp">${swatches}</div>
       <div class="ramp-labels"><span>under ${breaks[0]}</span><span>${breaks[Math.floor(breaks.length / 2)]}</span><span>${breaks[breaks.length - 1]}+ ${esc(meta.unit)}</span></div>
       <div class="key-row"><span class="swatch-nodata"></span>${zero}</div>`;
  }
  $("station-legend").innerHTML = `<div class="muted">Daily mean PM2.5, national bands</div>${bands}
    <div class="key-row"><span class="dot flagged"></span>Flagged, not used</div>
    <div class="key-row"><span class="dot silent"></span>Sent no data</div>`;
}

function drawStatus(day) {
  const st = day.status || {};
  const aod = { standard: "standard product", nrt: "near real time copy", pending: "not published yet",
    missing: "not collected", error: "download failed, retrying" }[st.aod] || "not published yet";
  const reporting = (day.stations || []).filter((s) => s.hours > 0).length;
  const usable = (day.stations || []).filter((s) => s.usable).length;
  const rows = [
    ["Ground monitors", `${reporting} reporting, ${usable} passed checks`, reporting > 0],
    ["Satellite haze", aod, st.aod && st.aod !== "pending"],
    ["Fires", st.fires ? "included" : "not available", st.fires],
    ["Weather", st.weather ? "included" : (st.weather_due ? "about 5 days late" : "not collected"), st.weather],
    ["Boundary layer", st.pblh ? "included" : (st.pblh_due ? "a few weeks late" : "not collected"), st.pblh],
  ];
  $("status").innerHTML = rows.map(([k, v, ok]) => `<li><span>${k}</span><span class="${ok ? "ok" : "wait"}">${esc(v)}</span></li>`).join("");
  const names = { openaq: "ground stations", firms: "fires", viirs: "satellite haze", weather: "weather", pblh: "boundary layer height", model: "PM2.5 model" };
  const failed = Object.keys(state.index.failures || {});
  const box = $("failures");
  box.hidden = failed.length === 0;
  box.textContent = failed.length
    ? `The last update could not refresh: ${failed.map((f) => names[f] || f).join(", ")}. It will try again tomorrow; the values shown are from earlier runs.`
    : "";
}

/* ---------- station check ---------- */
function renderCheck() {
  const data = state.check;
  if (!data) return;
  $("check-days").textContent = Math.round((new Date(data.last) - new Date(data.first)) / 864e5) + 1;
  $("flag-key").innerHTML = Object.entries(data.flag_words).map(([k, v]) => `<code>${esc(k)}</code><span>${esc(v)}</span>`).join("");
  const cols = [
    ["name", "Station", false], ["days", "Days", true], ["usable_days", "Passed", true],
    ["silent_days", "Silent days", true], ["mean_pm25", "Mean PM2.5 (passed days)", true], ["flags", "Flags (days)", false],
  ];
  const sortKey = state.checkSort || "flagged";
  const rows = [...data.stations].sort((a, b) => {
    if (sortKey === "flagged") return (b.days - b.usable_days) - (a.days - a.usable_days) || a.name.localeCompare(b.name);
    const x = a[sortKey], y = b[sortKey];
    if (typeof x === "string") return x.localeCompare(y);
    return (y ?? -1) - (x ?? -1);
  });
  const head = cols.map(([k, label, num]) => `<th data-k="${k}" class="${num ? "num" : ""}" scope="col">${label}</th>`).join("");
  const body = rows.map((s) => `<tr><td>${esc(s.name)}</td><td class="num">${s.days}</td><td class="num">${s.usable_days}</td>
      <td class="num">${s.silent_days}</td><td class="num">${s.mean_pm25 ?? ""}</td>
      <td>${Object.entries(s.flags).map(([f, n]) => `${esc(f)} ×${n}`).join(", ")}</td></tr>`).join("");
  const t = $("check-table");
  t.innerHTML = `<caption class="muted">${esc(data.first)} to ${esc(data.last)}. Click a heading to sort.</caption><thead><tr>${head}</tr></thead><tbody>${body}</tbody>`;
  t.querySelectorAll("th").forEach((th) => th.addEventListener("click", () => { state.checkSort = th.dataset.k === "flags" ? "flagged" : th.dataset.k; renderCheck(); }));

  const a = state.audit;
  if (!a || !a.rows) {
    $("audit").innerHTML = `<h2>Published AQI check</h2><p>No comparison yet. It needs the hourly copy of the CPCB feed, which builds up from the day the hourly job starts.</p>`;
    return;
  }
  const per = (a.stations || []).slice(0, 15).map((s) => `<tr><td>${esc(s.station)}</td><td class="num">${s.hours}</td>
      <td class="num">${s.median_ratio}</td><td class="num">${Math.round(100 * s.share_low)}%</td><td class="num">${s.revised}</td><td class="num">${s.late}</td></tr>`).join("");
  $("audit").innerHTML = `<h2>Published AQI check</h2>
    <p>The PM2.5 index CPCB published for each station-hour, divided by the index recomputed from the hourly readings behind it. 1.00 means they agree. Both come from the same monitors, so this checks consistency, not accuracy.</p>
    <p>${a.rows} station-hours compared. Median ratio <b>${a.median_ratio}</b>; published at least 20% lower in <b>${Math.round(100 * a.share_low)}%</b> of hours.${a.unmatched ? ` ${a.unmatched} published stations could not be matched to an hourly record.` : ""}</p>
    <div class="table-wrap"><table><thead><tr><th>Station</th><th class="num">Hours</th><th class="num">Median ratio</th><th class="num">20%+ lower</th><th class="num">Revised</th><th class="num">Late</th></tr></thead><tbody>${per}</tbody></table></div>`;
}

/* ---------- bulletin ---------- */
function markdown(md) {
  const out = [];
  let list = false, table = [];
  const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`(.+?)`/g, "<code>$1</code>");
  const flushTable = () => {
    if (!table.length) return;
    const rows = table.filter((r) => !/^\|\s*-/.test(r)).map((r) => r.replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
    out.push(`<table><thead><tr>${rows[0].map((c) => `<th>${inline(c)}</th>`).join("")}</tr></thead><tbody>${rows.slice(1).map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`);
    table = [];
  };
  for (const line of md.split("\n")) {
    if (line.startsWith("|")) { table.push(line); continue; }
    flushTable();
    if (line.startsWith("- ")) { if (!list) { out.push("<ul>"); list = true; } out.push(`<li>${inline(line.slice(2))}</li>`); continue; }
    if (list) { out.push("</ul>"); list = false; }
    if (line.startsWith("### ")) out.push(`<h4>${inline(line.slice(4))}</h4>`);
    else if (line.startsWith("## ")) out.push(`<h3>${inline(line.slice(3))}</h3>`);
    else if (line.startsWith("# ")) out.push(`<h2>${inline(line.slice(2))}</h2>`);
    else if (line.trim()) out.push(`<p>${inline(line)}</p>`);
  }
  flushTable();
  if (list) out.push("</ul>");
  return out.join("\n");
}

async function renderBulletin(date) {
  const list = state.index.bulletins || [];
  const sel = $("bulletin-date");
  sel.innerHTML = list.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join("");
  if (!list.length) { $("bulletin").innerHTML = "<p>No bulletin yet.</p>"; return; }
  const d = list.includes(date) ? date : list[0];
  sel.value = d;
  const path = `data/${state.region}/bulletins/${d}.md`;
  const r = await fetch(path, { cache: "no-cache" });
  $("bulletin").innerHTML = r.ok ? markdown(await r.text()) : "<p>Could not load this bulletin.</p>";
  $("bulletin-raw").href = path;
  sel.onchange = () => renderBulletin(sel.value);
}

/* ---------- flow ---------- */
async function loadDay(date) {
  if (!state.days[date]) state.days[date] = await getJSON(`data/${state.region}/days/${date}.json`);
  return state.days[date];
}

async function render() {
  $("hover").hidden = true;
  const dates = state.index.dates;
  const i = dates.indexOf(state.date);
  $("prev").disabled = i < 0 || i >= dates.length - 1;
  $("next").disabled = i <= 0;
  $("date").value = state.date;
  drawLegend();
  if (!state.date) { $("status").innerHTML = "<li>No data published yet.</li>"; return; }
  const day = await loadDay(state.date);
  drawCells(day);
  drawStations(day);
  drawStatus(day);
  writeHash();
}

async function loadRegion(region, want) {
  state.region = region;
  state.days = {};
  state.index = await getJSON(`data/${region}/index.json`);
  [state.check, state.audit] = await Promise.all([
    getJSON(`data/${region}/stations.json`).catch(() => null),
    getJSON(`data/${region}/audit.json`).catch(() => null),
  ]);
  $("region-name").textContent = state.index.name;
  state.layer = state.index.layers.pm25_est ? "pm25_est" : state.index.layers[state.layer] ? state.layer : "aod";
  if (want.layer && state.index.layers[want.layer]) state.layer = want.layer;
  state.date = state.index.dates.includes(want.date) ? want.date : state.index.dates[0] || null;
  $("date").innerHTML = state.index.dates.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join("");
  $("generated").textContent = `Data last updated ${state.index.generated_utc.replace("T", " ").replace("Z", " UTC")}.`;
  buildLayerList();
  setupMap();
  renderCheck();
  await renderBulletin(state.date);
  await renderModelReport();
  renderLive();
  await render();
}

function renderLive() {
  const box = $("live-record");
  const L = state.index.live;
  if (!L) { box.innerHTML = ""; return; }
  const row = (label, m) => m && m.n ? `<tr><td>${esc(label)}</td><td class="num">${esc(m.n)}</td><td class="num">${esc(m.mae)}</td><td class="num">${esc(m.bias)}</td><td class="num">${m.coverage === undefined ? "" : esc(Math.round(100 * m.coverage)) + "%"}</td></tr>` : "";
  const v = L.vs_baseline;
  const verdict = !v ? "Too few weeks yet to compare with the baseline." :
    v.ci90[1] < 0 ? `The first published estimates beat the baseline (90% interval of the difference in mean error, by whole weeks: ${esc(v.ci90[0])} to ${esc(v.ci90[1])} µg/m³).` :
    v.ci90[0] > 0 ? `The first published estimates do not beat the baseline (90% interval: ${esc(v.ci90[0])} to ${esc(v.ci90[1])} µg/m³).` :
    `No clear difference from the baseline yet (90% interval: ${esc(v.ci90[0])} to ${esc(v.ci90[1])} µg/m³).`;
  box.innerHTML = `<h2>Live record</h2>
    <p>Each estimate the site publishes is kept unchanged, then scored when the monitor readings for that day arrive. Only days after the model's training data count, only estimates first published within ${esc(L.max_delay_days)} days of the day, and at a monitor the estimate scored used no reading from that monitor's own cell. ${esc(L.rows)} monitor-days, ${esc(L.from)} to ${esc(L.to)}; estimates were first published a median ${esc(L.delay_days)} days after the day.</p>
    <div class="table-wrap"><table><thead><tr><th>Estimate</th><th class="num">Rows</th><th class="num">Mean error</th><th class="num">Bias</th><th class="num">In range</th></tr></thead><tbody>
    ${row("As first published", L.first_published)}${row("As now, with later inputs", L.latest)}
    ${row("First published, rows the baseline can do", L.first_where_baseline_exists)}${row("Baseline: final readings at monitors in other cells", L.baseline_idw)}
    </tbody></table></div><p>${verdict}</p>`;
}

async function renderModelReport() {
  const box = $("model-report");
  box.innerHTML = "";
  if (!(state.index.model && state.index.model.report)) return;
  const r = await fetch(`data/${state.region}/model-report.md`, { cache: "no-cache" });
  if (r.ok) box.innerHTML = markdown(await r.text());
}

function showTab(tab) {
  document.querySelectorAll(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  document.querySelectorAll(".tab").forEach((s) => (s.hidden = s.id !== `tab-${tab}`));
  if (tab === "map" && map) setTimeout(() => map.invalidateSize(), 0);
  if (state.region) writeHash(tab);
}

async function main() {
  const want = readHash();
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  $("date").addEventListener("change", (e) => { state.date = e.target.value; render(); });
  $("prev").addEventListener("click", () => { const d = state.index.dates; state.date = d[d.indexOf(state.date) + 1]; render(); });
  $("next").addEventListener("click", () => { const d = state.index.dates; state.date = d[d.indexOf(state.date) - 1]; render(); });
  $("show-flagged").addEventListener("change", (e) => { state.showFlagged = e.target.checked; render(); });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => state.index && render());
  try {
    const regions = await getJSON("data/regions.json");
    const region = regions.includes(want.region) ? want.region : regions[0];
    if (regions.length > 1) {
      $("region-field").hidden = false;
      $("region").innerHTML = regions.map((r) => `<option value="${esc(r)}">${esc(r)}</option>`).join("");
      $("region").value = region;
      $("region").addEventListener("change", (e) => loadRegion(e.target.value, {}));
    }
    await loadRegion(region, want);
    showTab(want.tab && $(`tab-${want.tab}`) ? want.tab : "map");
  } catch (err) {
    document.querySelector("main").innerHTML = `<p class="prose" style="padding:20px">The data could not be loaded (${esc(err.message)}). The daily job may not have run yet.</p>`;
  }
}

main();
