// Focus Guard - simple UI. One WebSocket for live status, a few fetch calls.

const $ = (id) => document.getElementById(id);
let status = null;

const api = async (path, opts = {}) => {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || res.statusText);
  return body;
};
const mmss = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const showError = (msg) => { $("error").hidden = !msg; $("error").textContent = msg || ""; };

// ---------- live status ----------
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (e) => render(JSON.parse(e.data));
  ws.onclose = () => setTimeout(connect, 1500);
}

const PILL = {
  idle: () => "Ready",
  paused: () => "Paused",
  focused: () => "Focused",
  distracted: (s) => `Phone spotted · ${s.distracted_for.toFixed(0)}s`,
  warning: () => "Put the phone down!",
  siren: () => "GET BACK TO WORK",
  break: () => "On break · no alarms",
};
const MESSAGE = { focus: "Time to focus!", short: "Time for a break!", long: "Time for a long break!" };

function render(s) {
  status = s;
  document.body.dataset.mode = s.mode;
  document.body.dataset.state = s.state;
  showError(s.error);

  document.querySelectorAll(".tabs button").forEach((b) =>
    b.setAttribute("aria-selected", String(b.dataset.mode === s.mode)));
  $("time").textContent = mmss(s.remaining);
  $("progress").style.width = `${(1 - s.remaining / s.total) * 100}%`;
  $("start").textContent = s.running ? "PAUSE" : "START";
  $("start").classList.toggle("pressed", s.running);
  $("start").disabled = !s.ready;
  $("skip").hidden = !s.running;
  $("round").textContent = `#${s.round}`;
  $("message").textContent = MESSAGE[s.mode];
  $("pill-text").textContent = (PILL[s.state] || (() => s.state))(s);
  $("loading").hidden = s.ready || !!s.error;
  document.title = `${mmss(s.remaining)} - ${MESSAGE[s.mode]}`;
  setCamera(s.camera_on);
}

// Keep the MJPEG stream open only while the camera is on.
function setCamera(on) {
  const img = $("cam");
  if (on && !img.getAttribute("src")) img.src = `/video.mjpg?t=${Date.now()}`;
  if (!on && img.getAttribute("src")) img.removeAttribute("src");
  img.hidden = !on;
  $("cam-off").hidden = on;
  $("cam-off").textContent = status?.running ? "Starting camera…" : "Camera turns on when the timer starts.";
}

// ---------- controls ----------
const act = (path) => api(path, { method: "POST" }).then(render).catch((e) => showError(e.message));
$("start").addEventListener("click", () => act(status?.running ? "/api/pause" : "/api/start"));
$("skip").addEventListener("click", () => act("/api/skip"));
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => {
  if (b.dataset.mode === status?.mode) return;
  if (status?.running && !confirm("The timer is still running. Switch anyway?")) return;
  act(`/api/mode/${b.dataset.mode}`);
}));
document.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !document.querySelector("dialog[open]") && e.target === document.body) {
    e.preventDefault();
    $("start").click();
  }
});

// ---------- dialogs ----------
document.querySelectorAll("[data-open]").forEach((b) => b.addEventListener("click", () => {
  const name = b.dataset.open;
  if (name === "settings") fillSettings();
  if (name === "report") loadReport();
  if (name === "shame") loadGallery();
  $(`dlg-${name}`).showModal();
}));
document.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => b.closest("dialog").close()));
document.querySelectorAll("dialog").forEach((d) => d.addEventListener("click", (e) => { if (e.target === d) d.close(); }));

// ---------- settings ----------
async function fillSettings() {
  const s = await api("/api/settings");
  for (const el of $("settings-form").elements) {
    if (!el.name || !(el.name in s)) continue;
    if (el.type === "checkbox") el.checked = !!s[el.name];
    else el.value = s[el.name];
  }
  showVol();
}
const showVol = () => { $("vol-out").textContent = `${Math.round($("settings-form").elements.alarm_volume.value * 100)}%`; };
$("settings-form").elements.alarm_volume.addEventListener("input", showVol);
$("dlg-settings").addEventListener("close", async () => {
  if ($("dlg-settings").returnValue !== "save") return;
  const data = {};
  for (const el of $("settings-form").elements) {
    if (!el.name) continue;
    data[el.name] = el.type === "checkbox" ? el.checked : Number(el.value);
  }
  try { await api("/api/settings", { method: "PUT", body: JSON.stringify(data) }); }
  catch (e) { showError(`Couldn't save settings: ${e.message}`); }
});

// ---------- report ----------
async function loadReport() {
  const r = await api("/api/report");
  const h = Math.floor(r.focus_min / 60), m = r.focus_min % 60;
  $("r-focus").textContent = h ? `${h}h ${m}m` : `${m}m`;
  $("r-days").textContent = r.days_studied;
  $("r-streak").textContent = r.streak;
  $("r-caught").textContent = r.caught;
  const fmt = new Intl.DateTimeFormat(undefined, { weekday: "short" });
  const full = new Intl.DateTimeFormat(undefined, { weekday: "long", month: "short", day: "numeric" });
  const data = r.daily.map((d) => {
    const dt = new Date(d.date + "T00:00");
    return { label: fmt.format(dt), value: d.focus_min, tip: `${full.format(dt)}: ${Math.round(d.focus_min)} min focused` };
  });
  // Dialog must be visible to measure width, so draw on the next frame.
  requestAnimationFrame(() => barChart($("chart"), data));
}

// Single-series bar chart: one color, no legend, rounded tops, hover tooltip.
function barChart(el, data) {
  if (data.every((d) => !d.value)) { el.innerHTML = `<p class="chart-empty">No focus time yet this week.</p>`; return; }
  const W = Math.max(260, el.clientWidth - 40), H = 180, m = { t: 8, r: 0, b: 24, l: 30 };
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const step = niceStep(Math.max(...data.map((d) => d.value)) / 3);
  const top = Math.ceil(Math.max(...data.map((d) => d.value)) / step) * step;
  const y = (v) => m.t + ih - (v / top) * ih;
  const band = iw / data.length, bw = Math.min(36, band * 0.6);
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Focused minutes per day"><g class="grid">`;
  for (let v = 0; v <= top + 1e-9; v += step) svg += `<line x1="${m.l}" x2="${W}" y1="${y(v)}" y2="${y(v)}"/>`;
  svg += `</g><g class="axis">`;
  for (let v = 0; v <= top + 1e-9; v += step) svg += `<text x="${m.l - 6}" y="${y(v) + 4}" text-anchor="end">${+v.toFixed(1)}</text>`;
  data.forEach((d, i) => { svg += `<text x="${m.l + i * band + band / 2}" y="${H - 4}" text-anchor="middle">${esc(d.label)}</text>`; });
  svg += `</g>`;
  data.forEach((d, i) => {
    const x = m.l + i * band + (band - bw) / 2, base = m.t + ih, h = base - y(d.value), r = Math.min(4, h);
    if (h > 0) svg += `<path class="bar" data-i="${i}" d="M${x},${base} V${base - h + r} Q${x},${base - h} ${x + r},${base - h} H${x + bw - r} Q${x + bw},${base - h} ${x + bw},${base - h + r} V${base} Z"/>`;
    svg += `<rect class="hit" data-i="${i}" x="${m.l + i * band}" y="${m.t}" width="${band}" height="${ih}"/>`;
  });
  el.innerHTML = svg + `</svg>`;
  const tip = $("tooltip");
  el.querySelectorAll(".hit").forEach((hit) => {
    const i = +hit.dataset.i, bar = el.querySelector(`.bar[data-i="${i}"]`);
    hit.addEventListener("mouseenter", () => { bar?.classList.add("hover"); tip.textContent = data[i].tip; tip.hidden = false; });
    hit.addEventListener("mousemove", (e) => { tip.style.left = `${e.clientX}px`; tip.style.top = `${e.clientY}px`; });
    hit.addEventListener("mouseleave", () => { bar?.classList.remove("hover"); tip.hidden = true; });
  });
}
function niceStep(raw) {
  if (raw <= 0) return 1;
  const p = 10 ** Math.floor(Math.log10(raw)), n = raw / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * p;
}
$("dlg-report").addEventListener("close", () => ($("tooltip").hidden = true));

// ---------- hall of shame ----------
async function loadGallery() {
  const shots = await api("/api/shame");
  const tf = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
  $("gallery-empty").hidden = shots.length > 0;
  $("gallery").hidden = !shots.length;
  $("gallery").innerHTML = shots.map((s) => {
    const when = s.taken ? tf.format(new Date(s.taken)) : s.name;
    return `<figure class="shot"><img src="${esc(s.url)}" alt="Caught on ${esc(when)}" loading="lazy">
      <figcaption><span>${esc(when)}</span><button data-name="${esc(s.name)}">Delete</button></figcaption></figure>`;
  }).join("");
}
$("gallery").addEventListener("click", async (e) => {
  const name = e.target.dataset?.name;
  if (!name || !confirm("Delete this photo? This can't be undone.")) return;
  await api(`/api/shame/${encodeURIComponent(name)}`, { method: "DELETE" });
  loadGallery();
});

connect();
