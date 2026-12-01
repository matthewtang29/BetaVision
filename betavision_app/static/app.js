// BetaVision web app: upload -> follow the camera -> mark the route -> analyze -> results.
// The hold picker mirrors the OpenCV picker in climb_holds.py; the server runs the
// same detection functions on every change and sends back the outlines.
"use strict";

const $ = (id) => document.getElementById(id);
const STEPS = ["step-upload", "step-holds", "step-run", "step-results", "step-error"];
const VIDEO_EXT = [".mp4", ".mov", ".m4v", ".avi"];
let limits = { max_upload_mb: 2048, max_minutes: 10 };   // replaced by the server's own limits below
fetch("/api/limits").then((r) => r.json()).then((l) => (limits = l)).catch(() => {});
const COLORS = { auto: "#3fae5a", manual: "#9b6bd6", start: "#1fb8c9", end: "#d0473b", vol: "#ebebeb", cut: "#ff69b4", off: "#ff4500" };

let job = null;          // {id, name, frames, fps, width, height, keyframes, camera_moved}
let P = null;            // picker state sent to the server (see jobs.Job.build_route)
let holds = [], vols = [], offs = [], skippedVols = 0;   // offs: off-route holds on the wall (this frame's pixels)
let mode = "AUTO", tag = null, poly = [], history = [];
let img = new Image(), view = { s: 1, ox: 0, oy: 0, fit: 1 };
let pollTimer = null, jobId = null;

const STEP_NUM = { "step-upload": 1, "step-holds": 2, "step-results": 3 };

function show(step, num) {
  STEPS.forEach((s) => ($(s).hidden = s !== step));
  setSteps(num || STEP_NUM[step]);
  window.scrollTo({ top: 0 });
}

// header step indicator: earlier steps get a tick, the current one is filled
function setSteps(n) {
  if (!n) return;
  document.querySelectorAll(".steps .step").forEach((el) => {
    const i = +el.dataset.step;
    el.classList.toggle("done", i < n);
    el.classList.toggle("current", i === n);
    if (i === n) el.setAttribute("aria-current", "step"); else el.removeAttribute("aria-current");
  });
  document.querySelectorAll(".steps .dash").forEach((el) => el.classList.toggle("done", +el.dataset.after < n));
}
setSteps(1);

// light / dark toggle; with no saved choice the page follows the system setting
$("theme").addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("bv-theme", root.dataset.theme); } catch (_) { /* storage blocked */ }
});

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof data.detail === "string" && data.detail ? data.detail : `Something went wrong (${r.status})`);
  return data;
}

function fail(msg) {
  clearInterval(pollTimer);
  $("error-message").textContent = msg;
  show("step-error");
}

// ------------------------------------------------------------------ 1. upload
const drop = $("drop"), fileInput = $("file");

["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => {
  e.preventDefault(); drop.classList.add("over");
}));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
drop.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); });
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); } });
fileInput.addEventListener("change", () => { if (fileInput.files[0]) upload(fileInput.files[0]); });
// a file dropped anywhere else shouldn't make the browser navigate away
["dragover", "drop"].forEach((ev) => window.addEventListener(ev, (e) => {
  if (!drop.contains(e.target)) e.preventDefault();
}));

function upload(file) {
  const err = $("upload-error");
  err.hidden = true;
  err.classList.remove("ok");
  if (!VIDEO_EXT.some((x) => file.name.toLowerCase().endsWith(x))) {
    err.textContent = "That isn't a video BetaVision can read. Choose an .mp4, .mov, .m4v or .avi file.";
    err.hidden = false;
    return;
  }
  if (file.size > limits.max_upload_mb * 1024 * 1024) {
    err.textContent = `That video is ${(file.size / 1024 ** 3).toFixed(1)} GB. BetaVision takes up to ` +
      `${limits.max_upload_mb / 1024} GB: trim it to the climb, or export it at 1080p.`;
    err.hidden = false;
    return;
  }
  drop.hidden = true;
  $("still-row").hidden = true;
  $("upload-progress").hidden = false;
  setBar("upload", 0, "Uploading…");

  const form = new FormData();
  form.append("file", file);
  form.append("still", $("still").checked ? "true" : "false");
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/upload");
  xhr.upload.onprogress = (e) => {
    if (!e.lengthComputable) return;
    const f = e.loaded / e.total;
    setBar("upload", f, f < 1 ? "Uploading…" : "Opening the video…");
  };
  xhr.onload = () => {
    let data = {};
    try { data = JSON.parse(xhr.responseText); } catch (_) { /* not JSON */ }
    if (xhr.status !== 200) return uploadFailed(data.detail || "The upload didn't work. Try again.");
    jobId = data.id;
    $("video-name").textContent = file.name;
    $("video-name").title = file.name;
    startPolling("Reading the wall…", 1);
  };
  xhr.onerror = () => uploadFailed("Lost connection to BetaVision. Is it still running?");
  xhr.send(form);
}

function uploadFailed(msg) {
  drop.hidden = false;
  $("still-row").hidden = false;
  $("upload-progress").hidden = true;
  fileInput.value = "";
  $("upload-error").textContent = msg;
  $("upload-error").hidden = false;
}

function setBar(which, f, label) {
  const pct = Math.round(Math.max(0, Math.min(1, f)) * 100);
  $(`${which}-bar`).style.width = pct + "%";
  $(`${which}-bar`).parentElement.setAttribute("aria-valuenow", pct);
  $(`${which}-pct`).textContent = pct + "%";
  if (label !== undefined) $(`${which}-label`).textContent = label;
}

// ------------------------------------------------------------------ status polling (preparing + analysis)
const STAGES = {
  camera: "Following the camera", keyframes: "Choosing frames", queued: "Waiting", model: "Downloading",
  lock: "Locking holds", track: "Tracking", draw: "Drawing", encode: "Encoding",
};

function startPolling(title, step) {
  $("run-title").textContent = title;
  $("run-message").textContent = "";
  $("run-stage").textContent = "Starting";
  setBar("run", 0);
  show("step-run", step);
  clearInterval(pollTimer);
  pollTimer = setInterval(poll, 600);
}

async function poll() {
  let s;
  try { s = await api(`/api/jobs/${jobId}`); } catch (e) { return fail(e.message); }
  $("run-stage").textContent = STAGES[s.stage] || "Working";
  $("run-message").textContent = s.message || "";
  setBar("run", ["keyframes", "encode", "model", "queued"].includes(s.stage) ? (s.stage === "encode" ? 1 : 0) : s.progress);
  $("run-bar").parentElement.classList.toggle("busy", ["keyframes", "encode", "model"].includes(s.stage));
  if (s.state === "error") fail(s.message);
  else if (s.state === "picking") { clearInterval(pollTimer); startPicker(s.info); }
  else if (s.state === "done") { clearInterval(pollTimer); showResults(s.results); }
}

// ------------------------------------------------------------------ 2. hold picker
const canvas = $("canvas"), ctx = canvas.getContext("2d");

function startPicker(info) {
  job = info;
  const first = job.keyframes ? job.keyframes[0] : 0;
  P = { frame: first, frames: job.keyframes ? job.keyframes.slice() : null, tol: 22, min_size: 3,
        auto: [], manual: [], deleted: [], starts: [], end: null, vols_manual: [], vols_deleted: [],
        off_deleted: [], cuts_deleted: [] };
  holds = []; vols = []; offs = []; history = []; poly = []; tag = null; setMode("AUTO");
  $("keyframes").hidden = $("add-frame").hidden = !job.keyframes;
  $("strip").dataset.html = "";
  $("frame").max = Math.max(0, job.frames - 1);
  $("frame").value = first;
  $("tol").value = 22; $("minsize").value = 3;
  $("tol-label").textContent = 22; $("minsize-label").textContent = 3;
  $("lock-row").hidden = !job.camera_moved;
  $("notes-error").hidden = true;
  updateFrameLabel(first);
  show("step-holds");
  loadPicture(first, true);
}

function loadPicture(i, fit) {
  const next = new Image();
  next.onload = () => {
    img = next;
    P.frame = i;
    renderStrip();
    if (fit) fitView();
    draw();
    refreshRoute();
  };
  next.src = `/api/jobs/${job.id}/frame/${i}`;
}

function updateFrameLabel(i) {
  $("frame-label").textContent = `${i} · ${(i / job.fps).toFixed(1)} s`;
}

function goToFrame(i) {
  if (tag === "poly") setTag(null);              // a traced volume's corners all belong to one frame
  $("frame").value = i;
  updateFrameLabel(i);
  loadPicture(i, false);
}

// ---------- keyframes (camera moved): a few frames that between them show the whole wall
const hasMarks = (f) => [P.auto, P.manual, P.vols_manual, P.deleted, P.off_deleted].some((list) => list.some((c) => c.frame === f)) ||
  [P.starts, P.vols_deleted, P.cuts_deleted, P.end ? [P.end] : []].some((list) => list.some((p) => p[2] === f));

function renderStrip() {
  if (!P.frames) return;
  const strip = $("strip");
  const html = P.frames.map((f, k) =>
    `<div class="kf${f === P.frame ? " on" : ""}"><button class="kf-pick" data-f="${f}" title="Frame ${f}">` +
    `<img src="/api/jobs/${job.id}/frame/${f}?w=240" alt=""><span class="mono">${k + 1} · ${(f / job.fps).toFixed(1)} s</span></button>` +
    (P.frames.length > 1 && !hasMarks(f) ? `<button class="kf-x" data-f="${f}" title="Remove this frame">×</button>` : "") +
    `</div>`).join("");
  if (strip.dataset.html !== html) {             // only rebuild when something changed (no thumbnail flicker)
    strip.dataset.html = html;
    strip.innerHTML = html;
    strip.querySelector(".kf.on")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }
  const here = P.frames.includes(P.frame);
  $("add-frame").disabled = here;
  $("keyframes-note").textContent = `${P.frames.length} frame${P.frames.length === 1 ? "" : "s"} cover the wall. ` +
    "Mark each hold once, on any frame. Use the slider to find a better view and add it.";
}

$("strip").addEventListener("click", (e) => {
  const pick = e.target.closest(".kf-pick"), x = e.target.closest(".kf-x");
  if (pick) goToFrame(+pick.dataset.f);
  else if (x) {
    P.frames = P.frames.filter((f) => f !== +x.dataset.f);
    if (+x.dataset.f === P.frame) goToFrame(P.frames[0]); else { renderStrip(); refreshRoute(); }
  }
});

function pinFrame() {                            // marks on a frame make it part of the route's frames
  if (P.frames && !P.frames.includes(P.frame)) {
    P.frames.push(P.frame); P.frames.sort((a, b) => a - b);
    renderStrip();
  }
}

function stepKeyframe(d) {
  if (!P.frames) return;
  const k = P.frames.findIndex((f) => f >= P.frame);
  const at = k < 0 ? P.frames.length : k;
  const exact = P.frames[at] === P.frame;
  const next = d > 0 ? (exact ? at + 1 : at) : at - 1;
  if (next >= 0 && next < P.frames.length) goToFrame(P.frames[next]);
}

// ---------- view: zoom + pan (image px at the canvas's top-left = ox, oy)
function resizeCanvas() {
  const dpr = window.devicePixelRatio || 1;
  const r = canvas.getBoundingClientRect();
  canvas.width = Math.round(r.width * dpr);
  canvas.height = Math.round(r.height * dpr);
}

function fitView() {
  resizeCanvas();
  const r = canvas.getBoundingClientRect();
  view.fit = Math.min(r.width / job.width, r.height / job.height);
  view.s = view.fit;
  clampView();
}

function clampView() {
  const r = canvas.getBoundingClientRect();
  const vw = r.width / view.s, vh = r.height / view.s;
  view.ox = vw >= job.width ? (job.width - vw) / 2 : Math.min(Math.max(view.ox, 0), job.width - vw);
  view.oy = vh >= job.height ? (job.height - vh) / 2 : Math.min(Math.max(view.oy, 0), job.height - vh);
}

function zoomAt(factor, cx, cy) {
  const r = canvas.getBoundingClientRect();
  if (cx === undefined) { cx = r.width / 2; cy = r.height / 2; }
  const ix = view.ox + cx / view.s, iy = view.oy + cy / view.s;
  view.s = Math.min(Math.max(view.s * factor, view.fit), view.fit * 8);
  view.ox = ix - cx / view.s; view.oy = iy - cy / view.s;
  clampView(); draw();
}

function toImage(e) {
  const r = canvas.getBoundingClientRect();
  const x = Math.round(view.ox + (e.clientX - r.left) / view.s);
  const y = Math.round(view.oy + (e.clientY - r.top) / view.s);
  return x >= 0 && y >= 0 && x < job.width && y < job.height ? [x, y] : null;
}

// ---------- drawing
function path(pts, close = true) {
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  if (close) ctx.closePath();
}

function draw() {
  if (!job) return;
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const k = view.s * dpr;
  ctx.setTransform(k, 0, 0, k, -view.ox * k, -view.oy * k);
  ctx.imageSmoothingQuality = "high";
  ctx.lineJoin = "round";
  if (img.complete && img.naturalWidth) ctx.drawImage(img, 0, 0, job.width, job.height);

  for (const v of vols) {                        // volumes: white outline on a dark edge, cut-outs pink
    path(v.contour);
    ctx.lineWidth = 4 / view.s; ctx.strokeStyle = "rgba(30,30,30,0.85)"; ctx.stroke();
    ctx.lineWidth = 2 / view.s; ctx.strokeStyle = COLORS.vol; ctx.stroke();
    for (const e of v.exclude || []) {
      path(e); ctx.lineWidth = 2 / view.s; ctx.strokeStyle = COLORS.cut; ctx.stroke();
    }
  }
  ctx.setLineDash([6 / view.s, 4 / view.s]);    // off-route holds on the wall: thin dashed orange-red
  for (const o of offs) {
    path(o.contour); ctx.lineWidth = 1.5 / view.s; ctx.strokeStyle = COLORS.off; ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const h of holds) {
    const color = h.role ? COLORS[h.role] : COLORS[h.source] || COLORS.auto;
    path(h.contour);
    if (h.role) { ctx.fillStyle = color + "33"; ctx.fill(); }
    ctx.lineWidth = (h.role ? 3 : 2) / view.s;
    ctx.strokeStyle = color;
    ctx.stroke();
  }
  for (const c of P.auto) {                      // where you clicked (AUTO samples)
    if (c.frame !== P.frame) continue;
    const r = 7 / view.s;
    ctx.lineWidth = 2 / view.s;
    ctx.strokeStyle = "#ffffff";
    ctx.beginPath(); ctx.moveTo(c.x - r, c.y); ctx.lineTo(c.x + r, c.y);
    ctx.moveTo(c.x, c.y - r); ctx.lineTo(c.x, c.y + r); ctx.stroke();
  }
  if (poly.length) {                             // volume corners clicked so far
    path(poly, false);
    ctx.lineWidth = 2 / view.s; ctx.strokeStyle = COLORS.vol; ctx.stroke();
    for (const [x, y] of poly) {
      ctx.beginPath(); ctx.arc(x, y, 4 / view.s, 0, 7);
      ctx.fillStyle = COLORS.vol; ctx.fill(); ctx.lineWidth = 1.5 / view.s; ctx.strokeStyle = "#222"; ctx.stroke();
    }
    ctx.beginPath(); ctx.arc(poly[0][0], poly[0][1], 18 / view.s, 0, 7);
    ctx.lineWidth = 1 / view.s; ctx.strokeStyle = COLORS.vol; ctx.stroke();
  }
  // labels in screen pixels so they stay readable at any zoom
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.font = "700 12px Manrope, Segoe UI, system-ui, sans-serif";
  ctx.lineWidth = 3;
  ctx.strokeStyle = "rgba(0,0,0,0.75)";
  const label = (text, x, y, color) => {
    const sx = (x - view.ox) * view.s, sy = (y - view.oy) * view.s;
    ctx.strokeText(text, sx, sy); ctx.fillStyle = color; ctx.fillText(text, sx, sy);
  };
  for (const v of vols) {
    const top = v.contour.reduce((a, b) => (b[1] < a[1] ? b : a));
    label(v.id, top[0] - 10, top[1] - 8, COLORS.vol);
  }
  for (const h of holds) {
    const text = h.id + (h.role === "start" ? " START" : h.role === "end" ? " END" : "");
    label(text, h.center[0] + 8 / view.s, h.center[1] + 4 / view.s, h.role ? COLORS[h.role] : "#ffffff");
  }
}

// ---------- geometry for clicks (same rules as climb_holds.py)
function insidePoly(p, [x, y]) {
  let c = false;
  for (let i = 0, j = p.length - 1; i < p.length; j = i++) {
    const [xi, yi] = p[i], [xj, yj] = p[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) c = !c;
  }
  return c;
}
const inside = (h, pt) => insidePoly(h.contour, pt);

function edgeDistance(h, [x, y]) {
  let best = Infinity;
  const p = h.contour;
  for (let i = 0, j = p.length - 1; i < p.length; j = i++) {
    const [ax, ay] = p[j], [bx, by] = p[i];
    const dx = bx - ax, dy = by - ay, L = dx * dx + dy * dy || 1;
    const t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / L));
    best = Math.min(best, Math.hypot(x - ax - t * dx, y - ay - t * dy));
  }
  return inside(h, [x, y]) ? 0 : best;
}

let msgTimer = null;
function flash(msg) {
  const el = $("canvas-msg");
  el.textContent = msg; el.hidden = false;
  clearTimeout(msgTimer);
  msgTimer = setTimeout(() => (el.hidden = true), 2800);
}

const frameMin = () => Math.min(job.width, job.height);

function tagHold(pt) {
  let hit = holds.find((h) => inside(h, pt));
  if (!hit && holds.length) {                    // forgiving: nearest hold if the click was close
    const near = holds.reduce((a, b) => (edgeDistance(a, pt) <= edgeDistance(b, pt) ? a : b));
    if (edgeDistance(near, pt) <= 0.04 * frameMin()) hit = near;
  }
  if (!hit) { flash("No hold there. Click inside an outline."); return; }
  const p = [...(inside(hit, hit.center) ? hit.center : pt), P.frame];
  if (tag === "start") {
    history.push(["starts", P.starts.slice()]);
    const same = hit.start_idx || [];              // start clicks on this hold, from any frame
    if (same.length) P.starts = P.starts.filter((_, k) => !same.includes(k));   // click again to untag
    else { P.starts.push(p); if (P.starts.length > 2) P.starts.shift(); }
  } else {
    history.push(["end", P.end]);
    P.end = p;
  }
  setTag(null);
}

function finishPoly() {
  if (poly.length >= 3) {
    P.vols_manual.push({ kind: "poly", points: poly.slice(), frame: P.frame });
    history.push("vol_manual");
  }
  poly = [];
  setTag(null);
  refreshRoute();
}

function onClick(pt, right) {
  if (!right && !tag && mode === "AUTO" && holds.some((h) => inside(h, pt))) {
    flash("That hold is already selected, so nothing was added.");   // a new sample would only widen the match
    return;
  }
  pinFrame();
  if (!right && tag === "poly") {
    if (poly.length >= 3 && Math.hypot(pt[0] - poly[0][0], pt[1] - poly[0][1]) < 18 / view.s) return finishPoly();
    poly.push(pt); updateStatus(); draw(); return;
  }
  if (!right && tag === "volume") {
    P.vols_manual.push({ kind: "click", x: pt[0], y: pt[1], frame: P.frame });
    history.push("vol_manual");
    setTag(null);
  } else if (!right && tag) tagHold(pt);
  else if (!right && mode === "AUTO") { P.auto.push({ x: pt[0], y: pt[1], frame: P.frame }); history.push("sample"); }
  else if (!right) { P.manual.push({ x: pt[0], y: pt[1], frame: P.frame }); history.push("manual"); }
  else {                                         // right click: delete a hold, else a volume
    const m = holds.find((h) => h.manual_index != null && inside(h, pt));
    const mv = vols.find((v) => v.manual_index != null && inside(v, pt));
    const off = offs.find((o) => inside(o, pt));
    const cut = vols.some((v) => (v.exclude || []).some((e) => insidePoly(e, pt)));
    if (m) {
      history.push(["unmanual", P.manual[m.manual_index], m.manual_index]);
      P.manual.splice(m.manual_index, 1);
    } else if (holds.some((h) => inside(h, pt))) {
      // remember the hold's OUTLINE (on this frame), so it stays deleted whatever the tolerance
      // or colour samples do later, and never takes a different hold with it
      const hit = holds.filter((h) => inside(h, pt)).reduce((a, b) => ((a.area || 0) <= (b.area || 0) ? a : b));
      P.deleted.push({ x: pt[0], y: pt[1], frame: P.frame, contour: hit.contour }); history.push("deleted");
    } else if (off) {                            // an off-route outline that isn't really a hold
      P.off_deleted.push({ x: pt[0], y: pt[1], frame: P.frame, contour: off.contour }); history.push("off_deleted");
    } else if (cut) {                            // a cut-out on a volume that isn't really a hold
      P.cuts_deleted.push([...pt, P.frame]); history.push("cut_deleted");
    } else if (mv) {
      history.push(["unvol", P.vols_manual[mv.manual_index], mv.manual_index]);
      P.vols_manual.splice(mv.manual_index, 1);
    } else if (vols.some((v) => inside(v, pt))) {
      P.vols_deleted.push([...pt, P.frame]); history.push("vol_deleted");
    } else { flash("Nothing to delete there."); return; }
  }
  refreshRoute();
}

function undo() {
  const last = history.pop();
  if (!last) return;
  if (last === "sample") P.auto.pop();
  else if (last === "manual") P.manual.pop();
  else if (last === "deleted") P.deleted.pop();
  else if (last === "vol_manual") P.vols_manual.pop();
  else if (last === "vol_deleted") P.vols_deleted.pop();
  else if (last === "off_deleted") P.off_deleted.pop();
  else if (last === "cut_deleted") P.cuts_deleted.pop();
  else if (last[0] === "starts") P.starts = last[1];
  else if (last[0] === "end") P.end = last[1];
  else if (last[0] === "unmanual") P.manual.splice(last[2], 0, last[1]);
  else if (last[0] === "unvol") P.vols_manual.splice(last[2], 0, last[1]);
  renderStrip();
  refreshRoute();
}

function clearAll() {
  Object.assign(P, { auto: [], manual: [], deleted: [], starts: [], end: null, vols_manual: [], vols_deleted: [],
                     off_deleted: [], cuts_deleted: [] });
  history = []; poly = []; setTag(null);
  renderStrip();
  refreshRoute();
}

// Ask the server for outlines. One request at a time: while one is out, further changes only
// mark the state dirty, and when it comes back the LATEST state is sent (changes in between are
// merged, so dragging the tolerance slider never queues up work on the server).
let refreshTimer = null, inFlight = false, dirty = false;
function setPending(on) { $("canvas-busy").hidden = !on; }

function refreshRoute() {
  updateStatus();
  draw();
  if (!job || !P) return;
  dirty = true;
  setPending(true);
  clearTimeout(refreshTimer);
  refreshTimer = setTimeout(sendRoute, 60);
}

async function sendRoute() {
  if (inFlight) return;                          // the running request's finish sends the latest state
  if (!dirty || !job || !P) { dirty = false; setPending(false); return; }
  inFlight = true; dirty = false;
  const jid = job.id, sent = P;
  try {
    const data = await api(`/api/jobs/${jid}/holds`, sent);
    if (!job || job.id !== jid || P !== sent) return;   // started over or another video meanwhile
    const current = !dirty;                      // nothing changed while this was out
    if (current && data.failed_volumes.length) { // a V click that found no volume: drop it again
      data.failed_volumes.slice().reverse().forEach((k) => {
        P.vols_manual.splice(k, 1);
        const at = history.lastIndexOf("vol_manual");
        if (at >= 0) history.splice(at, 1);
      });
      flash("Couldn't find a volume there. Try its middle, or trace its corners (P).");
      refreshRoute();
    } else if (current && data.rejected_auto && data.rejected_auto.length) {   // an AUTO click that wasn't on a hold
      data.rejected_auto.slice().reverse().forEach(({ index }) => {
        P.auto.splice(index, 1);
        const at = history.lastIndexOf("sample");
        if (at >= 0) history.splice(at, 1);
      });
      flash(data.rejected_auto[data.rejected_auto.length - 1].message);
      renderStrip();
      refreshRoute();
    } else {
      if (!data.failed_volumes.length && !(data.rejected_auto || []).length) {
        holds = data.holds; vols = data.volumes; offs = data.off_route || []; skippedVols = data.skipped_volumes;
        updateStatus(); draw();
        if (P.frames) renderStrip();             // a frame's × hides once it has marks
      }                                          // (else: the newer state that's queued sorts it out)
    }
  } catch (e) {
    if (job && job.id === jid) flash(e.message);
  } finally {
    inFlight = false;
    if (dirty) { clearTimeout(refreshTimer); refreshTimer = setTimeout(sendRoute, 0); }
    else setPending(false);
  }
}

function setMode(m) {
  mode = m;
  document.querySelectorAll(".seg button").forEach((b) => {
    b.classList.toggle("on", b.dataset.mode === m);
    b.setAttribute("aria-checked", b.dataset.mode === m ? "true" : "false");
  });
  setTag(null);
}

function setTag(t) {
  if (tag === "poly" && t !== "poly") poly = [];
  tag = t;
  for (const [id, name] of [["tag-start", "start"], ["tag-end", "end"], ["tag-volume", "volume"], ["tag-poly", "poly"]]) {
    $(id).classList.toggle("on", t === name);
    $(id).setAttribute("aria-pressed", t === name ? "true" : "false");
  }
  updateStatus();
  draw();
}

function updateStatus() {
  if (!P) return;
  const nStart = holds.filter((h) => h.role === "start").length;
  const hasEnd = holds.some((h) => h.role === "end");
  const nCut = vols.reduce((n, v) => n + (v.exclude || []).length, 0);
  $("mode-status").textContent =
    tag === "start" ? "Now: click a start hold" :
    tag === "end" ? "Now: click the end hold" :
    tag === "volume" ? "Now: click a volume to add it" :
    tag === "poly" ? `Now: click the volume's corners (${poly.length} so far)` :
    mode === "AUTO" ? "Now: click a hold to find all of its colour" : "Now: click a hold to add just that one";
  $("n-holds").textContent = `${holds.length} hold${holds.length === 1 ? "" : "s"}`;
  $("n-start").textContent = `Start ${nStart}/2`;
  $("n-end").textContent = `End ${hasEnd ? "✓" : "—"}`;
  $("n-vols").textContent = `${vols.length} volume${vols.length === 1 ? "" : "s"}` +
    (skippedVols ? ` (${skippedVols} painted, skipped)` : "");
  $("n-cuts").textContent = nCut || offs.length
    ? `Off-route: ${offs.length} on the wall` + (nCut ? `, ${nCut} cut out of volumes` : "") : "";
  $("analyze").disabled = holds.length === 0 || starting;
  $("skip").disabled = starting;
  $("undo").disabled = history.length === 0;
}

// ---------- canvas mouse: click = mark, drag = pan, wheel = zoom
let drag = null;
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  drag = { x: e.clientX, y: e.clientY, ox: view.ox, oy: view.oy, moved: false, button: e.button };
});
canvas.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (!drag.moved && Math.hypot(dx, dy) < 5) return;
  drag.moved = true;
  canvas.classList.add("dragging");
  view.ox = drag.ox - dx / view.s; view.oy = drag.oy - dy / view.s;
  clampView(); draw();
});
canvas.addEventListener("pointerup", (e) => {
  canvas.classList.remove("dragging");
  if (drag && !drag.moved) {
    const pt = toImage(e);
    if (pt) onClick(pt, drag.button === 2);
  }
  drag = null;
});
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const r = canvas.getBoundingClientRect();
  zoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - r.left, e.clientY - r.top);
}, { passive: false });
window.addEventListener("resize", () => { if (!$("step-holds").hidden) { fitView(); draw(); } });

// ---------- controls
document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
for (const [id, name] of [["tag-start", "start"], ["tag-end", "end"], ["tag-volume", "volume"], ["tag-poly", "poly"]]) {
  $(id).addEventListener("click", () => setTag(tag === name ? null : name));
}
$("undo").addEventListener("click", undo);
$("clear").addEventListener("click", clearAll);
$("zoom-in").addEventListener("click", () => zoomAt(1.25));
$("zoom-out").addEventListener("click", () => zoomAt(1 / 1.25));
$("zoom-fit").addEventListener("click", () => { fitView(); draw(); });

let frameTimer = null;
$("frame").addEventListener("input", (e) => {
  const i = +e.target.value;
  updateFrameLabel(i);
  clearTimeout(frameTimer);
  frameTimer = setTimeout(() => goToFrame(i), 120);
});
$("add-frame").addEventListener("click", pinFrame);
$("tol").addEventListener("input", (e) => { P.tol = +e.target.value; $("tol-label").textContent = P.tol; refreshRoute(); });
$("minsize").addEventListener("input", (e) => { P.min_size = +e.target.value; $("minsize-label").textContent = P.min_size; refreshRoute(); });

document.addEventListener("keydown", (e) => {
  if ($("step-holds").hidden || e.ctrlKey || e.metaKey || e.altKey) return;
  if (["SELECT", "TEXTAREA", "INPUT"].includes(e.target.tagName) && e.target.type !== "range") return;
  const k = e.key.toLowerCase();
  if (k === "m") setMode(mode === "AUTO" ? "MANUAL" : "AUTO");
  else if (k === "s") setTag("start");
  else if (k === "e") setTag("end");
  else if (k === "v") setTag("volume");
  else if (k === "p") setTag("poly");
  else if (k === "z") undo();
  else if (k === "r") clearAll();
  else if (k === "escape") setTag(null);
  else if (k === "+" || k === "=") zoomAt(1.25);
  else if (k === "-" || k === "_") zoomAt(1 / 1.25);
  else if (k === "0") { fitView(); draw(); }
  else if (k === "[" || k === "]") stepKeyframe(k === "]" ? 1 : -1);
  else if (k === "enter" && tag === "poly") finishPoly();
  else if (k === "enter" && holds.length) analyze(true);
  else return;
  e.preventDefault();
});

$("analyze").addEventListener("click", () => analyze(true));
$("skip").addEventListener("click", () => analyze(false));

// ------------------------------------------------------------------ 3. run
let starting = false;                            // a start request is out: Enter / clicks are ignored meanwhile
async function analyze(withHolds) {
  if (starting || !job) return;
  starting = true;
  $("analyze").setAttribute("aria-busy", "true");
  updateStatus();
  $("notes-error").hidden = true;
  try {
    await api(`/api/jobs/${job.id}/start`, {
      picker: withHolds ? P : null, model: $("model").value, notes: $("notes").value, lock: $("lock").checked,
      off_route: $("offroute").checked, record: $("record").checked, route_name: $("route-name").value.trim(),
    });
  } catch (e) {
    if (e.message.startsWith("Sticky notes")) { $("notes-error").textContent = e.message; $("notes-error").hidden = false; $("notes").focus(); }
    else flash(e.message);
    return;
  } finally {
    starting = false;
    $("analyze").removeAttribute("aria-busy");
    updateStatus();
  }
  startPolling("Reading the beta…", 3);
}

// ------------------------------------------------------------------ 4. results
function fmt(t) { return `${t.toFixed(1)} s`; }

function stat(value, label, cls) {
  return `<div class="stat ${cls || ""}"><div class="v">${value}</div><div class="k">${label}</div></div>`;
}

function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

// a clickable row that also works from the keyboard (Enter / Space)
function onActivate(el, fn) {
  el.addEventListener("click", fn);
  el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fn(); } });
}

function showResults(r) {
  const player = $("player");
  player.hidden = false;
  $("player-note").hidden = true;
  player.onerror = () => { player.hidden = true; $("player-note").hidden = false; };
  player.src = r.video_url;
  $("download").href = r.download_url;
  $("csv").href = r.csv_url;
  const name = job ? job.name : "";
  $("result-sub").textContent = `${name} · ${fmt(r.duration_s)} · ${r.frames} frames at ${r.fps} fps`;

  let top;
  if (r.topped_s != null) top = stat(fmt(r.topped_s), "Topped out. Nice send!", "topped");
  else if (r.has_end) top = stat("Not yet", "Both hands never matched the end hold");
  else top = stat("—", r.holds_total ? "No end hold tagged" : "Body tracking only");
  $("stats").innerHTML =
    stat(`${r.detected_pct}%`, `Climber tracked (${r.detected}/${r.frames} frames)`) + top +
    stat(r.holds_total ? `${r.holds_used}/${r.holds_total}` : "—",
         "Route holds used" + (r.volumes ? ` · ${r.volumes} volume${r.volumes === 1 ? "" : "s"}` : ""));

  const seek = (t) => { player.currentTime = t; player.play(); };
  const moves = $("moves");
  moves.innerHTML = r.moves.length ? r.moves.map((m, i) =>
    `<li data-i="${i}" tabindex="0" role="button"><span class="n">${i + 1}</span>` +
    `<span class="what"><span>${esc(m.limb)} on ${m.volume ? "volume" : "hold"} ${esc(m.hold)}${m.role ? `<span class="role">${esc(m.role)}</span>` : ""}</span>` +
    `<span class="t">[${fmt(m.t)}]</span></span><span class="d">${fmt(m.dur)}</span></li>`).join("")
    : `<li class="empty">${r.holds_total ? "No hand or foot stayed on a marked hold long enough to count." : "No holds were marked, so there's no hold sequence."}</li>`;
  $("moves-count").textContent = r.moves.length ? `${r.moves.length} move${r.moves.length === 1 ? "" : "s"}` : "";
  moves.querySelectorAll("li[data-i]").forEach((li) => onActivate(li, () => seek(r.moves[+li.dataset.i].t)));

  const offr = r.off_route || [];
  $("offroute-block").hidden = !r.off_route_enabled;
  $("offroute-count").textContent = offr.length ? `${offr.length} flagged` : "";
  $("offroute-list").innerHTML = offr.length ? offr.map((o, i) =>
    `<li data-i="${i}"><span class="n">!</span>` +
    `<span class="what"><span>${esc(o.limb)} on off-route hold ${esc(o.hold)}${o.on_volume ? ` (on volume ${esc(o.on_volume)})` : ""}</span>` +
    `<span class="t">[${fmt(o.t)}]</span></span><span class="d">${fmt(o.dur)}</span></li>`).join("")
    : `<li class="empty">${r.off_route_holds ? "None flagged." : "No off-route holds were found, so there was nothing to flag."}</li>`;
  $("offroute-list").querySelectorAll("li[data-i]").forEach((li) => li.addEventListener("click", () => seek(offr[+li.dataset.i].t)));

  const lb = r.library, note = $("library-note");
  note.hidden = !lb;
  if (lb) {
    note.textContent = lb.saved
      ? `Saved to your library${lb.route ? ` as “${lb.route}”` : " (no route name)"}${lb.climbs ? ` · ${lb.climbs} climb${lb.climbs === 1 ? "" : "s"} of this route` : ""}.`
      : lb.message;
    if (lb.saved) libraryInfo().then((l) => l && routeNames(l));     // the name just used is now a suggestion
  }

  $("notes-block").hidden = !r.notes.length;
  $("notes-list").innerHTML = r.notes.map((n, i) =>
    `<li data-i="${i}" tabindex="0" role="button"><span class="n">${i + 1}</span><span class="what"><span>${esc(n.text)}</span>` +
    `<span class="t">[${fmt(n.start)}] · ${esc(n.to)}</span></span></li>`).join("");
  $("notes-list").querySelectorAll("li").forEach((li) => onActivate(li, () => seek(r.notes[+li.dataset.i].start)));

  $("angles").innerHTML = r.angles.length
    ? "<tr><th>Joint</th><th>Most bent</th><th>Typical</th><th>Straightest</th></tr>" +
      r.angles.map((a) => `<tr><td>${a.joint}</td><td>${a.min}°</td><td>${a.median}°</td><td>${a.max}°</td></tr>`).join("")
    : "<tr><td>The climber wasn't tracked in any frame.</td></tr>";
  resetCompare();
  show("step-results");
}

// ------------------------------------------------------------------ 5. compare with a second climb
let compareTimer = null;

function resetCompare() {
  clearInterval(compareTimer);
  $("compare-file").value = "";
  $("compare-pick").hidden = false;
  $("compare-progress").hidden = true;
  $("compare-error").hidden = true;
  $("compare-results").hidden = true;
  $("compare-meta").textContent = "";
  $("compare-player").removeAttribute("src");
}

function compareProgress(label, frac, busy) {
  $("compare-progress").hidden = false;
  $("compare-stage").textContent = label;
  $("compare-pct").textContent = busy ? "" : `${Math.round(100 * frac)}%`;
  $("compare-bar").style.width = `${Math.round(100 * frac)}%`;
  $("compare-bar").parentElement.classList.toggle("busy", !!busy);
}

function compareFailed(msg) {
  clearInterval(compareTimer);
  $("compare-progress").hidden = true;
  $("compare-pick").hidden = false;
  $("compare-error").textContent = msg;
  $("compare-error").hidden = false;
}

$("compare-file").addEventListener("change", () => {
  const f = $("compare-file").files[0];
  if (!f || !jobId) return;
  $("compare-error").hidden = true;
  $("compare-results").hidden = true;
  $("compare-pick").hidden = true;
  const fd = new FormData();
  fd.append("file", f);
  fd.append("fell", $("compare-fell").value);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", `/api/jobs/${jobId}/compare`);
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) compareProgress("Uploading…", e.loaded / e.total); };
  xhr.onload = () => {
    let body = {};
    try { body = JSON.parse(xhr.responseText); } catch (e) { /* not JSON */ }
    if (xhr.status !== 200) return compareFailed(body.detail || `Upload failed (${xhr.status}).`);
    pollCompare();
  };
  xhr.onerror = () => compareFailed("Upload failed. Is BetaVision still running?");
  compareProgress("Uploading…", 0);
  xhr.send(fd);
  $("compare-file").value = "";
});

function pollCompare() {
  clearInterval(compareTimer);
  const id = jobId;
  compareTimer = setInterval(async () => {
    if (id !== jobId) return clearInterval(compareTimer);
    let s;
    try { s = await (await fetch(`/api/jobs/${id}`)).json(); } catch (e) { return; }
    const c = s.compare;
    if (!c) return;
    if (c.state === "error") return compareFailed(c.message);
    if (c.state === "done") {
      clearInterval(compareTimer);
      $("compare-progress").hidden = true;
      $("compare-pick").hidden = false;
      return showCompare(c.results);
    }
    compareProgress(c.message || "Working…", c.progress || 0, c.state === "queued" || c.stage === "encode");
  }, 1000);
}

function cap(s) { return s ? s[0].toUpperCase() + s.slice(1) : s; }

function showCompare(r) {
  const player = $("compare-player");
  player.src = r.video_url;
  $("compare-check").href = r.check_url;
  $("compare-meta").textContent = `${r.a.video} vs ${r.b.video}`;
  const N = r.names || { a: "A", b: "B" };
  const tag = (k) => cap(N[k].replace(/^the /, ""));            // "Send" / "Fall attempt" / "A"
  const km = r.key_move, fp = r.fall_point;
  let key = km
    ? `<div class="key-item" data-t="${km.video_t}"><div class="k">Most different move</div>` +
      `<div class="v">${esc(cap(km.move))}</div><ul>${km.reasons.map((t) => `<li>${esc(cap(t))}</li>`).join("")}</ul>` +
      `<span class="t">A ${fmt(km.a_t)} · B ${fmt(km.b_t)} · click to watch it</span></div>`
    : `<div class="key-item"><div class="k">Most different move</div><p>None stands out: the two climbs are close all the way.</p></div>`;
  if (fp) {
    key += `<div class="key-item" data-t="${fp.video_t}"><div class="k">Where ${esc(N[r.fell])} came off</div>` +
      `<div class="v">${esc(cap(fp.move || "the start"))}</div><ul>` +
      fp.reasons.map((t) => `<li>${esc(cap(t))}</li>`).join("") +
      `<li>The ${fmt(fp.a_t - fp.lead_in_from_a_t)} before: ${esc(fp.lead_in)}</li></ul>` +
      `<span class="t">A ${fmt(fp.a_t)} · B ${fmt(fp.b_t)} · click to watch the lead-in</span></div>`;
  }
  key += `<p class="hint small">These are differences, not causes${r.fell ? ": a fall can come from things the video can't show (pump, a slip, a spinning hold)" : ""}. Check them against the video.</p>`;
  $("compare-key").innerHTML = key;
  $("compare-key").querySelectorAll(".key-item[data-t]").forEach((el) =>
    el.addEventListener("click", () => { player.currentTime = +el.dataset.t; player.play(); }));
  $("compare-moves-meta").textContent = `${tag("a")}'s moves, ${N.b} over the same stretch`;
  $("compare-stats").innerHTML =
    stat(fmt(r.a.climb_s), `${tag("a")} on the route (${esc(r.a.video)})`) +
    stat(fmt(r.b.climb_s), `${tag("b")} on the route (${esc(r.b.video)})`) +
    stat(`${r.registration.inliers}`, `Wall features matched over ${r.registration.frame_pairs_agreeing} frame pairs`);
  $("compare-seqs").innerHTML = r.sequences.map((q) => q.same
    ? `<li class="same"><span>${esc(q.limb)}: same holds (${q.a.length})</span></li>`
    : `<li><span><b>${esc(q.limb)}</b>: ${q.differences.map(esc).join("; ")}</span></li>`).join("");
  $("compare-posture").innerHTML = r.posture.length ? r.posture.map((p, i) =>
    `<li data-t="${p.video_t}"><span class="what"><span>${esc(cap(p.summary))}</span>` +
    `<span class="t">A ${fmt(p.a_from)}–${fmt(p.a_to)} · B ${fmt(p.b_from)}–${fmt(p.b_to)} · ${p.mean_angle_diff_deg}° apart on average</span></span></li>`).join("")
    : `<li class="empty">Nowhere more than 25° apart on average.</li>`;
  $("compare-posture").querySelectorAll("li[data-t]").forEach((li) =>
    li.addEventListener("click", () => { player.currentTime = +li.dataset.t; player.play(); }));
  $("compare-moves").innerHTML = `<tr><th>Move</th><th>${esc(tag("a"))}</th><th>${esc(tag("b"))}</th><th>Difference</th></tr>` +
    r.moves.map((m) => `<tr><td>${esc(m.move)}</td><td>${m.a_s.toFixed(1)} s</td>` + (m.b_s === null
      ? `<td class="off">not reached</td><td></td>`
      : `<td>${m.b_s.toFixed(1)} s</td>` + (m.fall
        ? `<td class="slow">came off here</td>`
        : `<td class="${m.slow ? "slow" : ""}">${m.diff_s >= 0 ? "+" : ""}${m.diff_s.toFixed(1)} s</td>`)) +
      `</tr>`).join("");
  $("compare-results").hidden = false;
}

// ------------------------------------------------------------------ start over
function restart() {
  clearInterval(pollTimer);
  if (jobId) fetch(`/api/jobs/${jobId}`, { method: "DELETE", keepalive: true }).catch(() => {});   // let the server free it
  clearTimeout(refreshTimer); dirty = false; setPending(false);
  $("player").removeAttribute("src");
  $("player").load();
  resetCompare();
  job = null; P = null; holds = []; vols = []; offs = []; jobId = null;
  fileInput.value = "";
  drop.hidden = false;
  $("still-row").hidden = false;
  $("upload-progress").hidden = true;
  $("upload-error").hidden = true;
  $("upload-error").classList.remove("ok");
  $("delete-note").hidden = true;
  show("step-upload");
}
["restart-1", "restart-2", "restart-3"].forEach((id) => $(id).addEventListener("click", restart));

// ------------------------------------------------------------------ the library options (saving is opt-out)
async function libraryInfo() {
  try {
    const r = await fetch("/api/library");
    return r.ok ? await r.json() : null;
  } catch (_) { return null; }                    // the page works without it
}
function routeNames(lib) {
  $("route-names").innerHTML = lib.routes.map((x) => `<option value="${esc(x.name)}"></option>`).join("");
}
(async function libraryOptions() {
  const lib = await libraryInfo();
  if (!lib) return;
  $("record").checked = lib.enabled;
  $("record-where").textContent = `(a small file, no video, kept in ${lib.path})`;
  routeNames(lib);
})();

// delete this video and its results from the computer now (instead of the next time BetaVision starts)
$("delete").addEventListener("click", async () => {
  if (!jobId || !confirm("Delete this video and its analysis from this computer? Download anything you want to keep first.")) return;
  try {
    await fetch(`/api/jobs/${jobId}`, { method: "DELETE" }).then((r) => { if (!r.ok && r.status !== 404) throw new Error(); });
    restart();
    $("upload-error").textContent = "Deleted. Nothing from that climb is left on this computer.";
    $("upload-error").classList.add("ok");
    $("upload-error").hidden = false;
  } catch (_) { flashResult("Couldn't delete it. Is BetaVision still running?"); }
});

function flashResult(msg) { $("delete-note").textContent = msg; $("delete-note").hidden = false; }

// installable app: works like any installed app, and says how to start BetaVision when it isn't running
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
