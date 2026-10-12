"use strict";

// Keypoint layout of the drawing (COCO-WholeBody, 133 points).
const BODY_EDGES = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12]];
const HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], [10, 11], [11, 12],
                    [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20], [5, 9], [9, 13], [13, 17]];
const FACE_LINES = [[23, 39, false], [40, 44, false], [45, 49, false], [50, 53, false], [54, 58, false],
                    [59, 64, true], [65, 70, true], [71, 82, true], [83, 90, true]];
const LEFT_HAND = 91, RIGHT_HAND = 112, SEEN = 30, HAND_SEEN = 35;
const COLORS = { body: "#cbd5e1", face: "#94a3b8", left: "#f59e0b", right: "#22d3ee" };
const SEP = " - ";

const state = { overview: null, clips: [], model: null, clip: null, players: {}, run: 0, uploading: false, testing: 0 };
const $ = (id) => document.getElementById(id);

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
// A line of text in which some parts are bold: pieces are strings, and [string] means bold.
function rich(parent, pieces, cls) {
  const line = el("div", cls || "");
  for (const piece of pieces) line.appendChild(Array.isArray(piece) ? el("b", "", piece[0]) : document.createTextNode(piece));
  parent.appendChild(line);
  return line;
}
const pct = (x, digits = 1) => (x === null || x === undefined ? "n/a" : (100 * x).toFixed(digits) + "%");
const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
function shortName(name, limit = 30) {
  const plain = name.replace(/\s*\(.*?\)\s*/g, " ").trim();
  return plain.length > limit ? plain.slice(0, limit - 3).trim() + "..." : plain;
}
const className = (position) => state.overview.classes[position].name;
const signerLabel = (id) => (state.overview.signers.find((s) => s.id === id) || { label: "another signer" }).label;
const runs = (n) => (n === 1 ? "1 training run" : "mean of " + n + " training runs");

async function api(path, body, raw) {
  const options = body === undefined ? {} : { method: "POST", body: raw ? body : JSON.stringify(body),
                                              headers: { "Content-Type": raw ? "application/octet-stream" : "application/json" } };
  const response = await fetch(path, options);
  const answer = await response.json().catch(() => ({ error: "the server sent no readable answer" }));
  if (!response.ok) throw new Error(answer.error || response.statusText);
  return answer;
}

// ---- models ------------------------------------------------------------------------------
const servedModels = () => state.overview.models.filter((m) => m.folds.length > 0);
const repeatsExactly = (m) => Boolean(m.copies && m.copies.exact && m.copies.of_stored_run);

function renderFacts() {
  const d = state.overview.dataset;
  const facts = $("facts");
  const chip = (pieces, cls) => facts.appendChild(rich(document.createDocumentFragment(), pieces, "chip" + (cls ? " " + cls : "")));
  chip([[String(d.classes)], " signs"]);
  chip([[String(d.clips)], " clips"]);
  chip([[String(d.signers)], " signers"]);
  chip(["guessing: ", [pct(d.chance)]]);
  if (d.classes_annotated > d.classes) chip(["preliminary: " + d.classes + " of " + d.classes_annotated + " signs"], "note");
}

function renderModels() {
  const box = $("models");
  box.textContent = "";
  const titles = el("div", "row titles");
  ["Model", "Accuracy on unseen signers", "By held-out signer", "Other measurements"].forEach((t) => titles.appendChild(el("div", "", t)));
  box.appendChild(titles);
  const o = state.overview, chance = o.dataset.chance, marked = [];
  for (const m of o.models) {
    const usable = m.folds.length > 0;
    const failed = m.stored && !m.stored.trained;
    const row = el("div", "row model" + (usable ? "" : " off") + (state.model === m.name ? " on" : ""));
    row.dataset.name = m.name;

    const first = el("div");
    const name = el("div", "name", m.label);
    name.appendChild(el("span", "tag " + (failed ? "failed" : m.role), failed ? "did not train" : m.role));
    first.appendChild(name);
    first.appendChild(el("div", "desc", m.description));
    if (m.input) first.appendChild(el("div", "input", "Input: " + m.input));
    row.appendChild(first);

    // One source per row: the stored training runs when there are any, otherwise the saved copies.
    const fromStored = Boolean(m.stored);
    const main = fromStored ? m.stored.accuracy : (m.copies ? m.copies.accuracy : null);
    const second = el("div");
    const big = el("div", "big", pct(main));
    big.appendChild(el("small", "", fromStored ? runs(m.stored.seeds) : "saved copies only (" + m.folds.length + " of " + o.signers.length + ")"));
    second.appendChild(big);
    const bar = el("div", "bar" + (m.role === "baseline" ? " baseline" : ""));
    const fill = el("i");
    fill.style.width = (100 * (main || 0)).toFixed(1) + "%";
    bar.appendChild(fill);
    const mark = el("span", "chance");
    mark.style.left = (100 * chance).toFixed(1) + "%";
    mark.title = "guessing";
    bar.appendChild(mark);
    second.appendChild(bar);
    row.appendChild(second);

    const third = el("div", "signers");
    for (const s of o.signers) {
      const source = fromStored ? m.stored.per_signer[s.id] : (m.saved[s.id] ? m.saved[s.id].accuracy : null);
      const value = source === undefined ? null : source;
      const one = el("div", "signer" + (value !== null && value < 0.85 ? " low" : ""));
      const col = el("div", "col");
      const inner = el("i");
      inner.style.height = (100 * (value || 0)).toFixed(0) + "%";
      col.appendChild(inner);
      one.appendChild(col);
      one.appendChild(el("b", "", value === null ? "-" : (100 * value).toFixed(0)));
      one.appendChild(document.createTextNode(s.label.replace("Signer ", "S")));
      third.appendChild(one);
    }
    row.appendChild(third);

    const fourth = el("div", "other");
    if (m.copies && m.complete) {
      const star = fromStored && !repeatsExactly(m);
      rich(fourth, ["copies you can test below: ", [pct(m.copies.accuracy)], star ? " *" : ""]);
      if (star) marked.push(m.label + " " + pct(m.copies.accuracy) + " against " + pct(m.copies.stored_same_seed) + " for the stored run with that seed");
    } else if (m.copies) {
      rich(fourth, ["copies saved so far: ", [m.copies.saved + " of " + o.signers.length]]);
    } else {
      rich(fourth, ["no saved copy: nothing to test below"]);
    }
    if (m.stored) {
      rich(fourth, ["top 3: ", [pct(m.stored.top3)]]);
      if (m.stored.random_split !== null && m.stored.random_split !== undefined) {
        const line = rich(fourth, ["random split: ", [pct(m.stored.random_split)], " "]);
        line.appendChild(el("span", "gap", "(" + (100 * (m.stored.random_split - m.stored.accuracy)).toFixed(1) + " points higher)"));
      }
    }
    row.appendChild(fourth);

    if (usable) row.addEventListener("click", () => selectModel(m.name));
    box.appendChild(row);
  }
  $("models-note").textContent =
    "The red mark on each bar is guessing. The large number is the mean over the " + o.signers.length + " held-out signers and over the stored "
    + "training runs (the same procedure repeated with other random seeds). The copies you can test below are one training run each (seed "
    + o.dataset.seed + "), trained again to save their weights; unless marked, a copy gives exactly the answers of the stored run with that seed. "
    + "\"Random split\" mixes the same signers into training and test, which is how earlier work on this language was scored; the difference is "
    + "what that overstates."
    + (marked.length ? " * These copies did not repeat their stored run exactly: " + marked.join("; ") + "." : "");
}

function selectModel(name) {
  state.model = name;
  document.querySelectorAll(".row.model").forEach((r) => r.classList.toggle("on", r.dataset.name === name));
  document.querySelectorAll("#predictions .card").forEach((c) => c.classList.toggle("on", c.dataset.name === name));
  $("full-model").value = name;
}

// ---- drawing -----------------------------------------------------------------------------
function fitBox(sk) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let f = 0; f < sk.frames; f++) {
    const pts = sk.points[f], sc = sk.scores[f];
    for (let i = 0; i < 133; i++) {
      if (i >= 11 && i <= 22) continue;                       // legs and feet: the signers are seated
      if (sc[i] < SEEN) continue;
      const x = pts[i][0] * sk.aspect, y = pts[i][1];
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
  }
  if (!isFinite(x0)) return { x0: 0, y0: 0, x1: 1000 * sk.aspect, y1: 1000 };
  const pad = 0.08 * Math.max(x1 - x0, y1 - y0);
  return { x0: x0 - pad, y0: y0 - pad, x1: x1 + pad, y1: y1 + pad };
}

function clearCanvas(canvas) {
  const g = canvas.getContext("2d");
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.fillStyle = "#0f172a";
  g.fillRect(0, 0, canvas.width, canvas.height);
}

function drawFrame(canvas, sk, f) {
  const ratio = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 640, h = canvas.clientHeight || 480;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.fillStyle = "#0f172a";
  g.fillRect(0, 0, w, h);
  const box = sk.box || (sk.box = fitBox(sk));
  const scale = Math.min(w / (box.x1 - box.x0), h / (box.y1 - box.y0));
  const ox = (w - scale * (box.x1 - box.x0)) / 2, oy = (h - scale * (box.y1 - box.y0)) / 2;
  const pts = sk.points[f], sc = sk.scores[f];
  const X = (i) => ox + scale * (pts[i][0] * sk.aspect - box.x0);
  const Y = (i) => oy + scale * (pts[i][1] - box.y0);
  const seg = (a, b, color, width) => {
    g.strokeStyle = color; g.lineWidth = width; g.lineCap = "round";
    g.beginPath(); g.moveTo(X(a), Y(a)); g.lineTo(X(b), Y(b)); g.stroke();
  };
  const dot = (i, color, r) => { g.fillStyle = color; g.beginPath(); g.arc(X(i), Y(i), r, 0, 6.2832); g.fill(); };

  for (const [a, b] of BODY_EDGES) if (sc[a] >= SEEN && sc[b] >= SEEN) seg(a, b, COLORS.body, 4);
  for (const [a, b, closed] of FACE_LINES) {
    let ok = true;
    for (let i = a; i <= b; i++) if (sc[i] < SEEN) ok = false;
    if (!ok) continue;
    g.strokeStyle = COLORS.face; g.lineWidth = 1.6; g.lineJoin = "round";
    g.beginPath(); g.moveTo(X(a), Y(a));
    for (let i = a + 1; i <= b; i++) g.lineTo(X(i), Y(i));
    if (closed) g.closePath();
    g.stroke();
  }
  for (const [start, wrist, color] of [[LEFT_HAND, 9, COLORS.left], [RIGHT_HAND, 10, COLORS.right]]) {
    let total = 0;
    for (let i = 0; i < 21; i++) total += sc[start + i];
    if (total / 21 < HAND_SEEN) continue;
    if (sc[wrist] >= SEEN) seg(wrist, start, COLORS.body, 4);
    for (const [a, b] of HAND_EDGES) seg(start + a, start + b, color, 2.4);
    for (let i = 0; i < 21; i++) dot(start + i, color, 2.6);
  }
  for (const i of [5, 6, 7, 8, 9, 10]) if (sc[i] >= SEEN) dot(i, "#f8fafc", 4);
  g.fillStyle = "#64748b"; g.font = "12px system-ui, sans-serif";
  g.fillText("frame " + (f + 1) + " / " + sk.frames, 12, h - 12);
}

function play(canvas, sk, key) {
  const player = { sk, canvas, playing: true, frame: Math.floor(sk.frames / 2), last: 0 };
  state.players[key] = player;
  drawFrame(canvas, sk, player.frame);
  const step = (now) => {
    if (state.players[key] !== player) return;
    if (player.playing && now - player.last >= 1000 / (sk.fps || 30)) {
      player.frame = (player.frame + 1) % sk.frames;
      player.last = now;
      drawFrame(canvas, sk, player.frame);
    }
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ---- answers -----------------------------------------------------------------------------
function answerCard(model, result, truth) {
  const card = el("div", "card" + (state.model === model.name ? " on" : ""));
  card.dataset.name = model.name;
  const line = el("div", "line");
  line.appendChild(el("div", "who", model.label));
  card.appendChild(line);
  if (model.folds.length) card.addEventListener("click", () => selectModel(model.name));
  if (!result) {
    line.appendChild(el("span", "pill wait", "running"));
    return card;
  }
  if (result.error) {
    line.appendChild(el("span", "pill no", "no answer"));
    card.appendChild(el("div", "meta", result.error));
    return card;
  }
  if (truth !== null) line.appendChild(el("span", "pill " + (result.correct ? "yes" : "no"), result.correct ? "correct" : "wrong"));
  card.appendChild(el("div", "meta", truth !== null
    ? "copy trained without " + signerLabel(result.held_out_signer) + SEP + "answered in " + result.ms.toFixed(0) + " ms"
    : "average of " + result.models_averaged + " saved cop" + (result.models_averaged === 1 ? "y" : "ies")));
  const shown = result.top.slice(0, 3);
  if (truth !== null && !shown.some((t) => t.class === truth)) {
    const rank = result.top.findIndex((t) => t.class === truth);
    if (rank >= 0) shown.push(Object.assign({ rank: rank + 1 }, result.top[rank]));
  }
  shown.forEach((t, i) => {
    const isTrue = truth !== null && t.class === truth;
    const g = el("div", "guess" + (isTrue ? " true" : (i === 0 && truth !== null ? " wrong" : "")));
    const label = el("div", "label", (t.rank ? "#" + t.rank + " " : "") + shortName(className(t.class), 44));
    label.title = className(t.class);
    g.appendChild(label);
    const track = el("div", "track");
    const fill = el("i");
    fill.style.width = (100 * t.p).toFixed(1) + "%";
    track.appendChild(fill);
    g.appendChild(track);
    g.appendChild(el("div", "pct", pct(t.p, 0)));
    card.appendChild(g);
  });
  return card;
}

async function showClip(id) {
  const clip = state.clips.find((c) => c.id === id);
  if (!clip) return;
  state.clip = clip;
  const run = ++state.run;
  const info = state.overview.classes[clip.class];
  $("pick-signer").value = String(clip.signer);
  $("pick-class").value = String(clip.class);
  fillTakes();
  $("pick-clip").value = clip.id;
  const truth = $("truth");
  truth.textContent = "";
  truth.appendChild(el("div", "k", "Sign shown (" + signerLabel(clip.signer) + ")"));
  const v = el("div", "v", info.name);
  if (info.gloss) v.appendChild(el("span", "g", info.gloss));
  truth.appendChild(v);
  const facts = $("clip-facts");
  facts.textContent = "";
  rich(facts, [[String(clip.frames)], " frames"].concat(clip.seconds ? [", ", [clip.seconds.toFixed(1)], " s"] : [])
    .concat(info.type ? [SEP + info.type] : []).concat(info.urgent ? [SEP, ["urgent symptom"]] : []));
  showVideo(false);
  delete state.players.clip;                       // the previous clip must not keep playing under the next sign
  clearCanvas($("skeleton"));
  $("play").textContent = "Pause";                 // every drawing starts playing

  const box = $("predictions");
  box.textContent = "";
  const cards = {};
  for (const m of servedModels()) box.appendChild(cards[m.name] = answerCard(m, null, clip.class));
  api("/api/clip/" + encodeURIComponent(id) + "/skeleton").then((sk) => { if (run === state.run) play($("skeleton"), sk, "clip"); })
    .catch((e) => { if (run === state.run) rich(facts, ["No drawing: " + e.message]); });
  await Promise.all(servedModels().map((m) =>
    (m.folds.includes(clip.signer)
      ? api("/api/predict", { model: m.name, clip: id }).catch((e) => ({ error: e.message }))
      : Promise.resolve({ error: "no saved copy of this model was trained without " + signerLabel(clip.signer) + " yet" })
    ).then((result) => {
      if (run !== state.run) return;
      const fresh = answerCard(m, result, clip.class);
      box.replaceChild(fresh, cards[m.name]);
      cards[m.name] = fresh;
    })));
}

function showVideo(on) {
  const video = $("video");
  $("skeleton").classList.toggle("hidden", on);
  video.classList.toggle("hidden", !on);
  $("toggle-video").textContent = on ? "Show drawing" : "Show video";
  $("play").classList.toggle("hidden", on);         // the video has its own controls
  if (on && state.clip) { video.src = "/api/clip/" + encodeURIComponent(state.clip.id) + "/video"; video.play().catch(() => {}); }
  else { video.pause(); video.removeAttribute("src"); video.load(); }
}

function fillTakes() {
  const signer = Number($("pick-signer").value), cls = Number($("pick-class").value);
  const select = $("pick-clip");
  select.textContent = "";
  state.clips.filter((c) => c.signer === signer && c.class === cls).forEach((c, i) => {
    const o = el("option", "", "Take " + (i + 1));
    o.value = c.id;
    select.appendChild(o);
  });
}

function pickFromSelectors() {
  fillTakes();
  if ($("pick-clip").value) showClip($("pick-clip").value);
}

// ---- full test ---------------------------------------------------------------------------
function renderMatrix(box, counts) {
  const n = counts.length;
  box.textContent = "";
  box.style.gridTemplateColumns = "minmax(0, 11fr) repeat(" + n + ", minmax(0, 2fr))";
  box.appendChild(el("div"));
  for (let j = 0; j < n; j++) box.appendChild(el("div", "top-lab", String(j + 1)));
  for (let i = 0; i < n; i++) {
    const total = counts[i].reduce((a, b) => a + b, 0) || 1;
    const lab = el("div", "lab", (i + 1) + "  " + shortName(className(i), 22));
    lab.title = className(i);
    box.appendChild(lab);
    for (let j = 0; j < n; j++) {
      const share = counts[i][j] / total;
      const cell = el("div", "cell" + ((i === j ? share > 0.55 : share > 0.4) ? " dark" : ""), counts[i][j] ? String(counts[i][j]) : "");
      cell.style.background = i === j ? "rgba(15, 118, 110, " + (0.08 + 0.92 * share).toFixed(3) + ")"
                                      : (share > 0 ? "rgba(185, 28, 28, " + (0.15 + 0.85 * share).toFixed(3) + ")" : "#f1f5f9");
      cell.title = className(i) + " answered as " + className(j) + ": " + counts[i][j] + " of " + total;
      box.appendChild(cell);
    }
  }
}

async function runFull() {
  const name = $("full-model").value;
  const model = state.overview.models.find((m) => m.name === name);
  if (!model) return;
  selectModel(name);
  const mine = ++state.testing;                      // a newer run takes over the panel
  const button = $("run-full"), status = $("full-status");
  button.disabled = true;
  $("full-out").classList.remove("hidden");
  const n = state.overview.classes.length;
  const total = Array.from({ length: n }, () => new Array(n).fill(0));
  const missing = state.overview.signers.filter((s) => !model.folds.includes(s.id)).map((s) => s.label);
  const parts = [];
  let time = 0;
  const table = $("full-table");
  const draw = () => {
    table.textContent = "";
    const titles = el("div", "row titles");
    ["Held-out signer", "Clips", "Correct", "", "Accuracy"].forEach((t) => titles.appendChild(el("div", "", t)));
    table.appendChild(titles);
    for (const p of parts) {
      const row = el("div", "row");
      row.appendChild(el("div", "", signerLabel(p.signer)));
      row.appendChild(el("div", "num", String(p.clips)));
      row.appendChild(el("div", "num", String(p.correct)));
      const bar = el("div", "bar"); const fill = el("i"); fill.style.width = pct(p.accuracy); bar.appendChild(fill);
      row.appendChild(bar);
      row.appendChild(el("div", "num", pct(p.accuracy)));
      table.appendChild(row);
    }
    const score = $("full-score");
    score.textContent = "";
    if (parts.length) {
      const clips = parts.reduce((a, p) => a + p.clips, 0), right = parts.reduce((a, p) => a + p.correct, 0);
      const counted = right + " of " + clips + " clips correct" + SEP + "computed just now in " + (time / 1000).toFixed(1) + " s";
      if (missing.length) {
        score.appendChild(el("div", "n partial", "incomplete"));
        score.appendChild(el("div", "t", model.label + ": " + parts.length + " of " + state.overview.signers.length + " signers tested; no saved copy yet for "
          + missing.join(", ") + SEP + counted + ". Not the full held-out result."));
      } else {
        score.appendChild(el("div", "n", pct(mean(parts.map((p) => p.accuracy)))));
        score.appendChild(el("div", "t", model.label + ": mean over the " + parts.length + " held-out signers" + SEP + counted));
      }
    }
    renderMatrix($("confusion"), total);
    const wrong = [];
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j && total[i][j]) wrong.push([total[i][j], i, j]);
    wrong.sort((a, b) => b[0] - a[0]);
    const errors = $("full-errors");
    errors.textContent = "";
    const count = wrong.reduce((a, w) => a + w[0], 0);
    errors.appendChild(el("b", "", count + " wrong answer" + (count === 1 ? "" : "s") + (count ? ". Most frequent:" : ".")));
    const list = el("ul");
    wrong.slice(0, 5).forEach(([c, i, j]) => list.appendChild(el("li", "", shortName(className(i), 40) + " answered as " + shortName(className(j), 40) + " (" + c + ")")));
    errors.appendChild(list);
  };
  try {
    for (const signer of model.folds) {
      status.textContent = "testing " + signerLabel(signer) + " ...";
      const part = await api("/api/evaluate", { model: name, signer });
      if (mine !== state.testing) return;
      parts.push(part);
      time += part.ms;
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) total[i][j] += part.confusion[i][j];
      draw();
    }
    status.textContent = missing.length ? "stopped: " + missing.length + " signer" + (missing.length > 1 ? "s" : "") + " could not be tested" : "done";
  } catch (e) {
    if (mine === state.testing) status.textContent = "stopped: " + e.message;
  }
  if (mine === state.testing) button.disabled = false;
}

// ---- upload ------------------------------------------------------------------------------
function clearUpload() {                             // the answer to an earlier video must never stay next to another file name
  $("upload-out").classList.add("hidden");
  $("upload-predictions").textContent = "";
  delete state.players.upload;
  clearCanvas($("upload-skeleton"));
}

async function sendUpload() {
  const file = $("file").files[0];
  if (!file || state.uploading) return;
  const status = $("upload-status"), button = $("send");
  clearUpload();
  if (file.size > state.overview.upload.max_megabytes * 1048576) {
    status.textContent = "the file is larger than " + state.overview.upload.max_megabytes + " MB";
    return;
  }
  state.uploading = true;
  button.disabled = true;
  status.textContent = "extracting keypoints from " + file.name + " on the server; this takes up to a minute ...";
  try {
    const out = await api("/api/upload?models=" + encodeURIComponent(servedModels().map((m) => m.name).join(",")), file, true);
    $("upload-out").classList.remove("hidden");
    if (out.skeleton) play($("upload-skeleton"), out.skeleton, "upload");
    const box = $("upload-predictions");
    for (const r of out.results) {
      const model = state.overview.models.find((m) => m.name === r.model);
      if (model) box.appendChild(answerCard(model, r, null));
    }
    status.textContent = (out.warning ? out.warning + " " : "") + file.name + ": " + out.frames + " frames"
      + (out.seconds ? ", " + out.seconds.toFixed(1) + " s" : "") + "; keypoints "
      + Object.entries(out.timing).filter(([k]) => k !== "models").map(([, v]) => v + " s").join(" + ") + ", models " + out.timing.models + " s";
  } catch (e) {
    status.textContent = "failed for " + file.name + ": " + e.message;
  }
  state.uploading = false;
  button.disabled = !$("file").files.length;
}

// ---- start -------------------------------------------------------------------------------
async function start() {
  try {
    [state.overview, state.clips] = await Promise.all([api("/api/overview"), api("/api/clips")]);
  } catch (e) {
    document.querySelector("main").textContent = "The server did not answer: " + e.message;
    return;
  }
  const o = state.overview;
  renderFacts();
  const served = servedModels();
  state.model = served.length ? served[0].name : null;
  renderModels();

  for (const s of o.signers) { const op = el("option", "", s.label + " (" + s.clips + " clips)"); op.value = s.id; $("pick-signer").appendChild(op); }
  for (const c of o.classes) { const op = el("option", "", c.name + (c.gloss ? "  |  " + c.gloss : "")); op.value = c.position; $("pick-class").appendChild(op); }
  for (const m of served) { const op = el("option", "", m.label); op.value = m.name; $("full-model").appendChild(op); }
  if (state.model) $("full-model").value = state.model;
  $("pick-signer").addEventListener("change", pickFromSelectors);
  $("pick-class").addEventListener("change", pickFromSelectors);
  $("pick-clip").addEventListener("change", () => showClip($("pick-clip").value));
  $("random").addEventListener("click", () => showClip(state.clips[Math.floor(Math.random() * state.clips.length)].id));
  $("play").addEventListener("click", () => {
    const p = state.players.clip;
    if (p) { p.playing = !p.playing; $("play").textContent = p.playing ? "Pause" : "Play"; }
  });
  $("toggle-video").addEventListener("click", () => showVideo($("video").classList.contains("hidden")));
  $("full-model").addEventListener("change", () => selectModel($("full-model").value));
  $("run-full").addEventListener("click", runFull);
  $("file").addEventListener("change", () => { clearUpload(); $("upload-status").textContent = ""; $("send").disabled = state.uploading || !$("file").files.length; });
  $("send").addEventListener("click", sendUpload);
  window.addEventListener("resize", () => Object.values(state.players).forEach((p) => drawFrame(p.canvas, p.sk, p.frame)));

  const notes = $("notes");
  const say = (text) => notes.appendChild(el("p", "", text));
  say("How to read this page: a model is never shown a clip of a signer it trained on. For each of the " + o.dataset.signers
    + " signers a copy of the model is trained on the other " + (o.dataset.signers - 1) + ", and that copy answers for that signer's clips.");
  say("English names of the signs are working translations. With " + o.dataset.classes + " of " + o.dataset.classes_annotated
    + " signs and " + o.dataset.signers + " signers, a difference of two or three points between two models is within what chance alone produces.");

  const wanted = new URLSearchParams(location.search);
  const first = state.clips.find((c) => c.id === wanted.get("clip")) || state.clips[Math.floor(state.clips.length / 3)];
  if (wanted.get("model") && served.some((m) => m.name === wanted.get("model"))) selectModel(wanted.get("model"));
  if (first) showClip(first.id);
  if (wanted.get("full") && served.some((m) => m.name === wanted.get("full"))) {
    $("full-model").value = wanted.get("full");
    runFull();
  }
}

start();
