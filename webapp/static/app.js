"use strict";

// Keypoint layout of the drawing (COCO-WholeBody, 133 points).
var BODY_EDGES = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12]];
var HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [0, 9], [9, 10], [10, 11], [11, 12],
                  [0, 13], [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20], [5, 9], [9, 13], [13, 17]];
var FACE_LINES = [[23, 39, false], [40, 44, false], [45, 49, false], [50, 53, false], [54, 58, false],
                  [59, 64, true], [65, 70, true], [71, 82, true], [83, 90, true]];
var LEFT_HAND = 91, RIGHT_HAND = 112, SEEN = 30, HAND_SEEN = 35;
var COLORS = { body: "#1F2933", face: "#9AA5B1", left: "#D9730D", right: "#2C5F8A" };   // as in the figures of the paper

var state = { overview: null, clips: [], model: null, clip: null, players: {}, run: 0, uploading: false, testing: 0 };

function $(id) { return document.getElementById(id); }

function el(tag, cls, text) {
  var node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

// Adds a table cell to a row and returns it.
function cell(row, text, cls, tag) {
  var td = el(tag || "td", cls || "", text);
  row.appendChild(td);
  return td;
}

function headRow(table, titles) {
  var tr = el("tr");
  titles.forEach(function (t) { cell(tr, t[0], t[1] || "", "th"); });
  table.appendChild(tr);
}

function pct(x, digits) {
  if (x === null || x === undefined) return "-";
  return (100 * x).toFixed(digits === undefined ? 1 : digits) + "%";
}
function mean(values) { return values.reduce(function (a, b) { return a + b; }, 0) / values.length; }
function shortName(name, limit) {
  var plain = name.replace(/\s*\(.*?\)\s*/g, " ").trim();
  limit = limit || 30;
  return plain.length > limit ? plain.slice(0, limit - 3).trim() + "..." : plain;
}
function className(position) { return state.overview.classes[position].name; }
function signerLabel(id) {
  var found = state.overview.signers.filter(function (s) { return s.id === id; })[0];
  return found ? found.label : "another signer";
}
function servedModels() { return state.overview.models.filter(function (m) { return m.folds.length > 0; }); }
function repeatsExactly(m) { return Boolean(m.copies && m.copies.exact && m.copies.of_stored_run); }

function api(path, body, raw) {
  var options = {};
  if (body !== undefined) {
    options = { method: "POST", body: raw ? body : JSON.stringify(body),
                headers: { "Content-Type": raw ? "application/octet-stream" : "application/json" } };
  }
  // A server that has stopped shows up in two ways: no answer at all, or (behind a relay) an answer that is not ours.
  var closed = " (this test page has probably been closed)";
  return fetch(path, options).then(function (response) {
    return response.json().then(function (answer) {
      if (!response.ok) throw new Error(answer.error || response.statusText);
      return answer;
    }, function () { throw new Error("the server sent no readable answer" + closed); });
  }, function () { throw new Error("the server does not answer any more" + closed); });
}

// ---- results table -------------------------------------------------------------------------
function renderIntro() {
  var d = state.overview.dataset;
  $("intro").textContent = "Test page for the trained models. Data used here: " + d.classes + " signs, " + d.clips + " clips, "
    + d.signers + " signers. Guessing would give " + pct(d.chance) + ".";
  if (d.classes_annotated > d.classes) {
    var note = $("preliminary");
    note.textContent = "Preliminary results: only " + d.classes + " of the " + d.classes_annotated + " signs are included so far.";
    note.classList.remove("hidden");
  }
}

function renderModels() {
  var o = state.overview, table = $("models"), marked = [], copiesOnly = false;
  table.textContent = "";
  var titles = [["", ""], ["Model", ""], ["Unseen signers", "num"]];
  o.signers.forEach(function (s) { titles.push([s.label.replace("Signer ", "S"), "num"]); });
  titles = titles.concat([["Top-3", "num"], ["Random split", "num"], ["Runs", "num"], ["Saved copy", "num"]]);
  headRow(table, titles);
  o.models.forEach(function (m) {
    var usable = m.folds.length > 0;
    var failed = m.stored && !m.stored.trained;
    var tr = el("tr", (usable ? "pick" : "") + (state.model === m.name ? " selected" : ""));
    tr.setAttribute("data-name", m.name);

    var pick = cell(tr, "");
    if (usable) {
      var radio = el("input");
      radio.type = "radio";
      radio.name = "model";
      radio.value = m.name;
      radio.checked = state.model === m.name;
      radio.title = "use this model below";
      pick.appendChild(radio);
    }

    var name = cell(tr, "");
    name.appendChild(el("b", "", m.label));
    if (m.role === "proposed") name.appendChild(document.createTextNode(" (proposed)"));
    name.appendChild(el("div", "desc", m.description + (m.input ? " Input: " + m.input + "." : "")));

    // One source per row: the stored training runs if there are any, otherwise the saved copies.
    var fromStored = Boolean(m.stored);
    var main = fromStored ? m.stored.accuracy : (m.copies ? m.copies.accuracy : null);
    var acc = cell(tr, "", "num");
    acc.appendChild(el("b", "", pct(main)));
    if (failed) acc.appendChild(el("div", "bad", "did not train"));
    if (!fromStored && m.copies) {
      copiesOnly = true;
      acc.appendChild(el("div", "small", "saved copies only (" + m.folds.length + " of " + o.signers.length + ")"));
    }

    o.signers.forEach(function (s) {
      var v = fromStored ? m.stored.per_signer[s.id] : (m.saved[s.id] ? m.saved[s.id].accuracy : null);
      cell(tr, v === null || v === undefined ? "-" : (100 * v).toFixed(1), "num");
    });

    cell(tr, m.stored ? pct(m.stored.top3) : "-", "num");
    var split = m.stored ? m.stored.random_split : null;
    if (split !== null && split !== undefined) {
      var gap = 100 * (split - m.stored.accuracy);
      cell(tr, pct(split) + " (" + (gap >= 0 ? "+" : "") + gap.toFixed(1) + ")", "num");
    } else {
      cell(tr, "-", "num");
    }
    cell(tr, m.stored ? String(m.stored.seeds) : "-", "num");
    if (m.copies && m.complete) {
      var star = fromStored && !repeatsExactly(m);
      cell(tr, pct(m.copies.accuracy) + (star ? " *" : ""), "num");
      if (star) marked.push(m.label + " " + pct(m.copies.accuracy) + " against " + pct(m.copies.stored_same_seed) + " for the stored run with that seed");
    } else if (m.copies) {
      cell(tr, m.copies.saved + " of " + o.signers.length + " saved", "num");
    } else {
      cell(tr, "none", "num grey");
    }

    if (usable) tr.addEventListener("click", function () { selectModel(m.name); });
    table.appendChild(tr);
  });
  $("models-note").textContent =
    "Unseen signers: mean over the " + o.signers.length + " held-out signers and over the training runs (column Runs: the same procedure repeated "
    + "with other random seeds). S1 to S" + o.signers.length + ": accuracy when that signer is the one left out. "
    + "Random split: the same model scored with all signers mixed into training and test, which is how earlier work on this language was "
    + "scored; in brackets how many points that is higher. Saved copy: the copies used in sections 2 to 4 below, one training run (seed "
    + o.dataset.seed + "); unless marked they give exactly the answers of the stored run with that seed."
    + (copiesOnly ? " A row marked \"saved copies only\" has no stored training runs: its figures come from the saved copies alone, one training run." : "")
    + (marked.length ? " * These copies did not repeat their stored run exactly: " + marked.join("; ") + "." : "");
}

function selectModel(name) {
  state.model = name;
  var rows = document.querySelectorAll("tr[data-name]");
  for (var i = 0; i < rows.length; i++) rows[i].classList.toggle("selected", rows[i].getAttribute("data-name") === name);
  var radios = document.querySelectorAll("input[name=model]");
  for (var j = 0; j < radios.length; j++) radios[j].checked = radios[j].value === name;
  $("full-model").value = name;
}

// ---- drawing -------------------------------------------------------------------------------
function fitBox(sk) {
  var x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (var f = 0; f < sk.frames; f++) {
    var pts = sk.points[f], sc = sk.scores[f];
    for (var i = 0; i < 133; i++) {
      if (i >= 11 && i <= 22) continue;                       // legs and feet: the signers are seated
      if (sc[i] < SEEN) continue;
      var x = pts[i][0] * sk.aspect, y = pts[i][1];
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
    }
  }
  if (!isFinite(x0)) return { x0: 0, y0: 0, x1: 1000 * sk.aspect, y1: 1000 };
  var pad = 0.08 * Math.max(x1 - x0, y1 - y0);
  return { x0: x0 - pad, y0: y0 - pad, x1: x1 + pad, y1: y1 + pad };
}

function clearCanvas(canvas) {
  var g = canvas.getContext("2d");
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.fillStyle = "#ffffff";
  g.fillRect(0, 0, canvas.width, canvas.height);
}

function drawFrame(canvas, sk, f) {
  var ratio = window.devicePixelRatio || 1;
  var w = canvas.clientWidth || 400, h = canvas.clientHeight || 330;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  var g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.fillStyle = "#ffffff";
  g.fillRect(0, 0, w, h);
  var box = sk.box || (sk.box = fitBox(sk));
  var scale = Math.min(w / (box.x1 - box.x0), h / (box.y1 - box.y0));
  var ox = (w - scale * (box.x1 - box.x0)) / 2, oy = (h - scale * (box.y1 - box.y0)) / 2;
  var pts = sk.points[f], sc = sk.scores[f];
  function X(i) { return ox + scale * (pts[i][0] * sk.aspect - box.x0); }
  function Y(i) { return oy + scale * (pts[i][1] - box.y0); }
  function seg(a, b, color, width) {
    g.strokeStyle = color; g.lineWidth = width; g.lineCap = "round";
    g.beginPath(); g.moveTo(X(a), Y(a)); g.lineTo(X(b), Y(b)); g.stroke();
  }
  function dot(i, color, r) { g.fillStyle = color; g.beginPath(); g.arc(X(i), Y(i), r, 0, 6.2832); g.fill(); }

  BODY_EDGES.forEach(function (e) { if (sc[e[0]] >= SEEN && sc[e[1]] >= SEEN) seg(e[0], e[1], COLORS.body, 3); });
  FACE_LINES.forEach(function (line) {
    var a = line[0], b = line[1], i;
    for (i = a; i <= b; i++) if (sc[i] < SEEN) return;
    g.strokeStyle = COLORS.face; g.lineWidth = 1.3; g.lineJoin = "round";
    g.beginPath(); g.moveTo(X(a), Y(a));
    for (i = a + 1; i <= b; i++) g.lineTo(X(i), Y(i));
    if (line[2]) g.closePath();
    g.stroke();
  });
  [[LEFT_HAND, 9, COLORS.left], [RIGHT_HAND, 10, COLORS.right]].forEach(function (hand) {
    var start = hand[0], wrist = hand[1], color = hand[2], total = 0, i;
    for (i = 0; i < 21; i++) total += sc[start + i];
    if (total / 21 < HAND_SEEN) return;
    if (sc[wrist] >= SEEN) seg(wrist, start, COLORS.body, 3);
    HAND_EDGES.forEach(function (e) { seg(start + e[0], start + e[1], color, 2); });
    for (i = 0; i < 21; i++) dot(start + i, color, 2.2);
  });
  [5, 6, 7, 8, 9, 10].forEach(function (i) { if (sc[i] >= SEEN) dot(i, "#000000", 3); });
  g.fillStyle = "#777777"; g.font = "12px Arial, sans-serif";
  g.fillText("frame " + (f + 1) + " / " + sk.frames, 8, h - 8);
}

function play(canvas, sk, key) {
  var player = { sk: sk, canvas: canvas, playing: true, frame: Math.floor(sk.frames / 2), last: 0 };
  state.players[key] = player;
  drawFrame(canvas, sk, player.frame);
  function step(now) {
    if (state.players[key] !== player) return;
    if (player.playing && now - player.last >= 1000 / (sk.fps || 30)) {
      player.frame = (player.frame + 1) % sk.frames;
      player.last = now;
      drawFrame(canvas, sk, player.frame);
    }
    requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

// ---- answers -------------------------------------------------------------------------------
function guessText(t) { return shortName(className(t.class), 40) + " (" + pct(t.p, 0) + ")"; }

// One row of an answers table. truth is the position of the sign shown, or null for an uploaded video.
function answerRow(model, result, truth) {
  var tr = el("tr", "pick" + (state.model === model.name ? " selected" : ""));
  tr.setAttribute("data-name", model.name);
  tr.addEventListener("click", function () { selectModel(model.name); });
  cell(tr, model.label);
  if (!result) {
    cell(tr, "running ...", "grey").colSpan = 3;
    return tr;
  }
  if (result.error) {
    cell(tr, "no answer: " + result.error, "grey").colSpan = 3;
    return tr;
  }
  var top = result.top;
  var first = cell(tr, guessText(top[0]), truth === null ? "" : (result.correct ? "ok" : "bad"));
  first.title = className(top[0].class);
  cell(tr, top.slice(1, 3).map(guessText).join(", ") || "-");
  if (truth !== null) {
    var verdict = cell(tr, result.correct ? "correct" : "wrong", result.correct ? "ok" : "bad");
    var rank = -1;
    for (var i = 0; i < top.length; i++) if (top[i].class === truth) rank = i + 1;
    verdict.appendChild(el("div", "small", (!result.correct && rank > 0 ? "true sign is guess no. " + rank + ", " : "") + result.ms.toFixed(0) + " ms"));
  } else {
    cell(tr, String(result.models_averaged), "num");
  }
  return tr;
}

function showClip(id) {
  var clip = state.clips.filter(function (c) { return c.id === id; })[0];
  if (!clip) return;
  state.clip = clip;
  var run = ++state.run;
  var info = state.overview.classes[clip.class];
  $("pick-signer").value = String(clip.signer);
  $("pick-class").value = String(clip.class);
  fillTakes();
  $("pick-clip").value = clip.id;

  var truth = $("truth");
  truth.textContent = "Sign shown: ";
  truth.appendChild(el("b", "", info.name));
  truth.appendChild(document.createTextNode((info.gloss ? " (" + info.gloss + ")" : "") + ", " + signerLabel(clip.signer)));
  $("clip-facts").textContent = clip.frames + " frames" + (clip.seconds ? ", " + clip.seconds.toFixed(1) + " s" : "")
    + (info.type ? ", " + (info.type === "temporal word" ? "time expression" : info.type) : "") + (info.urgent ? ", urgent symptom" : "") + ".";
  showVideo(false);
  delete state.players.clip;                       // the previous clip must not keep playing under the next sign
  clearCanvas($("skeleton"));
  $("play").textContent = "Pause";                 // every drawing starts playing

  var table = $("predictions");
  table.textContent = "";
  headRow(table, [["Model"], ["Answer"], ["Next two guesses"], ["Result"]]);
  var rows = {};
  servedModels().forEach(function (m) { table.appendChild(rows[m.name] = answerRow(m, null, clip.class)); });
  api("/api/clip/" + encodeURIComponent(id) + "/skeleton").then(function (sk) {
    if (run === state.run) play($("skeleton"), sk, "clip");
  }).catch(function (e) {
    if (run === state.run) $("clip-facts").textContent += " No drawing: " + e.message;
  });
  servedModels().forEach(function (m) {
    var asked = m.folds.indexOf(clip.signer) >= 0
      ? api("/api/predict", { model: m.name, clip: id }).catch(function (e) { return { error: e.message }; })
      : Promise.resolve({ error: "no saved copy of this model was trained without " + signerLabel(clip.signer) + " yet" });
    asked.then(function (result) {
      if (run !== state.run) return;
      var fresh = answerRow(m, result, clip.class);
      table.replaceChild(fresh, rows[m.name]);
      rows[m.name] = fresh;
    });
  });
}

function showVideo(on) {
  var video = $("video");
  $("skeleton").classList.toggle("hidden", on);
  video.classList.toggle("hidden", !on);
  $("toggle-video").textContent = on ? "Show drawing" : "Show video";
  $("play").classList.toggle("hidden", on);         // the video has its own controls
  if (!state.overview.video) return;                // nothing to load or stop when recordings are not served
  if (on && state.clip) {
    video.src = "/api/clip/" + encodeURIComponent(state.clip.id) + "/video";
    video.play().catch(function () {});
  } else {
    video.pause();
    video.removeAttribute("src");
    video.load();
  }
}

function fillTakes() {
  var signer = Number($("pick-signer").value), cls = Number($("pick-class").value);
  var select = $("pick-clip");
  select.textContent = "";
  state.clips.filter(function (c) { return c.signer === signer && c.class === cls; }).forEach(function (c, i) {
    var o = el("option", "", String(i + 1));
    o.value = c.id;
    select.appendChild(o);
  });
}

function pickFromSelectors() {
  fillTakes();
  if ($("pick-clip").value) showClip($("pick-clip").value);
}

// ---- full test -----------------------------------------------------------------------------
function renderMatrix(table, counts) {
  var n = counts.length, i, j;
  table.textContent = "";
  var head = el("tr");
  cell(head, "", "", "th");
  for (j = 0; j < n; j++) cell(head, String(j + 1), "", "th").title = className(j);
  table.appendChild(head);
  for (i = 0; i < n; i++) {
    var tr = el("tr");
    var label = cell(tr, (i + 1) + ". " + shortName(className(i), 24), "row", "th");
    label.title = className(i);
    var total = counts[i].reduce(function (a, b) { return a + b; }, 0);
    for (j = 0; j < n; j++) {
      var td = cell(tr, counts[i][j] ? String(counts[i][j]) : "", counts[i][j] ? (i === j ? "hit" : "miss") : "");
      td.title = className(i) + " answered as " + className(j) + ": " + counts[i][j] + " of " + total;
    }
    table.appendChild(tr);
  }
}

function runFull() {
  var name = $("full-model").value;
  var model = state.overview.models.filter(function (m) { return m.name === name; })[0];
  if (!model) return;
  selectModel(name);
  var mine = ++state.testing;                        // a newer run takes over the output
  var button = $("run-full"), status = $("full-status");
  button.disabled = true;
  $("full-out").classList.remove("hidden");
  var n = state.overview.classes.length;
  var total = [];
  for (var r = 0; r < n; r++) { total.push([]); for (var c = 0; c < n; c++) total[r].push(0); }
  var missing = state.overview.signers.filter(function (s) { return model.folds.indexOf(s.id) < 0; }).map(function (s) { return s.label; });
  var parts = [], time = 0, broken = false;

  function draw() {
    var table = $("full-table");
    table.textContent = "";
    headRow(table, [["Held-out signer"], ["Clips", "num"], ["Correct", "num"], ["Accuracy", "num"]]);
    parts.forEach(function (p) {
      var tr = el("tr");
      cell(tr, signerLabel(p.signer));
      cell(tr, String(p.clips), "num");
      cell(tr, String(p.correct), "num");
      cell(tr, pct(p.accuracy), "num");
      table.appendChild(tr);
    });
    var score = $("full-score");
    score.textContent = "";
    if (parts.length) {
      var clips = parts.reduce(function (a, p) { return a + p.clips; }, 0), right = parts.reduce(function (a, p) { return a + p.correct; }, 0);
      var counted = right + " of " + clips + " clips correct, computed just now in " + (time / 1000).toFixed(1) + " s";
      if (broken) {
        score.appendChild(el("b", "bad", "Incomplete: "));
        score.appendChild(document.createTextNode(model.label + ", the test stopped after " + parts.length + " of " + state.overview.signers.length
          + " signers; " + counted + ". This is not the full result."));
      } else if (missing.length) {
        score.appendChild(el("b", "bad", "Incomplete: "));
        score.appendChild(document.createTextNode(model.label + ", " + parts.length + " of " + state.overview.signers.length
          + " signers tested (no saved copy yet for " + missing.join(", ") + "); " + counted + ". This is not the full result."));
      } else {
        score.appendChild(document.createTextNode(model.label + ": "));
        score.appendChild(el("b", "", pct(mean(parts.map(function (p) { return p.accuracy; })))));
        score.appendChild(document.createTextNode(" mean over the " + parts.length + " held-out signers (" + counted + ")."));
      }
    }
    renderMatrix($("confusion"), total);
    var wrong = [], i, j;
    for (i = 0; i < n; i++) for (j = 0; j < n; j++) if (i !== j && total[i][j]) wrong.push([total[i][j], i, j]);
    wrong.sort(function (a, b) { return b[0] - a[0]; });
    var errors = $("full-errors");
    errors.textContent = "";
    var count = wrong.reduce(function (a, w) { return a + w[0]; }, 0);
    errors.appendChild(el("p", "", count + " wrong answer" + (count === 1 ? "" : "s") + (count ? ". Most frequent:" : ".")));
    var list = el("ul");
    wrong.slice(0, 5).forEach(function (w) {
      list.appendChild(el("li", "", shortName(className(w[1]), 40) + " answered as " + shortName(className(w[2]), 40) + " (" + w[0] + ")"));
    });
    errors.appendChild(list);
  }

  var queue = model.folds.slice();
  function next() {
    if (mine !== state.testing) return;
    if (!queue.length) {
      status.textContent = missing.length ? "stopped: " + missing.length + " signer" + (missing.length > 1 ? "s" : "") + " could not be tested" : "done";
      button.disabled = false;
      return;
    }
    var signer = queue.shift();
    status.textContent = "testing " + signerLabel(signer) + " ...";
    api("/api/evaluate", { model: name, signer: signer }).then(function (part) {
      if (mine !== state.testing) return;
      parts.push(part);
      time += part.ms;
      for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) total[i][j] += part.confusion[i][j];
      draw();
      next();
    }).catch(function (e) {
      if (mine !== state.testing) return;
      broken = true;
      draw();
      status.textContent = "stopped: " + e.message;
      button.disabled = false;
    });
  }
  next();
}

// ---- upload --------------------------------------------------------------------------------
function clearUpload() {                             // the answer to an earlier video must never stay next to another file name
  $("upload-out").classList.add("hidden");
  $("upload-predictions").textContent = "";
  delete state.players.upload;
  clearCanvas($("upload-skeleton"));
}

function sendUpload() {
  var file = $("file").files[0];
  if (!file || state.uploading) return;
  var status = $("upload-status"), button = $("send");
  clearUpload();
  if (file.size > state.overview.upload.max_megabytes * 1048576) {
    status.textContent = "the file is larger than " + state.overview.upload.max_megabytes + " MB";
    return;
  }
  state.uploading = true;
  button.disabled = true;
  status.textContent = "extracting keypoints from " + file.name + " on the server, this can take a minute ...";
  var names = servedModels().map(function (m) { return m.name; }).join(",");
  api("/api/upload?models=" + encodeURIComponent(names), file, true).then(function (out) {
    $("upload-out").classList.remove("hidden");
    if (out.skeleton) play($("upload-skeleton"), out.skeleton, "upload");
    var table = $("upload-predictions");
    headRow(table, [["Model"], ["Answer"], ["Next two guesses"], ["Copies averaged", "num"]]);
    out.results.forEach(function (r) {
      var model = state.overview.models.filter(function (m) { return m.name === r.model; })[0];
      if (model) table.appendChild(answerRow(model, r, null));
    });
    var extract = [];
    for (var k in out.timing) if (k !== "models") extract.push(out.timing[k] + " s");
    status.textContent = (out.warning ? out.warning + " " : "") + file.name + ": " + out.frames + " frames"
      + (out.seconds ? ", " + out.seconds.toFixed(1) + " s" : "") + "; keypoints " + extract.join(" + ") + ", models " + out.timing.models + " s";
  }).catch(function (e) {
    status.textContent = "failed for " + file.name + ": " + e.message;
  }).then(function () {
    state.uploading = false;
    button.disabled = !$("file").files.length;
  });
}

// ---- start ---------------------------------------------------------------------------------
function start(overview, clips) {
  state.overview = overview;
  state.clips = clips;
  var o = overview, served = servedModels();
  state.model = served.length ? served[0].name : null;
  $("content").classList.remove("hidden");
  renderIntro();
  renderModels();

  o.signers.forEach(function (s) { var op = el("option", "", s.label + " (" + s.clips + " clips)"); op.value = s.id; $("pick-signer").appendChild(op); });
  o.classes.forEach(function (c) { var op = el("option", "", c.name + (c.gloss ? " / " + c.gloss : "")); op.value = c.position; $("pick-class").appendChild(op); });
  served.forEach(function (m) { var op = el("option", "", m.label); op.value = m.name; $("full-model").appendChild(op); });
  if (state.model) $("full-model").value = state.model;
  $("pick-signer").addEventListener("change", pickFromSelectors);
  $("pick-class").addEventListener("change", pickFromSelectors);
  $("pick-clip").addEventListener("change", function () { showClip($("pick-clip").value); });
  $("random").addEventListener("click", function () { showClip(state.clips[Math.floor(Math.random() * state.clips.length)].id); });
  $("play").addEventListener("click", function () {
    var p = state.players.clip;
    if (p) { p.playing = !p.playing; $("play").textContent = p.playing ? "Pause" : "Play"; }
  });
  if (o.video) {                                     // the button stays hidden when recordings are not served
    $("toggle-video").classList.remove("hidden");
    $("toggle-video").addEventListener("click", function () { showVideo($("video").classList.contains("hidden")); });
  }
  $("full-model").addEventListener("change", function () { selectModel($("full-model").value); });
  $("run-full").addEventListener("click", runFull);
  $("file").addEventListener("change", function () {
    clearUpload();
    $("upload-status").textContent = "";
    $("send").disabled = state.uploading || !$("file").files.length;
  });
  $("send").addEventListener("click", sendUpload);
  window.addEventListener("resize", function () {
    for (var k in state.players) drawFrame(state.players[k].canvas, state.players[k].sk, state.players[k].frame);
  });

  var notes = $("notes");
  notes.appendChild(el("p", "", "A model is never shown a clip of a signer it was trained on: for each of the " + o.dataset.signers
    + " signers a copy of the model is trained on the other " + (o.dataset.signers - 1) + ", and that copy answers for that signer's clips."));
  notes.appendChild(el("p", "", "English names of the signs are working translations. With " + o.dataset.classes + " of "
    + o.dataset.classes_annotated + " signs and " + o.dataset.signers + " signers, a difference of two or three points between two models can be chance."));
  if (!o.video) notes.appendChild(el("p", "", "The recordings themselves are not available on this page, only the keypoint drawings."));

  var wanted = new URLSearchParams(location.search);
  var first = state.clips.filter(function (c) { return c.id === wanted.get("clip"); })[0] || state.clips[Math.floor(state.clips.length / 3)];
  if (wanted.get("model") && served.some(function (m) { return m.name === wanted.get("model"); })) selectModel(wanted.get("model"));
  if (first) showClip(first.id);
  if (wanted.get("full") && served.some(function (m) { return m.name === wanted.get("full"); })) {
    $("full-model").value = wanted.get("full");
    runFull();
  }
}

Promise.all([api("/api/overview"), api("/api/clips")]).then(function (got) {
  start(got[0], got[1]);
}).catch(function (e) {
  $("intro").textContent = "The server did not answer: " + e.message;
});
