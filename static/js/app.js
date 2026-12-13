/* AffectLens front-end: live webcam, image analysis, session insights, evaluation. */
(() => {
  "use strict";

  const EMO = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"];
  const css = getComputedStyle(document.documentElement);
  const COLOR = Object.fromEntries(EMO.map(e => [e, css.getPropertyValue(`--e-${e.toLowerCase()}`).trim()]));
  const VALENCE = { Angry: -0.8, Disgust: -0.7, Fear: -0.6, Happy: 0.9, Sad: -0.7, Surprise: 0.3, Neutral: 0 };
  const BRANCH_NAME = { fused: "Fused", cnn: "CNN only", geometric: "Geometry only" };
  const FEAT_LABEL = {
    D1_mouth_width: "D1 Mouth width", D2_mouth_open: "D2 Mouth opening", D3r_eye_open: "D3 Eye opening",
    D4r_brow_eye: "D4 Brow–eye distance", T1_upper_lip_angle: "θ Lip angle (°)", MAR: "Mouth aspect ratio",
    EAR_r: "Eye aspect ratio", smile_ratio: "Smile ratio", corner_drop: "Mouth-corner drop",
    D6_brow_gap: "Inner brow gap", T5r_brow_slope: "Brow slope (°)", brow_raise_r: "Brow raise",
  };
  // little faces for the verdict swatch (eyes + mouth / brows)
  const GLYPH = {
    Angry: '<path d="M8 9l3 1.5M16 9l-3 1.5M8.5 16.5q3.5-2.5 7 0"/>',
    Disgust: '<path d="M8 10h3M13 10h3M8.5 16l2-1.5 3 1.5 2-1"/>',
    Fear: '<circle cx="9.5" cy="10.5" r="1.3"/><circle cx="14.5" cy="10.5" r="1.3"/><path d="M8.5 16.5q1-1.5 2-0 1-1.5 2 0 1-1.5 2 0 1-1.5 1 0"/>',
    Happy: '<path d="M8.5 10h2M13.5 10h2M8 14q4 4 8 0"/>',
    Sad: '<path d="M8.5 9.5l2 .8M15.5 9.5l-2 .8M8.5 17q3.5-3 7 0"/>',
    Surprise: '<circle cx="9.5" cy="10" r="1.2"/><circle cx="14.5" cy="10" r="1.2"/><circle cx="12" cy="15.5" r="2.2"/>',
    Neutral: '<path d="M8.5 10h2M13.5 10h2M8.5 15.5h7"/>',
  };
  const LAT_PARTS = [
    ["preprocess", "Preprocessing", "#9FB3C8"], ["detection", "Face detection", "#2C6CB5"],
    ["landmarks", "Landmarks", "#E8A317"], ["geometry", "Geometry", "#6E8B2F"],
    ["model_cnn", "CNN", "#7B4FB8"], ["model_fused", "Fusion net", "#D64545"],
  ];
  const GAPS = [
    ["<b>Landmark-only methods</b> miss appearance cues; sadness and fear stay low [2].",
      "CNN appearance features are fused with geometric features. Class-balanced loss weights and label smoothing lift the minority classes, and per-class F1 is reported."],
    ["<b>Occluded faces</b> remain difficult [3].",
      "Random-erasing occlusion augmentation, modality dropout and a quality-aware attention gate that down-weights unreliable landmarks. Robustness is measured with eye, mouth and random occlusions."],
    ["<b>Pixel-only CNNs</b> use no explicit face geometry and reach 63% on FER-2013 [5].",
      "A dedicated geometric branch (34 distances, angles and ratios plus 136 normalised coordinates). CNN-only, geometry-only and fused predictions are shown side by side."],
    ["<b>Deep hybrids</b> rely on a heavy alignment network and backbone [4].",
      "A 1.2 M-parameter CNN and dlib’s regression-tree landmarks run on a laptop CPU, with no GPU. Latency is measured for every module."],
    ["<b>Offline benchmarks only</b>, with no live-camera test [3], [4].",
      "Live webcam analysis in the browser with frame rate, per-module latency and temporal smoothing for stable output."],
    ["<b>Frontal, controlled data</b>; results depend on landmark accuracy [2].",
      "Roll alignment, scale and rotation-invariant features, CLAHE illumination normalisation, a HOG fallback detector, plus head pose and landmark quality reported to the user."],
  ];

  const $ = s => document.querySelector(s);
  const state = {
    status: null, branch: "fused", mesh: true, smooth: true, mirror: true,
    running: false, stream: null, ema: null, emaBranch: null,
    session: [], lastFrameT: [], img: null, imgResult: null, imgFace: 0, metrics: null,
  };

  // ------------------------------------------------------------------ utils
  const pct = v => (v * 100).toFixed(1) + "%";
  const fmt = (v, d = 2) => (v === null || v === undefined || isNaN(v)) ? "–" : Number(v).toFixed(d);
  function toast(msg) {
    const t = $("#toast"); t.textContent = msg; t.classList.add("show");
    clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.remove("show"), 2600);
  }
  // Backend base URL: "" = same server (python app.py). On GitHub Pages it comes from
  // static/js/config.js, or can be overridden once with ?api=https://your-backend and is remembered.
  const API_BASE = (() => {
    const q = new URLSearchParams(location.search).get("api");
    if (q !== null) { localStorage.setItem("affectlens_api", q); }
    return (localStorage.getItem("affectlens_api") || window.AFFECTLENS_API || "").replace(/\/+$/, "");
  })();
  async function api(url, opts) {
    let r;
    try { r = await fetch(API_BASE + url, opts); }
    catch (e) { throw new Error("Can't reach the analysis server. If it was asleep it needs about a minute to start; try again shortly."); }
    const j = await r.json().catch(() => ({}));
    if (!r.ok) {
      if (r.status === 413) throw new Error("Image too large. Use a smaller photo.");
      if (r.status === 502 || r.status === 503 || r.status === 504) throw new Error("The analysis server is starting up or busy. Try again in a minute.");
      throw new Error(j.error || `Request failed (${r.status})`);
    }
    return j;
  }
  const hasModel = () => state.status && Object.values(state.status.models).some(Boolean);

  // ------------------------------------------------------------------ routing
  function route() {
    const page = (location.hash || "#live").slice(1);
    document.querySelectorAll(".page").forEach(p => p.hidden = p.id !== `page-${page}`);
    document.querySelectorAll(".nav-link").forEach(a => a.classList.toggle("active", a.dataset.page === page));
    if (page === "insights") renderInsights();
    if (page === "evaluation") loadMetrics();
    if (page === "image") showImageResult();
  }
  window.addEventListener("hashchange", route);

  // ------------------------------------------------------------------ status
  async function loadStatus() {
    try {
      state.status = await api("/api/status");
    } catch (e) {
      $("#sysStatus").className = "sys bad"; $("#sysStatus").lastChild.textContent = "Server unreachable";
      if (location.protocol !== "file:" && !location.port && !API_BASE) {
        const b = $("#setupBanner");
        b.innerHTML = "<b>No backend configured</b><ul><li>This page needs the AffectLens Python server. Open it with <code>?api=https://your-backend-url</code>, or set the <code>BACKEND_URL</code> repository variable and re-run the Pages workflow.</li></ul>";
        b.hidden = false;
      }
      return;
    }
    const s = state.status, issues = [];
    if (!s.detector_ready) issues.push("No face detector found. Reinstall <code>opencv-python</code>.");
    if (!s.landmarks_ready) issues.push("Landmark model missing: run <code>python download_models.py</code>. The geometric branch is switched off until then.");
    if (!hasModel()) issues.push("No trained weights in <code>models/</code>. Faces, landmarks and geometric features still work; to get emotions run <code>python -m training.prepare_features --data fer2013.csv</code> then <code>python -m training.train</code>." + (s.model_error ? ` (${s.model_error})` : ""));
    else if (!s.models.fused) issues.push("The fused model is not trained yet, so predictions come from the available single-branch model.");
    const b = $("#setupBanner");
    if (issues.length) { b.innerHTML = "<b>Setup needed</b><ul>" + issues.map(i => `<li>${i}</li>`).join("") + "</ul>"; b.hidden = false; }
    const ready = s.detector_ready && hasModel() && s.landmarks_ready;
    $("#sysStatus").className = "sys " + (ready ? "ok" : (s.detector_ready ? "" : "bad"));
    $("#sysStatus").lastChild.textContent = ready ? "All modules ready" : "Partially ready";
    renderReadout($("#liveReadout"), null, null);
    renderReadout($("#imgReadout"), null, null);
  }

  // ------------------------------------------------------------------ overlay
  function drawOverlay(ctx, W, H, faces, opts) {
    ctx.clearRect(0, 0, W, H);
    const k = opts.scale, mir = opts.mirror;
    const mx = x => mir ? W - x * k : x * k, my = y => y * k;
    faces.forEach((f, i) => {
      const view = viewFor(f, opts.branch, i === 0 ? opts.smoothProbs : null);
      const col = view.top ? COLOR[view.top.label] : "#8FC3FF";
      const [bx, by, bw, bh] = f.box;
      const x0 = mir ? W - (bx + bw) * k : bx * k, y0 = by * k, w = bw * k, h = bh * k;
      const dim = opts.focus !== undefined && opts.focus !== i;
      ctx.globalAlpha = dim ? 0.45 : 1;
      // corner brackets instead of a full rectangle
      ctx.strokeStyle = col; ctx.lineWidth = Math.max(2, w / 90); ctx.lineCap = "round";
      const c = Math.min(w, h) * 0.18;
      [[x0, y0, 1, 1], [x0 + w, y0, -1, 1], [x0, y0 + h, 1, -1], [x0 + w, y0 + h, -1, -1]].forEach(([x, y, sx, sy]) => {
        ctx.beginPath(); ctx.moveTo(x, y + sy * c); ctx.lineTo(x, y); ctx.lineTo(x + sx * c, y); ctx.stroke();
      });
      if (opts.mesh && f.landmarks && state.status) {
        const P = f.landmarks;
        ctx.lineWidth = Math.max(1, w / 220); ctx.strokeStyle = col; ctx.globalAlpha = dim ? 0.3 : 0.75;
        state.status.contours.forEach(seg => {
          ctx.beginPath(); seg.forEach((idx, j) => { const X = mx(P[idx][0]), Y = my(P[idx][1]); j ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }); ctx.stroke();
        });
        ctx.globalAlpha = dim ? 0.45 : 1; ctx.fillStyle = "#fff";
        const r = Math.max(1.3, w / 150);
        P.forEach(p => { ctx.beginPath(); ctx.arc(mx(p[0]), my(p[1]), r, 0, 7); ctx.fill(); });
      }
      // label chip
      const txt = view.top ? `${view.top.label}  ${Math.round(view.top.confidence * 100)}%` : (f.landmarks ? "Face" : "Face · no landmarks");
      const fs = Math.max(12, Math.min(20, w / 9));
      ctx.font = `700 ${fs}px Sora, "Public Sans", sans-serif`;
      const tw = ctx.measureText(txt).width + fs * 1.1, th = fs * 1.75;
      let ty = y0 - th - 6; if (ty < 4) ty = y0 + h + 6;
      ctx.fillStyle = col; roundRect(ctx, x0, ty, tw, th, th / 2); ctx.fill();
      ctx.fillStyle = "#fff"; ctx.textBaseline = "middle"; ctx.fillText(txt, x0 + fs * 0.55, ty + th / 2 + 1);
      ctx.globalAlpha = 1;
    });
  }
  function roundRect(ctx, x, y, w, h, r) {
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }

  // which probabilities to show for a face, honouring the branch selector
  function viewFor(face, branch, override) {
    if (!face.branches) return { probs: null, top: null, branch: null };
    let b = branch;
    if (!face.branches[b] || !face.branches[b].probs) b = face.primary_branch;
    if (!b) return { probs: null, top: null, branch: null };
    const probs = override || face.branches[b].probs;
    let best = null;
    for (const e of EMO) if (!best || probs[e] > best.confidence) best = { label: e, confidence: probs[e] };
    return { probs, top: best, branch: b };
  }

  // ------------------------------------------------------------------ readout
  function renderReadout(el, face, timing, smoothProbs) {
    if (!face) {
      el.innerHTML = `
        <div class="card verdict idle"><div class="verdict-swatch"></div>
          <div><div class="verdict-label">No face yet</div><div class="verdict-meta">Results appear here once a face is detected.</div></div></div>
        <div class="card"><h3>Emotion probabilities</h3>${bars(null)}</div>`;
      return;
    }
    const v = viewFor(face, state.branch, smoothProbs);
    const col = v.top ? COLOR[v.top.label] : "var(--ink-3)";
    const verdict = v.top ? `
      <div class="card verdict" style="--emo:${col}">
        <div class="verdict-swatch"><svg viewBox="0 0 24 24">${GLYPH[v.top.label]}</svg></div>
        <div><div class="verdict-label">${v.top.label}</div>
        <div class="verdict-meta">${pct(v.top.confidence)} confidence · ${BRANCH_NAME[v.branch]}${smoothProbs ? " · smoothed" : ""}</div></div>
      </div>` : `
      <div class="card verdict idle"><div class="verdict-swatch"></div>
        <div><div class="verdict-label">Face found</div><div class="verdict-meta">No trained model is loaded, so no emotion is predicted.</div></div></div>`;

    const br = face.branches || {};
    const cnnP = br.cnn && br.cnn.probs, geoP = br.geometric && br.geometric.probs;
    const probCard = `<div class="card"><h3>Emotion probabilities</h3>${bars(v.probs, cnnP, geoP)}
      ${(cnnP || geoP) ? `<div class="legend">${cnnP ? '<span><i></i>CNN only</span>' : ""}${geoP ? '<span><i class="geo"></i>Geometry only</span>' : ""}</div>` : ""}</div>`;

    let branchCard = "";
    if (face.branches) {
      const rows = ["fused", "cnn", "geometric"].map(k => {
        const t = br[k] && br[k].top;
        return `<tr><td>${BRANCH_NAME[k]}</td><td>${t ? `<span class="chip"><i style="background:${COLOR[t.label]}"></i>${t.label}</span>` : '<span class="muted">' + (k === "geometric" && !face.landmarks ? "no landmarks" : "not trained") + "</span>"}</td><td>${t ? pct(t.confidence) : ""}</td></tr>`;
      }).join("");
      const tops = ["cnn", "geometric"].map(k => br[k] && br[k].top && br[k].top.label).filter(Boolean);
      let agree = "";
      if (tops.length === 2) agree = tops[0] === tops[1]
        ? "Both branches agree, so the fused result is well supported."
        : "The branches disagree; the fusion network weighs them using the attention gate.";
      branchCard = `<div class="card"><h3>Branch comparison</h3><table class="branches">${rows}</table>${agree ? `<div class="agree">${agree}</div>` : ""}</div>`;
    }

    const q = face.quality || 0, gw = face.geo_weight;
    const pose = face.pose;
    const relCard = `<div class="card"><h3>Reliability</h3>
      <div class="meters">
        <div class="meter"><div class="lbl">Landmark quality <b>${face.landmarks ? fmt(q) : "–"}</b></div><div class="track"><div style="width:${q * 100}%"></div></div>
          <div class="hint">${!face.landmarks ? "Landmarks unavailable" : q > 0.7 ? "Clear, frontal face" : q > 0.4 ? "Usable; some pose or size loss" : "Unreliable; appearance is trusted more"}</div></div>
        <div class="meter"><div class="lbl">Geometry weight <b>${gw === null || gw === undefined ? "–" : fmt(gw)}</b></div><div class="track"><div style="width:${(gw || 0) * 100}%;background:var(--e-happy)"></div></div>
          <div class="hint">Attention given to the geometric branch</div></div>
      </div>
      ${pose ? `<div class="pose"><span>Yaw<b>${fmt(pose.yaw, 0)}°</b></span><span>Pitch<b>${fmt(pose.pitch, 0)}°</b></span><span>Roll<b>${fmt(pose.roll, 0)}°</b></span></div>` : ""}
    </div>`;

    let featCard = "";
    if (face.features) {
      const items = Object.entries(face.features).map(([k, val]) =>
        `<dt>${FEAT_LABEL[k] || k}</dt><dd>${fmt(val, k.startsWith("T") ? 1 : 3)}</dd>`).join("");
      featCard = `<div class="card"><h3>Geometric features <span class="muted">(normalised by face width)</span></h3><dl class="feat-list">${items}</dl></div>`;
    }

    let latCard = "";
    if (timing) {
      const parts = LAT_PARTS.filter(([k]) => timing[k] !== undefined);
      const tot = parts.reduce((a, [k]) => a + timing[k], 0) || 1;
      latCard = `<div class="card"><h3>Processing time · ${fmt(timing.total, 0)} ms on the server</h3>
        <div class="lat">${parts.map(([k, , c]) => `<div style="width:${timing[k] / tot * 100}%;background:${c}"></div>`).join("")}</div>
        <div class="lat-legend">${parts.map(([k, n, c]) => `<span><i style="background:${c}"></i>${n}<b>${fmt(timing[k], 1)}</b></span>`).join("")}</div></div>`;
    }
    el.innerHTML = verdict + probCard + branchCard + relCard + featCard + latCard;
  }

  function bars(probs, cnnP, geoP) {
    return `<div class="bars">${EMO.map(e => {
      const v = probs ? probs[e] : 0;
      return `<div class="bar-row"><span class="name">${e}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${v * 100}%;background:${COLOR[e]}"></div>
        ${cnnP ? `<div class="bar-tick cnn" style="left:calc(${cnnP[e] * 100}% - 1px)"></div>` : ""}
        ${geoP ? `<div class="bar-tick geo" style="left:calc(${geoP[e] * 100}% - 1px)"></div>` : ""}</div>
        <span class="val">${probs ? Math.round(v * 100) + "%" : "–"}</span></div>`;
    }).join("")}</div>`;
  }

  // ------------------------------------------------------------------ live
  const video = $("#video"), liveCanvas = $("#liveOverlay"), grab = document.createElement("canvas");

  async function startCamera() {
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
    } catch (e) {
      toast("Camera access was blocked. Allow camera permission in the browser and try again."); return;
    }
    video.srcObject = state.stream;
    await video.play();
    state.running = true; state.ema = null;
    $("#liveEmpty").hidden = true; $("#liveHud").hidden = false;
    $("#camBtn").classList.remove("primary"); $("#camBtn").classList.add("danger");
    $("#camBtn span").textContent = "Stop camera";
    $("#camBtn svg").innerHTML = '<rect x="7" y="7" width="10" height="10" rx="1" fill="currentColor" stroke="none"/>';
    loop();
  }
  function stopCamera() {
    state.running = false;
    if (state.stream) state.stream.getTracks().forEach(t => t.stop());
    state.stream = null; video.srcObject = null;
    liveCanvas.getContext("2d").clearRect(0, 0, liveCanvas.width, liveCanvas.height);
    $("#liveEmpty").hidden = false; $("#liveHud").hidden = true; state.ema = null;
    renderReadout($("#liveReadout"), null, null);
    $("#camBtn").classList.add("primary"); $("#camBtn").classList.remove("danger");
    $("#camBtn span").textContent = "Start camera";
    $("#camBtn svg").innerHTML = '<path d="M8 5v14l11-7z"/>';
  }
  $("#camBtn").addEventListener("click", () => state.running ? stopCamera() : startCamera());

  async function loop() {
    while (state.running) {
      if (video.readyState < 2) { await new Promise(r => setTimeout(r, 60)); continue; }
      const vw = video.videoWidth, vh = video.videoHeight, s = Math.min(1, 640 / vw);
      grab.width = Math.round(vw * s); grab.height = Math.round(vh * s);
      grab.getContext("2d").drawImage(video, 0, 0, grab.width, grab.height);
      const t0 = performance.now();
      let res;
      try {
        res = await api("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: grab.toDataURL("image/jpeg", 0.82), mode: "live" }) });
      } catch (e) { toast(e.message); await new Promise(r => setTimeout(r, 800)); continue; }
      if (!state.running) break;
      const rtt = performance.now() - t0;
      onLiveResult(res, s, rtt);
    }
  }

  function onLiveResult(res, grabScale, rtt) {
    // size overlay to the displayed video box (object-fit: contain)
    const box = $("#liveStage").getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    liveCanvas.width = box.width * dpr; liveCanvas.height = box.height * dpr;
    const vw = video.videoWidth, vh = video.videoHeight;
    const fit = Math.min(box.width / vw, box.height / vh);
    const offX = (box.width - vw * fit) / 2, offY = (box.height - vh * fit) / 2;
    const ctx = liveCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, offX * dpr, offY * dpr);

    const face = res.faces[0];
    let smooth = null;
    if (face) {
      const v = viewFor(face, state.branch, null);
      if (v.probs) {
        if (state.smooth) {
          if (!state.ema || state.emaBranch !== v.branch) state.ema = { ...v.probs };
          else EMO.forEach(e => state.ema[e] = 0.6 * state.ema[e] + 0.4 * v.probs[e]);
          state.emaBranch = v.branch; smooth = { ...state.ema };
        }
        const vv = viewFor(face, state.branch, smooth);
        state.session.push({ t: Date.now(), label: vv.top.label, conf: vv.top.confidence, probs: vv.probs,
          branch: vv.branch, quality: face.quality, geo_weight: face.geo_weight, latency: res.timing_ms.total });
        if (state.session.length > 20000) state.session.shift();
      }
    } else state.ema = null;

    drawOverlay(ctx, vw * fit, vh * fit, res.faces, { scale: fit / grabScale, mirror: state.mirror,
      mesh: state.mesh, branch: state.branch, smoothProbs: smooth });
    renderReadout($("#liveReadout"), face, res.timing_ms, smooth);

    const now = performance.now(); state.lastFrameT.push(now);
    state.lastFrameT = state.lastFrameT.filter(t => now - t < 2000);
    $("#hudFps").textContent = `${(state.lastFrameT.length / 2).toFixed(1)} fps`;
    $("#hudLat").textContent = `${Math.round(rtt)} ms round trip`;
    $("#hudFaces").textContent = `${res.faces.length} face${res.faces.length === 1 ? "" : "s"}`;
  }

  document.querySelectorAll("#branchSeg button").forEach(b => b.addEventListener("click", () => {
    document.querySelectorAll("#branchSeg button").forEach(x => { x.classList.toggle("on", x === b); x.setAttribute("aria-checked", x === b); });
    state.branch = b.dataset.branch; state.ema = null;
    if (state.imgResult) showImageResult();
  }));
  $("#optMesh").addEventListener("change", e => { state.mesh = e.target.checked; if (state.imgResult) showImageResult(); });
  $("#optSmooth").addEventListener("change", e => { state.smooth = e.target.checked; state.ema = null; });
  $("#optMirror").addEventListener("change", e => { state.mirror = e.target.checked; $("#liveStage").classList.toggle("mirror", state.mirror); });
  $("#liveStage").classList.add("mirror");

  // ------------------------------------------------------------------ image
  const imgCanvas = $("#imgCanvas");
  // Photos are shrunk in the browser before upload (the server works at <= 960 px anyway):
  // a 12 MP phone photo becomes ~200 KB instead of ~10 MB of base64.
  const UPLOAD_MAX_SIDE = 1280;
  function handleFile(file) {
    if (!file) return;
    if (file.type && !file.type.startsWith("image/")) { toast("Choose an image file (JPG, PNG or WebP)."); return; }
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      const f = Math.min(1, UPLOAD_MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
      const c = document.createElement("canvas");
      c.width = Math.round(img.naturalWidth * f); c.height = Math.round(img.naturalHeight * f);
      c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
      const dataUrl = c.toDataURL("image/jpeg", 0.92);
      const small = new Image();
      small.onload = () => analyseImage(small, dataUrl);
      small.src = dataUrl;
    };
    img.onerror = () => { URL.revokeObjectURL(url); toast("This image format can't be opened in the browser. Use JPG or PNG."); };
    img.src = url;
  }
  async function analyseImage(img, dataUrl) {
    state.img = img; $("#imgEmpty").hidden = true; $("#imgSpin").hidden = false;
    imgCanvas.hidden = false;
    drawImageBase();
    try {
      state.imgResult = await api("/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrl, mode: "image" }) });
    } catch (e) { toast(e.message); $("#imgSpin").hidden = true; return; }
    $("#imgSpin").hidden = true; state.imgFace = 0;
    const r = state.imgResult;
    r.faces.forEach(f => {
      const v = viewFor(f, state.branch, null);
      if (v.top) state.session.push({ t: Date.now(), label: v.top.label, conf: v.top.confidence, probs: v.probs, branch: v.branch,
        quality: f.quality, geo_weight: f.geo_weight, latency: r.timing_ms.total, source: "image" });
    });
    if (!r.faces.length) toast("No face found. Try a clearer, more frontal photo.");
    $("#downloadBtn").disabled = false;
    showImageResult();
  }
  function drawImageBase() {
    const img = state.img, box = $("#dropZone").getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    imgCanvas.width = box.width * dpr; imgCanvas.height = box.height * dpr;
    const ctx = imgCanvas.getContext("2d");
    const fit = Math.min(box.width / img.width, box.height / img.height);
    const ox = (box.width - img.width * fit) / 2, oy = (box.height - img.height * fit) / 2;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, box.width, box.height);
    ctx.drawImage(img, ox, oy, img.width * fit, img.height * fit);
    return { ctx, fit, ox, oy, dpr };
  }
  function showImageResult() {
    const r = state.imgResult; if (!r || !state.img || $("#page-image").hidden) return;
    const { ctx, fit, ox, oy, dpr } = drawImageBase();
    ctx.setTransform(dpr, 0, 0, dpr, ox * dpr, oy * dpr);
    // the server may have scaled the image; result coordinates are in original pixels
    drawOverlayOnTop(ctx, state.img.width * fit, state.img.height * fit, r.faces, fit);
    renderReadout($("#imgReadout"), r.faces[state.imgFace], r.timing_ms, null);
    $("#faceTabs").innerHTML = r.faces.length > 1 ? r.faces.map((f, i) => {
      const v = viewFor(f, state.branch, null);
      return `<button class="${i === state.imgFace ? "on" : ""}" data-i="${i}"><i style="background:${v.top ? COLOR[v.top.label] : "#8FC3FF"}"></i>Face ${i + 1}${v.top ? " · " + v.top.label : ""}</button>`;
    }).join("") : "";
    $("#faceTabs").querySelectorAll("button").forEach(b => b.addEventListener("click", () => { state.imgFace = +b.dataset.i; showImageResult(); }));
  }
  function drawOverlayOnTop(ctx, W, H, faces, scale) {
    // drawOverlay clears the canvas, so draw onto a temporary layer and composite
    const layer = document.createElement("canvas"), dpr = window.devicePixelRatio || 1;
    layer.width = W * dpr; layer.height = H * dpr;
    const lctx = layer.getContext("2d"); lctx.scale(dpr, dpr);
    drawOverlay(lctx, W, H, faces, { scale, mirror: false, mesh: state.mesh, branch: state.branch, focus: faces.length > 1 ? state.imgFace : undefined });
    ctx.drawImage(layer, 0, 0, W, H);
  }
  $("#fileInput").addEventListener("change", e => handleFile(e.target.files[0]));
  const dz = $("#dropZone");
  ["dragenter", "dragover"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove("over"); }));
  dz.addEventListener("drop", e => handleFile(e.dataTransfer.files[0]));
  $("#downloadBtn").addEventListener("click", () => {
    const r = state.imgResult, img = state.img; if (!r) return;
    const c = document.createElement("canvas"); c.width = img.width; c.height = img.height;
    const ctx = c.getContext("2d"); ctx.drawImage(img, 0, 0);
    const layer = document.createElement("canvas"); layer.width = img.width; layer.height = img.height;
    drawOverlay(layer.getContext("2d"), img.width, img.height, r.faces, { scale: 1, mirror: false, mesh: state.mesh, branch: state.branch });
    ctx.drawImage(layer, 0, 0);
    const a = document.createElement("a"); a.download = "affectlens_annotated.png"; a.href = c.toDataURL("image/png"); a.click();
  });
  window.addEventListener("resize", () => { if (state.imgResult) showImageResult(); });

  // ------------------------------------------------------------------ insights
  function renderInsights() {
    const S = state.session;
    const counts = Object.fromEntries(EMO.map(e => [e, 0]));
    S.forEach(r => counts[r.label]++);
    const dom = S.length ? EMO.reduce((a, b) => counts[a] >= counts[b] ? a : b) : null;
    const meanConf = S.length ? S.reduce((a, r) => a + r.conf, 0) / S.length : null;
    const meanLat = S.length ? S.reduce((a, r) => a + r.latency, 0) / S.length : null;
    const meanVal = S.length ? S.reduce((a, r) => a + VALENCE[r.label], 0) / S.length : null;
    $("#sessionStats").innerHTML = [
      [S.length.toLocaleString(), "Predictions recorded"],
      [dom ? `<span style="color:${COLOR[dom]}">${dom}</span>` : "–", "Most frequent emotion"],
      [meanConf === null ? "–" : pct(meanConf), "Average confidence"],
      [meanLat === null ? "–" : Math.round(meanLat) + " ms", "Average processing time"],
    ].map(([v, k]) => `<div class="stat"><div class="v">${v}</div><div class="k">${k}</div></div>`).join("");
    $("#distBars").innerHTML = S.length ? bars(Object.fromEntries(EMO.map(e => [e, counts[e] / S.length]))) :
      '<p class="muted">No predictions yet. Run live or image analysis to build a session.</p>';
    drawTimeline(S); drawValence(S, meanVal);
  }
  function setupCanvas(c) {
    const dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = +c.getAttribute("height");
    c.width = w * dpr; c.height = h * dpr; c.style.height = h + "px";
    const ctx = c.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }
  function drawTimeline(S) {
    const { ctx, w, h } = setupCanvas($("#timeline"));
    const L = 82, R = 12, T = 8, B = 26, lane = (h - T - B) / EMO.length;
    ctx.font = "12px 'Public Sans', sans-serif"; ctx.textBaseline = "middle";
    EMO.forEach((e, i) => {
      const y = T + lane * i + lane / 2;
      ctx.fillStyle = "#4A5866"; ctx.fillText(e, 8, y);
      ctx.strokeStyle = "#E8EDF1"; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke();
    });
    if (!S.length) { ctx.fillStyle = "#7D8A97"; ctx.textAlign = "center"; ctx.fillText("No predictions yet", (L + w) / 2, h / 2); ctx.textAlign = "left"; return; }
    const tEnd = S[S.length - 1].t, tStart = Math.max(S[0].t, tEnd - 180000), span = Math.max(tEnd - tStart, 1000);
    const X = t => L + (t - tStart) / span * (w - L - R);
    ctx.fillStyle = "#7D8A97"; ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) { const t = tStart + span * i / 4; { const ago = Math.round((tEnd - t) / 1000); ctx.fillText(ago ? `${ago}s ago` : "now", X(t), h - 10); } }
    ctx.textAlign = "left";
    S.filter(r => r.t >= tStart).forEach(r => {
      const i = EMO.indexOf(r.label), y = T + lane * i + lane / 2;
      ctx.globalAlpha = 0.25 + 0.75 * r.conf; ctx.fillStyle = COLOR[r.label];
      ctx.fillRect(X(r.t) - 1.5, y - lane * 0.32, 3, lane * 0.64);
    });
    ctx.globalAlpha = 1;
  }
  function drawValence(S, mean) {
    const { ctx, w, h } = setupCanvas($("#valence"));
    const T = 12, B = 22, mid = T + (h - T - B) / 2;
    ctx.strokeStyle = "#D9E0E6"; ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(w, mid); ctx.stroke();
    ctx.font = "11px 'Public Sans', sans-serif"; ctx.fillStyle = "#7D8A97";
    ctx.fillText("+1", 2, T + 6); ctx.fillText("−1", 2, h - B - 4);
    if (!S.length) return;
    const pts = S.slice(-400); let ema = null;
    ctx.strokeStyle = "#1D4E89"; ctx.lineWidth = 2; ctx.beginPath();
    pts.forEach((r, i) => {
      const v = VALENCE[r.label] * r.conf; ema = ema === null ? v : 0.85 * ema + 0.15 * v;
      const x = 22 + i / Math.max(pts.length - 1, 1) * (w - 30), y = mid - ema * (h - T - B) / 2;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = "#16212C"; ctx.font = "600 12px 'Public Sans', sans-serif";
    ctx.fillText(`Session mean ${mean >= 0 ? "+" : ""}${mean.toFixed(2)}`, w - 130, h - 6);
  }
  $("#clearSession").addEventListener("click", () => { state.session = []; renderInsights(); toast("Session cleared"); });
  $("#exportCsv").addEventListener("click", () => {
    if (!state.session.length) { toast("Nothing to export yet."); return; }
    const head = ["timestamp", "emotion", "confidence", "branch", "landmark_quality", "geometry_weight", "latency_ms", ...EMO.map(e => "p_" + e)];
    const rows = state.session.map(r => [new Date(r.t).toISOString(), r.label, r.conf.toFixed(4), r.branch, fmt(r.quality, 3),
      r.geo_weight === null || r.geo_weight === undefined ? "" : r.geo_weight.toFixed(4), r.latency.toFixed(1), ...EMO.map(e => r.probs[e].toFixed(4))]);
    const blob = new Blob([[head, ...rows].map(r => r.join(",")).join("\n")], { type: "text/csv" });
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "affectlens_session.csv"; a.click();
  });

  // ------------------------------------------------------------------ evaluation
  async function loadMetrics() {
    const body = $("#evalBody");
    try { state.metrics = await api("/api/metrics"); }
    catch (e) {
      body.innerHTML = `<div class="panel empty"><h2>No evaluation results yet</h2>
        <p>Train the models and run the evaluation script. Its results (accuracy, precision, recall, F1, confusion matrices and occlusion robustness) appear here automatically.</p>
        <pre>python -m training.prepare_features --data data/fer2013.csv
python -m training.train
python -m training.evaluate --data data/fer2013.csv</pre></div>`;
      return;
    }
    renderMetrics();
  }
  function renderMetrics() {
    const body = $("#evalBody");
    const m = state.metrics, names = Object.keys(m.models);
    const title = { cnn: "CNN only", geometric: "Geometry only", fused: "Fused (proposed)" };
    const best = names.reduce((a, b) => m.models[a].accuracy >= m.models[b].accuracy ? a : b);
    $("#evalSub").innerHTML = `${m.dataset}, ${m.test_samples.toLocaleString()} test images · generated ${m.generated.replace("T", " ")} · dlib found the face in ${pct(m.landmark_detection_rate)} of test crops.`;
    const cards = names.map(n => {
      const s = m.models[n];
      return `<div class="model-card ${n === best ? "best" : ""}"><h3>${title[n]}${n === best ? '<span class="tag">Best</span>' : ""}</h3>
        <div class="acc">${pct(s.accuracy)}</div><div class="muted">accuracy</div>
        <dl><dt>Macro precision</dt><dd>${pct(s.macro_precision)}</dd><dt>Macro recall</dt><dd>${pct(s.macro_recall)}</dd>
        <dt>Macro F1</dt><dd>${pct(s.macro_f1)}</dd><dt>Weighted F1</dt><dd>${pct(s.weighted_f1)}</dd>
        <dt>Parameters</dt><dd>${s.params.toLocaleString()}</dd><dt>CPU time per face</dt><dd>${fmt(s.latency_ms_per_face, 1)} ms</dd></dl></div>`;
    }).join("");
    const occ = Object.keys(m.occlusion || {});
    body.innerHTML = `<div class="model-row">${cards}</div>
      <div class="panel"><div class="panel-head"><h2>F1-score by emotion</h2></div>${groupedBars(names.map(n => ({ name: title[n], vals: EMO.map(e => m.models[n].per_class[e].f1) })), EMO)}</div>
      <div class="grid-2">
        <div class="panel"><div class="panel-head"><h2>Confusion matrix</h2>
          <div class="seg" id="cmSeg">${names.map(n => `<button data-m="${n}" class="${n === best ? "on" : ""}">${title[n]}</button>`).join("")}</div></div>
          <div id="cmBox"></div></div>
        <div class="panel"><div class="panel-head"><h2>Occlusion robustness</h2><span class="muted">Accuracy with part of the face hidden</span></div>
          ${occ.length ? groupedBars(names.map(n => ({ name: title[n], vals: occ.map(k => m.occlusion[k][n]) })), occ.map(k => ({ eyes: "Eyes hidden", mouth: "Mouth hidden", random: "Random patch" })[k]), 460, 300)
            : '<p class="muted">Run the evaluation with <code>--data</code> to include the occlusion test.</p>'}</div>
      </div>`;
    const showCm = n => { $("#cmBox").innerHTML = confusion(m.models[n].confusion); };
    showCm(best);
    body.querySelectorAll("#cmSeg button").forEach(b => b.addEventListener("click", () => {
      body.querySelectorAll("#cmSeg button").forEach(x => x.classList.toggle("on", x === b)); showCm(b.dataset.m);
    }));
  }
  function groupedBars(series, cats, W = 900, H = 250) {
    const L = 36, B = 34, T = 26, lg = Math.min(150, (W - L) / series.length);
    const pal = n => n.startsWith("CNN") ? "#9FB3C8" : n.startsWith("Geometry") ? "#E8A317" : "#1D4E89";
    const gw = (W - L) / cats.length, bw = Math.min(26, gw * 0.8 / series.length);
    let s = `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img">`;
    for (let i = 0; i <= 4; i++) {
      const y = T + (H - T - B) * (1 - i / 4);
      s += `<line x1="${L}" x2="${W}" y1="${y}" y2="${y}" stroke="#E8EDF1"/><text x="${L - 6}" y="${y + 4}" text-anchor="end">${i * 25}%</text>`;
    }
    cats.forEach((c, ci) => {
      const cx = L + gw * ci + gw / 2;
      series.forEach((se, si) => {
        const v = se.vals[ci] || 0, h = (H - T - B) * v, x = cx + (si - (series.length - 1) / 2) * (bw + 3) - bw / 2;
        s += `<rect x="${x}" y="${H - B - h}" width="${bw}" height="${h}" rx="3" fill="${pal(se.name)}"><title>${se.name}: ${pct(v)}</title></rect>`;
      });
      s += `<text x="${cx}" y="${H - 12}" text-anchor="middle">${c}</text>`;
    });
    series.forEach((se, si) => {
      s += `<rect x="${L + si * lg}" y="4" width="10" height="10" rx="2" fill="${pal(se.name)}"/><text x="${L + si * lg + 16}" y="13">${se.name}</text>`;
    });
    return s + "</svg>";
  }
  function confusion(cm) {
    const rows = cm.map(r => { const t = r.reduce((a, b) => a + b, 0) || 1; return r.map(v => v / t); });
    return `<table class="cm"><tr><th></th>${EMO.map(e => `<th>${e.slice(0, 3)}</th>`).join("")}</tr>${rows.map((r, i) =>
      `<tr><th class="r">${EMO[i]}</th>${r.map((v, j) => `<td title="${cm[i][j]} images" style="background:rgba(29,78,137,${0.06 + v * 0.94});color:${v > 0.45 ? "#fff" : "#16212C"}">${Math.round(v * 100)}</td>`).join("")}</tr>`).join("")}</table>
      <div class="cm-axis">Rows: true emotion · Columns: predicted · Values: % of each true class</div>`;
  }

  // ------------------------------------------------------------------ init
  $("#gapRows").innerHTML = GAPS.map(([g, r]) => `<tr><td>${g}</td><td>${r}</td></tr>`).join("");
  route();
  loadStatus();
})();
