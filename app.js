// portfolio-config.json is the single source of truth for all content.
// These defaults exist only so a missing/partial config can never crash the page.
const DEFAULTS = {
  name: "Your Name",
  initials: "",
  photo: "",
  status_badge: "",
  greeting: "",
  tagline: "",
  affiliation: "",
  location: "",
  bio: "",
  about: {},
  currently: [],
  links: { github: "", linkedin: "", x: "", email: "", resume: "" },
  featured_project: {
    title: "",
    tag: "",
    summary: "",
    demo_path: "",
    walkthrough_path: "",
    code_path: "",
    stack: [],
    highlights: [],
  },
  foundations: [],
  reading_notes: [],
};

const isStr = (v) => typeof v === "string" && v.trim() !== "";

function mergeConfig(raw) {
  const src = raw && typeof raw === "object" && !Array.isArray(raw) ? raw : {};
  const cfg = { ...DEFAULTS, ...src };
  cfg.about = { ...DEFAULTS.about, ...(src.about || {}) };
  cfg.links = { ...DEFAULTS.links, ...(src.links || {}) };
  cfg.featured_project = {
    ...DEFAULTS.featured_project,
    ...(src.featured_project || {}),
  };
  for (const key of ["currently", "foundations", "reading_notes"]) {
    if (!Array.isArray(cfg[key])) cfg[key] = DEFAULTS[key];
  }
  for (const key of ["stack", "highlights"]) {
    if (!Array.isArray(cfg.featured_project[key])) {
      cfg.featured_project[key] = DEFAULTS.featured_project[key];
    }
  }
  if (!isStr(cfg.links.x) && isStr(src.links?.X)) cfg.links.x = src.links.X;
  return cfg;
}

const storage = {
  get(key) {
    try {
      return window.localStorage.getItem(key);
    } catch {
      return null;
    }
  },
  set(key, value) {
    try {
      window.localStorage.setItem(key, value);
    } catch {
      /* private mode: theme just won't persist */
    }
  },
};

// ---------- Deterministic Math & Simulation (matches Project 1) ----------
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const sigmoid = (x) =>
  x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
const logit = (p) => {
  const pc = clamp(p, 1e-12, 1 - 1e-12);
  return Math.log(pc / (1 - pc));
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

const DATASET = (() => {
  const rng = mulberry32(42);
  const probs = [];
  const outcomes = [];
  for (let i = 0; i < 700; i++) {
    const z = 0.65 + 1.35 * randn(rng);
    const pTrue = sigmoid(z);
    probs.push(sigmoid(z / 0.42));
    outcomes.push(rng() < pTrue ? 1 : 0);
  }
  return { probs, outcomes };
})();

const GATE_QUERIES = (() => {
  const rng = mulberry32(101);
  const items = [];
  for (let i = 0; i < 120; i++) {
    const z = 0.55 + 1.25 * randn(rng);
    const conf = clamp(sigmoid(z), 0.04, 0.97);
    const correct = rng() < conf ? 1 : 0;
    const jitter = rng();
    items.push({ conf, correct, jitter });
  }
  return items;
})();

// Shared layout & metric constants (single definition — draw + input handlers)
const CAL_PAD = { l: 44, r: 22, t: 22, b: 36 };
const GATE_PAD = { l: 22, r: 22, t: 28, b: 36 };
const ECE_GOOD = 0.06;
const ECE_BAD = 0.1;

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function evalAtTemp(T) {
  const nBins = 10;
  const counts = Array(nBins).fill(0);
  const sumP = Array(nBins).fill(0);
  const sumY = Array(nBins).fill(0);
  let nll = 0;
  let totalY = 0;

  for (let i = 0; i < DATASET.probs.length; i++) {
    const p = sigmoid(logit(DATASET.probs[i]) / T);
    const y = DATASET.outcomes[i];
    const m = Math.min(nBins - 1, Math.max(0, Math.floor(p * nBins)));
    counts[m]++;
    sumP[m] += p;
    sumY[m] += y;
    totalY += y;
    const pc = clamp(p, 1e-12, 1 - 1e-12);
    nll -= y * Math.log(pc) + (1 - y) * Math.log(1 - pc);
  }

  let ece = 0;
  const points = [];
  for (let m = 0; m < nBins; m++) {
    if (counts[m] > 0) {
      const conf = sumP[m] / counts[m];
      const acc = sumY[m] / counts[m];
      ece += (counts[m] / DATASET.probs.length) * Math.abs(acc - conf);
      points.push({ conf, acc, count: counts[m] });
    }
  }

  return {
    acc: totalY / DATASET.probs.length,
    ece,
    nll: nll / DATASET.probs.length,
    points,
  };
}

function setupCanvas(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(280, Math.floor(rect.width));
  const h = Math.max(220, Math.floor(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function roundRectPath(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, rad);
    return;
  }
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

// ---------- Instrument A: Calibration Curve ----------
let targetT = 1.0;
let displayT = 1.0;
let calHover = null;

function drawCalibrationCanvas() {
  const canvas = document.getElementById("cal-canvas");
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const pad = CAL_PAD;
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const xS = (v) => pad.l + v * pw;
  const yS = (v) => pad.t + (1 - v) * ph;

  const borderCol = cssVar("--border");
  const mutedCol = cssVar("--text-muted");
  const textCol = cssVar("--text");
  const cyanCol = cssVar("--cyan");
  const emeraldCol = cssVar("--emerald");
  const coralCol = cssVar("--coral");

  ctx.lineWidth = 1;
  ctx.font = `11px ${cssVar("--font-mono")}`;
  for (let i = 0; i <= 4; i++) {
    const v = i * 0.25;
    const y = yS(v);
    const x = xS(v);

    ctx.strokeStyle = borderCol;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + pw, y);
    ctx.moveTo(x, pad.t);
    ctx.lineTo(x, pad.t + ph);
    ctx.stroke();

    ctx.fillStyle = mutedCol;
    ctx.textAlign = "right";
    ctx.fillText(`${Math.round(v * 100)}%`, pad.l - 7, y + 4);
    ctx.textAlign = "center";
    ctx.fillText(`${Math.round(v * 100)}%`, x, pad.t + ph + 16);
  }

  ctx.save();
  ctx.setLineDash([5, 5]);
  ctx.strokeStyle = mutedCol;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(xS(0), yS(0));
  ctx.lineTo(xS(1), yS(1));
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = mutedCol;
  ctx.textAlign = "left";
  ctx.fillText("Ideal calibration (y = x)", xS(0.05), yS(0.92));

  const res = evalAtTemp(displayT);
  const pts = res.points;

  if (pts.length >= 2) {
    const isCalibrated = res.ece < ECE_GOOD;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(xS(pts[0].conf), yS(pts[0].acc));
    for (let i = 1; i < pts.length; i++) {
      ctx.lineTo(xS(pts[i].conf), yS(pts[i].acc));
    }
    for (let i = pts.length - 1; i >= 0; i--) {
      ctx.lineTo(xS(pts[i].conf), yS(pts[i].conf));
    }
    ctx.closePath();
    ctx.fillStyle = isCalibrated
      ? "rgba(52, 211, 153, 0.14)"
      : "rgba(248, 113, 113, 0.16)";
    ctx.fill();
    ctx.restore();

    ctx.save();
    ctx.strokeStyle = isCalibrated ? emeraldCol : cyanCol;
    ctx.lineWidth = 2.5;
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(xS(pts[0].conf), yS(pts[0].acc));
    for (let i = 1; i < pts.length; i++) {
      const prev = pts[i - 1];
      const curr = pts[i];
      const cx = xS((prev.conf + curr.conf) / 2);
      ctx.bezierCurveTo(
        cx,
        yS(prev.acc),
        cx,
        yS(curr.acc),
        xS(curr.conf),
        yS(curr.acc)
      );
    }
    ctx.stroke();
    ctx.restore();

    for (const p of pts) {
      const r = clamp(2.8 + Math.sqrt(p.count) * 0.28, 3, 6.2);
      ctx.beginPath();
      ctx.arc(xS(p.conf), yS(p.acc), r, 0, Math.PI * 2);
      ctx.fillStyle = isCalibrated ? emeraldCol : cyanCol;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = cssVar("--bg");
      ctx.stroke();
    }
  }

  if (calHover && pts.length > 0) {
    let nearest = pts[0];
    let bestDist = Infinity;
    for (const p of pts) {
      const d = Math.abs(p.conf - calHover.xNorm);
      if (d < bestDist) {
        bestDist = d;
        nearest = p;
      }
    }
    const nx = xS(nearest.conf);
    const ny = yS(nearest.acc);

    ctx.save();
    ctx.strokeStyle = cssVar("--border-strong");
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(nx, pad.t);
    ctx.lineTo(nx, pad.t + ph);
    ctx.moveTo(pad.l, ny);
    ctx.lineTo(pad.l + pw, ny);
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.strokeStyle = coralCol;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(nx, ny);
    ctx.lineTo(nx, yS(nearest.conf));
    ctx.stroke();
    ctx.restore();

    ctx.beginPath();
    ctx.arc(nx, ny, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = textCol;
    ctx.fill();

    const gapPct = Math.round((nearest.acc - nearest.conf) * 100);
    const label = `Conf ${Math.round(nearest.conf * 100)}% → Actual ${Math.round(
      nearest.acc * 100
    )}% (${gapPct >= 0 ? "+" : ""}${gapPct}%)`;
    const boxW = Math.min(250, ctx.measureText(label).width + 18);
    const boxX = clamp(nx - boxW / 2, pad.l + 4, pad.l + pw - boxW - 4);
    const boxY = ny < pad.t + 46 ? ny + 12 : ny - 34;

    ctx.fillStyle = cssVar("--bg-elevated");
    ctx.strokeStyle = cssVar("--border-strong");
    ctx.lineWidth = 1;
    roundRectPath(ctx, boxX, boxY, boxW, 24, 6);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = textCol;
    ctx.textAlign = "left";
    ctx.fillText(label, boxX + 9, boxY + 15.5);
  }

  ctx.fillStyle = mutedCol;
  ctx.textAlign = "center";
  ctx.fillText("Stated Model Confidence", pad.l + pw / 2, h - 5);

  const eceEl = document.getElementById("tele-ece");
  eceEl.textContent = res.ece.toFixed(4);
  eceEl.className = `tele-val ${
    res.ece < ECE_GOOD ? "good" : res.ece > ECE_BAD ? "bad" : ""
  }`;
  document.getElementById("tele-acc").textContent = `${(res.acc * 100).toFixed(1)}%`;
  document.getElementById("tele-nll").textContent = res.nll.toFixed(4);
}

// ---------- Instrument B: Selective Abstention Gate ----------
let currentTau = 0.58;
let draggingGate = false;

function drawGateCanvas() {
  const canvas = document.getElementById("gate-canvas");
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const pad = GATE_PAD;
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const xS = (c) => pad.l + c * pw;
  const xGate = xS(currentTau);

  const mutedCol = cssVar("--text-muted");
  const emeraldCol = cssVar("--emerald");
  const coralCol = cssVar("--coral");
  const cyanCol = cssVar("--cyan");

  ctx.fillStyle = "rgba(128, 128, 128, 0.08)";
  ctx.fillRect(pad.l, pad.t, Math.max(0, xGate - pad.l), ph);

  const midY = pad.t + ph * 0.52;
  ctx.strokeStyle = cssVar("--border");
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(pad.l, midY);
  ctx.lineTo(pad.l + pw, midY);
  ctx.stroke();

  ctx.font = `10.5px ${cssVar("--font-mono")}`;
  ctx.fillStyle = mutedCol;
  ctx.textAlign = "left";
  ctx.fillText("CORRECT ANSWERS", pad.l + 4, pad.t + 12);
  ctx.fillText("WRONG / HALLUCINATED", pad.l + 4, midY + 14);

  let kept = 0;
  let keptCorrect = 0;
  let totalWrong = 0;
  let caughtWrong = 0;

  for (const q of GATE_QUERIES) {
    const accepted = q.conf >= currentTau;
    if (!q.correct) totalWrong++;
    if (accepted) {
      kept++;
      if (q.correct) keptCorrect++;
    } else if (!q.correct) {
      caughtWrong++;
    }

    const cx = xS(q.conf);
    const cy = q.correct
      ? pad.t + 22 + q.jitter * (midY - pad.t - 32)
      : midY + 22 + q.jitter * (pad.t + ph - midY - 30);

    ctx.beginPath();
    ctx.arc(cx, cy, accepted ? 4.2 : 3.2, 0, Math.PI * 2);
    if (accepted) {
      ctx.fillStyle = q.correct ? emeraldCol : coralCol;
      ctx.globalAlpha = 0.92;
    } else {
      ctx.fillStyle = mutedCol;
      ctx.globalAlpha = 0.3;
    }
    ctx.fill();
    ctx.globalAlpha = 1;
  }

  ctx.save();
  ctx.strokeStyle = cyanCol;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(xGate, pad.t - 4);
  ctx.lineTo(xGate, pad.t + ph + 4);
  ctx.stroke();

  const pillW = 54;
  const pillX = clamp(xGate - pillW / 2, pad.l, pad.l + pw - pillW);
  ctx.fillStyle = cyanCol;
  roundRectPath(ctx, pillX, 4, pillW, 19, 5);
  ctx.fill();

  ctx.fillStyle = "#08090a";
  ctx.font = `600 10.5px ${cssVar("--font-mono")}`;
  ctx.textAlign = "center";
  ctx.fillText(`τ=${currentTau.toFixed(2)}`, pillX + pillW / 2, 17);
  ctx.restore();

  ctx.fillStyle = mutedCol;
  ctx.font = `11px ${cssVar("--font-mono")}`;
  ctx.textAlign = "center";
  for (let i = 0; i <= 4; i++) {
    const v = i * 0.25;
    ctx.fillText(`${Math.round(v * 100)}%`, xS(v), pad.t + ph + 18);
  }
  ctx.fillText("Query Confidence (Left = Abstained, Right = Answered)", pad.l + pw / 2, h - 5);

  const cov = kept / GATE_QUERIES.length;
  const selAcc = kept > 0 ? keptCorrect / kept : 1;
  document.getElementById("tele-cov").textContent = `${Math.round(cov * 100)}%`;
  document.getElementById("tele-sel-acc").textContent = `${(selAcc * 100).toFixed(1)}%`;
  document.getElementById("tele-caught").textContent = `${caughtWrong} / ${totalWrong}`;
}

let animRunning = false;
function scheduleCalAnim() {
  if (animRunning) return;
  animRunning = true;
  function tick() {
    const diff = targetT - displayT;
    if (Math.abs(diff) < 0.002) {
      displayT = targetT;
      drawCalibrationCanvas();
      animRunning = false;
      return;
    }
    displayT += diff * 0.22;
    drawCalibrationCanvas();
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

// ---------- DOM helpers (no innerHTML for config-sourced content) ----------
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function emptyEl(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function renderLinks(container, defs) {
  emptyEl(container);
  for (const [label, href, primary] of defs) {
    if (!isStr(href)) continue;
    const a = el("a", primary ? "btn btn-primary" : "btn", label);
    a.href = href;
    if (!href.startsWith("#") && !href.startsWith("mailto:")) {
      a.target = "_blank";
      a.rel = "noopener noreferrer";
    }
    container.appendChild(a);
  }
}

// ---------- Populate Page ----------
function renderPortrait(cfg) {
  const container = document.getElementById("portrait-media");
  emptyEl(container);
  const name = isStr(cfg.name) ? cfg.name : "";
  const initials = isStr(cfg.initials)
    ? cfg.initials
    : name
        .split(/\s+/)
        .map((w) => w[0] || "")
        .join("")
        .slice(0, 2)
        .toUpperCase();

  const renderPlaceholder = () => {
    emptyEl(container);
    const ph = el("div", "portrait-placeholder");
    ph.appendChild(el("div", "monogram-ring", initials || "?"));
    ph.appendChild(el("div", "photo-hint", "Portrait coming soon"));
    container.appendChild(ph);
  };

  if (isStr(cfg.photo)) {
    const img = document.createElement("img");
    img.src = cfg.photo;
    img.alt = `${name} portrait`;
    img.onerror = renderPlaceholder;
    container.appendChild(img);
  } else {
    renderPlaceholder();
  }
}

function renderPage(cfg) {
  document.title = `${cfg.name} — Personal Portfolio`;
  document.getElementById("nav-name").textContent = cfg.name;
  document.getElementById("hero-status").textContent = cfg.status_badge;
  document.getElementById("hero-greeting").textContent =
    cfg.greeting || `Hi, I'm ${cfg.name}.`;
  document.getElementById("hero-tagline").textContent = cfg.tagline;
  document.getElementById("hero-bio").textContent = cfg.bio;
  document.getElementById("portrait-name").textContent = cfg.name;
  document.getElementById("portrait-affiliation").textContent = [
    cfg.affiliation,
    cfg.location,
  ]
    .filter(isStr)
    .join(" · ");
  document.getElementById("footer-name").textContent = cfg.name;

  renderPortrait(cfg);

  const emailHref = isStr(cfg.links.email)
    ? cfg.links.email.startsWith("mailto:")
      ? cfg.links.email
      : `mailto:${cfg.links.email}`
    : "";

  renderLinks(document.getElementById("hero-links"), [
    ["About Me ↓", "#about", true],
    ["View Project ↓", "#projects", false],
    ["GitHub ↗", cfg.links.github, false],
    ["X ↗", cfg.links.x, false],
    ["Email", emailHref, false],
  ]);

  document.getElementById("about-who").textContent = cfg.about.who_i_am || "";
  document.getElementById("about-pursuing").textContent =
    cfg.about.what_im_pursuing || "";
  document.getElementById("about-projects").textContent =
    cfg.about.what_projects_are_about || "";

  const strip = document.getElementById("currently-strip");
  emptyEl(strip);
  for (const item of cfg.currently) {
    const box = el("div", "current-item");
    box.appendChild(el("div", "current-label", item.label || ""));
    box.appendChild(el("div", "current-val", item.value || ""));
    strip.appendChild(box);
  }

  const chips = document.getElementById("foundations-chips");
  emptyEl(chips);
  for (const f of cfg.foundations) {
    chips.appendChild(el("span", "chip", f));
  }

  const fp = cfg.featured_project;
  document.getElementById("proj-tag").textContent = fp.tag || "";
  document.getElementById("proj-title").textContent = fp.title || "";
  document.getElementById("proj-summary").textContent = fp.summary || "";

  const stack = document.getElementById("proj-stack");
  emptyEl(stack);
  for (const s of fp.stack) {
    stack.appendChild(el("span", "stack-pill", s));
  }

  const highlights = document.getElementById("proj-highlights");
  emptyEl(highlights);
  for (const h of fp.highlights) {
    highlights.appendChild(el("li", "", h));
  }

  const setCta = (id, href) => {
    const a = document.getElementById(id);
    if (isStr(href)) {
      a.href = href;
      a.hidden = false;
    } else {
      a.hidden = true;
    }
  };
  setCta("cta-demo", fp.demo_path);
  setCta("cta-walkthrough", fp.walkthrough_path);
  setCta("cta-code", fp.code_path);

  const reading = document.getElementById("reading-table");
  emptyEl(reading);
  for (const r of cfg.reading_notes) {
    const row = el("div", "reading-row");
    row.appendChild(el("div", "r-cite", r.citation || ""));
    row.appendChild(el("div", "r-title", r.title || ""));
    row.appendChild(el("div", "r-takeaway", r.takeaway || ""));
    reading.appendChild(row);
  }

  renderLinks(document.getElementById("contact-links"), [
    ["Email Me", emailHref, true],
    ["GitHub ↗", cfg.links.github, false],
    ["LinkedIn ↗", cfg.links.linkedin, false],
    ["X ↗", cfg.links.x, false],
    ["Resume / CV", cfg.links.resume, false],
  ]);
}

function bindEvents() {
  const tempSlider = document.getElementById("temp-slider");
  const tempReadout = document.getElementById("temp-readout");
  const presetBtns = document.querySelectorAll(".preset-btn");

  const setTemperature = (val) => {
    targetT = clamp(val, 0.45, 3.8);
    tempSlider.value = targetT.toFixed(2);
    tempReadout.textContent = targetT.toFixed(2);
    presetBtns.forEach((b) => {
      const active =
        Math.abs(parseFloat(b.dataset.temp) - targetT) < 0.03;
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    });
    scheduleCalAnim();
  };

  tempSlider.addEventListener("input", (e) =>
    setTemperature(parseFloat(e.target.value))
  );
  presetBtns.forEach((btn) =>
    btn.addEventListener("click", () =>
      setTemperature(parseFloat(btn.dataset.temp))
    )
  );

  const calCanvas = document.getElementById("cal-canvas");
  calCanvas.addEventListener("pointermove", (e) => {
    const rect = calCanvas.getBoundingClientRect();
    const xNorm = clamp(
      (e.clientX - rect.left - CAL_PAD.l) /
        (rect.width - CAL_PAD.l - CAL_PAD.r),
      0,
      1
    );
    calHover = { xNorm };
    drawCalibrationCanvas();
  });
  calCanvas.addEventListener("pointerleave", () => {
    calHover = null;
    drawCalibrationCanvas();
  });

  const tauSlider = document.getElementById("tau-slider");
  const tauReadout = document.getElementById("tau-readout");
  const setTau = (val) => {
    currentTau = clamp(val, 0, 0.92);
    tauSlider.value = currentTau.toFixed(2);
    tauReadout.textContent = currentTau.toFixed(2);
    drawGateCanvas();
  };
  tauSlider.addEventListener("input", (e) => setTau(parseFloat(e.target.value)));

  const gateCanvas = document.getElementById("gate-canvas");
  const updateGateFromPointer = (clientX) => {
    const rect = gateCanvas.getBoundingClientRect();
    const norm =
      (clientX - rect.left - GATE_PAD.l) /
      (rect.width - GATE_PAD.l - GATE_PAD.r);
    setTau(norm);
  };
  gateCanvas.addEventListener("pointerdown", (e) => {
    draggingGate = true;
    gateCanvas.setPointerCapture(e.pointerId);
    updateGateFromPointer(e.clientX);
  });
  gateCanvas.addEventListener("pointermove", (e) => {
    if (draggingGate) updateGateFromPointer(e.clientX);
  });
  const endGateDrag = () => {
    draggingGate = false;
  };
  gateCanvas.addEventListener("pointerup", endGateDrag);
  gateCanvas.addEventListener("pointercancel", endGateDrag);

  const themeBtn = document.getElementById("theme-toggle");
  const applyThemeButton = (theme) => {
    const toLight = theme !== "light";
    themeBtn.textContent = toLight ? "Light" : "Dark";
    themeBtn.setAttribute(
      "aria-label",
      `Switch to ${toLight ? "light" : "dark"} theme`
    );
  };
  const currentTheme =
    document.documentElement.getAttribute("data-theme") === "light"
      ? "light"
      : "dark";
  applyThemeButton(currentTheme);
  themeBtn.addEventListener("click", () => {
    const next =
      document.documentElement.getAttribute("data-theme") === "dark"
        ? "light"
        : "dark";
    document.documentElement.setAttribute("data-theme", next);
    storage.set("portfolio-theme", next);
    applyThemeButton(next);
    drawCalibrationCanvas();
    drawGateCanvas();
  });

  let resizeTimer = 0;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      drawCalibrationCanvas();
      drawGateCanvas();
    }, 100);
  });
}

async function init() {
  bindEvents();
  drawCalibrationCanvas();
  drawGateCanvas();

  let config = DEFAULTS;
  try {
    const resp = await fetch("./portfolio-config.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    config = mergeConfig(await resp.json());
  } catch (err) {
    console.warn(
      "portfolio-config.json could not be loaded — using built-in fallbacks.",
      err
    );
    config = mergeConfig(null);
  }

  renderPage(config);
}

init();
