const DEFAULT_CONFIG = {
  name: "Sarthak Rimal",
  initials: "SR",
  photo: "",
  status_badge: "AI Safety & Evaluation · Open to Research Fellowships",
  greeting: "Hi, I'm Sarthak.",
  tagline:
    "Computer Engineering undergraduate exploring the intersection of mathematics, code, and AI safety.",
  affiliation: "Your University · Department of Computer Engineering",
  location: "Biratnagar, Nepal",
  bio: "I'm Third Year Computer Engineering student who enjoys turning mathematical ideas into clear, working code. Lately, I've been diving into AI evaluations and safety—building small, transparent experiments I can understand and explain from first principles.",
  about: {
    who_i_am:
      "I'm in my 5th semester of B.E. Computer Engineering. My favorite part of CS is where probability, linear algebra, and clean programming meet—understanding not just how to call a library, but why the math underneath works.",
    what_im_pursuing:
      "I'm currently studying foundational AI safety and evaluation methods as I prepare for research fellowship applications. Rather than rushing through dozens of papers, I focus on learning one core concept deeply at a time.",
    what_projects_are_about:
      "My projects are small, reproducible experiments paired with interactive browser visuals. Each one takes a real question in AI reliability—like overconfident predictions or small-benchmark noise—and tests it transparently from scratch.",
  },
  currently: [
    { label: "Studying", value: "Statistical AI Evals, Calibration & Alignment Basics" },
    { label: "Building", value: "Interactive math-first Python & Canvas experiments" },
    { label: "Goal", value: "AI Safety / ML Research Fellowship (2027)" },
  ],
  links: {
    github: "https://github.com/Sarthak653",
    linkedin: "https://www.linkedin.com/in/thesarthakrimal/",
    X: "https://x.com/thesarthakrimal",
    email: "sarthakrimal653@gmail.com",
    resume: "",
  },
  featured_project: {
    title: "Eval Calibration & Selective Abstention",
    tag: "Project 01 · AI Evals & Reliability",
    summary:
      "When an AI says it is 90% sure, how often is it actually right? This project builds calibration metrics, temperature scaling, an abstention gate, and honest small-sample error bars from scratch in NumPy.",
    demo_path: "../projects/01-eval-calibration/demo/index.html",
    walkthrough_path: "../projects/01-eval-calibration/MATH_WALKTHROUGH.md",
    code_path: "../projects/01-eval-calibration/src/calibration_eval/metrics.py",
    stack: ["Python", "NumPy", "Probability", "HTML5 Canvas", "unittest"],
    highlights: [
      "Shows how two models with identical 62.7% accuracy can have wildly different reliability (ECE 0.043 vs. 0.138).",
      "Implements post-hoc temperature scaling from scratch, cutting ECE from 0.1383 to 0.0455.",
      "Demonstrates confidence-gated abstention and paired bootstrap error bars on small benchmarks.",
    ],
  },
  foundations: [
    "Probability & Statistics",
    "Linear Algebra",
    "Calculus & Optimization",
    "Data Structures & Algorithms",
    "Python & NumPy",
    "Git & Unit Testing",
  ],
  reading_notes: [
    {
      citation: "Guo et al. (2017)",
      title: "On Calibration of Modern Neural Networks",
      takeaway:
        "Why neural networks become overconfident and how scalar temperature T calibrates probabilities.",
    },
    {
      citation: "Murphy (1973)",
      title: "A New Vector Partition of the Probability Score",
      takeaway:
        "Separating calibration (Reliability) from ranking power (Resolution) via Brier decomposition.",
    },
    {
      citation: "Geifman & El-Yaniv (2017)",
      title: "Selective Classification for Deep Neural Networks",
      takeaway:
        "Trading coverage for lower error risk using confidence-based abstention curves.",
    },
    {
      citation: "Miller (2024)",
      title: "Adding Error Bars to Evals",
      takeaway:
        "Why small LLM benchmarks need Wilson intervals and paired bootstrap resampling.",
    },
  ],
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

// ---------- Instrument A: Calibration Curve ----------
let targetT = 1.0;
let displayT = 1.0;
let calHover = null;

function drawCalibrationCanvas() {
  const canvas = document.getElementById("cal-canvas");
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const pad = { l: 44, r: 22, t: 22, b: 36 };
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
    const isCalibrated = res.ece < 0.06;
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
    ctx.beginPath();
    ctx.roundRect(boxX, boxY, boxW, 24, 6);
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
  eceEl.className = `tele-val ${res.ece < 0.06 ? "good" : res.ece > 0.1 ? "bad" : ""}`;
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

  const pad = { l: 22, r: 22, t: 28, b: 36 };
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
  ctx.beginPath();
  ctx.roundRect(pillX, 4, pillW, 19, 5);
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

// ---------- Populate Page ----------
function renderPortrait(cfg) {
  const container = document.getElementById("portrait-media");
  const initials = cfg.initials || cfg.name.split(" ").map((w) => w[0]).join("").slice(0, 2).toUpperCase();

  const renderPlaceholder = () => {
    container.innerHTML = `
      <div class="portrait-placeholder">
        <div class="monogram-ring">${initials}</div>
        <div class="photo-hint">Add your photo path in portfolio-config.json</div>
      </div>
    `;
  };

  if (cfg.photo && cfg.photo.trim()) {
    const img = document.createElement("img");
    img.src = cfg.photo;
    img.alt = `${cfg.name} portrait`;
    img.onerror = renderPlaceholder;
    container.innerHTML = "";
    container.appendChild(img);
  } else {
    renderPlaceholder();
  }
}

function renderPage(cfg) {
  document.title = `${cfg.name} — Personal Portfolio`;
  document.getElementById("nav-name").textContent = cfg.name;
  document.getElementById("hero-status").textContent = cfg.status_badge;
  document.getElementById("hero-greeting").textContent = cfg.greeting || `Hi, I'm ${cfg.name}.`;
  document.getElementById("hero-tagline").textContent = cfg.tagline;
  document.getElementById("hero-bio").textContent = cfg.bio;
  document.getElementById("portrait-name").textContent = cfg.name;
  document.getElementById("portrait-affiliation").textContent = `${cfg.affiliation} · ${cfg.location}`;
  document.getElementById("footer-name").textContent = cfg.name;

  renderPortrait(cfg);

  const normalizeEmail = (val) => {
    if (!val || !val.trim()) return "";
    const trimmed = val.trim();
    return trimmed.startsWith("mailto:") ? trimmed : `mailto:${trimmed}`;
  };

  const emailHref = normalizeEmail(cfg.links?.email);
  const xHref = cfg.links?.X || cfg.links?.x || "";

  const heroActions = [
    ["About Me ↓", "#about", true],
    ["View Project ↓", "#projects", false],
    ["GitHub ↗", cfg.links?.github, false],
    ["X ↗", xHref, false],
    ["Email", emailHref, false],
  ];
  document.getElementById("hero-links").innerHTML = heroActions
    .filter(([, href]) => Boolean(href && href.trim()))
    .map(([label, href, primary]) => {
      const ext =
        href.startsWith("#") || href.startsWith("mailto:")
          ? ""
          : ' target="_blank" rel="noopener noreferrer"';
      return `<a class="btn ${primary ? "btn-primary" : ""}" href="${href}"${ext}>${label}</a>`;
    })
    .join("");

  document.getElementById("about-who").textContent = cfg.about.who_i_am;
  document.getElementById("about-pursuing").textContent = cfg.about.what_im_pursuing;
  document.getElementById("about-projects").textContent = cfg.about.what_projects_are_about;

  document.getElementById("currently-strip").innerHTML = (cfg.currently || [])
    .map(
      (item) => `
      <div class="current-item">
        <div class="current-label">${item.label}</div>
        <div class="current-val">${item.value}</div>
      </div>
    `
    )
    .join("");

  document.getElementById("foundations-chips").innerHTML = (cfg.foundations || [])
    .map((f) => `<span class="chip">${f}</span>`)
    .join("");

  const fp = cfg.featured_project;
  document.getElementById("proj-tag").textContent = fp.tag;
  document.getElementById("proj-title").textContent = fp.title;
  document.getElementById("proj-summary").textContent = fp.summary;
  document.getElementById("proj-stack").innerHTML = (fp.stack || [])
    .map((s) => `<span class="stack-pill">${s}</span>`)
    .join("");
  document.getElementById("proj-highlights").innerHTML = (fp.highlights || [])
    .map((h) => `<li>${h}</li>`)
    .join("");
  document.getElementById("cta-demo").href = fp.demo_path;
  document.getElementById("cta-walkthrough").href = fp.walkthrough_path;
  document.getElementById("cta-code").href = fp.code_path;

  document.getElementById("reading-table").innerHTML = (cfg.reading_notes || [])
    .map(
      (r) => `
      <div class="reading-row">
        <div class="r-cite">${r.citation}</div>
        <div class="r-title">${r.title}</div>
        <div class="r-takeaway">${r.takeaway}</div>
      </div>
    `
    )
    .join("");

  const contactDefs = [
    ["Email Me", emailHref, true],
    ["GitHub ↗", cfg.links?.github, false],
    ["LinkedIn ↗", cfg.links?.linkedin, false],
    ["X ↗", xHref, false],
    ["Resume / CV", cfg.links?.resume, false],
  ];
  document.getElementById("contact-links").innerHTML = contactDefs
    .filter(([, href]) => Boolean(href && href.trim()))
    .map(([label, href, primary]) => {
      const ext = href.startsWith("mailto:") ? "" : ' target="_blank" rel="noopener noreferrer"';
      return `<a class="btn ${primary ? "btn-primary" : ""}" href="${href}"${ext}>${label}</a>`;
    })
    .join("");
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
      b.classList.toggle("active", Math.abs(parseFloat(b.dataset.temp) - targetT) < 0.03);
    });
    scheduleCalAnim();
  };

  tempSlider.addEventListener("input", (e) => setTemperature(parseFloat(e.target.value)));
  presetBtns.forEach((btn) =>
    btn.addEventListener("click", () => setTemperature(parseFloat(btn.dataset.temp)))
  );

  const calCanvas = document.getElementById("cal-canvas");
  calCanvas.addEventListener("pointermove", (e) => {
    const rect = calCanvas.getBoundingClientRect();
    const padL = 44;
    const padR = 22;
    const xNorm = clamp((e.clientX - rect.left - padL) / (rect.width - padL - padR), 0, 1);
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
    const pad = 22;
    const norm = (clientX - rect.left - pad) / (rect.width - pad * 2);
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
  gateCanvas.addEventListener("pointerup", () => {
    draggingGate = false;
  });

  const saved = localStorage.getItem("portfolio-theme");
  const initial = saved === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", initial);
  const themeBtn = document.getElementById("theme-toggle");
  themeBtn.textContent = initial === "dark" ? "Light" : "Dark";
  themeBtn.addEventListener("click", () => {
    const next =
      document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("portfolio-theme", next);
    themeBtn.textContent = next === "dark" ? "Light" : "Dark";
    drawCalibrationCanvas();
    drawGateCanvas();
  });

  window.addEventListener("resize", () => {
    drawCalibrationCanvas();
    drawGateCanvas();
  });
}

async function init() {
  let config = DEFAULT_CONFIG;
  try {
    const resp = await fetch("../portfolio-config.json");
    if (resp.ok) config = await resp.json();
  } catch (_) {}

  renderPage(config);
  bindEvents();
  drawCalibrationCanvas();
  drawGateCanvas();
}

init();
