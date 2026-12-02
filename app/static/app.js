import { NeuralSignal3D } from "/static/neural3d.js";

(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

  const BUDGETS = ["0", "16", "64", "256"];
  let META = null;
  let DS = {};

  const D = {
    dataset: "vi_sms",
    stem: "opus_1",
    budget: "0",
    mode: "standard",
    muted: [],
    text: "",
    idx: 0,
    gt: null,
    curated: [],
  };

  const C = {
    dataset: "vi_sms",
    idx: null,
    gt: null,
    loaded: false,
  };

  const AUTO = { running: false, step: 0, total: 10, timer: null, duration: 8500 };
  let N3D = null;

  const STEP_SPOTLIGHTS = [
    ["d-preds", "d-cues-box"],          // 1: Zero-label VI SMS audit
    ["d-controls-bar", "d-preds", "d-cues-box"], // 2: Zero <url> in W1
    ["d-input-box", "d-preds"],         // 3: [TB] notice before pruning
    ["d-controls-bar", "d-preds"],      // 4: Zero top-6 carrier terms
    ["d-controls-bar", "d-preds", "d-units-box"], // 5: neon_comp_1 ReLU circuits
    ["d-controls-bar", "d-units-box"],  // 6: 64 labels weight shifts
    ["d-input-box", "d-preds"],         // 7: Vietnamese stripped accents
    ["d-cues-box", "d-preds"],          // 8: Bigram diacritic cloning
    ["d-preds", "d-units-box"],         // 9: AG News 4-class
    ["d-preds", "d-cues-box"],          // 10: Banking77 77-class
  ];

  const get = async (u) => (await fetch(u)).json();
  const post = async (u, b) => (await fetch(u, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(b),
  })).json();

  function fillDrafts(el, dsId, selected) {
    el.innerHTML = "";
    for (const [grp, stems] of Object.entries(DS[dsId].stem_groups)) {
      const og = document.createElement("optgroup");
      og.label = grp;
      for (const s of stems) {
        const o = document.createElement("option");
        o.value = s;
        o.textContent = s;
        if (s === selected) o.selected = true;
        og.appendChild(o);
      }
      el.appendChild(og);
    }
  }

  function fillModes(dsId, selected = "standard") {
    const isVi = DS[dsId].is_vi;
    const modes = [
      { id: "standard", label: "Standard (LLM-Written)" },
      { id: "ens3", label: "3-Family Ensemble" },
    ];
    if (dsId === "vi_sms") {
      modes.push(
        { id: "zero_url", label: "Surgical W1: Zero <url>" },
        { id: "zero_top6", label: "Surgical W1: Zero top-6 carrier" },
      );
    }
    if (isVi) {
      modes.push(
        { id: "nodiac", label: "Robustness: Strip diacritics" },
        { id: "nodiac_clone", label: "Strip diacritics + Bigram clone" },
        { id: "teencode", label: "Robustness: Teencode slang" },
      );
    }
    modes.push(
      { id: "tfidf_lr", label: "Baseline: TF-IDF Logistic Reg." },
      { id: "keyword_rules", label: "Baseline: LLM Keyword Rules" },
    );
    const el = $("d-mode");
    el.innerHTML = "";
    const valid = modes.some((m) => m.id === selected) ? selected : "standard";
    for (const m of modes) {
      const o = document.createElement("option");
      o.value = m.id;
      o.textContent = m.label;
      if (m.id === valid) o.selected = true;
      el.appendChild(o);
    }
    D.mode = valid;
  }

  function modeParams(mode) {
    let repair = "None (unmodified draft)";
    let perturb = "Original text";
    let clone = "Off (standard vocab)";
    let extraArm = "ens3";
    let primarySlot = 0; // 0 = written, 3 = extraArm

    if (mode === "zero_url") repair = "Zero <url> in W1";
    else if (mode === "zero_top6") repair = "Zero top-6 carrier terms in W1";
    else if (mode === "nodiac") perturb = "Strip Vietnamese diacritics";
    else if (mode === "nodiac_clone") {
      perturb = "Strip Vietnamese diacritics";
      clone = "Clone accented bigrams";
    } else if (mode === "teencode") perturb = "Teencode / SMS slang";
    else if (mode === "ens3") { extraArm = "ens3"; primarySlot = 3; }
    else if (mode === "tfidf_lr") { extraArm = "tfidf_lr"; primarySlot = 3; }
    else if (mode === "keyword_rules") { extraArm = "keyword_rules"; primarySlot = 3; }

    return { repair, perturb, clone, extraArm, primarySlot };
  }

  function setBudgetUI(val) {
    D.budget = val;
    $("d-budget").querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.val === val);
    });
  }

  function switchTab(tab) {
    document.querySelectorAll(".nav-tab").forEach((b) => {
      const on = b.dataset.tab === tab;
      b.classList.toggle("is-active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    $("view-demo").hidden = tab !== "demo";
    $("view-compare").hidden = tab !== "compare";
    if (tab === "compare" && !C.loaded) {
      C.loaded = true;
      syncCompareFromDemo();
    }
  }

  // =========================================================================
  // VIEW 1: DEMO
  // =========================================================================

  async function loadList(selectFirst = false) {
    const res = await get(`/api/curated?dataset=${encodeURIComponent(D.dataset)}&scheme=official`);
    D.curated = res.items || [];
    const sel = $("d-list");
    sel.innerHTML = `<option value="">Pick from test list (${D.curated.length})</option>`;
    for (const it of D.curated) {
      const o = document.createElement("option");
      o.value = String(it.idx);
      const tag = it.tag ? `[${it.tag}] ` : "";
      o.textContent = `${tag}#${it.idx} (${it.true_label}): ${it.snippet}`;
      sel.appendChild(o);
    }
    if (selectFirst && D.curated.length) {
      const first = D.curated[0];
      D.idx = first.idx;
      D.text = first.text;
      D.gt = first.true_idx;
      $("d-text").value = first.text;
      sel.value = String(first.idx);
    }
  }

  async function selectDataset(dsId, keepText = false) {
    D.dataset = dsId;
    D.stem = DS[dsId].default_stem;
    D.muted = [];
    $("d-dataset").value = dsId;
    fillDrafts($("d-stem"), dsId, D.stem);
    fillModes(dsId, "standard");
    await loadList(!keepText);
  }

  function renderDemo(res, primarySlot) {
    if (res.empty) {
      $("d-meta").textContent = "Type, paste, or pick a text.";
      $("d-preds").innerHTML = "";
      $("d-cues").innerHTML = "";
      $("d-units-table").querySelector("tbody").innerHTML = "";
      $("d-perturbed").hidden = true;
      return;
    }

    // Perturbed preview
    if (res.transformed_text) {
      $("d-perturbed").hidden = false;
      $("d-perturbed").textContent = `Perturbed input: ${res.transformed_text}`;
    } else {
      $("d-perturbed").hidden = true;
    }

    // Footer meta
    const bits = [];
    if (res.true_label !== null) bits.push(`Ground truth: <strong class="mono">${esc(res.true_label)}</strong>`);
    bits.push(`${res.matched_count} vocab cues matched`);
    if (res.muted_terms && res.muted_terms.length) {
      bits.push(`Muted: <span class="mono">${esc(res.muted_terms.join(", "))}</span>`);
    }
    $("d-meta").innerHTML = bits.join(" · ");
    $("btn-unmute").hidden = !(D.muted.length || D.mode === "zero_url" || D.mode === "zero_top6");

    // 3 columns: primary (Written or selected mode) | Random | Shuffled
    const cols = [res.arms[primarySlot], res.arms[1], res.arms[2]];
    $("d-preds").innerHTML = cols.map((arm, idx) => {
      const verdict = arm.correct === null ? "" : `<span class="${arm.correct ? "ok" : "bad"}">${arm.correct ? "Correct" : "Miss"}</span>`;
      const bars = arm.top.slice(0, 3).map((t) => `
        <div class="bar-row">
          <div>
            <span class="bar-name" title="${esc(t.label)}">${esc(t.label)}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${Math.max(1, t.prob * 100).toFixed(1)}%"></div></div>
          </div>
          <span class="bar-val">${(t.prob * 100).toFixed(1)}%</span>
        </div>`).join("");
      return `
        <div class="pred-col ${idx === 0 ? "is-main" : ""}">
          <div class="pred-head">
            <span class="pred-arm">${esc(arm.title)}</span>
            ${verdict}
          </div>
          <div class="pred-winner-row">
            <span class="pred-winner" title="${esc(arm.pred_label)}">${esc(arm.pred_label)}</span>
            <span class="pred-pct">${(arm.conf * 100).toFixed(1)}%</span>
          </div>
          <div class="bars">${bars}</div>
        </div>`;
    }).join("");

    // Active cues (interactive mute on click)
    $("d-target").textContent = res.pred_label;
    const cuesWrap = $("d-cues");
    cuesWrap.innerHTML = "";
    const active = (res.tokens || []).filter((t) => t.muted || Math.abs(t.push) >= 0.02);
    const neutral = (res.tokens || []).filter((t) => !t.muted && Math.abs(t.push) < 0.02);

    const makeCue = (t) => {
      const b = document.createElement("button");
      b.type = "button";
      const cls = t.muted ? "muted" : (t.push > 0.03 ? "pos" : (t.push < -0.03 ? "neg" : ""));
      b.className = `cue-btn ${cls}`;
      const sign = t.push > 0 ? "+" : "";
      b.textContent = t.muted ? `${t.term} (muted)` : `${t.term} ${sign}${t.push.toFixed(2)}`;
      b.addEventListener("click", () => {
        const key = t.term.toLowerCase();
        const i = D.muted.indexOf(key);
        if (i >= 0) D.muted.splice(i, 1);
        else D.muted.push(key);
        runDemo();
      });
      return b;
    };

    if (!res.tokens.length) {
      cuesWrap.innerHTML = `<span class="box-hint">No vocabulary cues matched.</span>`;
    } else {
      for (const t of (active.length ? active : neutral.slice(0, 8))) cuesWrap.appendChild(makeCue(t));
      if (active.length && neutral.length) {
        const more = document.createElement("button");
        more.type = "button";
        more.className = "btn-ghost btn-sm";
        more.textContent = `+${neutral.length} neutral`;
        more.addEventListener("click", () => {
          more.remove();
          for (const t of neutral) cuesWrap.appendChild(makeCue(t));
        });
        cuesWrap.appendChild(more);
      }
    }

    // Cloned hits
    if (res.cloned_hits && res.cloned_hits.length) {
      $("d-cloned").hidden = false;
      $("d-cloned").innerHTML = `Diacritic-cloned cues (${res.cloned_hits.length}): ` +
        res.cloned_hits.map((h) => `<span class="mono">${esc(h.from)} &rarr; ${esc(h.to)}</span>`).join(", ");
    } else {
      $("d-cloned").hidden = true;
    }

    // Fired units
    $("d-units-count").textContent = `${res.units.length} active`;
    const tb = $("d-units-table").querySelector("tbody");
    if (!res.units.length) {
      tb.innerHTML = `<tr><td colspan="4" class="empty">No hidden units fired.</td></tr>`;
    } else {
      tb.innerHTML = res.units.slice(0, 8).map((u) => {
        const pCls = u.push >= 0 ? "ok" : "bad";
        const terms = u.terms.map((t) => `${esc(t.term)} (${t.w >= 0 ? "+" : ""}${t.w.toFixed(2)}${Math.abs(t.delta) >= 0.005 ? `; Δ${t.delta >= 0 ? "+" : ""}${t.delta.toFixed(2)}` : ""})`).join(", ");
        return `<tr>
          <td class="mono">${esc(u.name)}</td>
          <td class="num mono">${u.activation.toFixed(2)}</td>
          <td class="num mono ${pCls}">${u.push >= 0 ? "+" : ""}${u.push.toFixed(2)}</td>
          <td class="mono">${terms || "-"}</td>
        </tr>`;
      }).join("");
    }
  }

  async function runDemo() {
    D.text = $("d-text").value;
    const mp = modeParams(D.mode);
    const res = await post("/api/inspect", {
      text: D.text,
      dataset: D.dataset,
      scheme: "official",
      stem: D.stem,
      budget: D.budget,
      repair: mp.repair,
      custom_mute: D.muted.join(", "),
      perturb: mp.perturb,
      clone_mode: mp.clone,
      extra_arm: mp.extraArm,
      true_label_idx: D.gt,
    });
    renderDemo(res, mp.primarySlot);
  }

  async function pickRandom(mode) {
    const mp = modeParams(D.mode);
    const res = await post("/api/pick", {
      dataset: D.dataset,
      scheme: "official",
      stem: D.stem,
      budget: D.budget,
      repair: mp.repair,
      custom_mute: D.muted.join(", "),
      mode,
      exclude_idx: D.idx,
    });
    D.idx = res.idx;
    D.text = res.text;
    D.gt = res.true_label_idx;
    $("d-text").value = res.text;
    $("d-list").value = D.curated.some((c) => c.idx === res.idx) ? String(res.idx) : "";
    await runDemo();
  }

  // =========================================================================
  // AUTO-DEMO SPOTLIGHT OVERLAY + 3D THREE.JS SIGNAL VISUALIZER
  // =========================================================================

  function ensure3D() {
    if (!N3D) {
      N3D = new NeuralSignal3D($("n3d-canvas"), $("n3d-labels"));
    }
    return N3D;
  }

  function clearSpotlight() {
    document.querySelectorAll(".is-spotlight").forEach((el) => el.classList.remove("is-spotlight"));
  }

  function applySpotlight(stepIdx) {
    clearSpotlight();
    const ids = STEP_SPOTLIGHTS[stepIdx % STEP_SPOTLIGHTS.length] || ["d-preds"];
    ids.forEach((id) => {
      const el = $(id);
      if (el) el.classList.add("is-spotlight");
    });
    const first = $(ids[0]);
    if (first) {
      first.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function renderTourDots(activeIdx, total) {
    const wrap = $("tour-dots");
    if (wrap.childElementCount !== total) {
      wrap.innerHTML = "";
      for (let i = 0; i < total; i++) {
        const dot = document.createElement("button");
        dot.type = "button";
        dot.className = "tour-dot";
        dot.title = `Jump to step ${i + 1}`;
        dot.addEventListener("click", () => showAutoStep(i));
        wrap.appendChild(dot);
      }
    }
    wrap.querySelectorAll(".tour-dot").forEach((d, i) => d.classList.toggle("is-active", i === activeIdx));
  }

  function restartCountdownBar() {
    const bar = $("auto-fill");
    bar.style.transition = "none";
    bar.style.width = "0%";
    void bar.offsetWidth;
    if (AUTO.running) {
      bar.style.transition = `width ${AUTO.duration}ms linear`;
      bar.style.width = "100%";
    }
  }

  function stopAuto() {
    AUTO.running = false;
    if (AUTO.timer) { clearInterval(AUTO.timer); AUTO.timer = null; }
    $("btn-auto").textContent = "Auto-demo";
    $("btn-auto").classList.remove("is-running");
    $("btn-auto-pause").textContent = "Play";
    const bar = $("auto-fill");
    bar.style.transition = "none";
    bar.style.width = `${((AUTO.step + 1) / AUTO.total) * 100}%`;
  }

  function closeTour() {
    stopAuto();
    clearSpotlight();
    $("auto-ribbon").hidden = true;
    $("tour-scrim").hidden = true;
    document.body.classList.remove("tour-open");
    if (N3D) N3D.stop();
  }

  async function showAutoStep(idx) {
    switchTab("demo");
    const wrapped = ((idx % AUTO.total) + AUTO.total) % AUTO.total;
    const res = await get(`/api/guided/${wrapped}`);
    AUTO.total = res.total_steps;
    AUTO.step = res.step_idx;
    const st = res.state;
    if (st.dataset !== D.dataset) await selectDataset(st.dataset, true);

    D.stem = st.stem;
    D.budget = st.budget;
    D.muted = [];
    D.idx = st.text_idx;
    D.text = st.text;
    D.gt = st.true_label_idx;

    let mode = "standard";
    if (st.repair.includes("<url>")) mode = "zero_url";
    else if (st.repair.includes("top-6")) mode = "zero_top6";
    else if (st.perturb.includes("diacritics") && st.clone_mode.includes("bigrams")) mode = "nodiac_clone";
    else if (st.perturb.includes("diacritics")) mode = "nodiac";
    D.mode = mode;

    $("d-stem").value = D.stem;
    setBudgetUI(D.budget);
    fillModes(D.dataset, mode);
    $("d-text").value = D.text;
    $("d-list").value = D.curated.some((c) => c.idx === D.idx) ? String(D.idx) : "";

    renderDemo(res.inspection, 0);

    // Reveal overlay + spotlight + update live 3D Three.js weight-space graph
    $("tour-scrim").hidden = false;
    $("auto-ribbon").hidden = false;
    document.body.classList.add("tour-open");
    $("auto-title").textContent = res.title;
    $("auto-caption").textContent = res.narration;
    $("btn-auto-pause").textContent = AUTO.running ? "Pause" : "Play";
    renderTourDots(res.step_idx, res.total_steps);
    applySpotlight(res.step_idx);

    const viz = ensure3D();
    viz.start();
    viz.setData(res.inspection);

    if (AUTO.running) {
      restartCountdownBar();
    } else {
      const bar = $("auto-fill");
      bar.style.transition = "width 200ms ease";
      bar.style.width = `${((res.step_idx + 1) / res.total_steps) * 100}%`;
    }
  }

  async function stepAuto(delta = 1) {
    const isOpen = !$("auto-ribbon").hidden;
    const target = isOpen ? AUTO.step + delta : 0;
    await showAutoStep(target);
    if (AUTO.running) {
      clearInterval(AUTO.timer);
      AUTO.timer = setInterval(() => { if (AUTO.running) showAutoStep(AUTO.step + 1); }, AUTO.duration);
    }
  }

  async function toggleAuto() {
    if (AUTO.running) { stopAuto(); return; }
    AUTO.running = true;
    $("btn-auto").textContent = "Pause";
    $("btn-auto").classList.add("is-running");
    const isOpen = !$("auto-ribbon").hidden;
    await showAutoStep(isOpen ? AUTO.step : 0);
    AUTO.timer = setInterval(() => { if (AUTO.running) showAutoStep(AUTO.step + 1); }, AUTO.duration);
  }

  // =========================================================================
  // VIEW 2: COMPARE
  // =========================================================================

  function setupCompareDataset(dsId) {
    C.dataset = dsId;
    $("c-dataset").value = dsId;
    const ds = DS[dsId];
    const stA = ds.default_stem;
    const stB = ds.stems.find((s) => s.startsWith("neon_comp_")) || ds.stems.find((s) => s !== stA) || stA;
    fillDrafts($("c-a-stem"), dsId, stA);
    fillDrafts($("c-b-stem"), dsId, stB);
  }

  function syncCompareFromDemo() {
    setupCompareDataset(D.dataset);
    $("c-a-stem").value = D.stem;
    $("c-a-budget").value = D.budget;
    $("c-b-budget").value = D.budget;
    $("c-text").value = D.text;
    C.idx = D.idx;
    C.gt = D.gt;
    runCompare();
  }

  function renderCompareChart(items) {
    const el = $("c-chart");
    if (!items || !items.length) { el.innerHTML = ""; return; }
    const W = 900, rowH = 38, padL = 160, padR = 62, padT = 10, padB = 24;
    const H = padT + items.length * rowH + padB;
    const plotW = W - padL - padR;

    const grid = [0, 0.25, 0.5, 0.75, 1].map((v) => {
      const x = padL + v * plotW;
      return `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="#E2E8F0" />
              <text x="${x}" y="${H - 6}" text-anchor="middle" fill="#64748B" font-size="11.5" font-family="JetBrains Mono">${Math.round(v * 100)}%</text>`;
    }).join("");

    const rows = items.map((d, i) => {
      const y = padT + i * rowH;
      const wA = Math.max(2, d.prob_a * plotW);
      const wB = Math.max(2, d.prob_b * plotW);
      const lbl = d.label.length > 22 ? d.label.slice(0, 21) + "…" : d.label;
      return `
        <text x="${padL - 12}" y="${y + 21}" text-anchor="end" fill="#0F172A" font-size="12.5" font-weight="500">${esc(lbl)}</text>
        <rect x="${padL}" y="${y + 5}" width="${wA}" height="11" rx="2" fill="#1D4ED8" />
        <text x="${padL + wA + 7}" y="${y + 14.5}" fill="#1D4ED8" font-size="11" font-family="JetBrains Mono">${(d.prob_a * 100).toFixed(1)}%</text>
        <rect x="${padL}" y="${y + 19}" width="${wB}" height="11" rx="2" fill="#D97706" />
        <text x="${padL + wB + 7}" y="${y + 28.5}" fill="#B45309" font-size="11" font-family="JetBrains Mono">${(d.prob_b * 100).toFixed(1)}%</text>`;
    }).join("");

    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}${rows}</svg>`;
  }

  async function runCompare() {
    if (!$("c-text").value.trim()) {
      const p = await post("/api/pick", { dataset: C.dataset, scheme: "official", stem: $("c-a-stem").value, budget: $("c-a-budget").value, mode: "any" });
      $("c-text").value = p.text;
      C.idx = p.idx;
      C.gt = p.true_label_idx;
    }
    const res = await post("/api/compare", {
      text: $("c-text").value,
      dataset: C.dataset,
      scheme: "official",
      stem_a: $("c-a-stem").value, arm_a: "written", budget_a: $("c-a-budget").value,
      stem_b: $("c-b-stem").value, arm_b: "written", budget_b: $("c-b-budget").value,
      true_label_idx: C.gt,
    });
    if (res.empty) return;

    const gt = res.true_label ? ` · Ground truth: <strong class="mono">${esc(res.true_label)}</strong>` : "";
    const tag = res.agree ? `<strong class="ok">Agree</strong>` : `<strong class="bad">Disagree</strong>`;
    $("c-verdict").innerHTML = `${tag}${gt} · A: <span class="mono">${esc(res.model_a.pred_label)}</span> (${(res.model_a.conf * 100).toFixed(1)}%) vs B: <span class="mono">${esc(res.model_b.pred_label)}</span> (${(res.model_b.conf * 100).toFixed(1)}%)`;
    renderCompareChart(res.chart);

    const fillU = (id, list) => {
      const tb = $(id).querySelector("tbody");
      const clean = (list || []).filter((u) => u.terms || Math.abs(u.push) >= 0.05);
      if (!clean.length) { tb.innerHTML = `<tr><td colspan="3" class="empty">No fired units.</td></tr>`; return; }
      tb.innerHTML = clean.slice(0, 6).map((u) => `
        <tr>
          <td class="mono">${esc(u.name)}</td>
          <td class="num mono ${u.push >= 0 ? "ok" : "bad"}">${u.push >= 0 ? "+" : ""}${u.push.toFixed(2)}</td>
          <td class="mono">${esc(u.terms || "-")}</td>
        </tr>`).join("");
    };
    fillU("c-units-a", res.model_a.units);
    fillU("c-units-b", res.model_b.units);
  }

  // =========================================================================
  // INIT
  // =========================================================================

  async function init() {
    META = await get("/api/metadata");
    for (const ds of META.datasets) DS[ds.id] = ds;

    const fillDs = (el) => {
      el.innerHTML = "";
      for (const ds of META.datasets) {
        const o = document.createElement("option");
        o.value = ds.id;
        o.textContent = ds.label;
        el.appendChild(o);
      }
    };
    fillDs($("d-dataset"));
    fillDs($("c-dataset"));

    // Budget segmented control
    const bWrap = $("d-budget");
    for (const b of BUDGETS) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "seg-btn" + (b === D.budget ? " is-active" : "");
      btn.dataset.val = b;
      btn.textContent = b;
      btn.addEventListener("click", () => { setBudgetUI(b); runDemo(); });
      bWrap.appendChild(btn);
    }

    for (const selId of ["c-a-budget", "c-b-budget"]) {
      const sel = $(selId);
      for (const b of BUDGETS) {
        const o = document.createElement("option");
        o.value = b;
        o.textContent = `${b} lbl`;
        sel.appendChild(o);
      }
    }

    // Tabs
    document.querySelectorAll(".nav-tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));

    // Auto-demo overlay & keyboard controls
    $("btn-auto").addEventListener("click", toggleAuto);
    $("btn-step").addEventListener("click", () => stepAuto(1));
    $("btn-auto-prev").addEventListener("click", () => stepAuto(-1));
    $("btn-auto-next").addEventListener("click", () => stepAuto(1));
    $("btn-auto-pause").addEventListener("click", toggleAuto);
    $("btn-auto-close").addEventListener("click", closeTour);
    $("tour-scrim").addEventListener("click", closeTour);
    document.addEventListener("keydown", (e) => {
      if ($("auto-ribbon").hidden) return;
      if (e.target && (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT")) return;
      if (e.key === "Escape") closeTour();
      else if (e.key === "ArrowRight") { e.preventDefault(); stepAuto(1); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); stepAuto(-1); }
      else if (e.key === " ") { e.preventDefault(); toggleAuto(); }
    });

    // Demo events
    $("d-dataset").addEventListener("change", async (e) => { await selectDataset(e.target.value, false); await runDemo(); });
    $("d-stem").addEventListener("change", (e) => { D.stem = e.target.value; runDemo(); });
    $("d-mode").addEventListener("change", (e) => { D.mode = e.target.value; runDemo(); });
    $("d-list").addEventListener("change", (e) => {
      const f = D.curated.find((c) => String(c.idx) === e.target.value);
      if (!f) return;
      D.idx = f.idx; D.text = f.text; D.gt = f.true_idx;
      $("d-text").value = f.text;
      runDemo();
    });
    $("btn-rand").addEventListener("click", () => pickRandom("any"));
    $("btn-win").addEventListener("click", () => pickRandom("win"));
    $("btn-err").addEventListener("click", () => pickRandom("error"));
    $("btn-clear").addEventListener("click", () => { $("d-text").value = ""; D.gt = null; $("d-list").value = ""; runDemo(); });
    $("btn-unmute").addEventListener("click", () => { D.muted = []; if (D.mode === "zero_url" || D.mode === "zero_top6") { D.mode = "standard"; $("d-mode").value = "standard"; } runDemo(); });

    let tId = null;
    $("d-text").addEventListener("input", () => {
      D.gt = null;
      $("d-list").value = "";
      clearTimeout(tId);
      tId = setTimeout(runDemo, 220);
    });

    // Compare events
    $("c-dataset").addEventListener("change", (e) => { setupCompareDataset(e.target.value); $("c-text").value = ""; C.gt = null; runCompare(); });
    ["c-a-stem", "c-a-budget", "c-b-stem", "c-b-budget"].forEach((id) => $(id).addEventListener("change", runCompare));
    $("btn-c-sync").addEventListener("click", syncCompareFromDemo);
    $("btn-c-rand").addEventListener("click", async () => {
      const p = await post("/api/pick", { dataset: C.dataset, scheme: "official", stem: $("c-a-stem").value, budget: $("c-a-budget").value, mode: "any", exclude_idx: C.idx });
      $("c-text").value = p.text; C.idx = p.idx; C.gt = p.true_label_idx;
      runCompare();
    });
    $("btn-c-disagree").addEventListener("click", async () => {
      const r = await post("/api/disagreement", {
        dataset: C.dataset, scheme: "official",
        stem_a: $("c-a-stem").value, arm_a: "written", budget_a: $("c-a-budget").value,
        stem_b: $("c-b-stem").value, arm_b: "written", budget_b: $("c-b-budget").value,
        exclude_idx: C.idx,
      });
      $("c-text").value = r.text; C.idx = r.idx; C.gt = r.true_label_idx;
      runCompare();
    });
    let ctId = null;
    $("c-text").addEventListener("input", () => { C.gt = null; clearTimeout(ctId); ctId = setTimeout(runCompare, 220); });

    await selectDataset("vi_sms", false);
    await runDemo();
  }

  init().catch((err) => { $("d-meta").textContent = `Error: ${err.message}`; });
})();
