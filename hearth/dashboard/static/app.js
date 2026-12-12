/* Hearth operations dashboard. Polls /api/state every 2s; hash routes (#/overview, #/delegations, ...).
   No framework, no chart library: tables are HTML, charts are inline SVG. */
(() => {
  "use strict";
  const POLL_MS = 2000;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const VIEWS = {
    overview: { title: "Overview", sub: "Savings, helpers and GPUs, live" },
    delegations: { title: "Delegations", sub: "Bounded work handed to helpers over MCP" },
    gateway: { title: "Metering", sub: "Every frontier call metered" },
    specialists: { title: "Specialists", sub: "LoRA helpers trained on idle GPU time, gated by an exam" },
    gpus: { title: "GPUs", sub: "GPU0 serves, GPU1 trains when idle, 2–7 belong to other users" },
    bench: { title: "Bench", sub: "Measured before and after, per agent, on a pinned repo" },
  };
  const RANGE_LABEL = { today: "today", "1h": "last hour", all: "all time" };
  const AGENTS = [["claude-code", "Claude Code"], ["codex", "Codex"], ["opencode", "OpenCode"]];

  const ui = {
    view: "overview",
    range: localStorage.getItem("hearth.range") || "today",
    chartMode: "usd",
    f: { agent: "all", kind: "all", route: "all" },
    data: null,
    failed: false,
    benchGroup: null,
  };

  // ---------------------------------------------------------------- formatting
  const fmt = {
    usd(v) {
      if (v == null || !isFinite(v)) return "—";
      const a = Math.abs(v);
      const s = a >= 1000 ? Math.round(a).toLocaleString("en-US") : a >= 100 ? a.toFixed(1) : a.toFixed(2);
      return (v < 0 ? "−$" : "$") + s;
    },
    usd4(v) { return v == null || !isFinite(v) ? "—" : "$" + (Math.abs(v) < 0.01 && v !== 0 ? v.toFixed(4) : v.toFixed(3)); },
    tokens(v) {
      if (v == null || !isFinite(v)) return "—";
      const a = Math.abs(v);
      if (a >= 1e6) return (v / 1e6).toFixed(a >= 1e7 ? 1 : 2) + "M";
      if (a >= 1e4) return Math.round(v / 1e3) + "k";
      if (a >= 1e3) return (v / 1e3).toFixed(1) + "k";
      return String(Math.round(v));
    },
    int(v) { return v == null || !isFinite(v) ? "—" : Math.round(v).toLocaleString("en-US"); },
    pct(v) { return v == null || !isFinite(v) ? "—" : Math.round(v * 100) + "%"; },
    gb(mb) { return mb == null ? "—" : (mb / 1024).toFixed(0); },
    time(ts) { return ts ? new Date(ts * 1000).toLocaleTimeString("en-GB", { hour12: false }) : "—"; },
    hm(ts) { return new Date(ts * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", hour12: false }); },
    dur(s) {
      if (s == null || !isFinite(s)) return "—";
      s = Math.max(0, Math.round(s));
      const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
      if (h) return `${h}h ${String(m).padStart(2, "0")}m`;
      if (m) return `${m}m ${String(sec).padStart(2, "0")}s`;
      return `${sec}s`;
    },
    ms(v) { if (v == null) return "—"; return v >= 1000 ? (v / 1000).toFixed(1) + "s" : Math.round(v) + "ms"; },
  };

  // Subtle count-up for headline numbers.
  function countTo(el, to, kind) {
    if (!el) return;
    const f = fmt[kind || el.dataset.fmt || "int"];
    if (to == null || !isFinite(to)) { el._v = null; el.textContent = "—"; return; }
    const from = el._v;
    el._v = to;
    if (from == null || reduce || from === to) { el.textContent = f(to); return; }
    const t0 = performance.now(), d = 650;
    cancelAnimationFrame(el._raf);
    const step = (now) => {
      const t = Math.min(1, (now - t0) / d), e = 1 - Math.pow(1 - t, 3);
      el.textContent = f(from + (to - from) * e);
      if (t < 1) el._raf = requestAnimationFrame(step);
    };
    el._raf = requestAnimationFrame(step);
  }

  // ---------------------------------------------------------------- small svg helpers
  function sparkPath(vals, w = 100, h = 30, pad = 2) {
    const v = vals && vals.length ? vals : [0];
    const max = Math.max(...v, 1e-9), min = Math.min(0, ...v);
    const n = Math.max(1, v.length - 1);
    const pts = v.map((y, i) => [(i / n) * w, h - pad - ((y - min) / (max - min || 1)) * (h - pad * 2)]);
    if (pts.length === 1) pts.unshift([0, pts[0][1]]);
    const line = pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ");
    return { line, fill: `${line} L${w} ${h} L0 ${h} Z` };
  }
  function setSpark(svg, vals, w = 100, h = 30) {
    if (!svg) return;
    const p = sparkPath(vals, w, h);
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("preserveAspectRatio", "none");
    svg.innerHTML = `<path class="spark-fill" d="${p.fill}"/><path class="spark-line" d="${p.line}"/>`;
  }
  const sparkSvg = (cls = "") => `<svg class="${cls}" aria-hidden="true"></svg>`;

  // ---------------------------------------------------------------- shared histories
  const gpuHist = new Map();   // idx -> util[]
  const lossHist = new Map();  // job id -> [[step, loss]]
  function feedHistories(s) {
    for (const g of s.gpus) {
      if (!g.online) continue;
      const a = gpuHist.get(g.idx) || [];
      a.push(g.util);
      while (a.length > 60) a.shift();
      gpuHist.set(g.idx, a);
    }
    const j = s.job;
    if (j && j.loss != null && isFinite(j.loss)) {
      const h = lossHist.get(j.id) || [];
      const last = h[h.length - 1];
      if (j.step != null) { if (!last || last[0] !== j.step) h.push([j.step, j.loss]); }
      else if (!last || last[1] !== j.loss) h.push([last ? last[0] + 1 : 0, j.loss]);
      while (h.length > 300) h.shift();
      lossHist.set(j.id, h);
    }
  }
  function lossSvg(svg, jobId, w = 118, h = 30) {
    if (!svg) return false;
    const hist = lossHist.get(jobId) || [];
    if (hist.length < 2) { svg.innerHTML = ""; return false; }
    const xs = hist.map((p) => p[0]), ys = hist.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y1 = Math.max(...ys) * 1.05;
    const pts = hist.map(([x, y]) => [((x - x0) / (x1 - x0 || 1)) * w, h - 1 - (y / (y1 || 1)) * (h - 3)]);
    const line = pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" ");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    svg.setAttribute("preserveAspectRatio", "none");
    svg.innerHTML = `<path class="loss-fill" d="${line} L${w} ${h} L0 ${h} Z"/><path class="loss-line" d="${line}"/>`;
    return true;
  }

  // ---------------------------------------------------------------- shared fragments
  const routeHtml = (r) => {
    const label = { delegate: "Delegate", local: "Local", fallback: "Fallback", passthrough: "Passthrough" }[r] || r;
    return `<span class="route" data-r="${esc(r)}"><span class="dot"></span>${label}</span>`;
  };
  const chip = (s, text) => `<span class="chip" data-s="${esc(s)}">${esc(text || s)}</span>`;
  const ROLE_TEXT = { serving: "Serving", training: "Training", yielded: "Yielded", idle: "Idle", "not ours": "Not ours" };
  function gpuRoleText(g) {
    if (!g.online) return g.role === "not ours" ? "Not ours" : "No signal";
    return ROLE_TEXT[g.role] || g.role;
  }
  // Specialist vs base on the held-out exam (the teacher score stays in the data, not in the UI).
  function duo(a) {
    const h = (v) => `${Math.max(4, (v || 0) * 100)}%`;
    return `<span class="duo" title="base ${fmt.pct(a.base_rate)} → specialist ${fmt.pct(a.exam)} on the held-out exam"><i style="height:${h(a.base_rate)}"></i><i style="height:${h(a.exam)}"></i></span>`;
  }
  const specStatus = (s) => (s === "failed" ? "gated" : s);
  function specChip(a) {
    if (a.status === "failed") return `<span class="chip" data-s="gated" title="held back by the exam until it beats the bar">gated</span>`;
    return chip(a.status);
  }
  const multHtml = (a) => (a.multiplier ? `<span class="mult">${a.multiplier.toFixed(1)}×</span>` : `<span class="dim">—</span>`);
  function specMeta(s) {
    const ads = s.adapters, live = ads.filter((a) => a.status === "live").length;
    const best = Math.max(0, ...ads.map((a) => a.multiplier || 0));
    return [live ? `${live} live` : "", `${ads.length} trained`, best ? `best ${best.toFixed(1)}× base` : ""].filter(Boolean).join(" · ");
  }
  const emptyHtml = (title, sub = "") => `<div class="empty"><b>${esc(title)}</b>${sub ? `<span>${sub}</span>` : ""}</div>`;
  const apiDown = () => !ui.data || !ui.data.online.api;

  // ---------------------------------------------------------------- overview
  // KPI cards: the backend sends `kpis.order`, the first five metrics with a positive value (no zero cards).
  const KPI_DEFS = {
    net_usd: { label: "Net saved", fmt: "usd", primary: true },
    tokens: { label: "Tokens kept out", fmt: "tokens" },
    tasks: { label: "Delegated tasks", fmt: "int" },
    local: { label: "Answered locally", fmt: "int" },
    specialists: { label: "Specialists trained", fmt: "int" },
    gpu_s: { label: "Helper GPU time", fmt: "dur" },
    metered: { label: "Frontier calls metered", fmt: "int" },
  };
  const KPI_OFFLINE = ["net_usd", "tokens", "tasks", "specialists", "gpu_s"];
  const N_KPI = 5;

  const overview = {
    mount(root) {
      root.classList.add("fit");
      root.innerHTML = `<div class="ov">
        <div class="kpis">${Array.from({ length: N_KPI }, (_, i) => `
          <article class="card kpi" data-slot="${i}">
            <div class="kpi-l"><span class="kpi-n"></span><span class="mono kpi-r"></span></div>
            <div class="kpi-v"><span class="v">—</span><small class="u"></small></div>
            ${sparkSvg("kpi-s")}
            <div class="kpi-d"></div>
          </article>`).join("")}</div>
        <section class="card c-chart">
          <div class="card-h"><span class="card-t">Saved over time</span>
            <div class="card-m"><span class="legend"><i class="sw sw-d"></i>Delegate</span><span class="legend" id="lg-r"><i class="sw sw-r"></i>Replace</span>
              <span class="bucket"></span>
              <div class="seg sm" id="chart-mode"><button type="button" data-m="usd">$</button><button type="button" data-m="tokens">Tokens</button></div></div></div>
          <div class="card-b"><div class="chart" id="chart"></div></div>
        </section>
        <section class="card c-gpu">
          <div class="card-h"><span class="card-t">GPUs</span><span class="card-m" id="gpu-meta"></span></div>
          <div class="card-b"><div class="gpu-rows" id="gpu-rows"></div></div>
        </section>
        <section class="card c-spec">
          <div class="card-h"><span class="card-t">Specialists</span><span class="card-m" id="spec-meta"></span></div>
          <div id="train-strip"></div>
          <div class="card-b"><div class="tbl-wrap" style="overflow:hidden"><table class="tbl">
            <colgroup><col style="width:24%"><col style="width:88px"><col><col style="width:96px"><col><col class="hide-md" style="width:66px"></colgroup>
            <thead><tr><th>Kind</th><th>Status</th><th class="n">Base</th><th class="n">Specialist</th><th class="n">× base</th><th class="hide-md">Exam</th></tr></thead>
            <tbody id="spec-body"></tbody></table></div></div>
        </section>
        <section class="card c-act">
          <div class="card-h"><span class="card-t">Live activity</span><span class="card-m" id="act-meta"></span></div>
          <div class="card-b"><div class="tbl-wrap" style="overflow:hidden"><table class="tbl dense">
            <colgroup><col style="width:84px"><col style="width:16%"><col style="width:16%"><col style="width:118px"><col style="width:12%"><col style="width:12%"><col class="hide-md"></colgroup>
            <thead><tr><th>Time</th><th>Agent</th><th>Kind</th><th>Route</th><th class="n">Saved</th><th class="n">$ saved</th><th class="hide-md">Model</th></tr></thead>
            <tbody id="act-body"></tbody></table></div></div>
        </section>
      </div>`;
      $$("#chart-mode button", root).forEach((b) => b.addEventListener("click", () => {
        ui.chartMode = b.dataset.m;
        if (ui.data) renderChart(ui.data);
      }));
    },
    update(s) {
      renderKpis(s);
      renderChart(s);
      renderGpuRows(s);
      renderSpecOverview(s);
      renderActivity(s);
    },
  };

  function kpiSub(key, k, s) {
    const d = k[key], wl = k.window_label;
    const up = (txt) => `<span class="up">▲ ${txt}</span> ${wl}`;
    switch (key) {
      case "net_usd": return d.delta > 0 ? up(fmt.usd(d.delta)) : `after ${fmt.usd(k.gpu_s.usd)} of GPU time`;
      case "tokens": return d.delta > 0 ? up(fmt.tokens(d.delta)) : `across ${fmt.int(k.tasks.value)} delegated tasks`;
      case "tasks": return d.delta > 0 ? up(fmt.int(d.delta)) : `${fmt.int(k.n_kinds)} kinds of job`;
      case "local": return (d.delta > 0 ? up(fmt.int(d.delta)) : `of ${fmt.int(d.calls)} model calls`) + (d.fallback ? ` · <span class="warn">${fmt.int(d.fallback)} fallback</span>` : "");
      case "specialists": return `on idle GPU${s.config.train_gpu}` + (d.best_multiplier ? ` · <span class="up">${d.best_multiplier.toFixed(1)}×</span> base` : "");
      case "gpu_s": return d.delta > 0 ? `${up(fmt.dur(d.delta))} · ${fmt.usd(d.usd)}` : `${fmt.usd(d.usd)} at A6000 rates`;
      case "metered": return (d.delta > 0 ? up(fmt.int(d.delta)) + " · " : "") + `${fmt.usd(d.usd)} metered`;
      default: return "";
    }
  }

  function renderKpis(s) {
    const k = s.kpis, on = s.online.api;
    const order = on && k.order && k.order.length ? k.order : KPI_OFFLINE;
    const wrap = $(".kpis");
    if (wrap) wrap.style.setProperty("--n", Math.min(N_KPI, order.length));
    $$(".kpi[data-slot]").forEach((card, i) => {
      const key = order[i];
      card.hidden = !key;
      if (!key) return;
      const def = KPI_DEFS[key], d = k[key];
      if (card.dataset.k !== key) {
        card.dataset.k = key;
        $(".v", card)._v = null;
        $(".kpi-n", card).textContent = def.label;
        if (def.primary) card.dataset.primary = ""; else delete card.dataset.primary;
      }
      const right = key === "specialists" ? `${fmt.int(d.kinds)} kind${d.kinds === 1 ? "" : "s"}` : RANGE_LABEL[s.range] || "";
      $(".kpi-r", card).textContent = right;
      countTo($(".v", card), on ? d.value : null, def.fmt);
      if (on) setSpark($(".kpi-s", card), d.spark); else $(".kpi-s", card).innerHTML = "";
      $(".u", card).textContent = "";
      const sub = on ? kpiSub(key, k, s) : "waiting for the Hearth API";
      const dEl = $(".kpi-d", card);
      if (dEl._h !== sub) { dEl.innerHTML = sub; dEl._h = sub; }
    });
  }

  // Stacked columns: delegate (chilli) under replace (coal), per time bucket.
  function niceMax(v) {
    if (v <= 0) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  }
  function renderChart(s) {
    const box = $("#chart");
    if (!box) return;
    $$("#chart-mode button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.m === ui.chartMode)));
    const ser = s.series;
    const usd = ui.chartMode === "usd";
    const d = usd ? ser.delegate_usd : ser.delegate_tokens;
    const r = usd ? ser.replace_usd : ser.replace_tokens;
    const tot = d.map((x, i) => x + r[i]);
    const lgr = $("#lg-r");
    if (lgr) lgr.hidden = !r.some((v) => v > 0);
    const bucket = $(".c-chart .bucket");
    if (bucket) bucket.textContent = s.online.api ? `per ${fmt.dur(ser.width_s)}` : "";
    if (!s.online.api) { box.innerHTML = `<div class="chart-empty">Waiting for the Hearth API</div>`; return; }
    if (!tot.some((v) => v > 0)) { box.innerHTML = `<div class="chart-empty">No savings in this range yet</div>`; return; }
    const W = box.clientWidth, H = box.clientHeight;
    if (W < 40 || H < 40) return;
    const L = 46, R = 4, T = 8, B = 20;
    const iw = W - L - R, ih = H - T - B;
    const ymax = niceMax(Math.max(...tot));
    const n = tot.length, bw = iw / n, gap = Math.min(3, bw * 0.25);
    const y = (v) => T + ih - (v / ymax) * ih;
    const step = ymax / 4;
    const dec = step >= 1 && Number.isInteger(step) ? 0 : Math.abs(step * 10 - Math.round(step * 10)) < 1e-9 ? 1 : 2;
    const f = usd ? (v) => (v === 0 ? "$0" : "$" + v.toFixed(dec)) : fmt.tokens;
    let g = "";
    for (let i = 0; i <= 4; i++) {
      const v = (ymax / 4) * i, yy = Math.round(y(v)) + 0.5;
      g += `<line class="${i ? "gridl" : "base"}" x1="${L}" x2="${W - R}" y1="${yy}" y2="${yy}"/><text class="ax" x="${L - 8}" y="${yy + 3.5}" text-anchor="end">${f(v)}</text>`;
    }
    const span = ser.t[n - 1] - ser.t[0];
    const lbl = (ts) => (span > 86400 * 1.5 ? new Date(ts * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short" }) : fmt.hm(ts));
    const every = Math.max(1, Math.round(n / 6));
    let bars = "", xs = "";
    for (let i = 0; i < n; i++) {
      const x = L + i * bw + gap / 2, w = Math.max(1, bw - gap);
      if (d[i] > 0) bars += `<rect class="a-d" x="${x.toFixed(1)}" y="${y(d[i]).toFixed(1)}" width="${w.toFixed(1)}" height="${(T + ih - y(d[i])).toFixed(1)}" rx="1"/>`;
      if (r[i] > 0) bars += `<rect class="a-r" x="${x.toFixed(1)}" y="${y(d[i] + r[i]).toFixed(1)}" width="${w.toFixed(1)}" height="${(y(d[i]) - y(d[i] + r[i])).toFixed(1)}" rx="1"/>`;
      if (i % every === 0) xs += `<text class="ax" x="${(L + i * bw + bw / 2).toFixed(1)}" y="${H - 5}" text-anchor="middle">${lbl(ser.t[i])}</text>`;
    }
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Saved over time">${g}${bars}${xs}<line class="cross" id="cross" x1="0" x2="0" y1="${T}" y2="${T + ih}" visibility="hidden"/><rect id="hit" x="${L}" y="${T}" width="${iw}" height="${ih}" fill="transparent"/></svg>`;
    const hit = $("#hit", box), cross = $("#cross", box), tip = $("#tip");
    hit.addEventListener("mousemove", (e) => {
      const rect = box.getBoundingClientRect();
      const i = Math.max(0, Math.min(n - 1, Math.floor((e.clientX - rect.left - L) / bw)));
      const cx = L + i * bw + bw / 2;
      cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("visibility", "visible");
      const v = usd ? fmt.usd : fmt.tokens;
      tip.innerHTML = `<div class="tt">${fmt.hm(ser.t[i])}–${fmt.hm(ser.t[i] + ser.width_s)}</div>
        <div class="tr"><span><i class="sw sw-d"></i>Delegate</span><span>${v(d[i])}</span></div>
        <div class="tr"><span><i class="sw sw-r"></i>Replace</span><span>${v(r[i])}</span></div>
        <div class="tr"><span>Total</span><span>${v(tot[i])}</span></div>`;
      tip.hidden = false;
      const tx = Math.min(window.innerWidth - tip.offsetWidth - 8, e.clientX + 14);
      tip.style.left = tx + "px"; tip.style.top = (e.clientY - tip.offsetHeight - 10) + "px";
    });
    hit.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; });
  }

  function renderGpuRows(s) {
    const box = $("#gpu-rows");
    if (!box) return;
    s.gpus.forEach((g) => {
      let row = box.querySelector(`[data-idx="${g.idx}"]`);
      if (!row) {
        row = document.createElement("div");
        row.className = "grow";
        row.dataset.idx = g.idx;
        row.innerHTML = `<span class="g-id">GPU${g.idx}</span><span class="g-role"><span class="rd"></span><span class="rt"></span><span class="rx"></span></span>
          <span class="bar util"><span class="bar-t"><i></i></span><span class="bar-v">—</span></span>
          <span class="bar mem"><span class="bar-t"><i></i></span><span class="bar-v">—</span></span>`;
        box.appendChild(row);
      }
      row.dataset.role = g.role;
      row.dataset.online = g.online ? "1" : "0";
      row.title = [g.busy_reason, (g.foreign || []).join(", ")].filter(Boolean).join(" · ");
      $(".rt", row).textContent = gpuRoleText(g);
      const extra = g.simulated ? `<span class="tag tag-sim">Sim</span>` : "";
      const rx = $(".rx", row);
      if (rx._h !== extra) { rx.innerHTML = extra; rx._h = extra; }
      $(".bar.util i", row).style.width = g.online ? `${g.util}%` : "0%";
      $(".bar.util .bar-v", row).textContent = g.online ? `${g.util}%` : "—";
      const mp = g.mem_total_mb ? (g.mem_used_mb / g.mem_total_mb) * 100 : 0;
      $(".bar.mem i", row).style.width = g.online ? `${mp}%` : "0%";
      $(".bar.mem .bar-v", row).textContent = g.online && g.mem_total_mb ? `${fmt.gb(g.mem_used_mb)}/${fmt.gb(g.mem_total_mb)}G` : "—";
    });
    const meta = $("#gpu-meta");
    if (meta) meta.textContent = s.online.engine ? "util · memory" : "engine offline";
  }

  function trainStripHtml() {
    return `<div class="train"><div class="train-top"><b class="t-target"></b><span class="t-chip"></span><span class="soft t-gpu"></span></div>
      <span class="train-pct t-pct">—</span>
      <div class="prog"><i></i></div><svg class="loss-mini" aria-hidden="true"></svg>
      <div class="train-meta t-meta"></div>
      <div class="train-note t-note"></div></div>`;
  }
  function updateTrainStrip(el, j, s) {
    el.dataset.status = j.stopping ? "yielded" : j.status;
    $(".t-target", el).textContent = `${j.active ? "Training" : "Last run"} ${j.target || j.kind}`;
    const st = j.stopping ? "yielding" : j.status === "running" ? "training" : j.status;
    const chipH = chip(st === "training" ? "running" : st, st) + (j.simulated ? ` <span class="tag tag-sim">Simulation</span>` : "");
    const c = $(".t-chip", el);
    if (c._h !== chipH) { c.innerHTML = chipH; c._h = chipH; }
    $(".t-gpu", el).textContent = `GPU${j.gpu != null ? j.gpu : s.config.train_gpu} · ${fmt.dur(j.gpu_seconds)} GPU`;
    const bar = $(".prog", el);
    if (j.progress == null) { bar.dataset.ind = ""; $(".t-pct", el).textContent = "—"; }
    else { delete bar.dataset.ind; $(".prog > i", el).style.width = `${(j.progress * 100).toFixed(1)}%`; countTo($(".t-pct", el), j.progress, "pct"); }
    const bits = [];
    if (j.step != null) bits.push(j.total_steps ? `step ${fmt.int(j.step)}/${fmt.int(j.total_steps)}` : `step ${fmt.int(j.step)}`);
    if (j.loss != null) bits.push(`loss ${j.loss.toFixed(3)}`);
    if (j.status === "running" && j.eta_s != null) bits.push(`ETA ${fmt.dur(j.eta_s)}`);
    else if (j.elapsed_s != null) bits.push(`${fmt.dur(j.elapsed_s)} elapsed`);
    $(".t-meta", el).textContent = bits.join(" · ");
    const trivial = /^\s*(step\s+\d|training$|running$|done$)/i.test(j.message || "") || j.message === j.trainer_state;
    $(".t-note", el).textContent = (j.status === "yielded" || j.stopping || j.status === "failed") && j.message && !trivial ? j.message : "";
    lossSvg($(".loss-mini", el), j.id);
  }

  function renderSpecOverview(s) {
    const strip = $("#train-strip"), body = $("#spec-body");
    if (!strip || !body) return;
    const j = s.job;
    if (j && s.online.engine) {
      if (!strip._on || strip._id !== j.id) { strip.innerHTML = trainStripHtml(); strip._on = true; strip._id = j.id; }
      updateTrainStrip($(".train", strip), j, s);
    } else if (strip._on !== false) {
      strip.innerHTML = `<div class="train" style="grid-template-columns:1fr"><div class="train-top"><b>${s.online.engine ? `GPU${s.config.train_gpu} idle` : "Engine offline"}</b><span class="soft">${s.online.engine ? "· training starts in the next idle window" : "· training status returns with the engine"}</span></div></div>`;
      strip._on = false; strip._id = null;
    }
    const ads = s.adapters.slice(0, 8);
    const key = (s.online.api ? "1" : "0") + ads.map((a) => a.id + a.status + a.exam).join();
    if (body._k === key) return;
    body._k = key;
    $("#spec-meta").textContent = s.online.api ? specMeta(s) : "offline";
    if (!ads.length) { body.innerHTML = `<tr><td colspan="6">${emptyHtml(s.online.api ? "No specialists yet" : "Waiting for the Hearth API", "Candidates appear after their first training run")}</td></tr>`; return; }
    body.innerHTML = ads.map((a) => `<tr data-status="${esc(specStatus(a.status))}"><td class="k">${esc(a.kind)}</td><td>${specChip(a)}</td>
      <td class="n">${fmt.pct(a.base_rate)}</td><td class="n score-spec">${fmt.pct(a.exam)}</td><td class="n">${multHtml(a)}</td><td class="hide-md">${duo(a)}</td></tr>`).join("");
  }

  let actPrimed = false;
  function renderActivity(s) {
    const body = $("#act-body");
    if (!body) return;
    // Show only whole rows: as many as fit in the card.
    const wrap = body.closest(".tbl-wrap");
    const rowH = (body.firstElementChild && body.firstElementChild.offsetHeight) || 28;
    const fit = wrap ? Math.max(3, Math.floor((wrap.clientHeight - 31) / rowH)) : 24;
    // Work Hearth did (delegations, local answers); plain passthrough calls live on the Metering page.
    const work = s.feed.filter((r) => r.route !== "passthrough");
    const rows = (work.length ? work : s.feed).slice(0, Math.min(30, fit));
    $("#act-meta").textContent = rows.length ? `delegations & local answers · last ${fmt.time(rows[0].ts)}` : "";
    if (!rows.length) {
      const msg = s.online.api ? "Quiet so far" : "Waiting for the Hearth API";
      if (body._empty !== msg) { body.innerHTML = `<tr><td colspan="7">${emptyHtml(msg, "Delegated tasks and gateway calls stream in here")}</td></tr>`; body._empty = msg; }
      return;
    }
    if (body._empty) { body.innerHTML = ""; body._empty = null; }
    const have = new Map($$("tr", body).map((tr) => [tr.dataset.id, tr]));
    const els = rows.map((r) => {
      let tr = have.get(r.id);
      if (!tr) {
        tr = document.createElement("tr");
        tr.dataset.id = r.id;
        tr.innerHTML = `<td class="t">${fmt.time(r.ts)}</td><td>${esc(r.agent_label)}</td><td class="k">${esc(r.kind)}</td>
          <td>${routeHtml(r.route)}</td><td class="n${r.tokens_saved ? "" : " dim"}">${r.tokens_saved ? fmt.int(r.tokens_saved) : "—"}</td>
          <td class="n">${r.usd_saved ? fmt.usd4(r.usd_saved) : "—"}</td><td class="k soft hide-md">${esc(r.model || "—")}</td>`;
        if (actPrimed) { tr.classList.add("enter"); tr.addEventListener("animationend", () => tr.classList.remove("enter"), { once: true }); }
      }
      return tr;
    });
    els.forEach((tr, i) => { if (body.children[i] !== tr) body.insertBefore(tr, body.children[i] || null); });
    while (body.children.length > els.length) body.lastElementChild.remove();
    actPrimed = true;
  }

  // ---------------------------------------------------------------- delegations
  function agentOptions(sel) {
    return `<option value="all">All agents</option>` + AGENTS.map(([k, l]) => `<option value="${k}"${sel === k ? " selected" : ""}>${l}</option>`).join("");
  }
  function bindFilters(root) {
    $$("select[data-f]", root).forEach((s) => s.addEventListener("change", () => {
      ui.f[s.dataset.f] = s.value;
      if (ui.data) VIEW_IMPL[ui.view].update(ui.data, true);
    }));
  }
  function hbarsHtml(items, fmtV) {
    if (!items.length) return emptyHtml("Nothing yet");
    const max = Math.max(...items.map((i) => i.v), 1e-9);
    return items.map((i) => `<div class="hbar"><span class="k">${esc(i.k)}</span><span class="bar-t"><i style="width:${(i.v / max) * 100}%"></i></span><span class="v">${fmtV(i.v)}</span></div>`).join("");
  }

  const delegations = {
    mount(root) {
      root.innerHTML = `<div class="page">
        <div class="toolbar"><span class="lbl">Filter</span><select class="sel" data-f="agent">${agentOptions(ui.f.agent)}</select>
          <select class="sel" data-f="kind" id="kind-sel"><option value="all">All kinds</option></select><span class="count" id="d-count"></span></div>
        <dl class="stats" id="d-stats"></dl>
        <div class="split">
          <section class="card"><div class="card-h"><span class="card-t">Delegated tasks</span><span class="card-m" id="d-meta"></span></div>
            <div class="card-b"><div class="tbl-wrap"><table class="tbl">
              <colgroup><col style="width:88px"><col style="width:104px"><col style="width:96px"><col style="width:120px"><col style="width:80px"><col style="width:80px"><col style="width:86px"><col style="width:76px"><col class="fb" style="width:44px"><col class="hide-md"></colgroup>
              <thead><tr><th>Time</th><th>Agent</th><th>Kind</th><th>Model</th><th class="n">Content</th><th class="n">Saved</th><th class="n">$ saved</th><th class="n">Latency</th><th class="fb">OK</th><th class="hide-md">Instruction</th></tr></thead>
              <tbody id="d-body"></tbody></table></div></div></section>
          <div class="side-col">
            <section class="card"><div class="card-h"><span class="card-t">By kind</span><span class="card-m">$ saved</span></div><div class="hbars" id="d-kinds"></div></section>
            <section class="card"><div class="card-h"><span class="card-t">By agent</span><span class="card-m">$ saved</span></div><div class="hbars" id="d-agents"></div></section>
          </div></div></div>`;
      bindFilters(root);
    },
    update(s, force) {
      const all = s.tasks || [];
      const kinds = [...new Set(all.map((t) => t.kind))].sort();
      const ks = $("#kind-sel");
      const kopts = "all|" + kinds.join("|");
      if (ks._k !== kopts) { ks.innerHTML = `<option value="all">All kinds</option>` + kinds.map((k) => `<option value="${k}"${ui.f.kind === k ? " selected" : ""}>${k}</option>`).join(""); ks._k = kopts; }
      const rows = all.filter((t) => (ui.f.agent === "all" || t.agent === ui.f.agent) && (ui.f.kind === "all" || t.kind === ui.f.kind));
      const sum = (f) => rows.reduce((a, t) => a + (f(t) || 0), 0);
      // Lead with what Hearth kept out of the frontier; zero tiles are left out (latency lives in the table).
      const spec = rows.filter((t) => t.specialist).length;
      const tiles = [
        ["Tokens kept out", fmt.tokens(sum((t) => t.tokens_saved)), sum((t) => t.tokens_saved)],
        ["$ saved", fmt.usd(sum((t) => t.usd_saved)), sum((t) => t.usd_saved)],
        ["Delegated tasks", fmt.int(rows.length), rows.length],
        ["Read by helpers", `${fmt.tokens(sum((t) => t.content_tokens))}<small>tokens of files and logs</small>`, sum((t) => t.content_tokens)],
        ["Answered by specialists", rows.length ? fmt.pct(spec / rows.length) : "—", spec],
      ].filter((t) => t[2] > 0 || apiDown());
      const statsH = tiles.map(([k, v]) => `<div class="stat"><dt>${k}</dt><dd>${v}</dd></div>`).join("");
      const st = $("#d-stats"); if (st._h !== statsH) { st.innerHTML = statsH; st._h = statsH; st.style.setProperty("--n", Math.max(1, tiles.length)); }
      $("#d-count").textContent = `${fmt.int(rows.length)} of ${fmt.int(all.length)} in ${RANGE_LABEL[s.range]}`;
      $("#d-meta").textContent = apiDown() ? "offline" : "newest first";
      const body = $("#d-body");
      body.closest("table").classList.toggle("no-fb", !rows.some((t) => t.feedback_ok != null));
      const key = `${ui.f.agent}|${ui.f.kind}|${rows.length}|${rows[0] ? rows[0].id : ""}|${s.online.api}`;
      if (force || body._k !== key) {
        body._k = key;
        body.innerHTML = rows.length ? rows.slice(0, 300).map((t) => `<tr><td class="t">${fmt.time(t.ts)}</td><td>${esc(t.agent_label)}</td><td class="k">${esc(t.kind)}</td>
          <td class="k">${esc(t.model)}${t.specialist ? '<span class="spec">spec</span>' : ""}</td><td class="n">${fmt.tokens(t.content_tokens)}</td><td class="n">${fmt.int(t.tokens_saved)}</td>
          <td class="n">${fmt.usd4(t.usd_saved)}</td><td class="n">${fmt.ms(t.latency_ms)}</td>
          <td class="fb ${t.feedback_ok === 1 ? "ok" : t.feedback_ok === 0 ? "bad" : "dim"}">${t.feedback_ok === 1 ? "✓" : t.feedback_ok === 0 ? "✗" : "·"}</td>
          <td class="ins hide-md" title="${esc(t.instruction)}">${esc(t.instruction)}</td></tr>`).join("")
          : `<tr><td colspan="10">${emptyHtml(apiDown() ? "Waiting for the Hearth API" : "No delegated tasks match", apiDown() ? "" : "Try another agent, kind or time range")}</td></tr>`;
      }
      const byKind = {}, byAgent = {};
      rows.forEach((t) => { byKind[t.kind] = (byKind[t.kind] || 0) + t.usd_saved; byAgent[t.agent_label] = (byAgent[t.agent_label] || 0) + t.usd_saved; });
      const kh = hbarsHtml(Object.entries(byKind).map(([k, v]) => ({ k, v })).sort((a, b) => b.v - a.v), fmt.usd);
      const ah = hbarsHtml(Object.entries(byAgent).map(([k, v]) => ({ k, v })).sort((a, b) => b.v - a.v), fmt.usd);
      const ke = $("#d-kinds"), ae = $("#d-agents");
      if (ke._h !== kh) { ke.innerHTML = kh; ke._h = kh; }
      if (ae._h !== ah) { ae.innerHTML = ah; ae._h = ah; }
    },
  };

  // ---------------------------------------------------------------- gateway
  // "Metering": every frontier call through the gateway. Replace-only panels appear once a specialist answers.
  const gateway = {
    mount(root) {
      root.innerHTML = `<div class="page">
        <div class="toolbar"><span class="lbl">Filter</span><select class="sel" data-f="agent">${agentOptions(ui.f.agent)}</select>
          <select class="sel" data-f="route" id="g-route" hidden><option value="all">All routes</option>${["local", "fallback", "passthrough"].map((r) => `<option value="${r}"${ui.f.route === r ? " selected" : ""}>${r}</option>`).join("")}</select>
          <span class="count" id="g-count"></span></div>
        <dl class="stats" id="g-stats"></dl>
        <div class="split">
          <section class="card"><div class="card-h"><span class="card-t">Metered calls</span><span class="card-m">newest first</span></div>
            <div class="card-b"><div class="tbl-wrap"><table class="tbl">
              <colgroup><col style="width:86px"><col style="width:96px"><col><col style="width:80px"><col style="width:112px"><col style="width:58px"><col style="width:54px"><col style="width:84px"><col style="width:62px"><col style="width:62px"></colgroup>
              <thead><tr><th>Time</th><th>Agent</th><th>Model</th><th>Kind</th><th>Route</th><th class="n">In</th><th class="n">Out</th><th class="n">Spent</th><th class="n">Saved</th><th class="n">Latency</th></tr></thead>
              <tbody id="g-body"></tbody></table></div></div></section>
          <div class="side-col">
            <section class="card"><div class="card-h"><span class="card-t">By model</span><span class="card-m">frontier spend</span></div><div class="hbars" id="g-models"></div></section>
            <section class="card" id="g-replace" hidden><div class="card-h"><span class="card-t">Route mix</span><span class="card-m" id="g-mix-m"></span></div>
              <div class="mix" id="g-mix"></div><div class="mix-legend" id="g-mix-l"></div>
              <div class="card-h" style="border-top:1px solid var(--line-2)"><span class="card-t">Answered locally by kind</span></div><div class="hbars" id="g-kinds"></div></section>
            <section class="card note" id="g-note"><p><b>Replace</b> turns on per job kind when a specialist passes its exam. Until then every call is metered and passed through to the frontier.</p></section>
          </div></div></div>`;
      bindFilters(root);
    },
    update(s, force) {
      const all = s.calls || [];
      const replaceOn = all.some((c) => c.route === "local" || c.route === "fallback" || c.usd_saved > 0);
      if (!replaceOn) ui.f.route = "all";
      const rows = all.filter((c) => (ui.f.agent === "all" || c.agent === ui.f.agent) && (ui.f.route === "all" || c.route === ui.f.route));
      const cnt = (r) => rows.filter((c) => c.route === r).length;
      const sum = (f) => rows.reduce((a, c) => a + (f(c) || 0), 0);
      // Unfiltered: totals for the whole range from the ledger (the table holds the newest 500 rows).
      const m = s.hero.metered || {};
      const whole = ui.f.agent === "all" && ui.f.route === "all" && m.calls;
      const models = whole && m.models ? m.models : [...new Set(rows.map((c) => c.model).filter(Boolean))];
      const tiles = [["Calls metered", fmt.int(whole ? m.calls : rows.length)], ["Frontier spend metered", fmt.usd(whole ? m.usd : sum((c) => c.usd))],
        ["Tokens metered", fmt.tokens(whole ? m.tokens : sum((c) => c.input_tokens + c.output_tokens + c.cache_read_tokens))],
        ["Models", `${fmt.int(models.length)}<small>${esc(models.slice(0, 2).join(", "))}${models.length > 2 ? "…" : ""}</small>`]];
      if (replaceOn) {
        if (cnt("local")) tiles.push(["Answered locally", fmt.int(cnt("local"))]);
        if (cnt("fallback")) tiles.push(["Fallback", fmt.int(cnt("fallback"))]);
        if (sum((c) => c.usd_saved) > 0) tiles.push(["$ saved", fmt.usd(sum((c) => c.usd_saved))]);
      }
      const statsH = tiles.map(([k, v]) => `<div class="stat"><dt>${k}</dt><dd>${v}</dd></div>`).join("");
      const st = $("#g-stats"); if (st._h !== statsH) { st.innerHTML = statsH; st._h = statsH; st.style.setProperty("--n", tiles.length); }
      $("#g-route").hidden = !replaceOn;
      $("#g-replace").hidden = !replaceOn;
      $("#g-note").hidden = replaceOn;
      $("#g-count").textContent = whole && m.calls > rows.length ? `newest ${fmt.int(rows.length)} of ${fmt.int(m.calls)} in ${RANGE_LABEL[s.range]}` : `${fmt.int(rows.length)} of ${fmt.int(all.length)} in ${RANGE_LABEL[s.range]}`;
      const body = $("#g-body");
      const key = `${ui.f.agent}|${ui.f.route}|${rows.length}|${rows[0] ? rows[0].id : ""}|${s.online.api}`;
      if (force || body._k !== key) {
        body._k = key;
        body.innerHTML = rows.length ? rows.slice(0, 300).map((c) => `<tr><td class="t">${fmt.time(c.ts)}</td><td>${esc(c.agent_label)}</td><td class="k">${esc(c.model)}</td>
          <td class="k">${esc(c.kind)}</td><td>${routeHtml(c.route)}</td><td class="n">${fmt.tokens(c.input_tokens)}</td><td class="n">${fmt.tokens(c.output_tokens)}</td>
          <td class="n${c.usd ? "" : " dim"}">${c.usd ? fmt.usd4(c.usd) : "—"}</td><td class="n${c.usd_saved ? "" : " dim"}">${c.usd_saved ? fmt.usd4(c.usd_saved) : "—"}</td><td class="n">${fmt.ms(c.latency_ms)}</td></tr>`).join("")
          : `<tr><td colspan="10">${emptyHtml(apiDown() ? "Waiting for the Hearth API" : "No metered calls match", apiDown() ? "" : "Point an agent's base URL at the gateway to meter its calls")}</td></tr>`;
      }
      const byModel = {};
      rows.forEach((c) => { if (c.model) byModel[c.model] = (byModel[c.model] || 0) + (c.usd || 0); });
      const mh = hbarsHtml(Object.entries(byModel).filter(([, v]) => v >= 0.005).map(([k, v]) => ({ k, v })).sort((a, b) => b.v - a.v).slice(0, 6), fmt.usd);
      const me = $("#g-models"); if (me._h !== mh) { me.innerHTML = mh; me._h = mh; }
      if (!replaceOn) return;
      const mix = [["local", "var(--coal)"], ["fallback", "var(--marigold)"], ["passthrough", "color-mix(in srgb, var(--coal) 20%, transparent)"]];
      const total = rows.length || 1;
      $("#g-mix").innerHTML = mix.map(([r, c]) => `<i style="flex-grow:${cnt(r)};background:${c}"></i>`).join("");
      $("#g-mix-l").innerHTML = mix.map(([r, c]) => `<span><i class="sw" style="background:${c}"></i>${r} ${fmt.pct(cnt(r) / total)}</span>`).join("");
      $("#g-mix-m").textContent = `${fmt.int(rows.length)} calls`;
      const byKind = {};
      rows.filter((c) => c.route === "local").forEach((c) => { byKind[c.kind] = (byKind[c.kind] || 0) + 1; });
      const kh = hbarsHtml(Object.entries(byKind).map(([k, v]) => ({ k, v })).sort((a, b) => b.v - a.v), fmt.int);
      const ke = $("#g-kinds"); if (ke._h !== kh) { ke.innerHTML = kh; ke._h = kh; }
    },
  };

  // ---------------------------------------------------------------- specialists
  const specialists = {
    mount(root) {
      root.innerHTML = `<div class="page">
        <section class="card"><div class="card-h"><span class="card-t" id="sp-job-t">Current training job</span><span class="card-m" id="sp-job-m"></span></div>
          <div class="big-train" id="sp-job"></div></section>
        <section class="card"><div class="card-h"><span class="card-t">Adapters</span><span class="card-m" id="sp-meta"></span></div>
          <div class="tbl-wrap"><table class="tbl">
            <colgroup><col style="width:130px"><col style="width:100px"><col><col style="width:80px"><col style="width:80px"><col style="width:80px"><col style="width:100px"><col style="width:90px"><col style="width:80px"><col style="width:132px"></colgroup>
            <thead><tr><th>Kind</th><th>Status</th><th>Base model</th><th class="n">Train</th><th class="n">Exam n</th><th class="n">Base</th><th class="n">Specialist</th><th class="n">× base</th><th>Exam</th><th>Created</th></tr></thead>
            <tbody id="sp-body"></tbody></table></div></section>
        <section class="card"><div class="card-h"><span class="card-t">Training jobs</span><span class="card-m">from the engine</span></div>
          <div class="tbl-wrap"><table class="tbl">
            <colgroup><col style="width:160px"><col style="width:140px"><col style="width:60px"><col style="width:156px"><col style="width:120px"><col style="width:90px"><col style="width:90px"><col></colgroup>
            <thead><tr><th>Job</th><th>Kind</th><th>GPU</th><th>Status</th><th>Progress</th><th class="n">Loss</th><th class="n">GPU time</th><th>Message</th></tr></thead>
            <tbody id="sp-jobs"></tbody></table></div></section></div>`;
    },
    update(s) {
      const box = $("#sp-job"), j = s.job;
      if (j && s.online.engine) {
        if (box._id !== j.id) {
          box._id = j.id;
          box.innerHTML = trainStripHtml() + `<div class="loss-big"><div class="hd"><span>Training loss · live</span><span class="mono l-last"></span></div><svg class="loss-svg" aria-hidden="true"></svg></div>`;
        }
        updateTrainStrip($(".train", box), j, s);
        const ok = lossSvg($(".loss-svg", box), j.id, 400, 110);
        const h = lossHist.get(j.id) || [];
        $(".l-last", box).textContent = ok ? h[h.length - 1][1].toFixed(3) : "";
        box.classList.toggle("no-loss", !ok);
        $("#sp-job-t").textContent = j.active ? "Current training job" : "Last training run";
        $("#sp-job-m").textContent = j.active ? (j.trainer_state || j.status) : `${j.target || j.kind} · ${fmt.dur(j.gpu_seconds)} on GPU${j.gpu ?? s.config.train_gpu}`;
      } else if (box._id !== "none") {
        box._id = "none";
        box.innerHTML = emptyHtml(s.online.engine ? `GPU${s.config.train_gpu} is idle` : "Engine offline", s.online.engine ? "Training starts in the next idle window" : "");
        $("#sp-job-m").textContent = "";
      }
      const body = $("#sp-body");
      const key = (s.online.api ? "1" : "0") + s.adapters.map((a) => a.id + a.status + a.exam).join();
      if (body._k !== key) {
        body._k = key;
        $("#sp-meta").textContent = s.online.api && s.adapters.length ? `${specMeta(s)} · held-out exam, LLM judge` : "";
        body.innerHTML = s.adapters.length ? s.adapters.map((a) => `<tr data-status="${esc(specStatus(a.status))}"><td class="k">${esc(a.kind)}</td><td>${specChip(a)}</td>
          <td class="k soft">${esc((a.base || "").split("/").pop())}</td><td class="n">${fmt.int(a.n_train)}</td><td class="n">${fmt.int(a.n_test)}</td>
          <td class="n">${fmt.pct(a.base_rate)}</td><td class="n score-spec">${fmt.pct(a.exam)}</td><td class="n">${multHtml(a)}</td>
          <td>${duo(a)}</td><td class="t">${a.ts ? new Date(a.ts * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }) : "—"}</td></tr>`).join("")
          : `<tr><td colspan="10">${emptyHtml(apiDown() ? "Waiting for the Hearth API" : "No adapters registered yet")}</td></tr>`;
      }
      const jobs = (s.jobs || []).filter((x) => !["failed", "cancelled"].includes(x.status));
      $("#sp-jobs").innerHTML = jobs.length ? jobs.map((x) => `<tr><td class="k soft">${esc(x.id)}</td><td class="k">${esc(x.kind)}</td><td class="k">${x.gpu ?? "—"}</td>
        <td>${chip(x.stopping ? "yielded" : x.status, x.stopping ? "yielding" : x.status)}${x.simulated ? ' <span class="tag tag-sim">Sim</span>' : ""}</td>
        <td><span class="bar"><span class="bar-t"><i style="width:${(x.progress || 0) * 100}%;background:var(--marigold)"></i></span><span class="bar-v">${fmt.pct(x.progress)}</span></span></td>
        <td class="n">${x.loss != null ? x.loss.toFixed(3) : "—"}</td><td class="n">${fmt.dur(x.gpu_seconds)}</td><td class="ins" title="${esc(x.message)}">${esc(x.message)}</td></tr>`).join("")
        : `<tr><td colspan="8">${emptyHtml(s.online.engine ? "No jobs yet" : "Engine offline")}</td></tr>`;
    },
  };

  // ---------------------------------------------------------------- gpus
  const gpus = {
    mount(root) {
      root.innerHTML = `<div class="page"><div class="gpu-tiles" id="gt"></div>
        <section class="card"><div class="card-h"><span class="card-t">Jobs on our GPUs</span><span class="card-m">trainers yield the moment another user's process appears on GPU1</span></div>
          <div class="tbl-wrap"><table class="tbl">
            <colgroup><col style="width:160px"><col style="width:140px"><col style="width:60px"><col style="width:156px"><col style="width:120px"><col style="width:90px"><col></colgroup>
            <thead><tr><th>Job</th><th>Kind</th><th>GPU</th><th>Status</th><th>Progress</th><th class="n">GPU time</th><th>Message</th></tr></thead>
            <tbody id="gj"></tbody></table></div></section></div>`;
    },
    update(s) {
      const box = $("#gt");
      s.gpus.forEach((g) => {
        let el = box.querySelector(`[data-idx="${g.idx}"]`);
        if (!el) {
          el = document.createElement("article");
          el.className = "card gt";
          el.dataset.idx = g.idx;
          el.innerHTML = `<div class="gt-h"><span class="g-id">GPU${g.idx}</span><span class="g-role"><span class="rd"></span><span class="rt"></span></span></div>
            <div class="gt-u"><span class="u">—</span><small>% util</small></div>${sparkSvg()}
            <span class="bar mem"><span class="bar-t"><i></i></span><span class="bar-v">—</span></span>
            <div class="gt-tags"></div><div class="gt-why"></div>`;
          box.appendChild(el);
        }
        el.dataset.role = g.role;
        el.dataset.online = g.online ? "1" : "0";
        $(".rt", el).textContent = gpuRoleText(g);
        countTo($(".u", el), g.online ? g.util : null, "int");
        setSpark($("svg", el), gpuHist.get(g.idx) || [], 100, 34);
        const mp = g.mem_total_mb ? (g.mem_used_mb / g.mem_total_mb) * 100 : 0;
        $(".bar.mem i", el).style.width = g.online ? `${mp}%` : "0%";
        $(".bar.mem .bar-v", el).textContent = g.online && g.mem_total_mb ? `${fmt.gb(g.mem_used_mb)} / ${fmt.gb(g.mem_total_mb)} GB` : "—";
        const tags = [];
        if (g.role === "yielded") tags.push('<span class="tag tag-mari">Stepped aside</span>');
        if (g.simulated) tags.push('<span class="tag tag-sim" title="Demo: a simulated other-user job on the train GPU">Simulation</span>');
        if (g.hearth_procs && g.role !== "yielded" && g.ours) tags.push('<span class="tag tag-coal">Hearth</span>');
        if (g.foreign_procs) tags.push(`<span class="tag">${g.foreign_procs} foreign</span>`);
        if (g.stale) tags.push('<span class="tag">Stale</span>');
        const th = tags.join("");
        const te = $(".gt-tags", el); if (te._h !== th) { te.innerHTML = th; te._h = th; }
        const why = g.busy_reason || (g.foreign || []).join(", ") || (g.idle_for_s ? `idle ${fmt.dur(g.idle_for_s)}` : "");
        $(".gt-why", el).textContent = why;
        $(".gt-why", el).title = why;
      });
      const jobs = (s.jobs || []).filter((x) => !["failed", "cancelled"].includes(x.status));
      $("#gj").innerHTML = jobs.length ? jobs.map((x) => `<tr><td class="k soft">${esc(x.id)}</td><td class="k">${esc(x.kind)}</td><td class="k">${x.gpu ?? "—"}</td>
        <td>${chip(x.stopping ? "yielded" : x.status, x.stopping ? "yielding" : x.status)}${x.simulated ? ' <span class="tag tag-sim">Sim</span>' : ""}</td>
        <td><span class="bar"><span class="bar-t"><i style="width:${(x.progress || 0) * 100}%;background:var(--marigold)"></i></span><span class="bar-v">${fmt.pct(x.progress)}</span></span></td>
        <td class="n">${fmt.dur(x.gpu_seconds)}</td><td class="ins" title="${esc(x.message)}">${esc(x.message)}</td></tr>`).join("")
        : `<tr><td colspan="7">${emptyHtml(s.online.engine ? "No jobs yet" : "Engine offline")}</td></tr>`;
    },
  };

  // ---------------------------------------------------------------- bench
  const TASK_NAMES = {
    ci_log_triage: "CI log triage", summarize_module: "Summarize module", package_overview: "Package overview",
    explain_function: "Explain function", failing_test: "Failing test triage", locate_behaviour: "Locate behaviour",
    commit_message: "Commit message", add_docstrings: "Add docstrings",
  };
  const taskName = (t) => TASK_NAMES[t] || String(t).replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
  const redHtml = (v) => (v == null ? "—" : `<span class="neg">${v >= 0 ? "−" : "+"}</span>${Math.round(Math.abs(v) * 100)}%`);
  const okc = (m) => (m ? `<span class="${m.success === m.n ? "ok" : "bad"}">${m.success}/${m.n}</span>` : "—");

  const bench = {
    mount(root) {
      root.innerHTML = `<div class="page">
        <div class="toolbar"><span class="lbl">Run</span><select class="sel" id="b-group"></select><span class="count" id="b-meta"></span></div>
        <div class="bench-hi" id="b-hi"></div>
        <div class="grid-2">
          <section class="card"><div class="card-h"><span class="card-t">Frontier $ per task</span>
            <div class="card-m"><span class="legend"><i class="sw" style="background:color-mix(in srgb, var(--coal) 30%, transparent)"></i>Agent alone</span><span class="legend"><i class="sw sw-d"></i>With Hearth</span></div></div>
            <div class="bchart" id="b-chart"></div></section>
          <section class="card"><div class="card-h"><span class="card-t">Frontier tokens per task</span>
            <div class="card-m"><span class="legend"><i class="sw" style="background:color-mix(in srgb, var(--coal) 30%, transparent)"></i>Agent alone</span><span class="legend"><i class="sw sw-d"></i>With Hearth</span></div></div>
            <div class="bchart" id="b-chart-t"></div></section>
        </div>
        <section class="card"><div class="card-h"><span class="card-t">Before → after, per task</span><span class="card-m">mean per task over repeats · strongest first</span></div>
          <div class="tbl-wrap"><table class="tbl">
            <colgroup><col style="width:110px"><col style="width:170px"><col><col><col style="width:64px"><col><col><col style="width:64px"><col style="width:76px"><col style="width:76px"><col style="width:76px"></colgroup>
            <thead><tr><th>Agent</th><th>Task</th><th class="n">Alone tokens</th><th class="n">Alone $</th><th>Pass</th><th class="n">Hearth tokens</th><th class="n">Hearth $</th><th>Pass</th><th class="n">Δ tokens</th><th class="n">Δ $</th><th class="n">Deleg.</th></tr></thead>
            <tbody id="b-body"></tbody></table></div></section></div>`;
      $("#b-group", root).addEventListener("change", (e) => { ui.benchGroup = e.target.value; poll(true); });
    },
    update(s) {
      const b = s.bench;
      const sel = $("#b-group");
      const groups = b ? b.groups || [b.group] : [];
      const gk = groups.join("|") + "|" + (b ? b.group : "");
      if (sel._k !== gk) { sel._k = gk; sel.innerHTML = groups.map((g) => `<option value="${esc(g)}"${b && g === b.group ? " selected" : ""}>${esc(g)}</option>`).join(""); }
      sel.hidden = !groups.length;
      const key = b ? JSON.stringify([b.group, b.agents.map((a) => [a.agent, a.usd_reduction])]) : "none";
      const hi = $("#b-hi");
      if (hi._k === key) return;
      hi._k = key;
      if (!b || !b.agents.length) {
        hi.style.setProperty("--n", 1);
        hi.innerHTML = `<section class="card">${emptyHtml("No benchmark run yet", "Run <code>python -m bench.run --agents opencode --modes baseline,hearth --tasks all</code> on the dev machine")}</section>`;
        $("#b-chart").innerHTML = ""; $("#b-chart-t").innerHTML = ""; $("#b-body").innerHTML = ""; $("#b-meta").textContent = "";
        return;
      }
      // Lead with the strongest per-task wins where Hearth stayed correct, then each agent's paired total.
      const cards = (b.highlights || []).map((t) => `<article class="card bh">
          <div class="bh-t"><span>${esc(taskName(t.task))}</span><span class="soft">${esc(t.label)}</span></div>
          <div class="bh-pct">${redHtml(t.usd_reduction)}</div>
          <div class="bh-s">frontier $ · ${fmt.usd4(t.baseline.usd)} → ${fmt.usd4(t.hearth.usd)}</div>
          <div class="bh-f">${t.token_reduction > 0 ? `tokens −${Math.round(t.token_reduction * 100)}% · ` : ""}passed ${t.hearth.success}/${t.hearth.n}</div></article>`);
      b.agents.forEach((a) => {
        if (!a.baseline || !a.hearth || a.usd_reduction == null) return;
        cards.push(`<article class="card bh bh-total">
          <div class="bh-t"><span>Paired total</span><span class="soft">${esc(a.label)} · ${a.tasks} tasks</span></div>
          <div class="bh-pct">${redHtml(a.usd_reduction)}</div>
          <div class="bh-s">frontier $ · ${fmt.usd4(a.baseline.usd)} → ${fmt.usd4(a.hearth.usd)}</div>
          <div class="bh-f">${a.token_reduction > 0 ? `tokens −${Math.round(a.token_reduction * 100)}% · ` : ""}passed ${a.hearth.success}/${a.hearth.n}</div></article>`);
      });
      hi.style.setProperty("--n", Math.max(1, Math.min(4, cards.length)));
      hi.innerHTML = cards.join("");
      const tasks = [];
      b.agents.forEach((a) => (a.per_task || []).forEach((t) => tasks.push({ agent: a.label, ...t })));
      tasks.sort((x, y) => (y.usd_reduction ?? -9) - (x.usd_reduction ?? -9));
      $("#b-chart").innerHTML = benchChart(tasks, "usd", fmt.usd4, b.agents.length > 1);
      $("#b-chart-t").innerHTML = benchChart(tasks, "tokens", fmt.tokens, b.agents.length > 1);
      const d = (v) => (v == null ? "—" : `${v >= 0 ? "−" : "+"}${Math.round(Math.abs(v) * 100)}%`);
      $("#b-body").innerHTML = tasks.map((t) => `<tr><td>${esc(t.agent)}</td><td>${esc(taskName(t.task))}</td>
        <td class="n">${t.baseline ? fmt.tokens(t.baseline.tokens) : "—"}</td><td class="n">${t.baseline ? fmt.usd4(t.baseline.usd) : "—"}</td><td>${okc(t.baseline)}</td>
        <td class="n">${t.hearth ? fmt.tokens(t.hearth.tokens) : "—"}</td><td class="n">${t.hearth ? fmt.usd4(t.hearth.usd) : "—"}</td><td>${okc(t.hearth)}</td>
        <td class="n">${d(t.token_reduction)}</td><td class="n">${d(t.usd_reduction)}</td>
        <td class="n">${t.hearth && t.hearth.delegations != null ? t.hearth.delegations : "—"}</td></tr>`).join("");
      const when = new Date(b.ts * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
      $("#b-meta").textContent = `${when} · ${b.source === "local" ? "bench/results" : "Hearth API"}${/^demo/.test(b.group) ? " · demo data" : ""}`;
    },
  };

  function benchChart(tasks, key, f, showAgent) {
    if (!tasks.length) return "";
    const rowH = 22, labelW = 170, W = 560, valW = 64;
    const max = Math.max(...tasks.map((t) => Math.max(t.baseline ? t.baseline[key] : 0, t.hearth ? t.hearth[key] : 0)), 1e-9);
    const iw = W - labelW - valW;
    let out = "", y = 0;
    tasks.forEach((t) => {
      const bw = t.baseline ? (t.baseline[key] / max) * iw : 0, hw = t.hearth ? (t.hearth[key] / max) * iw : 0;
      const label = (showAgent ? `${t.agent.split(" ")[0]} · ` : "") + taskName(t.task);
      out += `<text class="ax" x="0" y="${y + 13}" style="font-size:11px;fill:var(--coal)">${esc(label)}</text>
        <rect class="b-base" x="${labelW}" y="${y + 2}" width="${bw.toFixed(1)}" height="8" rx="1.5"/>
        <rect class="b-hearth" x="${labelW}" y="${y + 11}" width="${hw.toFixed(1)}" height="8" rx="1.5"/>
        <text class="ax" x="${W}" y="${y + 13}" text-anchor="end">${t.hearth ? f(t.hearth[key]) : "—"}</text>`;
      y += rowH;
    });
    return `<svg viewBox="0 0 ${W} ${y}" style="height:${y}px" preserveAspectRatio="xMinYMin meet">${out}</svg>`;
  }

  const VIEW_IMPL = { overview, delegations, gateway, specialists, gpus, bench };

  // ---------------------------------------------------------------- shell
  function renderShell(s) {
    const live = $("#live"), label = $("#live-label");
    let st = "live", text = "Live";
    if (ui.failed) { st = "offline"; text = "Offline"; }
    else if (!s.online.api && !s.online.engine) { st = "offline"; text = "Offline"; }
    else if (!s.online.api || !s.online.engine) { st = "partial"; text = "Partial"; }
    live.dataset.state = st;
    label.textContent = text;
    const conn = (k, v) => {
      const li = $(`#conn li[data-k="${k}"]`);
      li.dataset.s = v === true ? "up" : v === false ? "down" : "unknown";
      $(".cv", li).textContent = v === true ? "up" : v === false ? "down" : "—";
    };
    if (ui.failed) { conn("api", null); conn("engine", null); conn("helper", null); }
    else { conn("api", s.health.api); conn("engine", s.health.engine); conn("helper", s.health.api ? s.health.helper : null); }
    $("#updated").textContent = ui.failed ? "Retrying…" : `Updated ${fmt.time(s.ts)}`;
  }

  function setView(v) {
    if (v === "metering") v = "gateway";
    if (!VIEW_IMPL[v]) v = "overview";
    ui.view = v;
    const root = $("#view");
    root.className = "view";
    root.innerHTML = "";
    $$(".nav a").forEach((a) => (a.dataset.view === v ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current")));
    $("#page-title").textContent = VIEWS[v].title;
    $("#page-sub").textContent = VIEWS[v].sub;
    document.title = `Hearth · ${VIEWS[v].title}`;
    actPrimed = false;
    VIEW_IMPL[v].mount(root);
    if (ui.data) {
      try { VIEW_IMPL[v].update(ui.data); } catch (e) { console.error(e); }
    }
    poll(true);
  }

  function setRange(r) {
    ui.range = r;
    localStorage.setItem("hearth.range", r);
    $$("#range button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.range === r)));
    poll(true);
  }

  let timer = null, inflight = false;
  async function poll(now) {
    if (now) { clearTimeout(timer); }
    if (inflight && !now) return;
    inflight = true;
    const view = ui.view;
    try {
      const bg = view === "bench" && ui.benchGroup ? `&bench_group=${encodeURIComponent(ui.benchGroup)}` : "";
      const r = await fetch(`/api/state?range=${encodeURIComponent(ui.range)}&view=${encodeURIComponent(view)}${bg}`, { cache: "no-store" });
      if (!r.ok) throw new Error(String(r.status));
      const s = await r.json();
      if (view !== ui.view) return;
      ui.failed = false;
      ui.data = s;
      feedHistories(s);
      renderShell(s);
      VIEW_IMPL[ui.view].update(s);
    } catch (e) {
      ui.failed = true;
      if (ui.data) renderShell(ui.data); else renderShell({ online: { api: false, engine: false }, health: {}, ts: 0 });
    } finally {
      inflight = false;
      clearTimeout(timer);
      timer = setTimeout(() => poll(false), POLL_MS);
    }
  }

  $$("#range button").forEach((b) => b.addEventListener("click", () => setRange(b.dataset.range)));
  $$("#range button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.range === ui.range)));
  window.addEventListener("hashchange", () => setView((location.hash.match(/^#\/(\w+)/) || [])[1]));
  let rz = null;
  window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => { if (ui.data && ui.view === "overview") renderChart(ui.data); }, 120); });
  setView((location.hash.match(/^#\/(\w+)/) || [])[1] || "overview");
})();
