/* Hearth dashboard: polls /api/state every 2s and renders it. No framework, no chart library. */
(() => {
  "use strict";
  const POLL_MS = 2000;
  const FEED_ROWS = 11;
  const SPARK_N = 40;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const $ = (sel, root = document) => root.querySelector(sel);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // ---------------------------------------------------------------- formatting
  const fmt = {
    usd(v) {
      if (v == null || !isFinite(v)) return "—";
      const neg = v < 0; const a = Math.abs(v);
      const s = a >= 1000 ? Math.round(a).toLocaleString("en-US") : a.toFixed(2);
      return (neg ? "−$" : "$") + s;
    },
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
    gb(mb) { return mb == null ? "—" : (mb / 1024).toFixed(mb >= 10240 ? 0 : 1); },
    time(ts) { const d = new Date(ts * 1000); return d.toLocaleTimeString("en-GB", { hour12: false }); },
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

  // ---------------------------------------------------------------- count-up
  const easeOut = (t) => (t >= 1 ? 1 : 1 - Math.pow(2, -10 * t));
  function countTo(el, to, kind) {
    if (!el) return;
    kind = kind || el.dataset.fmt || "int";
    const f = fmt[kind];
    if (to == null || !isFinite(to)) { el._v = null; el.textContent = "—"; return; }
    const from = el._v;
    if (from == null || reduce || from === to) { el._v = to; el.textContent = f(to); return; }
    el._v = to;
    const start = performance.now(), dur = Math.min(1400, 700 + Math.abs(to - from) / Math.max(Math.abs(to), 1) * 900);
    cancelAnimationFrame(el._raf);
    const step = (now) => {
      const t = easeOut((now - start) / dur);
      el.textContent = f(from + (to - from) * t);
      if (t < 1) el._raf = requestAnimationFrame(step);
    };
    el._raf = requestAnimationFrame(step);
  }

  // ---------------------------------------------------------------- reveals + nav
  function setupMotion() {
    document.querySelectorAll('[data-reveal="lines"] .w').forEach((w, i) => w.style.setProperty("--i", i));
    const io = new IntersectionObserver((entries) => {
      for (const en of entries) if (en.isIntersecting) { en.target.dataset.in = ""; io.unobserve(en.target); }
    }, { rootMargin: "0px 0px -6% 0px", threshold: 0.08 });
    document.querySelectorAll("[data-reveal]").forEach((el) => io.observe(el));
    document.documentElement.classList.add("motion-ready");
    const onScroll = () => {
      if (window.scrollY > 24) document.documentElement.dataset.scrolled = "";
      else delete document.documentElement.dataset.scrolled;
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  // ---------------------------------------------------------------- status
  let firstOk = false;
  function renderStatus(s, failed) {
    const pill = $("#live-pill"), label = $("#live-label"), toast = $("#toast");
    let state, text, note = "";
    if (failed) { state = "offline"; text = "Offline"; note = "Dashboard server unreachable · retrying"; }
    else if (s.online.api && s.online.engine) { state = "live"; text = "Live"; }
    else if (s.online.api) { state = "partial"; text = "Live"; note = "Engine unreachable · GPU data paused"; }
    else if (s.online.engine) { state = "partial"; text = "Live · GPUs"; note = "Hearth API unreachable · retrying"; }
    else { state = "offline"; text = "Offline"; note = "Hearth API and engine unreachable · retrying"; }
    pill.dataset.state = state;
    label.textContent = text;
    if (state === "offline" || (!failed && !s.online.api)) document.documentElement.dataset.offline = ""; else delete document.documentElement.dataset.offline;
    const kicker = $("#hero-kicker");
    if (kicker) kicker.textContent = failed || !s.online.api ? "Offline · waiting for the Hearth API" : "Live · helper agents on our own GPUs";
    if (note && firstOk !== null) { toast.hidden = false; toast.textContent = note; } else toast.hidden = true;
    if (!failed) {
      $("#up-api").dataset.ok = s.online.api ? "1" : "0";
      $("#up-engine").dataset.ok = s.online.engine ? "1" : "0";
    }
  }

  // ---------------------------------------------------------------- hero
  function renderHero(s) {
    const h = s.hero, on = s.online.api;
    const v = (x) => (on ? x : null);
    countTo($("#net-usd"), v(h.net_usd), "usd");
    countTo($("#tokens-saved"), v(h.tokens_saved), "tokens");
    countTo($("#m-tasks"), v(h.delegate.n), "int");
    countTo($("#m-local"), v(h.replace.n_local), "int");
    countTo($("#m-gpu"), v(h.gpu_usd), "usd");
    countTo($("#d-usd"), v(h.delegate.usd), "usd");
    countTo($("#d-n"), v(h.delegate.n), "int");
    countTo($("#d-tok"), v(h.delegate.tokens), "tokens");
    countTo($("#r-usd"), v(h.replace.usd), "usd");
    countTo($("#r-n"), v(h.replace.n_local), "int");
    countTo($("#r-tok"), v(h.replace.tokens), "tokens");
    countTo($("#r-fb"), v(h.replace.n_fallback), "int");
    const d = Math.max(0, h.delegate.usd), r = Math.max(0, h.replace.usd), tot = d + r;
    $("#seg-delegate").style.flexGrow = on ? (tot ? d / tot : 1) : 0;
    $("#seg-replace").style.flexGrow = on && tot ? r / tot : 0;
    const since = new Date(h.since_ts * 1000);
    const sameDay = since.toDateString() === new Date().toDateString();
    $("#split-since").textContent = on ? (sameDay ? `Today · since ${fmt.time(h.since_ts).slice(0, 5)}` : `Since ${since.toLocaleDateString("en-GB", { day: "numeric", month: "short" })}`) : "Waiting for the API";
  }

  // ---------------------------------------------------------------- GPUs
  const sparks = new Map();
  function sparkPath(vals) {
    const pts = [];
    const span = Math.max(1, vals.length - 1);
    vals.forEach((v, i) => pts.push([(i / span) * 100, 28 - (Math.max(0, Math.min(100, v)) / 100) * 26]));
    if (pts.length === 1) pts.unshift([0, pts[0][1]]);
    const line = pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(2) + " " + p[1].toFixed(2)).join(" ");
    const fill = line + ` L${pts[pts.length - 1][0].toFixed(2)} 30 L${pts[0][0].toFixed(2)} 30 Z`;
    return { line, fill };
  }
  const ROLE_TEXT = { serving: "Serving", training: "Training", yielded: "Yielded", idle: "Idle", "not ours": "Not ours" };
  function renderGpus(s) {
    const strip = $("#gpu-strip");
    s.gpus.forEach((g) => {
      let el = strip.querySelector(`[data-idx="${g.idx}"]`);
      if (!el) {
        el = document.createElement("article");
        el.className = "slip gpu";
        el.dataset.idx = g.idx;
        el.innerHTML = `
          <div class="slip-top label"><span>GPU ${g.idx}</span><span class="g-total"></span></div>
          <div class="gpu-body">
            <span class="label gpu-role"><span class="dot"></span><span class="role-text"></span></span>
            <div class="gpu-util"><span class="u">—</span><small>%</small></div>
            <svg class="gpu-spark" viewBox="0 0 100 30" preserveAspectRatio="none" aria-hidden="true"><path class="fill" d=""/><path class="stroke" d=""/></svg>
            <div class="mem"><div class="mem-track"><span></span></div><div class="mem-text"></div></div>
            <div class="gpu-badges"></div>
          </div>`;
        strip.appendChild(el);
      }
      el.dataset.role = g.role;
      el.dataset.online = g.online ? "1" : "0";
      $(".role-text", el).textContent = g.online ? ROLE_TEXT[g.role] || g.role : (g.role === "not ours" ? "Not ours" : "No signal");
      const uEl = $(".u", el);
      countTo(uEl, g.online ? g.util : null, "int");
      $(".g-total", el).textContent = g.mem_total_mb ? `${fmt.gb(g.mem_total_mb)} GB` : "";
      const memPct = g.mem_total_mb ? (g.mem_used_mb / g.mem_total_mb) * 100 : 0;
      $(".mem-track > span", el).style.width = `${Math.min(100, memPct)}%`;
      $(".mem-text", el).textContent = g.online && g.mem_total_mb ? `${fmt.gb(g.mem_used_mb)} / ${fmt.gb(g.mem_total_mb)} GB` : "memory —";
      if (g.online) {
        const arr = sparks.get(g.idx) || [];
        arr.push(g.util);
        while (arr.length > SPARK_N) arr.shift();
        sparks.set(g.idx, arr);
        const p = sparkPath(arr);
        $(".gpu-spark .stroke", el).setAttribute("d", p.line);
        $(".gpu-spark .fill", el).setAttribute("d", p.fill);
      }
      const badges = [];
      if (g.role === "yielded") badges.push('<span class="badge badge-marigold">Stepped aside</span>');
      if (g.foreign_procs > 0) badges.push(`<span class="badge">${g.foreign_procs} foreign proc${g.foreign_procs > 1 ? "s" : ""}</span>`);
      if (g.ours && g.hearth_procs > 0 && g.role !== "yielded") badges.push('<span class="badge badge-coal">Hearth</span>');
      const html = badges.join("");
      const bEl = $(".gpu-badges", el);
      if (bEl._html !== html) { bEl.innerHTML = html; bEl._html = html; }
    });
  }

  // ---------------------------------------------------------------- savings
  function renderAgents(s) {
    const list = $("#agent-list");
    const max = Math.max(...s.agents.map((a) => a.usd), 0.000001);
    s.agents.forEach((a) => {
      let li = list.querySelector(`[data-key="${a.key}"]`);
      if (!li) {
        li = document.createElement("li");
        li.className = "agent-row";
        li.dataset.key = a.key;
        li.innerHTML = `<span class="agent-name">${esc(a.label)}</span><span class="agent-usd" data-fmt="usd">—</span>
          <div class="agent-bar"><span></span></div>
          <div class="agent-meta label"><span><span class="a-n">0</span> jobs</span><span><span class="a-tok">0</span> tokens kept out</span></div>`;
        list.appendChild(li);
      }
      const on = s.online.api;
      countTo($(".agent-usd", li), on ? a.usd : null, "usd");
      countTo($(".a-n", li), on ? a.n : null, "int");
      countTo($(".a-tok", li), on ? a.tokens : null, "tokens");
      $(".agent-bar > span", li).style.width = on ? `${(a.usd / max) * 100}%` : "0%";
      if (!a.n && !a.usd) li.dataset.zero = ""; else delete li.dataset.zero;
    });
    $("#agents-meta").textContent = s.online.api ? `${fmt.int(s.agents.reduce((t, a) => t + a.n, 0))} jobs` : "Offline";
  }

  function renderKinds(s) {
    const list = $("#kind-list");
    const kinds = s.kinds.slice(0, 8);
    if (!s.online.api || !kinds.length) {
      const msg = s.online.api ? "No jobs yet today." : "Waiting for the Hearth API.";
      if (list._empty !== msg) {
        list.innerHTML = `<li class="empty"><span class="serif">${msg}</span><span class="label">Savings by job kind appear with the first delegated task</span></li>`;
        list._empty = msg;
      }
      $("#kinds-meta").textContent = s.online.api ? "Today" : "Offline";
      return;
    }
    if (list._empty) { list.innerHTML = ""; list._empty = null; }
    const max = Math.max(...kinds.map((k) => k.usd), 0.000001);
    const want = kinds.map((k) => k.kind);
    [...list.children].forEach((c) => { if (!want.includes(c.dataset.kind)) c.remove(); });
    kinds.forEach((k, i) => {
      let li = list.querySelector(`[data-kind="${CSS.escape(k.kind)}"]`);
      if (!li) {
        li = document.createElement("li");
        li.className = "kind-row";
        li.dataset.kind = k.kind;
        li.innerHTML = `<span class="kind-name">${esc(k.kind)}</span><div class="kind-bar"><span></span></div><span class="kind-usd">—</span><span class="kind-n"></span>`;
      }
      if (list.children[i] !== li) list.insertBefore(li, list.children[i] || null);
      countTo($(".kind-usd", li), k.usd, "usd");
      $(".kind-n", li).textContent = `${fmt.int(k.n)} jobs`;
      requestAnimationFrame(() => { $(".kind-bar > span", li).style.width = `${Math.max(1.5, (k.usd / max) * 100)}%`; });
    });
    $("#kinds-meta").textContent = `${kinds.length} kinds`;
  }

  // ---------------------------------------------------------------- learn
  const STAGES = ["Log", "Label", "Train", "Exam", "Live"];
  const lossHist = new Map();
  function renderLoss(card, j) {
    const m = /loss\s*[:=]?\s*([\d.]+)/i.exec(j.message || "");
    const box = $(".loss", card);
    let hist = lossHist.get(j.id) || [];
    if (m) {
      const step = /(\d+)\s*\/\s*\d+/.exec(j.message || "");
      const x = step ? +step[1] : hist.length;
      const y = parseFloat(m[1]);
      if (!hist.length || hist[hist.length - 1][0] !== x) hist.push([x, y]);
      if (hist.length > 200) hist.shift();
      lossHist.set(j.id, hist);
    }
    if (hist.length < 2) { box.hidden = true; return; }
    box.hidden = false;
    const xs = hist.map((p) => p[0]), ys = hist.map((p) => p[1]);
    const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const pts = hist.map(([x, y]) => [((x - x0) / Math.max(1e-9, x1 - x0)) * 100, 3 + (1 - (y - y0) / Math.max(1e-9, y1 - y0)) * 34]);
    const line = pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(2) + " " + p[1].toFixed(2)).join(" ");
    $(".curve", box).setAttribute("d", line);
    $(".area", box).setAttribute("d", line + ` L100 40 L0 40 Z`);
    $(".l-last", box).textContent = ys[ys.length - 1].toFixed(2);
  }

  function renderTrain(s) {
    const card = $("#train-card");
    const j = s.job;
    const shape = !s.online.engine ? "offline" : j ? `job:${j.id}` : "none";
    if (card._shape !== shape) {
      card._shape = shape;
      if (shape === "offline" || shape === "none") {
        const title = shape === "offline" ? "Engine offline" : "GPU1 is resting";
        const sub = shape === "offline" ? "Training status returns when the engine does" : "Training starts in the next idle window";
        card.dataset.status = "none";
        card.innerHTML = `<div class="slip-top label"><span>Training · GPU${s.config.train_gpu}</span><span>—</span></div>
          <div class="empty"><span class="serif">${title}</span><span class="label">${sub}</span></div>`;
        return;
      }
      card.innerHTML = `<div class="slip-top label"><span class="t-head"></span><span class="t-id"></span></div>
        <div class="train-body">
          <div class="train-head">
            <div><p class="label t-label"></p><p class="train-target"><span class="t-target"></span></p></div>
            <span class="train-pct"><span class="t-pct">—</span></span>
          </div>
          <div class="progress"><span></span></div>
          <p class="train-msg t-msg"></p>
          <dl class="train-stats">
            <div><dt class="label">Status</dt><dd class="t-status">—</dd></div>
            <div><dt class="label">Elapsed</dt><dd class="t-elapsed">—</dd></div>
            <div><dt class="label">GPU time</dt><dd class="t-gpu">—</dd></div>
          </dl>
          <div class="loss" hidden>
            <div class="loss-head label"><span>Training loss · live</span><span class="l-last"></span></div>
            <svg viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden="true">
              <line class="grid-l" x1="0" x2="100" y1="0.5" y2="0.5"/><line class="grid-l" x1="0" x2="100" y1="20" y2="20"/><line class="grid-l" x1="0" x2="100" y1="39.5" y2="39.5"/>
              <path class="area" d=""/><path class="curve" d=""/>
            </svg>
          </div>
          <ol class="stages">${STAGES.map((st, i) => `<li data-i="${i}"><span class="label">${st}</span></li>`).join("")}</ol>
        </div>`;
    }
    if (!j || shape === "offline") return;
    card.dataset.status = j.status;
    const gpu = j.gpu != null ? j.gpu : s.config.train_gpu;
    $(".t-head", card).textContent = j.active ? `Training now · GPU${gpu}` : `Last training run · GPU${gpu}`;
    $(".t-id", card).textContent = j.kind;
    $(".t-label", card).textContent = j.status === "yielded" ? "Stepped aside for another team" : j.active ? "LoRA specialist for" : "Finished specialist for";
    $(".t-target", card).textContent = j.target || j.kind;
    const bar = $(".progress", card);
    if (j.progress == null) { bar.dataset.indeterminate = ""; $(".t-pct", card).textContent = ""; }
    else {
      delete bar.dataset.indeterminate;
      $(".progress > span", card).style.width = `${(j.progress * 100).toFixed(1)}%`;
      countTo($(".t-pct", card), j.progress, "pct");
    }
    $(".t-msg", card).textContent = j.message || "";
    $(".t-status", card).textContent = { running: "Training", yielded: "Yielded", queued: "Queued", done: "Done", failed: "Failed" }[j.status] || j.status;
    $(".t-elapsed", card).textContent = fmt.dur(j.elapsed_s);
    $(".t-gpu", card).textContent = fmt.dur(j.gpu_seconds);
    renderLoss(card, j);
    const stage = j.status === "done" ? 3 : 2;
    card.querySelectorAll(".stages li").forEach((li, i) => { li.dataset.state = i < stage ? "done" : i === stage ? "now" : "next"; });
  }

  function renderAdapters(s) {
    const grid = $("#adapter-grid");
    const ads = s.adapters.slice(0, 4);
    const key = s.online.api ? ads.map((a) => `${a.id}:${a.status}:${a.exam}`).join("|") || "empty" : "offline";
    if (grid._key === key) return;
    grid._key = key;
    if (!ads.length) {
      const msg = s.online.api ? "No specialists yet." : "Waiting for the Hearth API.";
      grid.innerHTML = `<article class="slip" style="grid-column:1/-1"><div class="slip-top label"><span>Specialists</span><span>—</span></div>
        <div class="empty"><span class="serif">${msg}</span><span class="label">Candidates appear here after their first training run</span></div></article>`;
      return;
    }
    grid.innerHTML = ads.map((a) => {
      const rows = [["base", "Base model", a.base_rate], ["spec", "Specialist", a.exam], ["teacher", "Teacher", a.teacher]];
      const thr = a.threshold;
      const trio = rows.map(([k, label, v]) => `<div class="trio-row" data-k="${k}"><span class="label">${label}</span>
          <div class="trio-track"><span data-w="${v == null ? 0 : v * 100}"></span>${thr != null ? `<i class="trio-thr" style="left:${thr * 100}%"></i>` : ""}</div>
          <span class="trio-val">${fmt.pct(v)}</span></div>`).join("");
      const baseFull = (a.base || "").split("/").pop();
      const base = (baseFull.match(/^(.*?\d+(\.\d+)?B)/i) || [baseFull])[0];
      return `<article class="slip adapter" data-status="${esc(a.status)}">
        <div class="slip-top label"><span>spec-${esc(a.kind)}</span><span class="chip" data-s="${esc(a.status)}">${esc(a.status)}</span></div>
        <div class="adapter-body">
          <div class="adapter-name"><h3>${esc(a.kind)}</h3></div>
          <p class="label adapter-sub">${esc(base)} · ${fmt.int(a.n_train)} train · ${fmt.int(a.n_test)} exam</p>
          <div class="trio">${trio}</div>
          ${thr != null ? `<p class="label trio-legend"><i></i> pass line ${fmt.pct(thr)}</p>` : ""}
        </div></article>`;
    }).join("");
    requestAnimationFrame(() => requestAnimationFrame(() => grid.querySelectorAll(".trio-track > span").forEach((sp) => { sp.style.width = sp.dataset.w + "%"; })));
  }

  // ---------------------------------------------------------------- feed
  let feedPrimed = false;
  function feedRow(r) {
    const li = document.createElement("li");
    li.className = "feed-row";
    li.dataset.id = r.id;
    const routeText = r.route === "delegate" ? "Delegate" : r.route === "local" ? "Local" : r.route === "fallback" ? "Fallback" : "Passthrough";
    li.innerHTML = `<span class="f-time">${fmt.time(r.ts)}</span>
      <span class="f-agent">${esc(r.agent_label)}</span>
      <span class="f-kind">${esc(r.kind)}${r.specialist ? '<span class="spec-tag">spec</span>' : ""}</span>
      <span><span class="route" data-r="${esc(r.route)}"><span class="dot"></span>${routeText}</span></span>
      <span class="f-tok${r.tokens_saved ? "" : " zero"}">${r.tokens_saved ? fmt.int(r.tokens_saved) : "—"}</span>
      <span class="f-lat">${fmt.ms(r.latency_ms)}</span>`;
    li.addEventListener("animationend", () => li.classList.remove("enter"));
    return li;
  }
  function renderFeed(s) {
    const list = $("#feed-list");
    const rows = s.feed.slice(0, FEED_ROWS);
    if (!rows.length) {
      const msg = s.online.api ? "Quiet so far today." : "Waiting for the Hearth API.";
      if (list._empty !== msg) {
        list.innerHTML = `<li class="empty"><span class="serif">${msg}</span><span class="label">Delegated tasks and gateway calls stream in here</span></li>`;
        list._empty = msg;
      }
      return;
    }
    if (list._empty) { list.innerHTML = ""; list._empty = null; }
    const existing = new Map([...list.children].map((c) => [c.dataset.id, c]));
    let fresh = 0;
    const els = rows.map((r) => {
      let el = existing.get(r.id);
      if (!el) {
        el = feedRow(r);
        if (feedPrimed) { el.classList.add("enter"); el.style.animationDelay = `${fresh * 70}ms`; fresh++; }
      }
      return el;
    });
    // keep nodes that are already in place in the DOM (moving them would restart their animation)
    els.forEach((el, i) => { if (list.children[i] !== el) list.insertBefore(el, list.children[i] || null); });
    while (list.children.length > els.length) list.lastElementChild.remove();
    feedPrimed = true;
    $("#feed-meta").textContent = `Last event ${fmt.time(rows[0].ts)}`;
  }

  // ---------------------------------------------------------------- bench
  function renderBench(s) {
    const grid = $("#bench-grid"), foot = $("#bench-foot");
    const b = s.bench;
    const key = b ? JSON.stringify([b.group, b.agents.map((a) => [a.agent, a.usd_reduction, a.hearth && a.hearth.n])]) : "none";
    if (grid._key === key) return;
    grid._key = key;
    if (!b || !b.agents.length) {
      grid.style.setProperty("--n", 1);
      grid.innerHTML = `<div class="empty"><span class="serif">No benchmark run yet.</span>
        <span class="label">Measured on the dev machine with</span><code>python -m bench.run --agents claude,codex --modes baseline,hearth --tasks all</code></div>`;
      foot.textContent = "";
      return;
    }
    grid.style.setProperty("--n", Math.min(3, b.agents.length));
    grid.innerHTML = b.agents.map((a) => {
      const base = a.baseline, h = a.hearth;
      const red = a.usd_reduction;
      const maxUsd = Math.max(base ? base.usd : 0, h ? h.usd : 0, 1e-9);
      const row = (mode, label, m) => !m ? `<div class="brow" data-mode="${mode}"><span class="label">${label}</span><div class="brow-bar"></div><span class="brow-nums"><span class="tok">not run</span></span></div>` :
        `<div class="brow" data-mode="${mode}"><span class="label">${label}</span>
          <div class="brow-bar"><span data-w="${(m.usd / maxUsd) * 100}"></span></div>
          <span class="brow-nums"><span class="tok">${fmt.tokens(m.tokens)} tok</span><span class="usd">${fmt.usd(m.usd)}</span>
          <span class="ok ${m.success === m.n ? "ok-yes" : "ok-no"}">${m.success === m.n ? "✓" : "✗"} ${m.success}/${m.n}</span></span></div>`;
      const pctTxt = red == null ? "—" : `${Math.round(Math.abs(red) * 100)}`;
      const sign = red == null ? "" : red >= 0 ? "−" : "+";
      return `<article class="bcard">
        <div class="slip-top label"><span>${esc(a.label)}</span><span>${a.tasks || (base ? base.n : 0)} tasks</span></div>
        <div class="bcard-body">
          <div class="bcard-big"><span class="bcard-pct"><span class="sign">${sign}</span><span class="b-pct" data-to="${red == null ? "" : Math.abs(red)}">${pctTxt}</span>%</span>
            <p class="bcard-cap"><b>${red != null && red < 0 ? "more" : "fewer"} frontier dollars</b> on the same tasks with Hearth</p></div>
          <div class="brows">${row("baseline", "Before", base)}${row("hearth", "Hearth", h)}</div>
          <p class="label bcard-foot"><span>Tokens ${a.token_reduction == null ? "—" : (a.token_reduction >= 0 ? "−" : "+") + fmt.pct(Math.abs(a.token_reduction))}</span>
            <span>${h ? fmt.int(h.delegations) : 0} delegations</span>
            <span>Wall ${base ? fmt.dur(base.wall_s) : "—"} → ${h ? fmt.dur(h.wall_s) : "—"}</span></p>
        </div></article>`;
    }).join("");
    requestAnimationFrame(() => requestAnimationFrame(() => {
      grid.querySelectorAll(".brow-bar > span").forEach((sp) => { sp.style.width = sp.dataset.w + "%"; });
      grid.querySelectorAll(".b-pct").forEach((el) => {
        if (el.dataset.to === "") return;
        const to = Math.round(parseFloat(el.dataset.to) * 100);
        el._v = 0; el.textContent = "0";
        const io = new IntersectionObserver((en) => { if (en[0].isIntersecting) { countTo(el, to, "int"); io.disconnect(); } });
        io.observe(el);
      });
    }));
    const when = new Date(b.ts * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
    const demo = /^demo/.test(b.group) ? " · demo data" : "";
    foot.textContent = `Run ${b.group} · ${when} · ${b.source === "local" ? "from bench/results" : "from the Hearth API"}${demo}`;
  }

  // ---------------------------------------------------------------- loop
  function render(s) {
    renderStatus(s, false);
    renderHero(s);
    renderGpus(s);
    renderAgents(s);
    renderKinds(s);
    renderTrain(s);
    renderAdapters(s);
    renderFeed(s);
    renderBench(s);
  }

  let last = null;
  async function poll() {
    try {
      const r = await fetch("/api/state", { cache: "no-store" });
      if (!r.ok) throw new Error(String(r.status));
      last = await r.json();
      firstOk = true;
      render(last);
    } catch (e) {
      renderStatus(last, true);
    } finally {
      setTimeout(poll, POLL_MS);
    }
  }

  function tickClock() {
    const c = $("#clock");
    if (c) c.textContent = new Date().toLocaleTimeString("en-GB", { hour12: false });
  }

  setupMotion();
  tickClock();
  setInterval(tickClock, 1000);
  poll();
})();
