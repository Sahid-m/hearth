/* Hearth landing page: one small motion + form script, no dependencies.
 * - [data-split] headings: split into masked words for a staggered rise (aria-label keeps the sentence whole).
 * - [data-reveal] / [data-split]: get data-in when they enter the viewport; CSS does the transitions.
 * - #platform: scroll progress across the tall section -> data-step (0..3) for the pinned orbital panel.
 * - #ending: scroll progress -> --z / --fire / --brand for the zoom into the rack.
 * - Hero: canvas embers (only while the hero is on screen). Replay: a looping replay of one real delegation.
 * - Install tabs, results.json, waitlist forms.
 */
(function () {
  "use strict";
  var root = document.documentElement;
  root.classList.add("js", "motion-ready");
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var $ = function (s, el) { return (el || document).querySelector(s); };
  var $$ = function (s, el) { return Array.prototype.slice.call((el || document).querySelectorAll(s)); };
  var fmt = function (n) { return Math.round(n).toLocaleString("en-US"); };

  /* ---------- Word split ---------- */
  $$("[data-split]").forEach(function (el) {
    var label = el.textContent.replace(/\s+/g, " ").trim();
    var wrap = document.createElement("span");
    wrap.setAttribute("aria-hidden", "true");
    var i = 0;
    var addWords = function (text, make) {
      text.split(/[ \t\n\r]+/).filter(Boolean).forEach(function (word) {
        var w = document.createElement("span");
        w.className = "w";
        w.style.setProperty("--i", i++);
        var inner = make();
        inner.textContent = word;
        w.appendChild(inner);
        wrap.appendChild(w);
        wrap.appendChild(document.createTextNode(" "));
      });
    };
    Array.prototype.slice.call(el.childNodes).forEach(function (node) {
      if (node.nodeType === 3) addWords(node.textContent, function () { return document.createElement("span"); });
      else if (node.nodeType === 1 && node.classList.contains("hl")) addWords(node.textContent.trim().replace(/\s+/g, "\u00a0"), function () {
        var c = document.createElement(node.tagName.toLowerCase());
        c.className = node.className;
        return c;
      });
      else if (node.nodeType === 1) addWords(node.textContent, function () {
        var c = document.createElement(node.tagName.toLowerCase());
        if (node.className) c.className = node.className;
        return c;
      });
    });
    el.textContent = "";
    el.appendChild(wrap);
    el.setAttribute("aria-label", label);
  });

  /* ---------- Reveals ---------- */
  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (en) {
      if (en.isIntersecting) { en.target.setAttribute("data-in", ""); io.unobserve(en.target); }
    });
  }, { rootMargin: "0px 0px -8% 0px", threshold: 0.12 });
  $$("[data-reveal], [data-split]").forEach(function (el) { io.observe(el); });

  /* ---------- Scroll: header state, pinned platform steps, ending zoom ---------- */
  var clamp01 = function (v) { return v < 0 ? 0 : v > 1 ? 1 : v; };
  var platform = $("#platform");
  var endStage = $(".end-stage");
  var ending = $("#ending");
  var heroEl = $(".hero");
  var heroLive = true;
  var ticking = false;
  var progress = function (el) {
    var r = el.getBoundingClientRect();
    return { p: clamp01(-r.top / Math.max(1, r.height - window.innerHeight)), r: r };
  };
  var onScroll = function () {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () {
      ticking = false;
      var y = window.scrollY, vh = window.innerHeight;
      if (y > 24) root.setAttribute("data-scrolled", ""); else root.removeAttribute("data-scrolled");
      heroLive = y < vh * 1.05;
      if (platform) {
        var step = String(Math.min(3, Math.floor(progress(platform).p * 4)));
        if (platform.getAttribute("data-step") !== step) platform.setAttribute("data-step", step);
      }
      if (ending && endStage && !reduce) {
        var e = progress(ending);
        if (e.r.top < vh && e.r.bottom > 0) {
          var p = e.p;
          var z = clamp01(p / 0.62);
          z = z * z * z; // ease-in: slow approach, then rush into the vent
          var fire = clamp01((p - 0.34) / 0.3);
          var brand = clamp01((p - 0.6) / 0.24);
          endStage.style.setProperty("--z", z.toFixed(4));
          endStage.style.setProperty("--rack", (1 - clamp01((p - 0.42) / 0.2)).toFixed(4));
          endStage.style.setProperty("--fire", (fire * (1 - 0.45 * brand) * (1 - 0.85 * clamp01((p - 0.86) / 0.14))).toFixed(4));
          endStage.style.setProperty("--brand", brand.toFixed(4));
        }
      }
    });
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll);
  onScroll();
  if (reduce && endStage) { endStage.style.setProperty("--brand", "1"); endStage.style.setProperty("--fire", ".5"); }

  // In-page links: data-step jumps to a platform step; data-focus scrolls to the hero form and focuses it.
  document.addEventListener("click", function (e) {
    var a = e.target.closest && e.target.closest('a[href^="#"]');
    if (!a) return;
    var behavior = reduce ? "auto" : "smooth";
    if (a.hasAttribute("data-focus")) {
      var field = $(a.getAttribute("data-focus"));
      if (!field) return;
      e.preventDefault();
      window.scrollTo({ top: 0, behavior: behavior });
      setTimeout(function () { field.focus({ preventScroll: true }); }, reduce ? 0 : 750);
    } else if (a.hasAttribute("data-step") && platform) {
      e.preventDefault();
      var r = platform.getBoundingClientRect();
      var span = platform.offsetHeight - window.innerHeight;
      var k = Number(a.getAttribute("data-step"));
      window.scrollTo({ top: r.top + window.scrollY + span * ((k + 0.5) / 4), behavior: behavior });
    }
  });

  // SMIL packets: frozen under reduced motion, paused while off-screen.
  var smil = $$("svg").filter(function (s) { return s.querySelector("animateMotion, animate") && s.pauseAnimations; });
  if (reduce) smil.forEach(function (s) { s.pauseAnimations(); });
  else {
    var sio = new IntersectionObserver(function (es) {
      es.forEach(function (en) { if (en.isIntersecting) en.target.unpauseAnimations(); else en.target.pauseAnimations(); });
    });
    smil.forEach(function (s) { sio.observe(s); });
  }

  /* ---------- Ending: reuse the hero rack for the zoom ---------- */
  var rackSrc = $("[data-rack]");
  var rackSlot = $("[data-rack-clone]");
  if (rackSrc && rackSlot) {
    var clone = rackSrc.cloneNode(true);
    var defs = clone.querySelector("defs");
    if (defs) defs.remove(); // gradient ids resolve to the hero's copy; no duplicate ids
    clone.removeAttribute("class");
    clone.removeAttribute("data-rack");
    rackSlot.appendChild(clone);
  }

  /* ---------- Hero embers (canvas): vent flicker + rising sparks, only while the hero is on screen ---------- */
  var canvas = $("[data-embers]");
  if (canvas && heroEl && rackSrc && canvas.getContext) {
    var ctx = canvas.getContext("2d");
    var dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    var W = 0, H = 0, vents = [], sparks = [], sc = 1;
    var sprite = function (size, stops) {
      var c = document.createElement("canvas");
      c.width = c.height = size;
      var g = c.getContext("2d");
      var grad = g.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
      stops.forEach(function (st) { grad.addColorStop(st[0], st[1]); });
      g.fillStyle = grad;
      g.fillRect(0, 0, size, size);
      return c;
    };
    // Spark colours come from the theme tokens; rebuilt on theme change.
    var probe = document.createElement("canvas").getContext("2d");
    var rgb = function (name) {
      probe.fillStyle = "#000";
      probe.fillStyle = getComputedStyle(root).getPropertyValue(name).trim() || "#000";
      var v = probe.fillStyle;
      if (v.charAt(0) === "#") return [parseInt(v.slice(1, 3), 16), parseInt(v.slice(3, 5), 16), parseInt(v.slice(5, 7), 16)].join(",");
      return (v.match(/[\d.]+/g) || [0, 0, 0]).slice(0, 3).join(",");
    };
    var spark, glow;
    var buildSprites = function () {
      var core = rgb("--spark-core"), mid = rgb("--spark-mid"), edge = rgb("--spark-edge");
      spark = sprite(32, [[0, "rgba(" + core + ",1)"], [0.25, "rgba(" + mid + ",.9)"], [0.6, "rgba(" + edge + ",.35)"], [1, "rgba(" + edge + ",0)"]]);
      glow = sprite(64, [[0, "rgba(" + mid + ",.75)"], [0.45, "rgba(" + edge + ",.3)"], [1, "rgba(" + edge + ",0)"]]);
    };
    buildSprites();
    document.addEventListener("hearth:theme", function () {
      [60, 160, 340].forEach(function (ms) { setTimeout(function () { buildSprites(); if (reduce) draw(1.2, null); }, ms); });
    });
    var layout = function () {
      var hr = heroEl.getBoundingClientRect();
      W = hr.width; H = hr.height;
      canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
      var rr = rackSrc.getBoundingClientRect();
      sc = Math.min(rr.width / 420, rr.height / 700);
      var ox = rr.left - hr.left + (rr.width - 420 * sc) / 2;
      var oy = rr.top - hr.top + (rr.height - 700 * sc) / 2;
      vents = [];
      for (var i = 0; i < 8; i++) vents.push({ x: ox + 150 * sc, y: oy + (72 + i * 72) * sc, w: 198 * sc, h: 30 * sc, ph: Math.random() * 6.28, sp: 0.8 + Math.random() * 1.4, k: (i === 4 || i === 7) ? 0.25 : 1 });
    };
    var spawn = function (s) {
      var v = vents[(Math.random() * vents.length) | 0];
      if (v.k < 1) v = vents[0];
      s.x = v.x + Math.random() * v.w;
      s.y = v.y + Math.random() * v.h;
      if (Math.random() < 0.35) { s.y = vents[0].y - 20 * sc; } // some rise off the top of the chassis
      s.vy = -(18 + Math.random() * 46) * Math.max(0.6, sc * 1.4);
      s.vx = (Math.random() - 0.5) * 10;
      s.life = 0; s.max = 2.5 + Math.random() * 4.5;
      s.r = (0.8 + Math.random() * 2) * Math.max(0.7, sc * 1.3);
      s.wob = Math.random() * 6.28;
      return s;
    };
    var COUNT = window.innerWidth < 700 ? 38 : 72;
    var draw = function (t, dt) {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      ctx.globalCompositeOperation = "lighter";
      for (var i = 0; i < vents.length; i++) {
        var v = vents[i];
        var f = 0.55 + 0.3 * Math.sin(t * v.sp + v.ph) + 0.15 * Math.sin(t * v.sp * 3.1 + v.ph * 2);
        ctx.globalAlpha = 0.38 * f * v.k;
        ctx.drawImage(glow, v.x - v.w * 0.25, v.y - v.h * 1.6, v.w * 1.5, v.h * 4.2);
      }
      if (dt === null) return;
      for (var k = 0; k < sparks.length; k++) {
        var s = sparks[k];
        s.life += dt;
        if (s.life > s.max || s.y < -10) { spawn(s); continue; }
        s.x += (s.vx + Math.sin(t * 1.3 + s.wob) * 9) * dt;
        s.y += s.vy * dt;
        var a = Math.min(1, s.life / 0.5) * (1 - s.life / s.max);
        ctx.globalAlpha = a;
        var d = s.r * 6;
        ctx.drawImage(spark, s.x - d / 2, s.y - d / 2, d, d);
      }
    };
    layout();
    for (var n = 0; n < COUNT; n++) { var s0 = spawn({}); s0.life = Math.random() * s0.max; s0.y -= Math.random() * 200 * sc; sparks.push(s0); }
    if (window.ResizeObserver) new ResizeObserver(layout).observe(heroEl); else window.addEventListener("resize", layout);
    if (reduce) {
      var still = function () { draw(1.2, null); };
      still();
      window.addEventListener("resize", function () { layout(); still(); });
    } else {
      var last = performance.now();
      var frame = function (now) {
        var dt = Math.min(0.05, (now - last) / 1000);
        last = now;
        if (heroLive && !document.hidden) draw(now / 1000, dt);
        requestAnimationFrame(frame);
      };
      requestAnimationFrame(frame);
    }
  }

  /* ---------- Count-up helper ---------- */
  var countUp = function (el, to, ms) {
    if (reduce) { el.textContent = fmt(to); return; }
    var t0 = performance.now();
    var tick = function (t) {
      var k = Math.min(1, (t - t0) / ms);
      var e = 1 - Math.pow(1 - k, 3);
      el.textContent = fmt(to * e);
      if (k < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  };

  /* ---------- Hero trace: replay loop ---------- */
  var trace = $(".trace");
  if (trace && !reduce) {
    $$(".t-lines li", trace).forEach(function (li, n) { li.style.setProperty("--n", n); });
    var readEl = $(".t-read b", trace);
    var keptEl = $(".trace-foot [data-count]", trace);
    var plan = [[0, 500], [1, 1100], [2, 1300], [3, 1800], [4, 1500], [5, 4800]];
    var idx = 0, timer = null, visible = false;
    var run = function () {
      var ph = plan[idx];
      trace.setAttribute("data-phase", String(ph[0]));
      if (ph[0] === 0) { readEl.textContent = "0"; keptEl.textContent = "0"; }
      if (ph[0] === 3) countUp(readEl, 6279, 1600);
      if (ph[0] === 5) countUp(keptEl, 6400, 1200);
      idx = (idx + 1) % plan.length;
      timer = setTimeout(function () { if (visible && !document.hidden) run(); else timer = null; }, ph[1]);
    };
    new IntersectionObserver(function (es) {
      visible = es[0].isIntersecting;
      if (visible && !timer) run();
    }, { threshold: 0.25 }).observe(trace);
    document.addEventListener("visibilitychange", function () { if (!document.hidden && visible && !timer) run(); });
  }

  /* ---------- Install tabs ---------- */
  var tabs = $$('[role="tab"]');
  var copyBtn = $(".copy");
  var cmds = { "tab-oc": "hearth init opencode", "tab-cc": "hearth init claude", "tab-cx": "hearth init codex" };
  var select = function (tab, focus) {
    tabs.forEach(function (t) {
      var on = t === tab;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
    });
    if (copyBtn) copyBtn.setAttribute("data-copy", cmds[tab.id]);
    if (focus) tab.focus();
  };
  tabs.forEach(function (t, i) {
    t.addEventListener("click", function () { select(t); });
    t.addEventListener("keydown", function (e) {
      var j = null;
      if (e.key === "ArrowRight") j = (i + 1) % tabs.length;
      else if (e.key === "ArrowLeft") j = (i - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") j = 0;
      else if (e.key === "End") j = tabs.length - 1;
      if (j !== null) { e.preventDefault(); select(tabs[j], true); }
    });
  });
  if (copyBtn) copyBtn.addEventListener("click", function () {
    var text = copyBtn.getAttribute("data-copy");
    var done = function () {
      copyBtn.textContent = "Copied";
      copyBtn.setAttribute("data-done", "");
      setTimeout(function () { copyBtn.textContent = "Copy"; copyBtn.removeAttribute("data-done"); }, 1600);
    };
    if (navigator.clipboard && window.isSecureContext) navigator.clipboard.writeText(text).then(done, function () {});
    else {
      var ta = document.createElement("textarea");
      ta.value = text; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.select();
      try { document.execCommand("copy"); done(); } catch (e) { /* no clipboard */ }
      ta.remove();
    }
  });

  /* ---------- Before / after from results.json ---------- */
  var bench = $("#bench");
  var esc = function (s) { return String(s).replace(/[&<>"']/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]; }); };
  var num = function (v) { return typeof v === "number" && isFinite(v); };
  var tok = function (n) { return n >= 1e6 ? (n / 1e6).toFixed(2) + "M" : n >= 1e3 ? Math.round(n / 1e3) + "k" : String(n); };
  var usd = function (n) { return "$" + n.toFixed(2); };
  var pendingCard = function (name, tasks) {
    var row = function (cls, label) { return '<div class="bench-row' + cls + '"><span class="label">' + label + '</span><span class="track"></span><b>—</b></div>'; };
    return '<div class="bench-card is-pending"><header class="label"><span>' + esc(name) + "</span><span>" + esc(tasks) +
      ' tasks</span></header><p class="bench-big">—%</p><p class="label bench-cap">fewer frontier tokens</p><div class="bench-rows">' +
      row("", "Before") + row(" after", "Hearth") + '</div><p class="bench-stamp label">Measured live at the demo</p></div>';
  };
  var measuredCard = function (a) {
    var b = a.before || {}, w = a.after || {}, tasks = a.tasks || 6;
    if (!num(b.frontier_tokens) || !num(w.frontier_tokens) || b.frontier_tokens <= 0) return pendingCard(a.name, tasks);
    var pct = Math.round((1 - w.frontier_tokens / b.frontier_tokens) * 100);
    var big = pct >= 0 ? '<span class="minus">−</span>' + pct + "%" : "+" + -pct + "%";
    var row = function (cls, label, pctW, val) {
      return '<div class="bench-row ' + cls + '"><span class="label">' + label + '</span><span class="track"><i style="--w:' +
        Math.max(2, Math.min(100, pctW)).toFixed(1) + '%"></i></span><b>' + val + "</b></div>";
    };
    var group = function (t) { return '<p class="label bench-group">' + t + "</p>"; };
    var rows = group("Frontier tokens") + row("before", "Before", 100, tok(b.frontier_tokens)) + row("after", "Hearth", (w.frontier_tokens / b.frontier_tokens) * 100, tok(w.frontier_tokens));
    if (num(b.usd) && num(w.usd) && b.usd > 0) rows += group("Frontier cost") + row("before", "Before", 100, usd(b.usd)) + row("after", "Hearth", (w.usd / b.usd) * 100, usd(w.usd));
    var meta = [];
    if (num(b.passed) && num(w.passed)) meta.push("passed " + b.passed + "/" + tasks + " → " + w.passed + "/" + tasks);
    if (num(w.delegations)) meta.push(w.delegations + " delegations");
    return '<div class="bench-card"><header class="label"><span>' + esc(a.name) + "</span><span>" + esc(tasks) +
      ' tasks</span></header><p class="bench-big">' + big + '</p><p class="label bench-cap">' + (pct >= 0 ? "fewer" : "more") +
      ' frontier tokens</p><div class="bench-rows">' + rows + "</div>" + (meta.length ? '<p class="label bench-meta">' + esc(meta.join(" · ")) + "</p>" : "") + "</div>";
  };
  if (bench && window.fetch) {
    fetch("/data/results.json", { cache: "no-store" }).then(function (r) { return r.ok ? r.json() : null; }).then(function (d) {
      if (!d || !Array.isArray(d.agents) || !d.agents.length) return;
      if (d.suite) { var s = $("#bench-suite"); if (s) s.textContent = d.suite; }
      var measured = d.status === "measured";
      bench.innerHTML = d.agents.map(function (a) { return measured ? measuredCard(a) : pendingCard(a.name, a.tasks || 6); }).join("");
    }).catch(function () { /* keep the static pending state */ });
  }

  /* ---------- Theme picker ---------- */
  var THEMES = ["ember", "cobalt", "graphite", "arctic", "moss", "mono", "violet"];
  var tp = $(".tp");
  var favicon = $('link[rel="icon"]');
  var themeMeta = $('meta[name="theme-color"]');
  var cssVar = function (n) { return getComputedStyle(root).getPropertyValue(n).trim(); };
  var paintChrome = function () {
    // Favicon and browser chrome follow the theme (read after the 300 ms token transition).
    var bg = cssVar("--bg"), ink = cssVar("--ink"), ac = cssVar("--accent");
    var svg = "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><rect x='1.5' y='1.5' width='21' height='21' rx='6' fill='" + bg + "' stroke='" + ink + "' stroke-width='2.2'/><path d='M12 5.6c.6 2.6 3.9 4.2 3.9 7.7a3.9 3.9 0 0 1-7.8 0c0-1.6.8-2.6 1.6-3.4.2 1.2.8 1.9 1.5 2.2-.4-2.4.1-4.6.8-6.5z' fill='" + ac + "'/></svg>";
    if (favicon) favicon.href = "data:image/svg+xml," + encodeURIComponent(svg);
    if (themeMeta) themeMeta.content = cssVar("--panel");
  };
  var setTheme = function (t, persist) {
    if (THEMES.indexOf(t) < 0) t = "ember";
    root.setAttribute("data-theme", t);
    if (tp) {
      var input = $('input[value="' + t + '"]', tp);
      if (input) input.checked = true;
      $(".tp-name", tp).textContent = input ? input.parentNode.querySelector(".tp-n").textContent : t;
    }
    if (persist) {
      try { localStorage.setItem("hearth-theme", t); } catch (e) { /* private mode */ }
      try { var u = new URL(location.href); u.searchParams.set("theme", t); history.replaceState(null, "", u); } catch (e) { /* file:// */ }
    }
    document.dispatchEvent(new CustomEvent("hearth:theme", { detail: t }));
    setTimeout(paintChrome, reduce ? 0 : 340);
  };
  setTheme(root.getAttribute("data-theme"), false);
  if (tp) {
    var toggle = $(".tp-toggle", tp), panel = $(".tp-panel", tp);
    var open = function (v) {
      tp.setAttribute("data-open", String(v));
      toggle.setAttribute("aria-expanded", String(v));
      panel.hidden = !v;
      if (v) { var c = $("input:checked", panel) || $("input", panel); c.focus(); }
    };
    toggle.addEventListener("click", function () { open(panel.hidden); });
    $$("input", panel).forEach(function (inp) {
      inp.addEventListener("change", function () { setTheme(inp.value, true); });
      inp.addEventListener("keydown", function (e) { if (e.key === "Enter") { e.preventDefault(); open(false); toggle.focus(); } });
    });
    tp.addEventListener("keydown", function (e) { if (e.key === "Escape" && !panel.hidden) { open(false); toggle.focus(); } });
    document.addEventListener("click", function (e) { if (!panel.hidden && !tp.contains(e.target)) open(false); });
  }

  /* ---------- Waitlist forms ---------- */
  var EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;
  $$("form.wl").forEach(function (form) {
    var email = $('input[name="email"]', form);
    var agent = $('select[name="agent"]', form);
    var hp = $('input[name="website"]', form);
    var btn = $(".wl-go", form);
    var btnLabel = $(".wl-go-label", form);
    var msg = $(".wl-msg", form);
    var done = $(".wl-done", form);
    var doneText = $(".wl-done-text", form);
    var setState = function (state, text) {
      form.setAttribute("data-state", state);
      btn.disabled = state === "submitting";
      form.setAttribute("aria-busy", String(state === "submitting"));
      btnLabel.textContent = state === "submitting" ? "Joining…" : "Join waitlist";
      email.setAttribute("aria-invalid", String(state === "error"));
      if (text !== undefined) msg.textContent = text;
    };
    email.addEventListener("input", function () {
      if (form.getAttribute("data-state") === "error") setState("idle", msg.getAttribute("data-default"));
    });
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      if (form.getAttribute("data-state") === "submitting") return;
      var value = email.value.trim();
      if (!EMAIL.test(value) || value.length > 254) {
        setState("error", value ? "That email doesn’t look right. Check it and try again." : "Enter your email to join the waitlist.");
        email.focus();
        return;
      }
      setState("submitting", "Adding you to the list…");
      fetch("/api/waitlist", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ email: value, agent: agent ? agent.value : "", website: hp ? hp.value : "", source: form.id })
      }).then(function (res) {
        return res.json().catch(function () { return {}; }).then(function (data) { return { ok: res.ok, status: res.status, data: data }; });
      }).then(function (r) {
        if (!r.ok || !r.data.ok) {
          setState("error", r.data.error || (r.status === 429 ? "Too many tries. Wait a minute and try again." : "Something went wrong on our side. Try again in a moment."));
          email.focus();
          return;
        }
        if (r.data.status === "already") doneText.textContent = "You’re already on the list. We’ll email you when your cluster can join.";
        setState("success", "Signed up as " + value + ".");
        done.focus();
      }).catch(function () {
        setState("error", "Couldn’t reach the server. Check your connection and try again.");
      });
    });
  });
})();
