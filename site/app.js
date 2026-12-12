/* Hearth landing page: one small motion + form script, no dependencies.
 * - [data-split] headings: split into masked words for a staggered rise (aria-label keeps the sentence whole).
 * - [data-reveal] / [data-split]: get data-in when they enter the viewport; CSS does the transitions.
 * - #how: scroll progress across the tall section -> data-step (0..2) for the pinned diagram.
 * - Hero trace: a looping replay of one real delegation (only while visible).
 * - GPU panel, install tabs, results.json, waitlist forms.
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
      text.split(/\s+/).filter(Boolean).forEach(function (word) {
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

  /* ---------- Scroll: header state + pinned steps ---------- */
  var how = $("#how");
  var meter = how && $(".how-meter", how);
  var ticking = false;
  var onScroll = function () {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () {
      ticking = false;
      var y = window.scrollY;
      if (y > 24) root.setAttribute("data-scrolled", ""); else root.removeAttribute("data-scrolled");
      if (how) {
        var r = how.getBoundingClientRect();
        var vh = window.innerHeight;
        var span = Math.max(1, r.height - vh);
        var p = Math.min(1, Math.max(0, -r.top / span));
        if (meter) meter.style.setProperty("--p", p.toFixed(4));
        var step = String(Math.min(2, Math.floor(p * 3)));
        if (how.getAttribute("data-step") !== step) how.setAttribute("data-step", step);
      }
    });
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll);
  onScroll();

  // Freeze SMIL packets for reduced motion (CSS can't reach animateMotion).
  if (reduce) $$("svg").forEach(function (s) { if (s.pauseAnimations) s.pauseAnimations(); });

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

  /* ---------- GPU panel ---------- */
  var panel = $(".gpu-panel");
  if (panel) {
    var touched = false;
    var setMode = function (m) {
      panel.setAttribute("data-mode", m);
      $$(".seg-btn", panel).forEach(function (b) { b.setAttribute("aria-pressed", String(b.getAttribute("data-mode") === m)); });
    };
    $$(".seg-btn", panel).forEach(function (b) {
      b.addEventListener("click", function () { touched = true; setMode(b.getAttribute("data-mode")); });
    });
    new IntersectionObserver(function (es, obs) {
      if (!es[0].isIntersecting) return;
      obs.disconnect();
      setTimeout(function () { if (!touched) setMode("hearth"); }, 1700);
    }, { threshold: 0.5 }).observe($(".gpus", panel));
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
