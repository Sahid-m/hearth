/* Hearth landing page: one small motion + form script, no dependencies.
 * - [data-split] headings: split into masked words for a staggered rise (aria-label keeps the sentence whole).
 * - [data-reveal] / [data-split]: get data-in when they enter the viewport; CSS does the transitions.
 * - #platform: scroll progress across the tall section -> data-step (0..3) for the pinned orbital panel.
 * - Hero: WebGL light scene + glass card typing in a real delegation. Replay: the same call as a full trace.
 * - #ending: scroll progress zooms the light scene into its warm filament, then --fire / --brand fade in the brand.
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
          renderEnd(z);
          var flash = clamp01((p - 0.4) / 0.2) * (1 - 0.6 * clamp01((p - 0.62) / 0.16));
          var brand = clamp01((p - 0.6) / 0.22);
          var out = clamp01((p - 0.88) / 0.12);
          endStage.style.setProperty("--fire", flash.toFixed(4));
          endStage.style.setProperty("--brand", brand.toFixed(4));
          endStage.style.setProperty("--dim", (0.55 * brand).toFixed(4));
          endStage.style.setProperty("--out", out.toFixed(4));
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

  /* ---------- Light scene (WebGL fragment shader): hero background and the ending zoom ---------- */
  // Flowing ribbons of light with a warm filament, domain-warped noise, vignette and grain. Colours come from the
  // theme tokens and are re-read on theme change. Rendered at reduced resolution and upscaled by CSS.
  var probe = document.createElement("canvas").getContext("2d");
  var tokenRGB = function (name) {
    probe.fillStyle = "#000";
    probe.fillStyle = getComputedStyle(root).getPropertyValue(name).trim() || "#000";
    var v = probe.fillStyle;
    if (v.charAt(0) === "#") return [parseInt(v.slice(1, 3), 16), parseInt(v.slice(3, 5), 16), parseInt(v.slice(5, 7), 16)];
    return (v.match(/[\d.]+/g) || [0, 0, 0]).slice(0, 3).map(Number);
  };
  var FRAG = [
    "precision mediump float;",
    "uniform vec2 uRes; uniform float uTime, uZoom, uExpo, uWarm; uniform vec2 uFocus;",
    "uniform vec3 cBg0, cBg1, cA, cB, cHot, cWhite;",
    "float hash(vec2 p){ p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }",
    "float noise(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);",
    "  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y); }",
    "float fbm(vec2 p){ float v = 0.0, a = 0.5; for (int i = 0; i < 3; i++) { v += a * noise(p); p = p * 2.03 + 17.1; a *= 0.5; } return v; }",
    "void main(){",
    "  vec2 uv = gl_FragCoord.xy / uRes;",
    "  vec2 asp = vec2(uRes.x / uRes.y, 1.0);",
    "  vec2 p = (uv - 0.5) * asp;",
    "  vec2 f = (uFocus - 0.5) * asp;",
    "  p = f + (p - f) / uZoom;",
    "  float t = uTime;",
    "  vec3 A = mix(cA, cB, uWarm);",
    "  vec2 w = vec2(fbm(p * 1.3 + vec2(0.0, t * 0.035)), fbm(p * 1.3 + vec2(5.2, -t * 0.03)));",
    "  vec2 q = p + (w - 0.5) * 0.42;",
    "  float x = q.x;",
    "  float curve = 0.26 * sin(x * 2.2 - 0.5 + t * 0.045) - 0.24 * x + 0.05 * sin(x * 5.1 + t * 0.07);",
    "  float d = q.y - curve;",
    "  float body = exp(-d * d * 7.0);",
    "  float strands = 0.0;",
    "  for (int i = 0; i < 4; i++) { float fi = float(i);",
    "    float off = (fi - 1.5) * 0.07 + 0.02 * sin(t * 0.06 + fi * 1.7 + x * 1.3);",
    "    strands += exp(-abs(d - off) * (34.0 + fi * 16.0)) * (0.55 - fi * 0.08); }",
    "  float brush = noise(vec2(x * 2.4 - t * 0.04, d * 55.0)) * 0.6 + noise(vec2(x * 5.0 + t * 0.02, d * 150.0)) * 0.4;",
    "  float df = d - 0.055 - 0.03 * sin(x * 3.0 + t * 0.1);",
    "  float fil = exp(-abs(df) * 150.0) + 0.3 * exp(-abs(df) * 20.0);",
    "  float mask = smoothstep(-0.95, 0.3, x) * (0.75 + 0.25 * smoothstep(0.9, 0.2, x));",
    "  float d2 = q.y - (0.18 * sin(x * 1.6 + 1.2 - t * 0.035) - 0.34 - 0.12 * x);",
    "  float low = exp(-d2 * d2 * 22.0) * (0.35 + 0.65 * noise(vec2(x * 3.0 + t * 0.03, d2 * 40.0)));",
    "  vec3 col = mix(cBg1, cBg0, smoothstep(0.0, 1.0, uv.y)) * (0.85 + 0.3 * fbm(p * 2.0 + t * 0.02));",
    "  col += A * body * 0.5 * mask;",
    "  col += mix(A, cBg1, 0.35) * low * 0.45 * smoothstep(-0.6, 0.6, x);",
    "  col += mix(A, cWhite, 0.4) * strands * (0.4 + 0.6 * brush) * mask;",
    "  col += cB * fil * (0.55 + 0.45 * brush) * mask;",
    "  col += cHot * pow(fil, 3.0) * 0.7 * mask;",
    "  vec2 vv = uv - 0.5; col *= 1.0 - dot(vv * vec2(1.0, 1.2), vv * vec2(1.0, 1.2)) * 1.25;",
    "  col = 1.0 - exp(-col * 1.35 * uExpo);",
    "  col += (hash(gl_FragCoord.xy + fract(t * 7.0) * 91.7) - 0.5) * 0.03;",
    "  gl_FragColor = vec4(col, 1.0);",
    "}"
  ].join("\n");
  var makeScene = function (canvas, maxW) {
    var gl;
    try { gl = canvas.getContext("webgl", { antialias: false, alpha: false, depth: false, stencil: false, powerPreference: "low-power", preserveDrawingBuffer: false }); } catch (e) { gl = null; }
    if (!gl) return null;
    var sh = function (type, src) { var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return gl.getShaderParameter(s, gl.COMPILE_STATUS) ? s : null; };
    var vs = sh(gl.VERTEX_SHADER, "attribute vec2 a; void main(){ gl_Position = vec4(a, 0.0, 1.0); }");
    var fs = sh(gl.FRAGMENT_SHADER, FRAG);
    if (!vs || !fs) return null;
    var prog = gl.createProgram();
    gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return null;
    gl.useProgram(prog);
    var buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    var loc = gl.getAttribLocation(prog, "a");
    gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    var U = {};
    ["uRes", "uTime", "uZoom", "uExpo", "uWarm", "uFocus", "cBg0", "cBg1", "cA", "cB", "cHot", "cWhite"].forEach(function (n) { U[n] = gl.getUniformLocation(prog, n); });
    var lost = false;
    canvas.addEventListener("webglcontextlost", function (e) { e.preventDefault(); lost = true; canvas.style.display = "none"; });
    var api = {
      colors: function () {
        var set = function (u, n) { var c = tokenRGB(n); gl.uniform3f(U[u], c[0] / 255, c[1] / 255, c[2] / 255); };
        set("cBg0", "--panel"); set("cBg1", "--panel-2"); set("cA", "--glow-a"); set("cB", "--glow-b"); set("cHot", "--glow-hot"); set("cWhite", "--glow-white");
      },
      resize: function () {
        var r = canvas.getBoundingClientRect();
        var k = Math.min(0.5, maxW / Math.max(1, r.width));
        var w = Math.max(2, Math.round(r.width * k)), h = Math.max(2, Math.round(r.height * k));
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; gl.viewport(0, 0, w, h); }
        gl.uniform2f(U.uRes, w, h);
      },
      draw: function (t, zoom, expo, fx, fy, warm) {
        if (lost) return;
        gl.uniform1f(U.uTime, t); gl.uniform1f(U.uZoom, zoom || 1); gl.uniform1f(U.uExpo, expo || 1); gl.uniform1f(U.uWarm, warm || 0); gl.uniform2f(U.uFocus, fx || 0.7, fy || 0.55);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      },
      gl: gl
    };
    api.resize(); api.colors();
    return api;
  };
  var small = window.matchMedia("(max-width: 899px)").matches;
  var perf = /[?&]perf\b/.test(location.search);
  window.__frames = [];
  var heroCanvas = $('[data-scene="hero"]');
  var hero = heroCanvas ? makeScene(heroCanvas, 760) : null;
  var colorUntil = 0;
  if (hero) {
    var still = reduce || small;
    var drawHero = function (t) {
      var t0 = perf ? performance.now() : 0;
      if (performance.now() < colorUntil) hero.colors();
      hero.draw(t, 1, 1);
      if (perf) { hero.gl.finish(); window.__frames.push(performance.now() - t0); }
    };
    drawHero(still ? 24 : 0);
    heroCanvas.setAttribute("data-ready", "");
    var onHeroResize = function () { hero.resize(); if (still) drawHero(24); };
    if (window.ResizeObserver) new ResizeObserver(onHeroResize).observe(heroCanvas); else window.addEventListener("resize", onHeroResize);
    if (!still) {
      var startT = performance.now();
      var heroLoop = function (now) {
        if (heroLive && !document.hidden) drawHero(12 + (now - startT) / 1000);
        requestAnimationFrame(heroLoop);
      };
      requestAnimationFrame(heroLoop);
    }
    document.addEventListener("hearth:theme", function () {
      colorUntil = performance.now() + 450;
      if (still) [60, 180, 360].forEach(function (ms) { setTimeout(function () { hero.colors(); drawHero(24); }, ms); });
    });
  }
  // Ending: the same light, zoomed into the warm filament as you scroll (rendered only when progress changes).
  var endCanvas = $('[data-scene="end"]');
  var endScene = endCanvas && !reduce ? makeScene(endCanvas, 760) : null;
  var lastEndZ = -1;
  var renderEnd = function (z) {
    if (!endScene || Math.abs(z - lastEndZ) < 0.0005) return;
    lastEndZ = z;
    endScene.draw(30 + z * 1.5, 1 + z * z * 11, 1 + z * 0.8, 0.64, 0.85, clamp01((z - 0.35) / 0.65));
  };
  if (endScene) {
    if (window.ResizeObserver) new ResizeObserver(function () { endScene.resize(); lastEndZ = -1; onScroll(); }).observe(endCanvas);
    document.addEventListener("hearth:theme", function () { [60, 180, 360].forEach(function (ms) { setTimeout(function () { endScene.colors(); lastEndZ = -1; onScroll(); }, ms); }); });
  } else if (endCanvas) endCanvas.style.display = "none";

  /* ---------- Glass card: type the real delegation in, line by line, then loop ---------- */
  var gcard = $(".gcard");
  if (gcard) {
    var steps = $$("[data-k]", gcard);
    steps.forEach(function (el) { var t = $(".gc-t", el); if (t) t.style.setProperty("--n", t.textContent.length + 1); });
    if (reduce || small) {
      gcard.classList.add("static");
      steps.forEach(function (el) { el.classList.add("on"); });
    } else {
      var at = [500, 2300, 4400, 4800, 5200, 5600, 6100, 6700];
      var readN = $(".gc-gpu [data-count]", gcard), keptN = $(".gc-foot [data-count]", gcard);
      var timers = [], running = false;
      var cycle = function () {
        running = true;
        gcard.classList.remove("fade");
        steps.forEach(function (el) { el.classList.remove("on", "typing"); });
        readN.textContent = "0"; keptN.textContent = "0";
        steps.forEach(function (el) {
          var k = Number(el.getAttribute("data-k"));
          timers.push(setTimeout(function () {
            steps.forEach(function (s) { s.classList.remove("typing"); });
            el.classList.add("on", "typing");
            if (k === 2) countUp(readN, 6279, 2200);
            if (k === 8) { el.classList.remove("typing"); countUp(keptN, 6400, 1300); }
          }, at[k - 1]));
        });
        timers.push(setTimeout(function () { gcard.classList.add("fade"); }, 12500));
        timers.push(setTimeout(function () { timers = []; running = false; if (heroLive && !document.hidden) cycle(); }, 13600));
      };
      setTimeout(cycle, 300);
      var resume = function () { if (!running && heroLive && !document.hidden) cycle(); };
      document.addEventListener("visibilitychange", resume);
      window.addEventListener("scroll", function () { if (!running && heroLive) resume(); }, { passive: true });
    }
  }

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
  var THEMES = ["cobalt", "ember", "graphite", "arctic", "moss", "mono", "violet"];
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
    if (THEMES.indexOf(t) < 0) t = "cobalt";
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
