// Render every generated component in the built gallery with Playwright, run axe-core, take a screenshot.
//   node scripts/render.mjs <job.json> <out.json>
// job: {baseUrl, shotDir, concurrency, timeoutMs, entries: [{side, id}]}
// out: {results: [{side, id, status, rendered, errors, console, a11y: {critical, serious, violations}, shot, height}]}
import fs from "node:fs"
import path from "node:path"
import { chromium } from "playwright"
import { AxeBuilder } from "@axe-core/playwright"

const [jobPath, outPath] = process.argv.slice(2)
const job = JSON.parse(fs.readFileSync(jobPath, "utf8"))
const MAX_SHOT_H = 2400
// Benign browser noise that is not a component bug.
const BENIGN = /ResizeObserver loop/

async function renderOne(context, { side, id }) {
  const page = await context.newPage()
  const res = { side, id, status: "unknown", rendered: false, errors: [], console: [], a11y: null, shot: null }
  page.on("pageerror", (e) => BENIGN.test(String(e.message)) || res.errors.push({ kind: "pageerror", message: String(e.message).slice(0, 1000) }))
  page.on("console", (m) => {
    if (m.type() === "error") res.console.push(m.text().slice(0, 500))
  })
  try {
    const url = `${job.baseUrl}/?side=${encodeURIComponent(side)}&id=${encodeURIComponent(id)}`
    await page.goto(url, { waitUntil: "load", timeout: job.timeoutMs })
    await page
      .waitForFunction(() => window.__gen && window.__gen.status !== "loading", null, { timeout: job.timeoutMs })
      .catch(() => {})
    await page.waitForLoadState("networkidle", { timeout: job.timeoutMs }).catch(() => {})
    await page.waitForTimeout(250)
    const gen = await page.evaluate(() => window.__gen)
    res.status = gen?.status ?? "no-flags"
    for (const e of gen?.errors ?? []) if (!BENIGN.test(e.message)) res.errors.push(e)
    const box = await page.evaluate(() => {
      const root = document.querySelector("[data-gen-root]")
      if (!root) return { h: 0, text: 0, nodes: 0 }
      const r = root.getBoundingClientRect()
      return { h: Math.round(r.height), text: (root.textContent || "").trim().length, nodes: root.querySelectorAll("*").length }
    })
    res.height = box.h
    const nonEmpty = box.nodes > 2 && (box.text > 0 || box.nodes > 5)
    res.rendered = res.status === "ready" && res.errors.length === 0 && nonEmpty
    if (res.status === "ready" && !nonEmpty) res.errors.push({ kind: "empty", message: "component rendered nothing visible" })

    const shot = path.join(job.shotDir, side, `${id}.png`)
    fs.mkdirSync(path.dirname(shot), { recursive: true })
    // Crop to the component: the union of visible leaf boxes (text, icons, inputs) plus padding, so narrow
    // components are not lost in a 1280px canvas. Falls back to the full page.
    const clip = await page.evaluate((maxH) => {
      const W = document.documentElement.scrollWidth, H = document.documentElement.scrollHeight
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity
      for (const el of document.querySelectorAll("body *")) {
        if (el.closest("script,style")) continue
        const leaf = el.childElementCount === 0 || ["svg", "img", "input", "textarea", "button", "select"].includes(el.tagName.toLowerCase())
        if (!leaf) continue
        const st = getComputedStyle(el)
        if (st.visibility === "hidden" || st.display === "none" || Number(st.opacity) === 0) continue
        const r = el.getBoundingClientRect()
        if (r.width < 1 || r.height < 1) continue
        x0 = Math.min(x0, r.left + scrollX); y0 = Math.min(y0, r.top + scrollY)
        x1 = Math.max(x1, r.right + scrollX); y1 = Math.max(y1, r.bottom + scrollY)
      }
      if (!isFinite(x0)) return { x: 0, y: 0, width: 1280, height: Math.min(H, maxH) }
      const pad = 40
      let x = Math.max(0, x0 - pad), y = Math.max(0, y0 - pad)
      let w = Math.min(W, x1 + pad) - x, h = Math.min(H, y1 + pad) - y
      if (w < 520) { const c = x + w / 2; w = Math.min(W, 520); x = Math.max(0, Math.min(W - w, c - w / 2)) }
      return { x: Math.round(x), y: Math.round(y), width: Math.round(w), height: Math.round(Math.min(h, maxH)) }
    }, MAX_SHOT_H)
    await page.screenshot({ path: shot, animations: "disabled", fullPage: true, clip })
    res.shot = shot

    if (res.status === "ready") {
      const axe = await new AxeBuilder({ page })
        .include("[data-gen-root]")
        .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
        .analyze()
      const v = axe.violations
      res.a11y = {
        critical: v.filter((x) => x.impact === "critical").reduce((n, x) => n + x.nodes.length, 0),
        serious: v.filter((x) => x.impact === "serious").reduce((n, x) => n + x.nodes.length, 0),
        violations: v.map((x) => ({ id: x.id, impact: x.impact, nodes: x.nodes.length, help: x.help })),
      }
    }
  } catch (e) {
    res.errors.push({ kind: "harness", message: String(e?.message ?? e).slice(0, 1000) })
    res.rendered = false
  } finally {
    await page.close().catch(() => {})
  }
  return res
}

const browser = await chromium.launch()
const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 1, reducedMotion: "reduce" })
const queue = job.entries.map((e, i) => [i, e])
const results = new Array(job.entries.length)
let done = 0
async function worker() {
  while (queue.length) {
    const [i, e] = queue.shift()
    let r = await renderOne(context, e)
    // A chunk that failed to load is a harness hiccup, not a component bug: retry once.
    if (r.status === "load-error" || r.errors.some((x) => x.kind === "harness")) r = await renderOne(context, e)
    results[i] = r
    done += 1
    if (done % 10 === 0 || done === job.entries.length) console.error(`[render] ${done}/${job.entries.length}`)
  }
}
await Promise.all(Array.from({ length: Math.max(1, job.concurrency || 8) }, worker))
await browser.close()
fs.writeFileSync(outPath, JSON.stringify({ results }, null, 1))
