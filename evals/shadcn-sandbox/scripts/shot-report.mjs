// Screenshot a report.html: node scripts/shot-report.mjs <url> <out.png> [maxHeight]
import { chromium } from "playwright"
const [url, out, maxH] = process.argv.slice(2)
const b = await chromium.launch()
const p = await b.newPage({ viewport: { width: 1440, height: 900 } })
await p.goto(url)
await p.waitForLoadState("networkidle")
await p.waitForTimeout(500)
const h = await p.evaluate(() => document.documentElement.scrollHeight)
const clip = maxH && h > Number(maxH) ? { x: 0, y: 0, width: 1440, height: Number(maxH) } : undefined
await p.screenshot({ path: out, fullPage: true, clip })
await b.close()
