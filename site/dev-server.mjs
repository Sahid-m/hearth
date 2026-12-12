// Local dev server for the Hearth landing page (node, no deps).
// Serves the static files and implements POST /api/waitlist by appending to .data/waitlist.jsonl.
//   node site/dev-server.mjs            -> http://localhost:4321
//   PORT=5000 node site/dev-server.mjs
import { createServer } from "node:http";
import { readFile, appendFile, mkdir, stat } from "node:fs/promises";
import { extname, join, normalize, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { handleWaitlist } from "./api/waitlist.js";

const ROOT = fileURLToPath(new URL(".", import.meta.url));
const DATA_DIR = join(ROOT, ".data");
const DATA_FILE = join(DATA_DIR, "waitlist.jsonl");
const PORT = Number(process.env.PORT) || 4321;
const TYPES = {
  ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8", ".json": "application/json; charset=utf-8", ".svg": "image/svg+xml",
  ".png": "image/png", ".ico": "image/x-icon", ".txt": "text/plain; charset=utf-8",
};
const BLOCKED = [".data", "api", "dev-server.mjs", "screens", "node_modules", ".gitignore", "package.json", "vercel.json", "README.md"];

const fileStore = {
  async add(record) {
    await mkdir(DATA_DIR, { recursive: true });
    let existing = "";
    try { existing = await readFile(DATA_FILE, "utf8"); } catch { /* first signup */ }
    const already = existing.split("\n").some((line) => {
      if (!line.trim()) return false;
      try { return JSON.parse(line).email === record.email; } catch { return false; }
    });
    if (already) return "already";
    await appendFile(DATA_FILE, JSON.stringify(record) + "\n");
    return "joined";
  },
};

function send(res, status, body, type = "application/json; charset=utf-8") {
  res.writeHead(status, { "content-type": type, "cache-control": "no-store" });
  res.end(typeof body === "string" || Buffer.isBuffer(body) ? body : JSON.stringify(body));
}

async function readJson(req) {
  let raw = "";
  for await (const chunk of req) {
    raw += chunk;
    if (raw.length > 10 * 1024) return null;
  }
  try { return JSON.parse(raw || "{}"); } catch { return null; }
}

createServer(async (req, res) => {
  const url = new URL(req.url, `http://${req.headers.host || "localhost"}`);
  if (url.pathname === "/api/waitlist") {
    if (req.method !== "POST") return send(res, 405, { ok: false, error: "Use POST." });
    const body = await readJson(req);
    const { status, json } = await handleWaitlist(body, fileStore);
    console.log(`[waitlist] ${status} ${json.status || json.error}`);
    return send(res, status, json);
  }
  if (req.method !== "GET" && req.method !== "HEAD") return send(res, 405, "Method not allowed", "text/plain");
  let rel = decodeURIComponent(url.pathname);
  if (rel.endsWith("/")) rel += "index.html";
  const path = normalize(join(ROOT, rel));
  const first = rel.split("/").filter(Boolean)[0] || "";
  if (!path.startsWith(ROOT) || BLOCKED.includes(first) || path.includes(`${sep}.data`)) return send(res, 404, "Not found", "text/plain");
  try {
    const s = await stat(path);
    if (!s.isFile()) throw new Error("not a file");
    const data = await readFile(path);
    res.writeHead(200, { "content-type": TYPES[extname(path)] || "application/octet-stream", "cache-control": "no-store" });
    res.end(req.method === "HEAD" ? undefined : data);
  } catch {
    send(res, 404, "Not found", "text/plain");
  }
}).listen(PORT, () => console.log(`Hearth site on http://localhost:${PORT}  (signups -> ${DATA_FILE})`));
