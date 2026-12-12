// POST /api/waitlist: a Vercel serverless function (Node 18+, no npm deps).
// Validates the email, drops bots that fill the honeypot field, and stores one private blob per signup in
// Vercel Blob through its REST API. Without BLOB_READ_WRITE_TOKEN it answers 503 with a clear message.
// The validation core (handleWaitlist) is shared with dev-server.mjs, which stores to .data/waitlist.jsonl.
import { createHmac } from "node:crypto";

const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;
const AGENTS = new Set(["claude-code", "codex", "opencode", "several", "other"]);
const BLOB_API = "https://vercel.com/api/blob";
const MAX_BODY = 10 * 1024;

/** Validate a signup and store it. Returns { status, json } so any server can send it. */
export async function handleWaitlist(body, store) {
  if (!body || typeof body !== "object") return { status: 400, json: { ok: false, error: "Send the form as JSON." } };
  // Honeypot: humans never see this field. Pretend it worked so bots learn nothing; store nothing.
  if (typeof body.website === "string" && body.website.trim() !== "") return { status: 200, json: { ok: true, status: "joined" } };
  const email = typeof body.email === "string" ? body.email.trim().toLowerCase() : "";
  if (!email || email.length > 254 || !EMAIL.test(email)) {
    return { status: 400, json: { ok: false, error: "That email doesn’t look right. Check it and try again." } };
  }
  if (!store) {
    return {
      status: 503,
      json: { ok: false, error: "Signups are paused while we connect storage. Please try again later.", detail: "BLOB_READ_WRITE_TOKEN is not set" },
    };
  }
  const record = {
    email,
    agent: AGENTS.has(body.agent) ? body.agent : "",
    source: typeof body.source === "string" ? body.source.slice(0, 40) : "",
    ts: new Date().toISOString(),
  };
  try {
    const result = await store.add(record);
    return { status: 200, json: { ok: true, status: result } };
  } catch (err) {
    console.error("waitlist store failed:", err && err.message);
    return { status: 502, json: { ok: false, error: "We couldn’t save that just now. Please try again in a moment." } };
  }
}

/** Vercel Blob store: one blob per email, keyed by an HMAC of the email so paths aren't guessable. */
export function blobStore(token, access = process.env.WAITLIST_BLOB_ACCESS || "public") {
  const key = (email) => createHmac("sha256", token).update(email).digest("hex").slice(0, 40);
  const headers = { authorization: `Bearer ${token}`, "x-api-version": "11" };
  return {
    async add(record) {
      const pathname = `waitlist/${key(record.email)}.json`;
      const listed = await fetch(`${BLOB_API}?${new URLSearchParams({ prefix: pathname, limit: "1" })}`, { headers });
      if (listed.ok) {
        const data = await listed.json().catch(() => ({}));
        if (Array.isArray(data.blobs) && data.blobs.length) return "already";
      }
      const put = await fetch(`${BLOB_API}/?${new URLSearchParams({ pathname })}`, {
        method: "PUT",
        headers: {
          ...headers,
          "x-vercel-blob-access": access,
          access,
          "x-add-random-suffix": "0",
          "x-allow-overwrite": "0",
          "x-content-type": "application/json",
        },
        body: JSON.stringify(record),
      });
      if (put.ok) return "joined";
      const text = await put.text().catch(() => "");
      if (/already exists/i.test(text)) return "already";
      throw new Error(`blob put ${put.status}: ${text.slice(0, 200)}`);
    },
  };
}

async function readBody(req) {
  if (req.body && typeof req.body === "object" && !Buffer.isBuffer(req.body)) return req.body;
  let raw = typeof req.body === "string" ? req.body : Buffer.isBuffer(req.body) ? req.body.toString("utf8") : null;
  if (raw === null) {
    raw = "";
    for await (const chunk of req) {
      raw += chunk;
      if (raw.length > MAX_BODY) return null;
    }
  }
  if (raw.length > MAX_BODY) return null;
  try { return JSON.parse(raw || "{}"); } catch { return null; }
}

// Best-effort per-instance rate limit (serverless instances are short-lived; this only blunts bursts).
const hits = new Map();
function limited(ip) {
  const now = Date.now();
  const recent = (hits.get(ip) || []).filter((t) => now - t < 60_000);
  recent.push(now);
  hits.set(ip, recent);
  return recent.length > 8;
}

export default async function handler(req, res) {
  res.setHeader("cache-control", "no-store");
  if (req.method !== "POST") {
    res.setHeader("allow", "POST");
    return res.status(405).json({ ok: false, error: "Use POST." });
  }
  const ip = String(req.headers["x-forwarded-for"] || "").split(",")[0].trim() || "unknown";
  if (limited(ip)) return res.status(429).json({ ok: false, error: "Too many tries. Wait a minute and try again." });
  const body = await readBody(req);
  const token = process.env.BLOB_READ_WRITE_TOKEN;
  const { status, json } = await handleWaitlist(body, token ? blobStore(token) : null);
  return res.status(status).json(json);
}
