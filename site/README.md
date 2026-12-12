# Hearth landing page

Static site (no build step) plus one Vercel function for the waitlist. Design system: `../DESIGN.md`.

```
index.html  styles.css  app.js     the page (inline SVG visuals, Google Fonts)
data/results.json                  before/after bench numbers, read at page load
api/waitlist.js                    POST /api/waitlist (Vercel function, Node 18+, no deps)
dev-server.mjs                     local server: static files + /api/waitlist -> .data/waitlist.jsonl
screens/                           QA screenshots (1440x900 and 390x844)
```

## Run locally

```bash
node site/dev-server.mjs           # http://localhost:4321   (PORT=5000 to change)
cat site/.data/waitlist.jsonl      # signups, one JSON object per line (gitignored)
```

## Deploy (Vercel)

```bash
cd site
vercel link                        # project root = site/
vercel --prod
```

Then in the Vercel dashboard: Storage -> Create -> Blob, connect it to this project (that sets
`BLOB_READ_WRITE_TOKEN`), and redeploy.

- Each signup is one blob, `waitlist/<hmac(email)>.json`, so a repeat email answers "already on the list".
  `WAITLIST_BLOB_ACCESS` defaults to `public` (the path is an unguessable HMAC); set it to `private` if the store is private.
- Without `BLOB_READ_WRITE_TOKEN` the function answers 503 and the form says signups are paused.
- The honeypot field (`website`) gets a fake success and is never stored.
- Signups are listed in the project's Blob tab under `waitlist/`.

## Filling in the before/after numbers

Edit `data/results.json`: set `"status": "measured"` and fill `before` / `after` per agent
(`frontier_tokens` required; `usd`, `passed`, `delegations` optional). Until then the band shows
"Measured live at the demo". Nothing on the page is hard-coded except the one real delegation receipt.
