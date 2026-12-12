// Runtime status read by scripts/render.mjs through window.__gen.
export type GenStatus = "loading" | "ready" | "boundary" | "missing" | "load-error"

export type GenFlags = {
  status: GenStatus
  errors: { kind: string; message: string; stack?: string }[]
}

declare global {
  interface Window {
    __gen: GenFlags
  }
}

window.__gen = { status: "loading", errors: [] }

export function flag(kind: string, message: string, stack?: string) {
  window.__gen.errors.push({ kind, message: message.slice(0, 2000), stack: stack?.slice(0, 2000) })
  if (kind === "boundary") window.__gen.status = "boundary"
}

export function setStatus(status: GenStatus) {
  if (window.__gen.status === "loading") window.__gen.status = status
}

window.addEventListener("error", (e) => flag("error", e.message || String(e.error), e.error?.stack))
window.addEventListener("unhandledrejection", (e) => flag("unhandledrejection", String(e.reason?.message ?? e.reason)))
