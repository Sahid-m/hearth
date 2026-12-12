import "./gallery/flags"
import "./index.css"
import { StrictMode, Suspense, lazy, useEffect, type ComponentType } from "react"
import { createRoot } from "react-dom/client"
import { TooltipProvider } from "@/components/ui/tooltip"
import { ErrorBoundary } from "./gallery/ErrorBoundary"
import { setStatus, flag } from "./gallery/flags"
import { entries } from "./gen/manifest"

// Gallery: renders src/gen/<side>/<id>.tsx for ?side=..&id=.. at the size the exam screenshots (1280x800).
const params = new URLSearchParams(window.location.search)
const key = `${params.get("side") ?? ""}/${params.get("id") ?? ""}`

function Ready({ children }: { children: React.ReactNode }) {
  useEffect(() => {
    // Two frames so layout and effects settle before the screenshot.
    requestAnimationFrame(() => requestAnimationFrame(() => setStatus("ready")))
  }, [])
  return <>{children}</>
}

function Missing() {
  useEffect(() => setStatus("missing"), [])
  return <p style={{ padding: 24, fontFamily: "monospace" }}>No component for {key}</p>
}

function load(): ComponentType {
  const loader = entries[key]
  if (!loader) return Missing
  return lazy(() =>
    loader().catch((err: unknown) => {
      flag("load-error", String((err as Error)?.message ?? err))
      setStatus("load-error")
      throw err
    }),
  )
}

const Gen = load()

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ErrorBoundary>
      <TooltipProvider>
        <Suspense fallback={null}>
          <div data-gen-root className="min-h-[200px] w-full bg-background p-8">
            <Ready>
              <Gen />
            </Ready>
          </div>
        </Suspense>
      </TooltipProvider>
    </ErrorBoundary>
  </StrictMode>,
)
