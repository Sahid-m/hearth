import { Component, type ErrorInfo, type ReactNode } from "react"
import { flag } from "./flags"

type Props = { children: ReactNode }
type State = { error: Error | null }

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    flag("boundary", `${error.name}: ${error.message}`, info.componentStack ?? undefined)
  }

  render() {
    if (this.state.error) {
      return (
        <div data-gen-boundary role="alert" style={{ padding: 24, color: "#b91c1c", fontFamily: "monospace" }}>
          Render error: {this.state.error.message}
        </div>
      )
    }
    return this.props.children
  }
}
