import path from "node:path"
import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(import.meta.dirname, "./src") } },
  build: {
    chunkSizeWarningLimit: 4000,
    reportCompressedSize: false,
    minify: false,
    rollupOptions: {
      // Next.js directives ("use client"/"use server") are meaningless in the sandbox; silence their warnings.
      onwarn(warning, warn) {
        if (warning.code === "MODULE_LEVEL_DIRECTIVE") return
        warn(warning)
      },
    },
  },
  preview: { host: "127.0.0.1" },
})
