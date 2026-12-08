import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Built files go into the Python package so `python -m kw.server` serves them without Node.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../kw/ui_dist", emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:8765", "/files": "http://127.0.0.1:8765" } },
});
