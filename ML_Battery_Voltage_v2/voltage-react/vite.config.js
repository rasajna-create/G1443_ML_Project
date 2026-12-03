import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev:   npm run dev   -> http://localhost:5173, API calls proxied to FastAPI on :8000
// Build: npm run build -> voltage-react/dist. Serve it from FastAPI with FRONTEND_DIR=<path to dist>.
const API = "http://127.0.0.1:8000";
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: { outDir: "dist", emptyOutDir: true },
  server: { proxy: { "/health": API, "/predict": API, "/known": API, "/model-info": API } },
});