// Hush's window (index.html) and floating bar (bar.html), built into ../hush/ui/static, which is committed:
// running Hush never needs Node. Rebuild after changing anything in src/: npm install && npm run build.
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
  resolve: { dedupe: ["react", "react-dom"] },
  server: { port: 1421, strictPort: true, proxy: { "/api": "http://127.0.0.1:8765", "/camera.mjpg": "http://127.0.0.1:8765" } },
  build: {
    outDir: "../hush/ui/static",
    emptyOutDir: true,
    target: "es2022",
    sourcemap: false,
    rollupOptions: { input: { index: "index.html", bar: "bar.html" } },
  },
});
