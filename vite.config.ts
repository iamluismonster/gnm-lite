import fs from "node:fs";
import path from "node:path";
import type { IncomingMessage, ServerResponse } from "node:http";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";

const ORT_DIST_DIR = path.resolve(__dirname, "node_modules/onnxruntime-web/dist");

function listOrtRuntimeFiles(): string[] {
  if (!fs.existsSync(ORT_DIST_DIR)) {
    return [];
  }
  return fs
    .readdirSync(ORT_DIST_DIR)
    .filter(
      (name) =>
        name.startsWith("ort-wasm-") && (name.endsWith(".wasm") || name.endsWith(".mjs"))
    );
}

function serveOrtMiddleware(
  req: IncomingMessage,
  res: ServerResponse,
  next: () => void
): void {
  const urlPath = (req.url || "").split("?")[0];
  const match = urlPath.match(/(?:^|\/)ort\/([^/]+\.(?:wasm|mjs))$/);
  if (!match) {
    next();
    return;
  }
  const fileName = match[1];
  const fullPath = path.resolve(ORT_DIST_DIR, fileName);
  if (!fullPath.startsWith(ORT_DIST_DIR) || !fs.existsSync(fullPath)) {
    next();
    return;
  }
  res.setHeader(
    "Content-Type",
    fileName.endsWith(".wasm") ? "application/wasm" : "application/javascript; charset=utf-8"
  );
  res.setHeader("Cache-Control", "no-cache");
  fs.createReadStream(fullPath).pipe(res);
}

function ortWasmPlugin(): Plugin {
  return {
    name: "ort-wasm-bundle",
    configureServer(server) {
      server.middlewares.use(serveOrtMiddleware);
    },
    configurePreviewServer(server) {
      server.middlewares.use(serveOrtMiddleware);
    },
    generateBundle() {
      for (const fileName of listOrtRuntimeFiles()) {
        const fullPath = path.resolve(ORT_DIST_DIR, fileName);
        this.emitFile({
          type: "asset",
          fileName: `ort/${fileName}`,
          source: fs.readFileSync(fullPath),
        });
      }
    },
  };
}

const ISOLATION_HEADERS = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "credentialless",
};

export default defineConfig({
  base: process.env.VITE_BASE_PATH || "./",
  plugins: [ortWasmPlugin()],
  worker: {
    format: "es",
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  server: {
    headers: ISOLATION_HEADERS,
  },
  preview: {
    headers: ISOLATION_HEADERS,
  },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
  },
});
