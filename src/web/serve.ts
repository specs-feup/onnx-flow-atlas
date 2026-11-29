import http from "http";
import fs from "fs";
import path from "path";

const MIME_TYPES: Record<string, string> = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".onnx": "application/octet-stream",
    ".dot": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
};

/**
 * Creates a lightweight static HTTP server for the zero-server Atlas Web Observatory.
 */
export function createAtlasServer(rootDir: string): http.Server {
    const targetDir = path.resolve(rootDir);

    return http.createServer((req, res) => {
        const rawUrl = (req.url ?? "/").split("?")[0];
        const relPath = decodeURIComponent(rawUrl === "/" ? "/index.html" : rawUrl);
        const fullPath = path.resolve(targetDir, `.${relPath}`);

        // Prevent path traversal outside targetDir
        if (!fullPath.startsWith(targetDir)) {
            res.writeHead(403, { "Content-Type": "text/plain" });
            res.end("Forbidden");
            return;
        }

        if (!fs.existsSync(fullPath) || fs.statSync(fullPath).isDirectory()) {
            res.writeHead(404, { "Content-Type": "text/plain" });
            res.end("Not Found");
            return;
        }

        const ext = path.extname(fullPath).toLowerCase();
        const contentType = ext in MIME_TYPES ? MIME_TYPES[ext] : "application/octet-stream";
        res.writeHead(200, {
            "Content-Type": contentType,
            "Cache-Control": "no-cache",
        });
        fs.createReadStream(fullPath).pipe(res);
    });
}

const entryArg = process.argv.length > 1 ? process.argv[1] : "";
const isDirectRun = entryArg.endsWith("serve.js") || entryArg.endsWith("serve.ts");

if (isDirectRun) {
    const targetDir = path.resolve(process.argv.length > 2 ? process.argv[2] : "atlas");
    const port = Number(process.argv.length > 3 ? process.argv[3] : (process.env["PORT"] ?? 4173));
    const server = createAtlasServer(targetDir);
    server.listen(port, "127.0.0.1", () => {
        console.log(`[Atlas Web] Serving ${targetDir} at http://localhost:${port}`);
        console.log(`[Atlas Web] Press Ctrl+C to stop.`);
    });
}
