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

const targetDir = path.resolve(process.argv[2] ?? "atlas");
const port = Number(process.argv[3] ?? process.env["PORT"] ?? 4173);

const server = http.createServer((req, res) => {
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
    const contentType = MIME_TYPES[ext] ?? "application/octet-stream";
    res.writeHead(200, {
        "Content-Type": contentType,
        "Cache-Control": "no-cache",
    });
    fs.createReadStream(fullPath).pipe(res);
});

server.listen(port, "127.0.0.1", () => {
    console.log(`[Atlas Web] Serving ${targetDir} at http://localhost:${port}`);
    console.log(`[Atlas Web] Press Ctrl+C to stop.`);
});
