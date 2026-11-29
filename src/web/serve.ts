import http from "http";
import fs from "fs";
import os from "os";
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

function resolveAllowedDir(rawDir: string): string {
    const resolved = path.resolve(rawDir);
    const allowedRoots = [path.resolve(process.cwd()), path.resolve(os.tmpdir())];
    const isAllowed = allowedRoots.some(
        (root) => resolved === root || resolved.startsWith(root + path.sep),
    );
    if (!isAllowed) {
        throw new Error(`Refusing to serve directory outside workspace or tmpdir: ${resolved}`);
    }
    return resolved;
}

/**
 * Creates a lightweight static HTTP server for the zero-server Atlas Web Observatory.
 */
export function createAtlasServer(rootDir: string): http.Server {
    const targetDir = resolveAllowedDir(rootDir);
    const targetPrefix = targetDir.endsWith(path.sep) ? targetDir : targetDir + path.sep;

    return http.createServer((req, res) => {
        const rawUrl = (req.url ?? "/").split("?")[0];
        let relPath: string;
        try {
            relPath = decodeURIComponent(rawUrl === "/" ? "/index.html" : rawUrl);
        } catch {
            res.writeHead(400, { "Content-Type": "text/plain" });
            res.end("Bad Request");
            return;
        }

        if (relPath.includes("\0") || relPath.split(/[\\/]/).includes("..")) {
            res.writeHead(403, { "Content-Type": "text/plain" });
            res.end("Forbidden");
            return;
        }

        const safeRel = relPath.replace(/^\/+/, "");
        const fullPath = path.resolve(targetDir, safeRel);

        // Strict prefix check prevents sibling-directory traversal (e.g. /atlas-other)
        if (!fullPath.startsWith(targetPrefix)) {
            res.writeHead(403, { "Content-Type": "text/plain" });
            res.end("Forbidden");
            return;
        }

        let stat: fs.Stats;
        try {
            stat = fs.statSync(fullPath);
        } catch {
            res.writeHead(404, { "Content-Type": "text/plain" });
            res.end("Not Found");
            return;
        }

        if (!stat.isFile()) {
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
    const targetDir = resolveAllowedDir(process.argv.length > 2 ? process.argv[2] : "atlas");
    const port = Number(process.argv.length > 3 ? process.argv[3] : (process.env["PORT"] ?? 4173));
    const server = createAtlasServer(targetDir);
    server.listen(port, "127.0.0.1", () => {
        console.log(`[Atlas Web] Serving ${targetDir} at http://localhost:${port}`);
        console.log(`[Atlas Web] Press Ctrl+C to stop.`);
    });
}
