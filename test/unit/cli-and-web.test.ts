import fs from "fs";
import http from "http";
import os from "os";
import path from "path";
import type { AddressInfo } from "net";
import { describe, it, expect, afterAll } from "vitest";
import { runCli } from "../../src/index.js";
import { resolveAllowedPath } from "../../src/utils/safePath.js";
import { createAtlasServer } from "../../src/web/serve.js";

describe("CLI entry point & Atlas Web static server", () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "onnx-flow-atlas-cli-"));

    afterAll(() => {
        fs.rmSync(tmpRoot, { recursive: true, force: true });
    });

    it("runs the standalone analysis CLI writing Markdown, DOT, and SVG outputs", async () => {
        const mdPath = path.join(tmpRoot, "report.md");
        const dotPath = path.join(tmpRoot, "softmax.dot");
        const svgPath = path.join(tmpRoot, "softmax.svg");

        await runCli([
            "--profile",
            "vector-dsp",
            "--op",
            "Softmax",
            "--no-verify-dynamic",
            "--report",
            mdPath,
            "--dot",
            dotPath,
            "--svg",
            svgPath,
        ]);

        expect(fs.readFileSync(mdPath, "utf8")).toContain("vector-dsp");
        expect(fs.readFileSync(dotPath, "utf8")).toContain('"op_Softmax"');
        expect(fs.readFileSync(svgPath, "utf8")).toContain("<svg");
    });

    it("serves static Atlas Web assets, returns 404 on missing files, and blocks path traversal", async () => {
        const webDir = path.join(tmpRoot, "web_root");
        fs.mkdirSync(path.join(webDir, "data"), { recursive: true });
        fs.writeFileSync(path.join(webDir, "index.html"), "<h1>Atlas Test</h1>", "utf8");
        fs.writeFileSync(path.join(webDir, "data", "atlas.json"), '{"ok":true}', "utf8");

        const server = createAtlasServer(webDir);
        await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));

        try {
            const addr = server.address() as AddressInfo;
            const base = `http://127.0.0.1:${addr.port}`;

            const resHtml = await fetch(`${base}/`);
            expect(resHtml.status).toBe(200);
            expect(resHtml.headers.get("content-type")).toContain("text/html");
            expect(await resHtml.text()).toContain("Atlas Test");

            const resJson = await fetch(`${base}/data/atlas.json?v=1`);
            expect(resJson.status).toBe(200);
            expect(resJson.headers.get("content-type")).toContain("application/json");
            expect(await resJson.text()).toBe('{"ok":true}');

            const res404 = await fetch(`${base}/does-not-exist.svg`);
            expect(res404.status).toBe(404);

            // Use raw http.get so Node does not normalize `..` before reaching the server
            const status403 = await new Promise<number>((resolve, reject) => {
                http.get(
                    { hostname: "127.0.0.1", port: addr.port, path: "/../report.md" },
                    (res) => {
                        res.resume();
                        resolve(res.statusCode ?? 0);
                    },
                ).on("error", reject);
            });
            expect(status403).toBe(403);
        } finally {
            await new Promise<void>((resolve) => server.close(() => resolve()));
        }
    });

    it("enforces workspace and tmpdir boundaries in resolveAllowedPath", () => {
        expect(resolveAllowedPath(".")).toBe(path.resolve(process.cwd()));
        expect(resolveAllowedPath("atlas")).toBe(path.resolve(process.cwd(), "atlas"));
        expect(resolveAllowedPath(os.tmpdir())).toBe(path.resolve(os.tmpdir()));
        expect(resolveAllowedPath(tmpRoot)).toBe(path.resolve(tmpRoot));

        const outsidePath = path.resolve(path.parse(process.cwd()).root, "forbidden-atlas-outside");
        expect(() => resolveAllowedPath(outsidePath)).toThrow(/outside workspace or tmpdir/i);
    });
});
