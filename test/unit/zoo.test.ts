import fs from "fs";
import http from "http";
import os from "os";
import path from "path";
import type { AddressInfo } from "net";
import { describe, it, expect, afterAll, beforeAll } from "vitest";
import {
    DataType,
    GraphBuilder,
    OnnxGraph,
    exportGraphToOnnx,
    initializeSchemaRegistry,
} from "@specs-feup/onnx-flow";
import { SHOWCASE_WORKLOADS } from "../../src/showcase/Workloads.js";
import {
    buildDeterministicFeeds,
    verifyOnnxEquivalence,
    verifyOnnxLoadOnly,
} from "../../src/showcase/OrtVerifier.js";
import { loadZooManifest, selectZooModels, type ZooManifest } from "../../src/zoo/ZooManifest.js";
import { computeFileSha256, ensureZooModelCached } from "../../src/zoo/ZooFetcher.js";
import {
    renderZooCsv,
    renderZooLatexTable,
    renderZooMarkdown,
} from "../../src/analyses/ZooAnalysis.js";
import { generateFullSnapshot } from "../../src/snapshot.js";

describe("ONNX Model Zoo manifest, verified fetcher, ZooAnalysis & dual-mode ORT runtime", () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "onnx-flow-atlas-zoo-"));
    const fixturePath = path.join(tmpRoot, "fixture_cnn.onnx");
    let fixtureSha = "";
    let fixtureSize = 0;
    let server: http.Server;
    let baseUrl = "";

    beforeAll(async () => {
        initializeSchemaRegistry();
        const g = SHOWCASE_WORKLOADS.cnnConvBnRelu.build();
        await exportGraphToOnnx(g, fixturePath);
        fixtureSha = computeFileSha256(fixturePath);
        fixtureSize = fs.statSync(fixturePath).size;

        server = http.createServer((req, res) => {
            if (req.url === "/fixture_cnn.onnx") {
                res.writeHead(200, { "Content-Type": "application/octet-stream" });
                fs.createReadStream(fixturePath).pipe(res);
                return;
            }
            if (req.url === "/corrupt.onnx") {
                res.writeHead(200, { "Content-Type": "application/octet-stream" });
                res.end(Buffer.from("not-an-onnx-model"));
                return;
            }
            res.writeHead(404);
            res.end("Not Found");
        });
        await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
        const addr = server.address() as AddressInfo;
        baseUrl = `http://127.0.0.1:${addr.port}`;
    });

    afterAll(async () => {
        await new Promise<void>((resolve) => server.close(() => resolve()));
        fs.rmSync(tmpRoot, { recursive: true, force: true });
    });

    it("loads the default zoo-manifest.json and filters models by tier and explicit IDs", () => {
        const manifest = loadZooManifest();
        expect(manifest.schemaVersion).toBe(1);
        expect(manifest.models.length).toBeGreaterThanOrEqual(6);

        const smoke = selectZooModels(manifest, "smoke");
        expect(smoke.length).toBeGreaterThanOrEqual(6);
        expect(smoke.every((m) => m.tier === "smoke")).toBe(true);

        const standard = selectZooModels(manifest, "standard");
        expect(standard.length).toBeGreaterThan(smoke.length);

        const all = selectZooModels(manifest, "all");
        expect(all.length).toBe(manifest.models.length);

        const single = selectZooModels(manifest, "smoke", ["mnist-12", "bert-tiny"]);
        expect(single.map((m) => m.id)).toEqual(["mnist-12", "bert-tiny"]);

        expect(() => selectZooModels(manifest, "smoke", ["nonexistent-model"])).toThrow(
            /Unknown zoo model/i,
        );
    });

    it("rejects malformed manifest model IDs and SHA-256 digests", () => {
        const badIdPath = path.join(tmpRoot, "bad-id-manifest.json");
        fs.writeFileSync(
            badIdPath,
            JSON.stringify({
                schemaVersion: 1,
                models: [
                    {
                        id: "../escape",
                        name: "Bad",
                        domain: "Test",
                        architecture: "Test",
                        tier: "smoke",
                        sourceUrl: "https://example.com/a.onnx",
                        sha256: "a".repeat(64),
                        sizeBytes: 1,
                        opset: 12,
                    },
                ],
            }),
            "utf8",
        );
        expect(() => loadZooManifest(badIdPath)).toThrow(/Invalid zoo model id/i);

        const badHashPath = path.join(tmpRoot, "bad-hash-manifest.json");
        fs.writeFileSync(
            badHashPath,
            JSON.stringify({
                schemaVersion: 1,
                models: [
                    {
                        id: "valid-id",
                        name: "Bad Hash",
                        domain: "Test",
                        architecture: "Test",
                        tier: "smoke",
                        sourceUrl: "https://example.com/a.onnx",
                        sha256: "not-a-sha256",
                        sizeBytes: 1,
                        opset: 12,
                    },
                ],
            }),
            "utf8",
        );
        expect(() => loadZooManifest(badHashPath)).toThrow(/Invalid sha256/i);
    });

    it("downloads, SHA-256-verifies, caches, and enforces offline/HTTPS safety in ZooFetcher", async () => {
        const cacheDir = path.join(tmpRoot, "cache");
        const entry = {
            id: "fixture-cnn",
            name: "Fixture CNN",
            domain: "Vision — Classification",
            architecture: "Conv-BN-Relu",
            tier: "smoke" as const,
            sourceUrl: `${baseUrl}/fixture_cnn.onnx`,
            sha256: fixtureSha,
            sizeBytes: fixtureSize,
            opset: 19,
        };

        // Non-HTTPS rejected unless allowLocalHttp is explicitly enabled
        await expect(
            ensureZooModelCached(entry, { cacheDir, allowLocalHttp: false }),
        ).rejects.toThrow(/non-HTTPS/i);

        // Offline miss rejected before download
        await expect(
            ensureZooModelCached(entry, { cacheDir, offline: true, allowLocalHttp: true }),
        ).rejects.toThrow(/not present in offline cache/i);

        // Fresh download succeeds and verifies SHA-256
        const first = await ensureZooModelCached(entry, { cacheDir, allowLocalHttp: true });
        expect(first.fromCache).toBe(false);
        expect(first.sha256).toBe(fixtureSha);
        expect(first.sizeBytes).toBe(fixtureSize);

        // Second call hits cache even in offline mode
        const second = await ensureZooModelCached(entry, {
            cacheDir,
            offline: true,
            allowLocalHttp: true,
        });
        expect(second.fromCache).toBe(true);
        expect(second.localPath).toBe(first.localPath);

        // Corrupt download rejected on SHA-256 mismatch
        await expect(
            ensureZooModelCached(
                {
                    ...entry,
                    id: "corrupt-cnn",
                    sourceUrl: `${baseUrl}/corrupt.onnx`,
                },
                { cacheDir, allowLocalHttp: true },
            ),
        ).rejects.toThrow(/SHA-256 mismatch/i);

        // HTTP 404 rejected cleanly
        await expect(
            ensureZooModelCached(
                {
                    ...entry,
                    id: "missing-cnn",
                    sourceUrl: `${baseUrl}/does-not-exist.onnx`,
                },
                { cacheDir, allowLocalHttp: true },
            ),
        ).rejects.toThrow(/HTTP 404/i);

        // Corrupted cached file rejected in offline mode, auto-recovered when online
        fs.writeFileSync(first.localPath, Buffer.from("tampered"));
        await expect(
            ensureZooModelCached(entry, { cacheDir, offline: true, allowLocalHttp: true }),
        ).rejects.toThrow(/failed SHA-256 verification/i);

        const repaired = await ensureZooModelCached(entry, {
            cacheDir,
            offline: false,
            allowLocalHttp: true,
        });
        expect(repaired.fromCache).toBe(false);
        expect(repaired.sha256).toBe(fixtureSha);
    });

    it("runs ZooAnalysis end-to-end with dual-mode ORT runtimes, LaTeX, CSV, and Web bundle export", async () => {
        const manifestPath = path.join(tmpRoot, "local-zoo-manifest.json");
        const cacheDir = path.join(tmpRoot, "zoo-cache");
        const outDir = path.join(tmpRoot, "zoo-atlas");

        const localManifest: ZooManifest = {
            schemaVersion: 1,
            models: [
                {
                    id: "fixture-cnn",
                    name: "Fixture Conv-BN-ReLU",
                    domain: "Vision — Classification",
                    architecture: "Conv + BatchNorm + ReLU",
                    tier: "smoke",
                    sourceUrl: `${baseUrl}/fixture_cnn.onnx`,
                    sha256: fixtureSha,
                    sizeBytes: fixtureSize,
                    opset: 19,
                    ortVariants: ["opt_only", "canon_only", "vector_dsp", "scalar_cgra"],
                    ortTol: 0.05,
                },
            ],
        };
        fs.writeFileSync(manifestPath, JSON.stringify(localManifest, null, 2), "utf8");

        await generateFullSnapshot({
            outDir,
            only: ["zoo"],
            zooTier: "smoke",
            zooManifestPath: manifestPath,
            zooCacheDir: cacheDir,
            verifyOrt: true,
        });

        expect(fs.existsSync(path.join(outDir, "showcases", "05_model_zoo.md"))).toBe(true);
        expect(fs.existsSync(path.join(outDir, "showcases", "05_model_zoo.tex"))).toBe(true);
        expect(fs.existsSync(path.join(outDir, "showcases", "05_model_zoo.csv"))).toBe(true);

        const tex = fs.readFileSync(path.join(outDir, "showcases", "05_model_zoo.tex"), "utf8");
        expect(tex).toContain("\\begin{tabular}");
        expect(tex).toContain("Fixture Conv-BN-ReLU");

        const csv = fs.readFileSync(path.join(outDir, "showcases", "05_model_zoo.csv"), "utf8");
        expect(csv).toContain("ort_disabled_before_ms");
        expect(csv).toContain("ort_all_before_ms");
        expect(csv).toContain("fixture-cnn");

        const bundle = JSON.parse(
            fs.readFileSync(path.join(outDir, "data", "atlas.json"), "utf8"),
        ) as {
            zoo?: {
                models: Array<{
                    id: string;
                    baselineOps: number;
                    variants: Array<{
                        id: string;
                        nativeCoveragePct?: number;
                        ort?: {
                            status: string;
                            runtimeDisabled?: {
                                beforeMedianMs: number;
                                afterMedianMs: number;
                                speedupRatio: number;
                            };
                            runtimeAll?: {
                                beforeMedianMs: number;
                                afterMedianMs: number;
                                speedupRatio: number;
                            };
                        };
                    }>;
                }>;
            };
        };

        expect(bundle.zoo?.models.length).toBe(1);
        const m = bundle.zoo!.models[0];
        expect(m.id).toBe("fixture-cnn");
        expect(m.baselineOps).toBeGreaterThan(0);

        const optVariant = m.variants.find((v) => v.id === "opt_only");
        expect(optVariant?.ort?.status).toBe("pass");
        expect(optVariant?.ort?.runtimeDisabled?.beforeMedianMs).toBeGreaterThan(0);
        expect(optVariant?.ort?.runtimeAll?.beforeMedianMs).toBeGreaterThan(0);

        const cgraVariant = m.variants.find((v) => v.id === "scalar_cgra");
        expect(cgraVariant?.nativeCoveragePct).toBe(100);
        expect(cgraVariant?.ort?.status).toBe("pass");

        // Exercise error-entry, variant-error, residual-gap, and multiline ORT failure rendering helpers
        const mixedModels = [
            {
                id: "err-model",
                name: "Broken Model",
                domain: "Test",
                architecture: "None",
                tier: "smoke" as const,
                sourceUrl: "https://example.com/x.onnx",
                sizeBytes: 1024,
                originalOpset: 12,
                inputShapes: [],
                baselineOps: 0,
                baselineUniqueOpTypes: 0,
                baselineOpCounts: {},
                variants: [],
                error: "Simulated download error",
            },
            {
                id: "edge-model",
                name: "Edge_Model & 100% #1 ~ ^",
                domain: "Audio, Speech",
                architecture: "Hybrid",
                tier: "smoke" as const,
                sourceUrl: "https://example.com/y.onnx",
                sizeBytes: 2048,
                originalOpset: 16,
                inputShapes: ["x:[1×4]"],
                baselineOps: 4,
                baselineUniqueOpTypes: 2,
                baselineOpCounts: { Conv: 2, Relu: 2 },
                variants: [
                    {
                        id: "opt_only",
                        label: "Opts",
                        totalOps: 4,
                        uniqueOpTypes: 2,
                        loopCount: 0,
                        maxLoopDepth: 0,
                        compileDurationMs: 1.5,
                        residualNonNativeOps: [],
                        opCountsByType: { Conv: 2, Relu: 2 },
                        ort: { status: "fail" as const, message: "line1\nline2 | pipe" },
                    },
                    {
                        id: "vector_dsp",
                        label: "Vector-DSP",
                        targetProfile: "vector-dsp",
                        totalOps: 8,
                        uniqueOpTypes: 3,
                        loopCount: 1,
                        maxLoopDepth: 1,
                        compileDurationMs: 4.0,
                        nativeCoveragePct: 100.0,
                        residualNonNativeOps: [],
                        opCountsByType: { Add: 8 },
                        ort: {
                            status: "load_pass" as const,
                            mode: "load_only" as const,
                            sessionCreateMs: 12.4,
                        },
                    },
                    {
                        id: "scalar_cgra",
                        label: "CGRA",
                        targetProfile: "scalar-cgra",
                        totalOps: 10,
                        uniqueOpTypes: 3,
                        loopCount: 2,
                        maxLoopDepth: 1,
                        compileDurationMs: 5.0,
                        nativeCoveragePct: 80.0,
                        residualNonNativeOps: ["Conv", "Dropout"],
                        opCountsByType: { Add: 8, Conv: 1, Dropout: 1 },
                        ort: { status: "skipped" as const },
                    },
                    {
                        id: "broken_variant",
                        label: "Broken",
                        totalOps: 0,
                        uniqueOpTypes: 0,
                        loopCount: 0,
                        maxLoopDepth: 0,
                        compileDurationMs: 0,
                        residualNonNativeOps: [],
                        opCountsByType: {},
                        error: "variant boom",
                    },
                ],
            },
        ];
        const edgeTex = renderZooLatexTable(mixedModels);
        expect(edgeTex).toContain("Simulated download error");
        expect(edgeTex).toContain("FAIL");
        expect(edgeTex).toContain("LOAD");
        expect(renderZooCsv(mixedModels)).toContain('"Audio, Speech"');
        expect(renderZooCsv(mixedModels)).toContain("load_pass");
        const edgeMd = renderZooMarkdown(mixedModels, "smoke", edgeTex);
        expect(edgeMd).toContain("line1 line2 / pipe");
        expect(edgeMd).toContain("LOAD OK");
        expect(edgeMd).toContain("ORT Load-Only Validation");
        expect(edgeMd).toContain("`Conv`, `Dropout`");
        expect(edgeMd).toContain("variant boom");
    });

    it("supports custom feed overrides and OrtVerifier edge paths (tol, maxIterations, skipped)", async () => {
        const g = OnnxGraph.create();
        const gb = new GraphBuilder(g, "override_test");
        const fIn = gb.createTensor("f_in", DataType.FLOAT, ["batch", 4], "input");
        const dIn = gb.createTensor("d_in", DataType.DOUBLE, [2], "input");
        const i64In = gb.createTensor("i64_in", DataType.INT64, ["batch", 3], "input");
        const i32In = gb.createTensor("i32_in", DataType.INT32, [2], "input");
        const srIn = gb.createTensor("sr_in", DataType.INT64, [], "input");
        gb.createOp("Relu", [fIn], { outputNames: ["f_out"] });
        expect([dIn.id, i64In.id, i32In.id, srIn.id].length).toBe(4);

        const feeds1 = buildDeterministicFeeds(g, "seed_a", {
            dimOverrides: { batch: 1 },
            inputOverrides: {
                [fIn.id]: { fill: "float-unit" },
                [dIn.id]: { fill: "zeros" },
                [i64In.id]: { fill: "token-ids", value: 100 },
                [i32In.id]: { fill: "ones" },
                [srIn.id]: { dims: [], fill: "scalar-int64", value: 16000 },
            },
        });
        expect(feeds1).toBeDefined();
        expect(feeds1![fIn.id].dims).toEqual([1, 4]);
        expect(Array.from(feeds1![dIn.id].data as Float64Array)).toEqual([0, 0]);
        expect(Array.from(feeds1![i32In.id].data as Int32Array)).toEqual([1, 1]);
        expect(Array.from(feeds1![srIn.id].data as BigInt64Array)).toEqual([16000n]);

        const feeds2 = buildDeterministicFeeds(g, "seed_b", {
            dimOverrides: { batch: 1 },
            inputOverrides: {
                [fIn.id]: { fill: "ones" },
                [dIn.id]: { fill: "ones" },
                [i64In.id]: { fill: "zeros" },
                [i32In.id]: { fill: "token-ids", value: 50 },
                [srIn.id]: { fill: "ones" },
            },
        });
        expect(feeds2).toBeDefined();
        expect(Array.from(feeds2![fIn.id].data as Float32Array)).toEqual([1, 1, 1, 1]);
        expect(Array.from(feeds2![i64In.id].data as BigInt64Array)).toEqual([0n, 0n, 0n]);

        // Exercise maxIterations: 1 fast path + strict tol pass on identical model
        const cnnG = SHOWCASE_WORKLOADS.cnnConvBnRelu.build();
        const cnnFeeds = buildDeterministicFeeds(cnnG, "ort_self_check")!;
        const selfRes = await verifyOnnxEquivalence(fixturePath, fixturePath, cnnFeeds, {
            tol: 1e-6,
            optLevels: ["disabled", "all"],
            warmupRuns: 1,
            maxIterations: 1,
            timeBudgetMs: 100,
        });
        expect(selfRes.status).toBe("pass");
        expect(selfRes.maxDiff).toBe(0);
        expect(selfRes.runtimeDisabled?.iterations).toBe(1);
        expect(selfRes.runtimeAll?.iterations).toBe(1);

        // Exercise tolerance failure path (tol < 0 forces maxDiff > tol)
        const tolFail = await verifyOnnxEquivalence(fixturePath, fixturePath, cnnFeeds, {
            tol: -1,
            optLevels: ["disabled"],
            warmupRuns: 1,
            maxIterations: 1,
        });
        expect(tolFail.status).toBe("fail");
        expect(tolFail.message).toContain("maxDiff");

        // Exercise verifyOnnxLoadOnly success and failure paths
        const loadOk = await verifyOnnxLoadOnly(fixturePath);
        expect(loadOk.status).toBe("load_pass");
        expect(loadOk.mode).toBe("load_only");
        expect(loadOk.sessionCreateMs).toBeGreaterThanOrEqual(0);

        const loadBad = await verifyOnnxLoadOnly(path.join(tmpRoot, "does-not-exist.onnx"));
        expect(loadBad.status).toBe("fail");
        expect(loadBad.mode).toBe("load_only");
        expect(loadBad.message).toBeDefined();
    });
});
