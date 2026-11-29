import fs from "fs";
import os from "os";
import path from "path";
import { describe, it, expect, afterAll } from "vitest";
import {
    OnnxGraph,
    GraphBuilder,
    TensorNode,
    DataType,
    exportGraphToOnnx,
    convertFlowGraphToOnnxJson,
} from "@specs-feup/onnx-flow";
import { SHOWCASE_WORKLOADS } from "../../src/showcase/Workloads.js";
import { buildDeterministicFeeds, verifyOnnxEquivalence } from "../../src/showcase/OrtVerifier.js";
import { runExperiment, renderExperimentMarkdown } from "../../src/showcase/ExperimentRunner.js";
import { generateFullSnapshot } from "../../src/snapshot.js";

describe("Showcases, Workloads, OrtVerifier, ExperimentRunner & Modular Snapshot", () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "onnx-flow-atlas-test-"));

    afterAll(() => {
        fs.rmSync(tmpRoot, { recursive: true, force: true });
    });

    it("builds all Reference Models and Extra Examples and constructs deterministic feeds across dtypes", () => {
        for (const wl of Object.values(SHOWCASE_WORKLOADS)) {
            const g = wl.build();
            expect(g.getOperationNodes().length).toBeGreaterThan(0);
            const feeds = buildDeterministicFeeds(g, wl.id);
            expect(feeds).toBeDefined();
            expect(Object.keys(feeds!).length).toBeGreaterThan(0);
        }

        // Cover every supported DataType in buildDeterministicFeeds plus unsupported fallback
        const multi = OnnxGraph.create();
        const b = new GraphBuilder(multi, "dt");
        b.createTensor("f32", DataType.FLOAT, [2], "input");
        b.createTensor("f64", DataType.DOUBLE, [2], "input");
        b.createTensor("i64", DataType.INT64, [2], "input");
        b.createTensor("i32", DataType.INT32, [2], "input");
        b.createTensor("i8", DataType.INT8, [2], "input");
        b.createTensor("u8", DataType.UINT8, [2], "input");
        b.createTensor("bl", DataType.BOOL, [-1], "input");
        const allFeeds = buildDeterministicFeeds(multi, "all_dtypes");
        expect(allFeeds).toBeDefined();
        expect(Object.keys(allFeeds!)).toHaveLength(7);

        const unsupported = OnnxGraph.create();
        new GraphBuilder(unsupported, "u").createTensor("str", DataType.STRING, [2], "input");
        expect(buildDeterministicFeeds(unsupported, "str")).toBeUndefined();
    });

    it("runs ExperimentRunner with ORT equivalence, SVGs, .onnx export, and error capture", async () => {
        const expOutDir = path.join(tmpRoot, "exp_unit");
        const res = await runExperiment(
            {
                id: "unit_relu",
                workloadId: "relu_unit",
                workloadName: "Relu Unit",
                workloadRole: "reference",
                title: "Unit Relu Experiment",
                summary: "Tests ExperimentRunner end-to-end.",
                buildGraph: () => {
                    const g = OnnxGraph.create();
                    const b = new GraphBuilder(g, "r");
                    const x = b.createTensor("X", DataType.FLOAT, [2, 4], "input");
                    const [y] = b.createOp("Relu", [x], {}, [
                        { type: DataType.FLOAT, shape: [2, 4] },
                    ]);
                    if (y.is(TensorNode)) y.as(TensorNode).setType("output");
                    return g;
                },
                renderIrSvg: true,
                maxSvgOps: 100,
                variants: [
                    {
                        id: "dsp",
                        label: "vector-dsp",
                        options: { targetProfile: "vector-dsp" },
                        renderSvg: true,
                    },
                    {
                        id: "broken",
                        label: "failing pass",
                        options: { canonicalize: false, loopLowering: false, optimize: false },
                        customizePasses: () => {
                            throw new Error("Simulated pass failure");
                        },
                    },
                ],
            },
            {
                outDir: expOutDir,
                reportDir: path.join(expOutDir, "showcases"),
                emitOnnx: true,
                verifyOrt: true,
                renderSvgs: true,
            },
        );

        expect(res.variants[0].ort?.status).toBe("pass");
        expect(res.variants[0].svgRelPath).toBeDefined();
        expect(res.variants[1].error).toContain("Simulated pass failure");

        const md = renderExperimentMarkdown(res).join("\n");
        expect(md).toContain("## Unit Relu Experiment");
        expect(md).toContain("Simulated pass failure");
        expect(md).toContain("Visual Comparison");

        // Verify failure path of verifyOnnxEquivalence on nonexistent path
        const bad = await verifyOnnxEquivalence(
            path.join(tmpRoot, "does_not_exist.onnx"),
            path.join(tmpRoot, "does_not_exist.onnx"),
            {},
        );
        expect(bad.status).toBe("fail");
    });

    it("runs showcase modules (targets, optimizations, schedules, lineage) via generateFullSnapshot", async () => {
        const snapDir = path.join(tmpRoot, "showcase_snap");

        await generateFullSnapshot({
            outDir: snapDir,
            only: ["targets", "optimizations", "schedules", "lineage"],
            fast: true,
            emitOnnx: true,
            verifyOrt: true,
            renderSvgs: true,
        });

        expect(fs.existsSync(path.join(snapDir, "showcases", "01_target_profiles.md"))).toBe(true);
        expect(fs.existsSync(path.join(snapDir, "showcases", "02_optimizations.md"))).toBe(true);
        expect(fs.existsSync(path.join(snapDir, "showcases", "03_schedules_and_codegen.md"))).toBe(
            true,
        );
        expect(
            fs.existsSync(path.join(snapDir, "showcases", "04_lineage_and_partitioning.md")),
        ).toBe(true);
        expect(fs.existsSync(path.join(snapDir, "index.html"))).toBe(true);
        expect(fs.existsSync(path.join(snapDir, "purify.es.js"))).toBe(true);

        const bundle = JSON.parse(
            fs.readFileSync(path.join(snapDir, "data", "atlas.json"), "utf8"),
        ) as {
            showcases: { targets?: unknown[]; optimizations?: unknown[]; schedules?: unknown[] };
            walkthroughs?: unknown[];
        };
        expect(bundle.showcases.targets?.length ?? 0).toBeGreaterThan(0);
        expect(bundle.showcases.optimizations?.length ?? 0).toBeGreaterThan(0);
        expect(bundle.showcases.schedules?.length ?? 0).toBeGreaterThan(0);
        expect(bundle.walkthroughs?.length ?? 0).toBe(2);
    });

    it("runs coverage, filtered benchmarks, and filtered trees via generateFullSnapshot", async () => {
        const snapDir = path.join(tmpRoot, "cov_snap");

        await generateFullSnapshot({
            outDir: snapDir,
            only: ["coverage"],
            renderSvgs: false,
            emitOnnx: false,
            verifyOrt: false,
        });

        await generateFullSnapshot({
            outDir: snapDir,
            only: ["benchmarks", "trees"],
            opsFilter: ["Softmax", "Relu"],
            fast: true,
            emitOnnx: true,
            emitOpModels: true,
            verifyOrt: false,
            renderSvgs: true,
        });

        expect(fs.existsSync(path.join(snapDir, "README.md"))).toBe(true);
        expect(fs.existsSync(path.join(snapDir, "01_cgra_full_report.md"))).toBe(true);
        expect(fs.existsSync(path.join(snapDir, "03_vector_dsp_report.md"))).toBe(true);
        expect(fs.existsSync(path.join(snapDir, "trees", "Softmax.md"))).toBe(true);
        expect(fs.existsSync(path.join(snapDir, "trees", "Softmax.svg"))).toBe(true);
        expect(
            fs.existsSync(path.join(snapDir, "models", "operators", "Softmax", "before.svg")),
        ).toBe(true);
        expect(
            fs.existsSync(
                path.join(snapDir, "models", "operators", "Softmax", "after_vector_dsp.svg"),
            ),
        ).toBe(true);

        const bundle = JSON.parse(
            fs.readFileSync(path.join(snapDir, "data", "atlas.json"), "utf8"),
        ) as {
            profiles: Record<
                string,
                {
                    fusedBenchmarks: unknown[];
                    operators: Array<{ opType: string; models?: { beforeSvg?: string } }>;
                }
            >;
        };
        expect(bundle.profiles["scalar-cgra"].fusedBenchmarks.length).toBeGreaterThan(0);
        const smEntry = bundle.profiles["scalar-cgra"].operators.find(
            (o) => o.opType === "Softmax",
        );
        expect(smEntry?.models?.beforeSvg).toBe("models/operators/Softmax/before.svg");
    });

    it("runs custom ModelAnalysis for both .onnx and .json models via generateFullSnapshot", async () => {
        const snapDir = path.join(tmpRoot, "model_snap");
        const customGraph = SHOWCASE_WORKLOADS.softmaxBlock.build();
        const customOnnx = path.join(tmpRoot, "custom_softmax.onnx");
        const customJson = path.join(tmpRoot, "custom_softmax.json");
        await exportGraphToOnnx(customGraph, customOnnx);
        fs.writeFileSync(
            customJson,
            JSON.stringify(convertFlowGraphToOnnxJson(customGraph, "custom")),
            "utf8",
        );

        await generateFullSnapshot({
            outDir: snapDir,
            only: ["model"],
            customModelPath: customOnnx,
            emitOnnx: true,
            verifyOrt: true,
            renderSvgs: true,
        });

        await generateFullSnapshot({
            outDir: snapDir,
            only: ["model"],
            customModelPath: customJson,
            emitOnnx: false,
            verifyOrt: false,
            renderSvgs: false,
        });

        const bundle = JSON.parse(
            fs.readFileSync(path.join(snapDir, "data", "atlas.json"), "utf8"),
        ) as { showcases: { model?: unknown[] } };
        expect(bundle.showcases.model?.length ?? 0).toBe(1);
    });
});
