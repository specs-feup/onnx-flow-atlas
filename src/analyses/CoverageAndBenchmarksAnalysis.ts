import fs from "fs";
import path from "path";
import { graphviz } from "node-graphviz";
import {
    OnnxGraphTransformer,
    OnnxDotFormatter,
    collectGraphMetrics,
    exportGraphToOnnx,
    type OnnxGraph,
} from "@specs-feup/onnx-flow";
import { BUILTIN_PROFILES } from "../types.js";
import { RecipeGraphAnalyzer } from "../RecipeGraphAnalyzer.js";
import { DynamicProbeVerifier } from "../DynamicProbeVerifier.js";
import { DotFormatter } from "../formatters/DotFormatter.js";
import { MarkdownReporter } from "../formatters/MarkdownReporter.js";
import { buildDeterministicFeeds, verifyOnnxEquivalence } from "../showcase/OrtVerifier.js";
import {
    renderDotAndSvg,
    type AnalysisContext,
    type AnalysisModule,
    type OperatorProbeRuntimeSummary,
    type OperatorProfileProbeSummary,
} from "./types.js";

function ensureBaseCoverageLoaded(ctx: AnalysisContext): void {
    if (ctx.cgraReport && ctx.dspReport && ctx.recipes) return;

    console.log(`[Coverage] Initializing analyzer and running 164 dynamic recipe probes...`);
    const analyzer = new RecipeGraphAnalyzer();
    const recipes = analyzer.loadRecipes();
    const verifier = new DynamicProbeVerifier();
    verifier.verifyAllRecipes(recipes);

    ctx.recipes = recipes;
    ctx.cgraReport = analyzer.analyze(BUILTIN_PROFILES["scalar-cgra"], recipes);
    ctx.dspReport = analyzer.analyze(BUILTIN_PROFILES["vector-dsp"], recipes);
}

/**
 * Core static + dynamic coverage, recipe audit, approximation hotspots, and
 * emergent abstraction hierarchy maps for `scalar-cgra` and `vector-dsp`.
 */
export const CoverageAnalysis: AnalysisModule = {
    id: "coverage",
    title: "Coverage, Recipe Audit & Emergent Abstraction Hierarchy",
    description:
        "Runs the 164-recipe dynamic probe audit, coverage analysis, and global DOT/SVG maps for scalar-cgra and vector-dsp.",

    async run(ctx: AnalysisContext): Promise<void> {
        ensureBaseCoverageLoaded(ctx);
        const cgraReport = ctx.cgraReport!;
        const dspReport = ctx.dspReport!;

        fs.mkdirSync(ctx.outDir, { recursive: true });

        fs.writeFileSync(
            path.join(ctx.outDir, "01_cgra_full_report.md"),
            MarkdownReporter.generateReport(cgraReport),
            "utf8",
        );
        fs.writeFileSync(
            path.join(ctx.outDir, "03_vector_dsp_report.md"),
            MarkdownReporter.generateReport(dspReport),
            "utf8",
        );

        if (ctx.renderSvgs) {
            console.log(
                `[Coverage] Rendering global atlas and emergent abstraction hierarchy SVGs...`,
            );
            await renderDotAndSvg(
                path.join(ctx.outDir, "01_cgra_full_atlas"),
                DotFormatter.toDot(cgraReport, { includeLoopLowering: true }),
            );
            await renderDotAndSvg(
                path.join(ctx.outDir, "02_canonicalization_only"),
                DotFormatter.toDot(cgraReport, { includeLoopLowering: false }),
            );
            await renderDotAndSvg(
                path.join(ctx.outDir, "03_vector_dsp_atlas"),
                DotFormatter.toDot(dspReport, { includeLoopLowering: true }),
            );
            await renderDotAndSvg(
                path.join(ctx.outDir, "04_cgra_abstraction_hierarchy"),
                DotFormatter.toDot(cgraReport, { groupByLevel: true }),
            );
            await renderDotAndSvg(
                path.join(ctx.outDir, "05_vector_dsp_abstraction_hierarchy"),
                DotFormatter.toDot(dspReport, { groupByLevel: true }),
            );
        }
    },
};

/**
 * Full end-to-end single-operator and multi-op scenario benchmarks for `scalar-cgra`
 * and `vector-dsp`, enriching `01_cgra_full_report.md` and `03_vector_dsp_report.md`.
 * Supports `--fast` (skips heavy unfused baselines) and `--ops Op1,Op2`.
 */
export const BenchmarksAnalysis: AnalysisModule = {
    id: "benchmarks",
    title: "End-to-End Single-Op & Scenario Benchmarks",
    description:
        "Measures fused vs unfused loops, 0D compute vs scaffolding ratios, barriers, and leaks across all decomposable operators.",

    async run(ctx: AnalysisContext): Promise<void> {
        ensureBaseCoverageLoaded(ctx);
        const verifier = new DynamicProbeVerifier();
        const cgraProfile = BUILTIN_PROFILES["scalar-cgra"];
        const dspProfile = BUILTIN_PROFILES["vector-dsp"];

        const filterOps = (ops: string[]): string[] => {
            if (!ctx.opsFilter || ctx.opsFilter.length === 0) return ops;
            const allow = new Set(ctx.opsFilter);
            return ops.filter((o) => allow.has(o));
        };

        const hasOpsFilter = ctx.opsFilter !== undefined && ctx.opsFilter.length > 0;
        const cgraOps = filterOps(
            Array.from(ctx.cgraReport!.operators.values())
                .filter((o) => o.atlasDetail !== undefined && !o.isNativePrimitive)
                .map((o) => o.opType)
                .sort((a, b) => a.localeCompare(b)),
        );
        console.log(
            `[Benchmarks] Running Scalar-CGRA benchmarks (${cgraOps.length} ops, fast=${ctx.fast})...`,
        );
        ctx.cgraReport = {
            ...ctx.cgraReport!,
            fusedBenchmarks: verifier.measureFusedBenchmarks(cgraOps, cgraProfile, {
                skipHeavyUnfused: ctx.fast,
            }),
            ...(hasOpsFilter
                ? {}
                : { scenarioBenchmarks: verifier.measureScenarioBenchmarks(cgraProfile) }),
        };
        fs.mkdirSync(ctx.outDir, { recursive: true });
        fs.writeFileSync(
            path.join(ctx.outDir, "01_cgra_full_report.md"),
            MarkdownReporter.generateReport(ctx.cgraReport),
            "utf8",
        );

        const dspOps = filterOps(
            Array.from(ctx.dspReport!.operators.values())
                .filter((o) => o.atlasDetail !== undefined && !o.isNativePrimitive)
                .map((o) => o.opType)
                .sort((a, b) => a.localeCompare(b)),
        );
        console.log(
            `[Benchmarks] Running Vector-DSP benchmarks (${dspOps.length} ops, fast=${ctx.fast})...`,
        );
        ctx.dspReport = {
            ...ctx.dspReport!,
            fusedBenchmarks: verifier.measureFusedBenchmarks(dspOps, dspProfile, {
                skipHeavyUnfused: ctx.fast,
            }),
            ...(hasOpsFilter
                ? {}
                : { scenarioBenchmarks: verifier.measureScenarioBenchmarks(dspProfile) }),
        };
        fs.writeFileSync(
            path.join(ctx.outDir, "03_vector_dsp_report.md"),
            MarkdownReporter.generateReport(ctx.dspReport),
            "utf8",
        );
    },
};

/**
 * Renders individual per-operator lowering tree SVGs, DOTs, and Markdown breakdowns
 * under `<outDir>/trees/`.
 */
export const TreesAnalysis: AnalysisModule = {
    id: "trees",
    title: "Per-Operator Lowering Trees (139 Operators)",
    description:
        "Generates individual SVG/DOT lowering trees and Markdown breakdowns for every decomposable operator.",

    async run(ctx: AnalysisContext): Promise<void> {
        ensureBaseCoverageLoaded(ctx);
        const cgraReport = ctx.cgraReport!;

        const treesDir = path.join(ctx.outDir, "trees");
        fs.mkdirSync(treesDir, { recursive: true });

        let decomposableOps = Array.from(cgraReport.operators.values())
            .filter((o) => o.atlasDetail !== undefined)
            .map((o) => o.opType)
            .sort((a, b) => a.localeCompare(b));

        if (ctx.opsFilter && ctx.opsFilter.length > 0) {
            const allow = new Set(ctx.opsFilter);
            decomposableOps = decomposableOps.filter((o) => allow.has(o));
        }

        console.log(
            `[Trees] Rendering ${decomposableOps.length} per-operator lowering trees, breakdowns${ctx.emitOpModels ? ", and isolated .onnx models" : ""}...`,
        );
        const verifier = new DynamicProbeVerifier();
        const opModelsRoot = path.join(ctx.outDir, "models", "operators");
        const MAX_OP_IR_SVG_OPS = 140;
        const operatorProbes: Record<string, OperatorProbeRuntimeSummary> = {
            ...(ctx.operatorProbes ?? {}),
        };

        const maybeRenderOpSvg = async (g: OnnxGraph.Class, svgPath: string): Promise<boolean> => {
            if (!ctx.renderSvgs) return false;
            if (collectGraphMetrics(g).totalOps > MAX_OP_IR_SVG_OPS) return false;
            const dot = g.toString(new OnnxDotFormatter());
            const svg = await graphviz.layout(dot, "svg", "dot");
            fs.mkdirSync(path.dirname(svgPath), { recursive: true });
            fs.writeFileSync(svgPath, svg, "utf8");
            return true;
        };

        for (const op of decomposableOps) {
            if (ctx.renderSvgs) {
                const opDot = DotFormatter.toDot(cgraReport, {
                    rootOp: op,
                    includeLoopLowering: true,
                });
                await renderDotAndSvg(path.join(treesDir, op), opDot);
            }

            const modelLinks: string[] = [];
            let beforeSvgRel: string | undefined;
            let dspSvgRel: string | undefined;
            let cgraSvgRel: string | undefined;
            let probeSummary: OperatorProbeRuntimeSummary | undefined;

            if (ctx.emitOpModels) {
                const opModelDir = path.join(opModelsRoot, op);
                try {
                    const beforeGraph = verifier.buildSyntheticGraphForOp(op);
                    const beforeMetrics = collectGraphMetrics(beforeGraph);
                    const inputShapes = Array.from(beforeGraph.getTensorNodes())
                        .filter((tn) => tn.type === "input")
                        .map((tn) => `${tn.id}:[${(tn.shape as (number | string)[]).join("×")}]`);
                    const beforeOnnxPath = path.join(opModelDir, "before.onnx");
                    await exportGraphToOnnx(beforeGraph, beforeOnnxPath);
                    modelLinks.push(`[before.onnx](../models/operators/${op}/before.onnx)`);
                    if (await maybeRenderOpSvg(beforeGraph, path.join(opModelDir, "before.svg"))) {
                        beforeSvgRel = `../models/operators/${op}/before.svg`;
                    }

                    const feeds = ctx.verifyOrt
                        ? buildDeterministicFeeds(beforeGraph, `op_${op}`)
                        : undefined;

                    const compileProfileProbe = async (
                        profileKey: "scalar-cgra" | "vector-dsp",
                        fileStem: string,
                    ): Promise<{
                        readonly summary: OperatorProfileProbeSummary;
                        readonly svgRel?: string;
                    }> => {
                        const g = verifier.buildSyntheticGraphForOp(op);
                        const rep = new OnnxGraphTransformer({
                            targetProfile: BUILTIN_PROFILES[profileKey],
                        }).applyWithReport(g, false);
                        const afterMetrics = collectGraphMetrics(g);
                        const afterOnnxPath = path.join(opModelDir, `${fileStem}.onnx`);
                        await exportGraphToOnnx(g, afterOnnxPath);
                        modelLinks.push(
                            `[${fileStem}.onnx](../models/operators/${op}/${fileStem}.onnx)`,
                        );
                        let svgRel: string | undefined;
                        if (await maybeRenderOpSvg(g, path.join(opModelDir, `${fileStem}.svg`))) {
                            svgRel = `../models/operators/${op}/${fileStem}.svg`;
                        }
                        const ort =
                            ctx.verifyOrt && feeds !== undefined
                                ? await verifyOnnxEquivalence(
                                      beforeOnnxPath,
                                      afterOnnxPath,
                                      feeds,
                                      {
                                          tol: 1e-2,
                                          optLevels: ["disabled"],
                                          warmupRuns: 1,
                                          maxIterations: 5,
                                          timeBudgetMs: 120,
                                      },
                                  )
                                : undefined;
                        return {
                            summary: {
                                totalOps: afterMetrics.totalOps,
                                loopCount: afterMetrics.loopCount,
                                maxLoopDepth: afterMetrics.maxLoopDepth,
                                compileDurationMs: Number(
                                    rep.passReport.totalDurationMs.toFixed(2),
                                ),
                                ...(ort !== undefined ? { ort } : {}),
                            },
                            ...(svgRel !== undefined ? { svgRel } : {}),
                        };
                    };

                    const cgraProbe = await compileProfileProbe("scalar-cgra", "after_scalar_cgra");
                    cgraSvgRel = cgraProbe.svgRel;

                    const dspProbe = await compileProfileProbe("vector-dsp", "after_vector_dsp");
                    dspSvgRel = dspProbe.svgRel;

                    probeSummary = {
                        opType: op,
                        inputShapes,
                        beforeOps: beforeMetrics.totalOps,
                        scalarCgra: cgraProbe.summary,
                        vectorDsp: dspProbe.summary,
                    };
                    operatorProbes[op] = probeSummary;
                } catch {
                    // Non-fatal: some synthetic edge-case ops may not export cleanly
                }
            }

            const opInfo = cgraReport.operators.get(op)!;
            if (opInfo.atlasDetail) {
                const probeSection: string[] = [];
                if (probeSummary !== undefined) {
                    const fmtRow = (
                        label: string,
                        s?: OperatorProfileProbeSummary,
                    ): string | undefined => {
                        if (s === undefined) return undefined;
                        const rt = s.ort?.runtimeDisabled;
                        const rtStr =
                            rt !== undefined
                                ? `${rt.beforeMedianMs.toFixed(2)} → ${rt.afterMedianMs.toFixed(2)} ms (${rt.speedupRatio.toFixed(2)}×)`
                                : "—";
                        const ortStr =
                            s.ort === undefined
                                ? "—"
                                : s.ort.status === "pass"
                                  ? `PASS (Δ=${s.ort.maxDiff === 0 ? "0" : (s.ort.maxDiff ?? 0).toExponential(1)})`
                                  : `FAIL (${s.ort.message ?? "err"})`;
                        return `| \`${label}\` | ${probeSummary.beforeOps} → **${s.totalOps}** | ${s.loopCount} (d=${s.maxLoopDepth}) | ${s.compileDurationMs.toFixed(1)} ms | ${ortStr} | ${rtStr} |`;
                    };
                    const probeRows = [
                        fmtRow("scalar-cgra", probeSummary.scalarCgra),
                        fmtRow("vector-dsp", probeSummary.vectorDsp),
                    ].filter((r): r is string => r !== undefined);
                    if (probeRows.length > 0) {
                        probeSection.push(
                            ``,
                            `## Isolated Micro-Probe Telemetry (ORT \`graphOptimizationLevel: "disabled"\`)`,
                            `- **Synthetic Inputs:** ${probeSummary.inputShapes.map((s) => `\`${s}\``).join(", ") || "none"}`,
                            ``,
                            `| Target Profile | Ops (Before → After) | Loops | Compile Time | ORT Equivalence | ORT Latency (Before → After) |`,
                            `| :--- | :---: | :---: | :---: | :---: | :--- |`,
                            ...probeRows,
                        );
                    }
                }
                const irSection: string[] = [];
                if (
                    beforeSvgRel !== undefined &&
                    (dspSvgRel !== undefined || cgraSvgRel !== undefined)
                ) {
                    irSection.push(
                        ``,
                        `## Isolated ONNX IR (Before vs. After)`,
                        `| Before | After (${dspSvgRel !== undefined ? "vector-dsp" : "scalar-cgra"}) |`,
                        `| :---: | :---: |`,
                        `| ![Before ${op}](${beforeSvgRel}) | ![After ${op}](${dspSvgRel ?? cgraSvgRel}) |`,
                    );
                }
                const mdLines = [
                    `# \`${op}\` — Decomposition & Scalar Lowering Atlas`,
                    ``,
                    `[← Back to Atlas Index](../README.md)`,
                    ...(modelLinks.length > 0
                        ? [``, `**Isolated ONNX Models (Netron):** ${modelLinks.join(" · ")}`]
                        : []),
                    ``,
                    `![${op} Lowering Tree](./${op}.svg)`,
                    ...probeSection,
                    ...irSection,
                    ``,
                    ...MarkdownReporter.renderOperatorDetail(opInfo.atlasDetail),
                ];
                fs.writeFileSync(path.join(treesDir, `${op}.md`), mdLines.join("\n"), "utf8");
            }
        }
        ctx.operatorProbes = operatorProbes;
    },
};
