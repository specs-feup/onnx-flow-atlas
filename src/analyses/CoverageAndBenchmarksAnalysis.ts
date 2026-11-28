import fs from "fs";
import path from "path";
import { BUILTIN_PROFILES } from "../types.js";
import { RecipeGraphAnalyzer } from "../RecipeGraphAnalyzer.js";
import { DynamicProbeVerifier } from "../DynamicProbeVerifier.js";
import { DotFormatter } from "../formatters/DotFormatter.js";
import { MarkdownReporter } from "../formatters/MarkdownReporter.js";
import { renderDotAndSvg, type AnalysisContext, type AnalysisModule } from "./types.js";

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
            console.log(`[Coverage] Rendering global atlas and emergent abstraction hierarchy SVGs...`);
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

        const cgraOps = filterOps(
            Array.from(ctx.cgraReport!.operators.values())
                .filter((o) => o.atlasDetail !== undefined && !o.isNativePrimitive)
                .map((o) => o.opType)
                .sort(),
        );
        console.log(
            `[Benchmarks] Running Scalar-CGRA benchmarks (${cgraOps.length} ops, fast=${ctx.fast})...`,
        );
        ctx.cgraReport = {
            ...ctx.cgraReport!,
            fusedBenchmarks: verifier.measureFusedBenchmarks(cgraOps, cgraProfile, {
                skipHeavyUnfused: ctx.fast,
            }),
            scenarioBenchmarks: verifier.measureScenarioBenchmarks(cgraProfile),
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
                .sort(),
        );
        console.log(
            `[Benchmarks] Running Vector-DSP benchmarks (${dspOps.length} ops, fast=${ctx.fast})...`,
        );
        ctx.dspReport = {
            ...ctx.dspReport!,
            fusedBenchmarks: verifier.measureFusedBenchmarks(dspOps, dspProfile, {
                skipHeavyUnfused: ctx.fast,
            }),
            scenarioBenchmarks: verifier.measureScenarioBenchmarks(dspProfile),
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
            .sort();

        if (ctx.opsFilter && ctx.opsFilter.length > 0) {
            const allow = new Set(ctx.opsFilter);
            decomposableOps = decomposableOps.filter((o) => allow.has(o));
        }

        console.log(
            `[Trees] Rendering ${decomposableOps.length} per-operator lowering trees & breakdowns...`,
        );
        for (const op of decomposableOps) {
            if (ctx.renderSvgs) {
                const opDot = DotFormatter.toDot(cgraReport, {
                    rootOp: op,
                    includeLoopLowering: true,
                });
                await renderDotAndSvg(path.join(treesDir, op), opDot);
            }

            const opInfo = cgraReport.operators.get(op)!;
            if (opInfo.atlasDetail) {
                const mdLines = [
                    `# \`${op}\` — Decomposition & Scalar Lowering Atlas`,
                    ``,
                    `[← Back to Atlas Index](../README.md)`,
                    ``,
                    `![${op} Lowering Tree](./${op}.svg)`,
                    ``,
                    ...MarkdownReporter.renderOperatorDetail(opInfo.atlasDetail),
                ];
                fs.writeFileSync(path.join(treesDir, `${op}.md`), mdLines.join("\n"), "utf8");
            }
        }
    },
};
