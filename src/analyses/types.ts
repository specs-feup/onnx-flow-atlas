import fs from "fs";
import path from "path";
import { graphviz } from "node-graphviz";
import type { AnalyzedRecipe, LibraryAnalysisReport } from "../types.js";
import type { ExperimentRunConfig } from "../showcase/ExperimentRunner.js";

export type AnalysisModuleId =
    | "coverage"
    | "targets"
    | "optimizations"
    | "schedules"
    | "lineage"
    | "benchmarks"
    | "trees"
    | "model";

export const ALL_STANDARD_MODULES: readonly AnalysisModuleId[] = [
    "coverage",
    "targets",
    "optimizations",
    "schedules",
    "lineage",
    "benchmarks",
    "trees",
];

export const SHOWCASE_MODULES: readonly AnalysisModuleId[] = [
    "targets",
    "optimizations",
    "schedules",
    "lineage",
];

export interface AnalysisSummaryLink {
    readonly moduleId: AnalysisModuleId;
    readonly title: string;
    readonly reportRelPath: string;
    readonly summary: string;
}

export interface AnalysisContext {
    readonly outDir: string;
    readonly fast: boolean;
    readonly emitOnnx: boolean;
    readonly verifyOrt: boolean;
    readonly renderSvgs: boolean;
    readonly opsFilter?: readonly string[];
    readonly customModelPath?: string;
    /** Shared state populated by `coverage` and reused by `benchmarks` and `trees`. */
    recipes?: AnalyzedRecipe[];
    cgraReport?: LibraryAnalysisReport;
    dspReport?: LibraryAnalysisReport;
    /** Collected showcase links used to build the top-level `atlas/README.md` landing page. */
    readonly showcaseLinks: AnalysisSummaryLink[];
}

export interface AnalysisModule {
    readonly id: AnalysisModuleId;
    readonly title: string;
    readonly description: string;
    run(ctx: AnalysisContext): Promise<void>;
}

export function makeExperimentConfig(ctx: AnalysisContext, reportDir: string): ExperimentRunConfig {
    return {
        outDir: ctx.outDir,
        reportDir,
        emitOnnx: ctx.emitOnnx,
        verifyOrt: ctx.verifyOrt,
        renderSvgs: ctx.renderSvgs,
    };
}

export async function renderDotAndSvg(basePath: string, dotContent: string): Promise<void> {
    fs.mkdirSync(path.dirname(basePath), { recursive: true });
    fs.writeFileSync(`${basePath}.dot`, dotContent, "utf8");
    const svgContent = await graphviz.layout(dotContent, "svg", "dot");
    fs.writeFileSync(`${basePath}.svg`, svgContent, "utf8");
}
