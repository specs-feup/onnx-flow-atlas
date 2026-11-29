import fs from "fs";
import path from "path";
import { graphviz } from "node-graphviz";
import type { AnalyzedRecipe, LibraryAnalysisReport } from "../types.js";
import type { ExperimentResult, ExperimentRunConfig } from "../showcase/ExperimentRunner.js";

export interface LineageLoopWebEntry {
    readonly id: string;
    readonly sources: readonly string[];
    readonly steps: readonly {
        readonly stepIndex: number;
        readonly label: string;
        readonly role: string;
    }[];
}

export interface LineageWebData {
    readonly cnnOriginalOps: readonly { readonly id: string; readonly type: string }[];
    readonly cnnRecordedPatches: number;
    readonly cnnLoops: readonly LineageLoopWebEntry[];
    readonly selectiveUndo: readonly {
        readonly scenario: string;
        readonly targetNode: string;
        readonly canUndo: boolean;
        readonly outcome: string;
    }[];
    readonly partition: {
        readonly splitNode: string;
        readonly cutTensors: readonly string[];
        readonly originalOps: number;
        readonly originalTypes: readonly string[];
        readonly headOps: number;
        readonly headTypes: readonly string[];
        readonly tailOps: number;
        readonly tailTypes: readonly string[];
        readonly svgs: {
            readonly original?: string;
            readonly head?: string;
            readonly tail?: string;
        };
        readonly onnx: { readonly head?: string; readonly tail?: string };
    };
}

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

export interface WalkthroughStageWebEntry {
    readonly stageIndex: number;
    readonly label: string;
    readonly phaseTag: string;
    readonly explanation: string;
    readonly optionsSummary: string;
    readonly totalOps: number;
    readonly loopCount: number;
    readonly maxLoopDepth: number;
    readonly opCountsByType: Readonly<Record<string, number>>;
    readonly svgPath?: string;
    readonly onnxPath?: string;
}

export interface WalkthroughWebEntry {
    readonly id: string;
    readonly title: string;
    readonly description: string;
    readonly stages: readonly WalkthroughStageWebEntry[];
}

export interface AnalysisContext {
    readonly outDir: string;
    readonly fast: boolean;
    readonly emitOnnx: boolean;
    readonly emitOpModels: boolean;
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
    /** Structured experiment results keyed by showcase module id (`targets`, `optimizations`, `schedules`, `model`). */
    readonly showcaseExperiments: Partial<
        Record<"targets" | "optimizations" | "schedules" | "model", ExperimentResult[]>
    >;
    /** Structured lineage, selective-undo, and partitioning data for `atlas/data/atlas.json`. */
    lineageData?: LineageWebData;
    /** Multi-stage progressive lowering walkthroughs for the interactive "How It Works" guide. */
    walkthroughs?: WalkthroughWebEntry[];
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
