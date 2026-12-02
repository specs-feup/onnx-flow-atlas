import fs from "fs";
import path from "path";
import { graphviz } from "node-graphviz";
import {
    OnnxGraphTransformer,
    OnnxDotFormatter,
    HistoryManager,
    collectGraphMetrics,
    exportGraphToOnnx,
    getLoopSemanticMeta,
    resolveTargetProfile,
    initializeSchemaRegistry,
    type OnnxGraph,
    type DecompositionOptions,
    type GraphMetrics,
    type PassManager,
    type PassExecutionEntry,
    type TargetProfile,
} from "@specs-feup/onnx-flow";
import {
    buildDeterministicFeeds,
    verifyOnnxEquivalence,
    type FeedBuildOptions,
    type OrtVerificationResult,
} from "./OrtVerifier.js";

export interface LoopGranularitySummary {
    readonly tile: number;
    readonly vector: number;
    readonly scalar: number;
    readonly aguPointers: number;
    readonly nhwcOps: number;
    readonly tileKernels: number;
}

export interface ExperimentVariant {
    readonly id: string;
    readonly label: string;
    readonly description?: string;
    readonly options: Partial<DecompositionOptions>;
    /** Optional hook demonstrating white-box `PassManager` customization via `buildPassManager()`. */
    readonly customizePasses?: (pm: PassManager) => void;
    /** Render an IR SVG for this variant when `ExperimentSpec.renderIrSvg` is true (default: false unless marked). */
    readonly renderSvg?: boolean;
    /** Skip ORT equivalence check for this variant (e.g., non-ORT-native custom ops). */
    readonly skipOrt?: boolean;
}

export interface ExperimentSpec {
    readonly id: string;
    readonly title: string;
    readonly summary: string;
    /** Optional canonical workload identifier (e.g. `"cnn_conv_bn_relu"`) for cross-feature filtering. */
    readonly workloadId?: string;
    /** Short human-readable workload badge name (e.g. `"CNN Block"`). */
    readonly workloadName?: string;
    /** Distinguishes canonical Reference Suite models from specialized Feature Spotlights. */
    readonly workloadRole?: "reference" | "spotlight";
    readonly buildGraph: () => OnnxGraph.Class;
    readonly variants: readonly ExperimentVariant[];
    /** Render `before.svg` + SVGs for variants with `renderSvg: true` (skipped if graph exceeds `maxSvgOps`). */
    readonly renderIrSvg?: boolean;
    readonly maxSvgOps?: number;
    /** Numerical tolerance for ORT verification (default: `1e-2` to accommodate polynomial approximations). */
    readonly ortTol?: number;
    /** Optional deterministic feed dimension/value overrides (e.g., to match `specializeShapes`). */
    readonly feedOptions?: FeedBuildOptions;
}

export interface ExperimentVariantResult {
    readonly variant: ExperimentVariant;
    readonly metrics: GraphMetrics;
    readonly loopSummary?: LoopGranularitySummary;
    readonly compileDurationMs: number;
    readonly passes: readonly PassExecutionEntry[];
    readonly historySteps: number;
    readonly nonNativeLeaks: readonly string[];
    readonly svgRelPath?: string;
    readonly onnxRelPath?: string;
    readonly ort?: OrtVerificationResult;
    readonly error?: string;
}

export interface ExperimentResult {
    readonly spec: ExperimentSpec;
    readonly baselineMetrics: GraphMetrics;
    readonly beforeSvgRelPath?: string;
    readonly beforeOnnxRelPath?: string;
    readonly variants: readonly ExperimentVariantResult[];
}

export interface ExperimentRunConfig {
    readonly outDir: string;
    /** Subdirectory inside `outDir` where Markdown reports live (used to compute relative links). */
    readonly reportDir: string;
    readonly emitOnnx: boolean;
    readonly verifyOrt: boolean;
    readonly renderSvgs: boolean;
}

function safeSlug(s: string): string {
    return s.replace(/[^a-zA-Z0-9_-]+/g, "_").toLowerCase();
}

function relPosix(fromDir: string, toFile: string): string {
    return path.relative(fromDir, toFile).split(path.sep).join("/");
}

async function writeGraphSvg(graph: OnnxGraph.Class, svgPath: string): Promise<void> {
    const dot = graph.toString(new OnnxDotFormatter());
    const svg = await graphviz.layout(dot, "svg", "dot");
    fs.mkdirSync(path.dirname(svgPath), { recursive: true });
    fs.writeFileSync(svgPath, svg, "utf8");
}

function collectLoopGranularitySummary(graph: OnnxGraph.Class): LoopGranularitySummary {
    let tile = 0;
    let vector = 0;
    let scalar = 0;
    let aguPointers = 0;
    let nhwcOps = 0;
    let tileKernels = 0;

    const visit = (g: OnnxGraph.Class): void => {
        for (const op of g.getOperationNodes().toArray()) {
            if (op.type === "Loop") {
                const meta = getLoopSemanticMeta(op);
                if (meta !== undefined) {
                    if (meta.granularity === "tile") tile++;
                    else if (meta.granularity === "vector") vector++;
                    else scalar++;
                    aguPointers += meta.aguPointers.length;
                }
            }
            if (op.getMetadata("dataLayout") === "NHWC") nhwcOps++;
            if (op.type === "MatMul" && op.getMetadata("tiledMatrixKernel") === true) tileKernels++;
            for (const r of op.regions) visit(r);
        }
    };
    visit(graph);
    return { tile, vector, scalar, aguPointers, nhwcOps, tileKernels };
}

function findNonNativeLeaks(metrics: GraphMetrics, profile?: TargetProfile): string[] {
    if (profile === undefined) return [];
    return Object.keys(metrics.opCountsByType)
        .filter((opType) => !profile.nativePrimitives.has(opType))
        .sort((a, b) => a.localeCompare(b));
}

/**
 * Executes a declarative `ExperimentSpec` across all configured variants using
 * `@specs-feup/onnx-flow`'s public compilation, pass-manager, export, and metrics APIs.
 */
export async function runExperiment(
    spec: ExperimentSpec,
    config: ExperimentRunConfig,
): Promise<ExperimentResult> {
    initializeSchemaRegistry();

    const maxSvgOps = spec.maxSvgOps ?? 80;
    const svgDir = path.join(config.outDir, "showcases", "svgs", spec.id);
    const modelDir = path.join(config.outDir, "models", spec.id);

    const baselineGraph = spec.buildGraph();
    const baselineMetrics = collectGraphMetrics(baselineGraph);

    let beforeSvgRelPath: string | undefined;
    if (config.renderSvgs && spec.renderIrSvg === true && baselineMetrics.totalOps <= maxSvgOps) {
        const beforeSvgPath = path.join(svgDir, "before.svg");
        await writeGraphSvg(baselineGraph, beforeSvgPath);
        beforeSvgRelPath = relPosix(config.reportDir, beforeSvgPath);
    }

    let beforeOnnxPath: string | undefined;
    let beforeOnnxRelPath: string | undefined;
    if (config.emitOnnx || config.verifyOrt) {
        beforeOnnxPath = path.join(modelDir, "before.onnx");
        await exportGraphToOnnx(baselineGraph, beforeOnnxPath);
        if (config.emitOnnx) {
            beforeOnnxRelPath = relPosix(config.reportDir, beforeOnnxPath);
        }
    }

    const feeds = config.verifyOrt
        ? buildDeterministicFeeds(baselineGraph, spec.id, spec.feedOptions)
        : undefined;

    const variantResults: ExperimentVariantResult[] = [];

    for (const variant of spec.variants) {
        try {
            const graph = spec.buildGraph();
            const transformer = new OnnxGraphTransformer(variant.options);
            const resolvedProfile =
                transformer.getTargetProfile() ??
                resolveTargetProfile(variant.options.targetProfile);

            let passes: readonly PassExecutionEntry[];
            let compileDurationMs: number;
            let historySteps: number;

            if (variant.customizePasses !== undefined) {
                const pm = transformer.buildPassManager();
                variant.customizePasses(pm);
                const history = new HistoryManager(graph);
                const passReport = pm.runWithReport(graph, history);
                passes = passReport.passes;
                compileDurationMs = passReport.totalDurationMs;
                historySteps = history.getHistory().length;
            } else {
                const report = transformer.applyWithReport(graph, false);
                passes = report.passReport.passes;
                compileDurationMs = report.passReport.totalDurationMs;
                historySteps = report.history.getHistory().length;
            }

            const metrics = collectGraphMetrics(graph);
            const loopSummary = collectLoopGranularitySummary(graph);
            const nonNativeLeaks = findNonNativeLeaks(metrics, resolvedProfile);

            let svgRelPath: string | undefined;
            if (
                config.renderSvgs &&
                spec.renderIrSvg === true &&
                variant.renderSvg === true &&
                metrics.totalOps <= maxSvgOps
            ) {
                const variantSvgPath = path.join(svgDir, `after_${safeSlug(variant.id)}.svg`);
                await writeGraphSvg(graph, variantSvgPath);
                svgRelPath = relPosix(config.reportDir, variantSvgPath);
            }

            let onnxRelPath: string | undefined;
            let ortResult: OrtVerificationResult | undefined;
            if (config.emitOnnx || (config.verifyOrt && variant.skipOrt !== true)) {
                const variantOnnxPath = path.join(modelDir, `after_${safeSlug(variant.id)}.onnx`);
                await exportGraphToOnnx(graph, variantOnnxPath);
                if (config.emitOnnx) {
                    onnxRelPath = relPosix(config.reportDir, variantOnnxPath);
                }
                if (
                    config.verifyOrt &&
                    variant.skipOrt !== true &&
                    beforeOnnxPath !== undefined &&
                    feeds !== undefined
                ) {
                    ortResult = await verifyOnnxEquivalence(
                        beforeOnnxPath,
                        variantOnnxPath,
                        feeds,
                        {
                            tol: spec.ortTol ?? 1e-2,
                            optLevels: ["disabled", "all"],
                            warmupRuns: 2,
                            maxIterations: 8,
                            timeBudgetMs: 250,
                        },
                    );
                } else if (config.verifyOrt) {
                    ortResult = { status: "skipped" };
                }
            }

            variantResults.push({
                variant,
                metrics,
                loopSummary,
                compileDurationMs,
                passes,
                historySteps,
                nonNativeLeaks,
                ...(svgRelPath !== undefined ? { svgRelPath } : {}),
                ...(onnxRelPath !== undefined ? { onnxRelPath } : {}),
                ...(ortResult !== undefined ? { ort: ortResult } : {}),
            });
        } catch (err) {
            variantResults.push({
                variant,
                metrics: collectGraphMetrics(spec.buildGraph()),
                compileDurationMs: 0,
                passes: [],
                historySteps: 0,
                nonNativeLeaks: [],
                error: err instanceof Error ? err.message : String(err),
            });
        }
    }

    return {
        spec,
        baselineMetrics,
        ...(beforeSvgRelPath !== undefined ? { beforeSvgRelPath } : {}),
        ...(beforeOnnxRelPath !== undefined ? { beforeOnnxRelPath } : {}),
        variants: variantResults,
    };
}

function formatOrtBadge(ort?: OrtVerificationResult): string {
    if (!ort || ort.status === "skipped") return "—";
    if (ort.status === "pass") {
        const diffStr =
            ort.maxDiff !== undefined
                ? ort.maxDiff === 0
                    ? "0"
                    : ort.maxDiff.toExponential(1)
                : "ok";
        return `PASS (\`Δ=${diffStr}\`)`;
    }
    const cleanMsg = (ort.message ?? "error").replace(/\s+/g, " ").replace(/\|/g, "/").trim();
    const shortMsg = cleanMsg.length > 140 ? `${cleanMsg.slice(0, 139)}…` : cleanMsg;
    return `FAIL (${shortMsg})`;
}

function formatOrtRuntime(ort?: OrtVerificationResult): string {
    if (!ort || ort.status === "skipped") return "—";
    const parts: string[] = [];
    if (ort.runtimeDisabled !== undefined) {
        const r = ort.runtimeDisabled;
        parts.push(
            `off: ${r.beforeMedianMs.toFixed(2)}→${r.afterMedianMs.toFixed(2)}ms (${r.speedupRatio.toFixed(2)}×)`,
        );
    }
    if (ort.runtimeAll !== undefined) {
        const r = ort.runtimeAll;
        parts.push(
            `all: ${r.beforeMedianMs.toFixed(2)}→${r.afterMedianMs.toFixed(2)}ms (${r.speedupRatio.toFixed(2)}×)`,
        );
    }
    return parts.length > 0 ? parts.join(" · ") : "—";
}

function formatOpSummary(opCounts: Readonly<Record<string, number>>): string {
    const entries = Object.entries(opCounts).sort(
        (a, b) => b[1] - a[1] || a[0].localeCompare(b[0]),
    );
    if (entries.length === 0) return "None";
    const top = entries.slice(0, 6).map(([k, v]) => `\`${k}\`×${v}`);
    if (entries.length > 6) top.push(`*(+${entries.length - 6} more)*`);
    return top.join(", ");
}

function formatLoopGranularity(summary?: LoopGranularitySummary): string {
    if (summary === undefined) return "";
    const parts: string[] = [];
    if (summary.tile > 0) {
        parts.push(
            summary.tileKernels > 0
                ? `${summary.tile} tile (${summary.tileKernels}mm)`
                : `${summary.tile} tile`,
        );
    }
    if (summary.vector > 0) parts.push(`${summary.vector} vec`);
    if (summary.scalar > 0) parts.push(`${summary.scalar} sc`);
    if (summary.aguPointers > 0) parts.push(`${summary.aguPointers} AGU`);
    if (summary.nhwcOps > 0) parts.push(`${summary.nhwcOps} NHWC`);
    return parts.length > 0 ? ` · ${parts.join(", ")}` : "";
}

/**
 * Renders a completed `ExperimentResult` as an approachable GitHub-Flavored Markdown section
 * with comparison table, side-by-side before/after IR SVGs, Netron `.onnx` links, and
 * collapsible per-pass telemetry.
 */
export function renderExperimentMarkdown(result: ExperimentResult): string[] {
    const { spec, baselineMetrics } = result;
    const lines: string[] = [
        `## ${spec.title}`,
        ``,
        spec.summary,
        ``,
        `- **Baseline Graph:** **${baselineMetrics.totalOps}** ops (${formatOpSummary(baselineMetrics.opCountsByType)})${result.beforeOnnxRelPath !== undefined && result.beforeOnnxRelPath.length > 0 ? ` · [Open baseline \`.onnx\` (Netron)](${result.beforeOnnxRelPath})` : ""}`,
        ``,
        `| Configuration | Total Ops | Loops (Max Depth) | Compile Time | Non-Native Leaks | ORT Equivalence | ORT Runtime (off / all) | Top Emitted Ops | Artifacts |`,
        `| :--- | :---: | :---: | :---: | :--- | :---: | :--- | :--- | :---: |`,
    ];

    const baseOps = Math.max(1, baselineMetrics.totalOps);
    for (const r of result.variants) {
        if (r.error !== undefined) {
            lines.push(
                `| **${r.variant.label}** | ERROR | — | — | — | FAIL | — | \`${r.error}\` | — |`,
            );
            continue;
        }
        const deltaPct = Math.round(((r.metrics.totalOps - baseOps) / baseOps) * 100);
        const sign = deltaPct > 0 ? "+" : "";
        const opsCell = `**${r.metrics.totalOps}** (${sign}${deltaPct}%)`;
        const metaSuffix = formatLoopGranularity(r.loopSummary);
        const loopsCell =
            r.metrics.loopCount > 0
                ? `**${r.metrics.loopCount}** (d=${r.metrics.maxLoopDepth})${metaSuffix}`
                : r.loopSummary !== undefined && r.loopSummary.nhwcOps > 0
                  ? `0 (${r.loopSummary.nhwcOps} NHWC)`
                  : "0";
        const timeCell = `${r.compileDurationMs.toFixed(1)} ms`;
        const leaksCell =
            r.nonNativeLeaks.length > 0
                ? r.nonNativeLeaks.map((l) => `\`${l}\``).join(", ")
                : "None";
        const ortCell = formatOrtBadge(r.ort);
        const ortRuntimeCell = formatOrtRuntime(r.ort);
        const topOpsCell = formatOpSummary(r.metrics.opCountsByType);
        const artifactLinks: string[] = [];
        if (r.svgRelPath !== undefined && r.svgRelPath.length > 0) {
            artifactLinks.push(`[SVG](${r.svgRelPath})`);
        }
        if (r.onnxRelPath !== undefined && r.onnxRelPath.length > 0) {
            artifactLinks.push(`[.onnx](${r.onnxRelPath})`);
        }
        const artifactCell = artifactLinks.join(" · ") || "—";

        lines.push(
            `| **${r.variant.label}** | ${opsCell} | ${loopsCell} | ${timeCell} | ${leaksCell} | ${ortCell} | ${ortRuntimeCell} | ${topOpsCell} | ${artifactCell} |`,
        );
    }

    // Side-by-side Before / After IR SVG gallery for highlighted variants
    const visualVariants = result.variants.filter((v) => v.svgRelPath !== undefined);
    if (result.beforeSvgRelPath !== undefined && visualVariants.length > 0) {
        lines.push(``, `### Visual Comparison (Before vs. After IR)`);
        for (const v of visualVariants) {
            lines.push(
                ``,
                `| Before (\`${baselineMetrics.totalOps}\` ops) | After: **${v.variant.label}** (\`${v.metrics.totalOps}\` ops, \`${v.metrics.loopCount}\` loops) |`,
                `| :---: | :---: |`,
                `| ![Before ${spec.id}](${result.beforeSvgRelPath}) | ![After ${v.variant.label}](${v.svgRelPath}) |`,
            );
        }
    }

    // Collapsible per-pass execution telemetry (from `applyWithReport()`)
    const mutatedVariants = result.variants.filter(
        (v) => v.passes.length > 0 && v.error === undefined,
    );
    if (mutatedVariants.length > 0) {
        lines.push(
            ``,
            `<details>`,
            `<summary>Per-Pass Pipeline Telemetry (<code>applyWithReport()</code>)</summary>`,
            ``,
        );
        for (const v of mutatedVariants) {
            const activePasses = v.passes.filter(
                (p) => p.changed || p.opCountBefore !== p.opCountAfter,
            );
            lines.push(`#### ${v.variant.label}`);
            if (activePasses.length === 0) {
                lines.push(
                    `*No passes mutated the graph (${v.passes.length} passes ran in ${v.compileDurationMs.toFixed(1)} ms).*`,
                    ``,
                );
                continue;
            }
            lines.push(
                `| Pass | Ops Before → After | Patches | Time |`,
                `| :--- | :---: | :---: | :---: |`,
            );
            for (const p of activePasses) {
                lines.push(
                    `| \`${p.name}\` | ${p.opCountBefore} → **${p.opCountAfter}** | ${p.patchesAdded} | ${p.durationMs.toFixed(1)} ms |`,
                );
            }
            lines.push(``);
        }
        lines.push(`</details>`);
    }

    lines.push(``);
    return lines;
}
