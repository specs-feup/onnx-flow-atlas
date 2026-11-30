import fs from "fs";
import path from "path";
import yargs from "yargs";
import { hideBin } from "yargs/helpers";
import {
    ALL_STANDARD_MODULES,
    SHOWCASE_MODULES,
    type AnalysisContext,
    type AnalysisModule,
    type AnalysisModuleId,
    type ZooModelTier,
} from "./analyses/types.js";
import {
    CoverageAnalysis,
    BenchmarksAnalysis,
    TreesAnalysis,
} from "./analyses/CoverageAndBenchmarksAnalysis.js";
import { TargetsAnalysis } from "./analyses/TargetsAnalysis.js";
import { OptimizationsAnalysis } from "./analyses/OptimizationsAnalysis.js";
import { SchedulesAnalysis } from "./analyses/SchedulesAnalysis.js";
import { LineageAnalysis } from "./analyses/LineageAnalysis.js";
import { ModelAnalysis } from "./analyses/ModelAnalysis.js";
import { ZooAnalysis } from "./analyses/ZooAnalysis.js";
import { exportAtlasWebBundle } from "./web/AtlasDataExporter.js";
import { resolveAllowedPath } from "./utils/safePath.js";

const MODULE_REGISTRY: Record<AnalysisModuleId, AnalysisModule> = {
    coverage: CoverageAnalysis,
    targets: TargetsAnalysis,
    optimizations: OptimizationsAnalysis,
    schedules: SchedulesAnalysis,
    lineage: LineageAnalysis,
    benchmarks: BenchmarksAnalysis,
    trees: TreesAnalysis,
    zoo: ZooAnalysis,
    model: ModelAnalysis,
};

export interface SnapshotRunOptions {
    readonly outDir?: string;
    readonly only?: readonly AnalysisModuleId[];
    readonly skip?: readonly AnalysisModuleId[];
    readonly fast?: boolean;
    readonly emitOnnx?: boolean;
    readonly emitOpModels?: boolean;
    readonly verifyOrt?: boolean;
    readonly renderSvgs?: boolean;
    readonly opsFilter?: readonly string[];
    readonly customModelPath?: string;
    readonly zooTier?: ZooModelTier | "all";
    readonly zooModels?: readonly string[];
    readonly zooCacheDir?: string;
    readonly zooManifestPath?: string;
    readonly zooOffline?: boolean;
}

function resolveSelectedModules(options: SnapshotRunOptions): AnalysisModuleId[] {
    let selected: AnalysisModuleId[] =
        options.only && options.only.length > 0 ? [...options.only] : [...ALL_STANDARD_MODULES];

    if (options.skip && options.skip.length > 0) {
        const skipSet = new Set(options.skip);
        selected = selected.filter((m) => !skipSet.has(m));
    }

    if (
        options.customModelPath !== undefined &&
        options.customModelPath.length > 0 &&
        !selected.includes("model")
    ) {
        selected.push("model");
    }

    // Deduplicate while preserving registry execution order
    const order: AnalysisModuleId[] = [
        "coverage",
        "targets",
        "optimizations",
        "schedules",
        "lineage",
        "zoo",
        "model",
        "benchmarks",
        "trees",
    ];
    const selectedSet = new Set(selected);
    return order.filter((id) => selectedSet.has(id));
}

function discoverExistingShowcases(
    outDir: string,
): Array<{ title: string; relPath: string; summary: string }> {
    const known = [
        {
            file: "01_target_profiles.md",
            title: "Target Profiles & Recipe Policies",
            summary:
                "`scalar-cgra` vs `vector-dsp` vs dtype-aware `int8-npu` vs `exactOnly` across Softmax, Mixed-Precision MLP, CNN, and LLM blocks (SVGs, Netron `.onnx`, ORT checks).",
        },
        {
            file: "02_optimizations.md",
            title: "Optimization Pass Ablation & Fixed-Point Groups",
            summary:
                "Step-by-step ablation of DCE, Constant Folding, Algebraic Simplification, CSE, Shape Optimization, `FixedPointPassGroup`, and Conv+BN folding (SVGs & ORT verification).",
        },
        {
            file: "03_schedules_and_codegen.md",
            title: "Schedules, Loop Fusion & Codegen Modes",
            summary:
                "Compares `flat-loops` vs `sfu-loops`, Pointer vs Radix indexing, `useScanOutputs`, `tileSize`, `fuseMultiOutput`, `Schedule.stopAt`, and `Schedule.cacheRead`.",
        },
        {
            file: "04_lineage_and_partitioning.md",
            title: "Per-Node History, Selective Undo & Graph Partitioning",
            summary:
                "Per-node history graphs, `canUndoNode`/`undoNode` selective rollback, reversible `ConvBnFoldingPass`, and `GraphPartitioner` head/tail SVGs + `.onnx` exports.",
        },
        {
            file: "05_model_zoo.md",
            title: "Real-World ONNX Model Zoo Benchmarks",
            summary:
                "Manifest-driven real-world ONNX models across vision, audio, and NLP — measuring compilation coverage, residual gaps, dual-mode ORT runtime, and LaTeX/CSV exports.",
        },
    ];

    const out: Array<{ title: string; relPath: string; summary: string }> = [];
    const showcasesDir = path.join(outDir, "showcases");
    if (!fs.existsSync(showcasesDir)) return out;

    for (const k of known) {
        if (fs.existsSync(path.join(showcasesDir, k.file))) {
            out.push({ title: k.title, relPath: `showcases/${k.file}`, summary: k.summary });
        }
    }
    for (const entry of fs.readdirSync(showcasesDir).sort((a, b) => a.localeCompare(b))) {
        if (entry.startsWith("model_") && entry.endsWith(".md")) {
            out.push({
                title: `Custom Model Diagnostic (\`${entry.replace(/^model_/, "").replace(/\.md$/, "")}\`)`,
                relPath: `showcases/${entry}`,
                summary:
                    "End-to-end before/after diagnostic of a user-supplied ONNX model across optimizations and target profiles.",
            });
        }
    }
    return out;
}

function writeLandingPageReadme(ctx: AnalysisContext): void {
    const outDir = ctx.outDir;
    const cgraReport = ctx.cgraReport;
    const dspReport = ctx.dspReport;

    const lines: string[] = [
        `# ONNX-Flow Atlas — Compiler Showcase, Diagnostics & Coverage Map`,
        ``,
        `*Auto-generated by \`onnx-flow-atlas\` directly from \`@specs-feup/onnx-flow\`'s public API.*`,
        ``,
        `> **What is this?** A live, verifiable visual tour of **ONNX-Flow** — an ONNX-to-ONNX multi-level compiler that folds weights, simplifies graphs, canonicalizes high-level neural network operators, and lowers tensors into explicit target-aware \`Loop\` nests with per-node history and ONNX Runtime numerical verification.`,
        ``,
    ];

    // Section 1: Live KPIs (if coverage ran)
    if (cgraReport) {
        const ops = Array.from(cgraReport.operators.values());
        const decomposable = ops.filter((o) => o.atlasDetail !== undefined);
        const fullScalar = decomposable.filter(
            (o) =>
                o.atlasDetail!.scalarReadiness === "full-scalar-exact" ||
                o.atlasDetail!.scalarReadiness === "full-scalar-approx",
        ).length;
        const dynamicCount = decomposable.filter((o) => o.bestShapeSupport === "dynamic").length;
        const audited = cgraReport.recipes.filter((r) => r.dynamicAudit !== undefined);
        const undeclared = audited.filter((r) => r.dynamicAudit!.undeclaredOps.length > 0).length;
        let cgraBench = cgraReport.fusedBenchmarks ?? [];
        let dspBench = dspReport?.fusedBenchmarks ?? [];
        if (cgraBench.length === 0 || dspBench.length === 0) {
            const jsonPath = path.join(outDir, "data", "atlas.json");
            if (fs.existsSync(jsonPath)) {
                try {
                    const saved = JSON.parse(fs.readFileSync(jsonPath, "utf8")) as {
                        profiles?: Record<string, { fusedBenchmarks?: typeof cgraBench }>;
                    };
                    if (cgraBench.length === 0) {
                        cgraBench = saved.profiles?.["scalar-cgra"]?.fusedBenchmarks ?? [];
                    }
                    if (dspBench.length === 0) {
                        dspBench = saved.profiles?.["vector-dsp"]?.fusedBenchmarks ?? [];
                    }
                } catch {
                    // ignore
                }
            }
        }
        const cgraLeaks = cgraBench.filter((b) => b.unloweredNonNativeOps.length > 0).length;
        const dspLeaks = dspBench.filter((b) => b.unloweredNonNativeOps.length > 0).length;

        lines.push(
            `## 1. Compiler at a Glance`,
            ``,
            `| Metric | Current Status |`,
            `| :--- | :--- |`,
            `| **Registered Decomposition & Lowering Recipes** | **${cgraReport.recipes.length}** (dynamic audit: ${audited.length}/${audited.length} PASS, ${undeclared} undeclared) |`,
            `| **Decomposable Operators Reaching 100% \`0D\` Scalar Compute** | **${fullScalar} / ${decomposable.length}** (${dynamicCount}/${decomposable.length} dynamic-shape capable) |`,
            `| **Emergent Abstraction Hierarchy** | **${cgraReport.hierarchy.maxLevel + 1} levels** (\`L${cgraReport.hierarchy.maxLevel} → L0\`), **${cgraReport.cycles.length}** rewrite cycles |`,
            ...(cgraBench.length > 0
                ? [
                      `| **End-to-End \`scalar-cgra\` Lowering Benchmarks** | **${cgraBench.filter((b) => b.succeeded).length} / ${cgraBench.length}** PASS (**${cgraLeaks}** non-native leaks) |`,
                  ]
                : []),
            ...(dspBench.length > 0
                ? [
                      `| **End-to-End \`vector-dsp\` Lowering Benchmarks** | **${dspBench.filter((b) => b.succeeded).length} / ${dspBench.length}** PASS (**${dspLeaks}** non-native leaks) |`,
                  ]
                : []),
            ``,
        );
    }

    // Section 2: Interactive Feature Showcases (Before/After SVGs, Netron .onnx, ORT Verification)
    const showcases = discoverExistingShowcases(outDir);
    if (showcases.length > 0) {
        lines.push(
            `## 2. Feature Showcases (Visual Before/After IR, Netron \`.onnx\` & ORT Equivalence)`,
            ``,
            `Each showcase below isolates a core capability of \`@specs-feup/onnx-flow\` on recognizable workloads with side-by-side Graphviz SVGs, downloadable Netron \`.onnx\` models, collapsible per-pass \`applyWithReport()\` telemetry, and live ONNX Runtime numerical verification.`,
            ``,
            `| Showcase | What It Demonstrates |`,
            `| :--- | :--- |`,
        );
        for (const sc of showcases) {
            lines.push(`| [**${sc.title}**](./${sc.relPath}) | ${sc.summary} |`);
        }
        lines.push(``);
    }

    // Section 3: Global Hardware Coverage & Emergent Hierarchy Reports
    const hasCgraReport = fs.existsSync(path.join(outDir, "01_cgra_full_report.md"));
    const hasDspReport = fs.existsSync(path.join(outDir, "03_vector_dsp_report.md"));
    if (hasCgraReport || hasDspReport) {
        lines.push(
            `## 3. Hardware Coverage Reports & Architecture Maps`,
            ``,
            ...(hasCgraReport
                ? [
                      `- [**Scalar-CGRA Full Analysis & Benchmark Report**](./01_cgra_full_report.md) ([Full SVG Map](./01_cgra_full_atlas.svg) · [DOT](./01_cgra_full_atlas.dot))`,
                      `- [**Algebraic Canonicalization Map (No Loops)**](./02_canonicalization_only.svg) ([DOT](./02_canonicalization_only.dot))`,
                  ]
                : []),
            ...(hasDspReport
                ? [
                      `- [**Vector-DSP Comparison Report**](./03_vector_dsp_report.md) ([Full SVG Map](./03_vector_dsp_atlas.svg) · [DOT](./03_vector_dsp_atlas.dot))`,
                  ]
                : []),
            ...(hasCgraReport
                ? [
                      `- [**Scalar-CGRA Emergent Abstraction Hierarchy**](./04_cgra_abstraction_hierarchy.svg) ([DOT](./04_cgra_abstraction_hierarchy.dot))`,
                  ]
                : []),
            ...(hasDspReport
                ? [
                      `- [**Vector-DSP Emergent Abstraction Hierarchy**](./05_vector_dsp_abstraction_hierarchy.svg) ([DOT](./05_vector_dsp_abstraction_hierarchy.dot))`,
                  ]
                : []),
            ``,
        );
    }

    // Section 4: Per-Operator Lowering Atlas (139 ops)
    if (cgraReport) {
        const decomposableOps = Array.from(cgraReport.operators.values())
            .filter((o) => o.atlasDetail !== undefined)
            .map((o) => o.opType)
            .sort((a, b) => a.localeCompare(b));

        lines.push(
            `## 4. Per-Operator Lowering Atlas (${decomposableOps.length} Decomposable Operators)`,
            ``,
            `| Operator | Level | Status (\`scalar-cgra\`) | Scalar (\`0D\`) Readiness | Shape Support | Best \`0D\` Ratio | Max Depth | Blocking Gaps | Breakdown & Tree |`,
            `| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :--- | :---: |`,
        );

        for (const op of decomposableOps) {
            const info = cgraReport.operators.get(op)!;
            const detail = info.atlasDetail!;
            const ratioPct = `${(detail.bestScalarComputeRatio * 100).toFixed(0)}%`;
            const shapeCol = info.bestShapeSupport ?? "—";
            const gaps = info.blockingLeafGaps.map((g) => `\`${g}\``).join(", ") || "None";
            const lvl = info.hierarchyMetrics?.level;
            const lvlCell = lvl !== undefined && lvl >= 0 ? `**L${lvl}**` : "Gap";

            lines.push(
                `| \`${op}\` | ${lvlCell} | **${info.status}** | ${detail.scalarReadiness} | ${shapeCol} | **${ratioPct}** | ${info.maxLoweringDepth} | ${gaps} | [Text](./trees/${op}.md) · [SVG](./trees/${op}.svg) · [DOT](./trees/${op}.dot) |`,
            );
        }
        lines.push(``);
    }

    lines.push(
        `---`,
        `*Modular CLI usage:*`,
        "```bash",
        `# Fast feature showcase tour (~10s): targets, optimizations, schedules, lineage`,
        `npm run showcase`,
        ``,
        `# Fast full snapshot (~45s, skips heavy unfused baselines)`,
        `npm run snapshot:fast`,
        ``,
        `# Run specific modules or inspect your own ONNX model`,
        `npm run atlas -- --only targets,optimizations --model path/to/model.onnx`,
        "```",
        ``,
    );

    fs.writeFileSync(path.join(outDir, "README.md"), lines.join("\n"), "utf8");
}

/**
 * Modular Atlas snapshot orchestrator. Runs only the selected `AnalysisModule`s
 * and updates `<outDir>/README.md` without losing any existing analysis outputs.
 */
export async function generateFullSnapshot(
    outDirOrOpts: string | SnapshotRunOptions = "atlas",
): Promise<void> {
    const opts: SnapshotRunOptions =
        typeof outDirOrOpts === "string" ? { outDir: outDirOrOpts } : outDirOrOpts;
    const outDir = resolveAllowedPath(opts.outDir ?? "atlas");
    fs.mkdirSync(outDir, { recursive: true });

    const selected = resolveSelectedModules(opts);
    console.log(`[Atlas] Running modules: ${selected.join(", ")} -> ./${outDir}/`);

    const emitOnnx = opts.emitOnnx ?? true;
    const ctx: AnalysisContext = {
        outDir,
        fast: opts.fast ?? false,
        emitOnnx,
        emitOpModels: opts.emitOpModels ?? emitOnnx,
        verifyOrt: opts.verifyOrt ?? true,
        renderSvgs: opts.renderSvgs ?? true,
        ...(opts.opsFilter !== undefined ? { opsFilter: opts.opsFilter } : {}),
        ...(opts.customModelPath !== undefined ? { customModelPath: opts.customModelPath } : {}),
        ...(opts.zooTier !== undefined ? { zooTier: opts.zooTier } : {}),
        ...(opts.zooModels !== undefined ? { zooModels: opts.zooModels } : {}),
        ...(opts.zooCacheDir !== undefined ? { zooCacheDir: opts.zooCacheDir } : {}),
        ...(opts.zooManifestPath !== undefined ? { zooManifestPath: opts.zooManifestPath } : {}),
        ...(opts.zooOffline !== undefined ? { zooOffline: opts.zooOffline } : {}),
        showcaseLinks: [],
        showcaseExperiments: {},
    };

    const tStart = performance.now();
    for (const moduleId of selected) {
        const mod = MODULE_REGISTRY[moduleId];
        const t0 = performance.now();
        console.log(`[Atlas] ▶ ${mod.id}: ${mod.title}`);
        await mod.run(ctx);
        console.log(`[Atlas] ✓ ${mod.id} (${((performance.now() - t0) / 1000).toFixed(1)}s)`);
    }

    // Export structured `data/atlas.json` and static zero-server Web Observatory files
    exportAtlasWebBundle(ctx);

    // Only rewrite README when coverage ran or README doesn't exist yet (so running a single
    // showcase module doesn't erase the 139-op table from an earlier full run unless coverage ran)
    if (ctx.cgraReport !== undefined || !fs.existsSync(path.join(outDir, "README.md"))) {
        writeLandingPageReadme(ctx);
    }

    console.log(
        `[Atlas] Complete in ${((performance.now() - tStart) / 1000).toFixed(1)}s! Artifacts written to ./${outDir}/ (Markdown: ./${outDir}/README.md | Web: npm run web)`,
    );
}

async function runFromCli(): Promise<void> {
    const argv = await yargs(hideBin(process.argv))
        .usage("Usage: node out/src/snapshot.js [outDir] [options]")
        .option("out", {
            alias: "o",
            describe: "Output directory for generated Atlas artifacts",
            type: "string",
        })
        .option("only", {
            describe: `Comma-separated modules to run (${ALL_STANDARD_MODULES.join(",")},model) or 'showcase'`,
            type: "string",
        })
        .option("skip", {
            describe: "Comma-separated modules to skip",
            type: "string",
        })
        .option("fast", {
            describe: "Skip slow unfused baselines on heavy RNN/Log ops inside benchmarks",
            type: "boolean",
            default: false,
        })
        .option("ops", {
            describe: "Comma-separated operator subset for benchmarks/trees (e.g., Softmax,GRU)",
            type: "string",
        })
        .option("model", {
            describe: "Path to a custom .onnx (or .json) model to diagnose",
            type: "string",
        })
        .option("zooTier", {
            describe:
                "Model Zoo tier to evaluate when running the `zoo` module (smoke|standard|all)",
            choices: ["smoke", "standard", "heavy", "all"] as const,
            default: "smoke" as const,
        })
        .option("zooModels", {
            describe:
                "Comma-separated manifest model IDs for the `zoo` module (e.g., mnist-12,bert-tiny)",
            type: "string",
        })
        .option("zooCache", {
            describe: "Directory for cached Model Zoo .onnx files (default: .cache/zoo)",
            type: "string",
        })
        .option("zooOffline", {
            describe: "Refuse network downloads and use cached Model Zoo files only",
            type: "boolean",
            default: false,
        })
        .option("emitOnnx", {
            describe: "Export before/after Netron-ready .onnx models for showcases",
            type: "boolean",
            default: true,
        })
        .option("emitOpModels", {
            describe:
                "Export isolated before/after .onnx models for all 139 operators in the trees module",
            type: "boolean",
            default: true,
        })
        .option("verifyOrt", {
            describe: "Verify numerical equivalence via ONNX Runtime (WASM) on showcases",
            type: "boolean",
            default: true,
        })
        .option("svgs", {
            describe: "Render Graphviz SVGs for before/after IR and coverage maps",
            type: "boolean",
            default: true,
        })
        .help("help")
        .alias("help", "h")
        .parseAsync();

    const parseModules = (raw?: string): AnalysisModuleId[] | undefined => {
        if (raw === undefined || raw.length === 0) return undefined;
        const expanded: AnalysisModuleId[] = [];
        for (const token of raw
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean)) {
            if (token === "showcase") {
                expanded.push(...SHOWCASE_MODULES);
            } else if (token in MODULE_REGISTRY) {
                expanded.push(token as AnalysisModuleId);
            } else {
                throw new Error(
                    `Unknown Atlas module "${token}". Available: ${Object.keys(MODULE_REGISTRY).join(", ")}, showcase`,
                );
            }
        }
        return expanded;
    };

    const positionalOut = typeof argv._[0] === "string" ? argv._[0] : undefined;
    const only = parseModules(argv.only);
    const skip = parseModules(argv.skip);
    const opsFilter =
        argv.ops !== undefined && argv.ops.length > 0
            ? argv.ops
                  .split(",")
                  .map((s) => s.trim())
                  .filter(Boolean)
            : undefined;

    const zooModels =
        argv.zooModels !== undefined && argv.zooModels.length > 0
            ? argv.zooModels
                  .split(",")
                  .map((s) => s.trim())
                  .filter(Boolean)
            : undefined;

    await generateFullSnapshot({
        outDir: argv.out ?? positionalOut ?? "atlas",
        ...(only !== undefined ? { only } : {}),
        ...(skip !== undefined ? { skip } : {}),
        fast: argv.fast,
        emitOnnx: argv.emitOnnx,
        emitOpModels: argv.emitOpModels,
        verifyOrt: argv.verifyOrt,
        renderSvgs: argv.svgs,
        ...(opsFilter !== undefined ? { opsFilter } : {}),
        ...(argv.model !== undefined ? { customModelPath: argv.model } : {}),
        zooTier: argv.zooTier,
        ...(zooModels !== undefined ? { zooModels } : {}),
        ...(argv.zooCache !== undefined ? { zooCacheDir: argv.zooCache } : {}),
        zooOffline: argv.zooOffline,
    });
}

// Run when invoked directly
const entryArg = process.argv.length > 1 ? process.argv[1] : "";
const isDirectRun = entryArg.endsWith("snapshot.js") || entryArg.endsWith("snapshot.ts");

if (isDirectRun) {
    runFromCli().catch((err) => {
        console.error("[Atlas] Failed:", err);
        process.exit(1);
    });
}
