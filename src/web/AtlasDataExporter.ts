import fs from "fs";
import { createRequire } from "module";
import path from "path";
import { fileURLToPath } from "url";
import type {
    ApproximationRootEntry,
    DynamicHierarchyReport,
    FusedLoweringMetrics,
    LibraryAnalysisReport,
    OpCoverageStatus,
    ScalarReadinessStatus,
} from "../types.js";
import type { ExperimentResult } from "../showcase/ExperimentRunner.js";
import type { OrtVerificationResult } from "../showcase/OrtVerifier.js";
import type {
    AnalysisContext,
    LineageWebData,
    OperatorProbeRuntimeSummary,
    WalkthroughWebEntry,
    ZooWebBundle,
} from "../analyses/types.js";

export interface ProfileWebKpis {
    readonly totalOps: number;
    readonly totalRecipes: number;
    readonly nativeCount: number;
    readonly exactCount: number;
    readonly approxCount: number;
    readonly blockedCount: number;
    readonly gapCount: number;
    readonly decomposableCount: number;
    readonly fullScalarCount: number;
    readonly dynamicShapeCount: number;
    readonly cyclesCount: number;
    readonly maxLevel: number;
    readonly progressiveRatio: number;
    readonly auditTotal: number;
    readonly auditPassed: number;
    readonly auditUndeclared: number;
}

export interface OperatorWebEntry {
    readonly opType: string;
    readonly category?: string;
    readonly status: OpCoverageStatus;
    readonly isNativePrimitive: boolean;
    readonly level: number;
    readonly maxLoweringDepth: number;
    readonly bestShapeSupport?: string;
    readonly scalarReadiness?: ScalarReadinessStatus;
    readonly bestScalarComputeRatio?: number;
    readonly blockingLeafGaps: readonly string[];
    readonly directRecipes: readonly {
        readonly name: string;
        readonly phase: string;
        readonly precision: string;
        readonly priority: number;
        readonly shapeSupport: string;
    }[];
    readonly hasTreeSvg: boolean;
    /** Approximation root primitives that cause this operator to be approximate (for What-If SFU Explorer). */
    readonly approxRoots: readonly string[];
    /** Isolated before/after Netron `.onnx` models and ONNX IR SVGs for this operator, if exported. */
    readonly models?: {
        readonly before?: string;
        readonly scalarCgra?: string;
        readonly vectorDsp?: string;
        readonly beforeSvg?: string;
        readonly scalarCgraSvg?: string;
        readonly vectorDspSvg?: string;
    };
    /** Isolated single-operator micro-probe compilation & ORT runtime (`graphOptimizationLevel: "disabled"`). */
    readonly probe?: {
        readonly inputShapes: readonly string[];
        readonly beforeOps: number;
        readonly totalOps: number;
        readonly loopCount: number;
        readonly maxLoopDepth: number;
        readonly compileDurationMs: number;
        readonly ort?: OrtVerificationResult;
    };
}

export interface ProfileWebBundle {
    readonly name: string;
    readonly description: string;
    readonly nativePrimitives: readonly string[];
    readonly nativeTensorOps: readonly string[];
    readonly kpis: ProfileWebKpis;
    readonly hierarchy: DynamicHierarchyReport;
    readonly approximationHotspots: readonly ApproximationRootEntry[];
    readonly operators: readonly OperatorWebEntry[];
    readonly fusedBenchmarks: readonly FusedLoweringMetrics[];
    readonly scenarioBenchmarks: readonly FusedLoweringMetrics[];
    readonly maps: {
        readonly fullAtlasSvg: string;
        readonly canonOnlySvg?: string;
        readonly hierarchySvg: string;
    };
}

export interface WebExperimentEntry {
    readonly id: string;
    readonly title: string;
    readonly summary: string;
    readonly workloadId?: string;
    readonly workloadName?: string;
    readonly workloadRole?: "reference" | "spotlight";
    readonly baselineMetrics: ExperimentResult["baselineMetrics"];
    readonly beforeSvgPath?: string;
    readonly beforeOnnxPath?: string;
    readonly variants: readonly {
        readonly id: string;
        readonly label: string;
        readonly metrics: ExperimentResult["variants"][number]["metrics"];
        readonly loopSummary?: ExperimentResult["variants"][number]["loopSummary"];
        readonly compileDurationMs: number;
        readonly passes: ExperimentResult["variants"][number]["passes"];
        readonly historySteps: number;
        readonly nonNativeLeaks: readonly string[];
        readonly svgPath?: string;
        readonly onnxPath?: string;
        readonly ort?: ExperimentResult["variants"][number]["ort"];
        readonly error?: string;
    }[];
}

export interface AtlasWebBundle {
    readonly schemaVersion: 1;
    readonly generatedAt: string;
    readonly profiles: Record<string, ProfileWebBundle>;
    readonly showcases: {
        readonly targets?: readonly WebExperimentEntry[];
        readonly optimizations?: readonly WebExperimentEntry[];
        readonly schedules?: readonly WebExperimentEntry[];
        readonly model?: readonly WebExperimentEntry[];
    };
    readonly lineage?: LineageWebData;
    readonly walkthroughs?: readonly WalkthroughWebEntry[];
    readonly zoo?: ZooWebBundle;
}

function normalizeFromShowcasesDir(relPath: string | undefined): string | undefined {
    if (relPath === undefined || relPath.length === 0) return undefined;
    if (relPath.startsWith("../")) return relPath.slice(3);
    if (relPath.startsWith("showcases/")) return relPath;
    return `showcases/${relPath}`;
}

function serializeExperiment(res: ExperimentResult): WebExperimentEntry {
    const beforeSvgPath = normalizeFromShowcasesDir(res.beforeSvgRelPath);
    const beforeOnnxPath = normalizeFromShowcasesDir(res.beforeOnnxRelPath);
    return {
        id: res.spec.id,
        title: res.spec.title,
        summary: res.spec.summary,
        ...(res.spec.workloadId !== undefined ? { workloadId: res.spec.workloadId } : {}),
        ...(res.spec.workloadName !== undefined ? { workloadName: res.spec.workloadName } : {}),
        ...(res.spec.workloadRole !== undefined ? { workloadRole: res.spec.workloadRole } : {}),
        baselineMetrics: res.baselineMetrics,
        ...(beforeSvgPath !== undefined ? { beforeSvgPath } : {}),
        ...(beforeOnnxPath !== undefined ? { beforeOnnxPath } : {}),
        variants: res.variants.map((v) => {
            const svgPath = normalizeFromShowcasesDir(v.svgRelPath);
            const onnxPath = normalizeFromShowcasesDir(v.onnxRelPath);
            return {
                id: v.variant.id,
                label: v.variant.label,
                metrics: v.metrics,
                ...(v.loopSummary !== undefined ? { loopSummary: v.loopSummary } : {}),
                compileDurationMs: v.compileDurationMs,
                passes: v.passes,
                historySteps: v.historySteps,
                nonNativeLeaks: v.nonNativeLeaks,
                ...(svgPath !== undefined ? { svgPath } : {}),
                ...(onnxPath !== undefined ? { onnxPath } : {}),
                ...(v.ort !== undefined ? { ort: v.ort } : {}),
                ...(v.error !== undefined ? { error: v.error } : {}),
            };
        }),
    };
}

function serializeProfile(
    report: LibraryAnalysisReport,
    outDir: string,
    existing?: ProfileWebBundle,
    operatorProbes?: Readonly<Record<string, OperatorProbeRuntimeSummary>>,
): ProfileWebBundle {
    const ops = Array.from(report.operators.values());
    const decomposable = ops.filter((o) => o.atlasDetail !== undefined);
    const fullScalarCount = decomposable.filter(
        (o) =>
            o.atlasDetail!.scalarReadiness === "full-scalar-exact" ||
            o.atlasDetail!.scalarReadiness === "full-scalar-approx",
    ).length;
    const audited = report.recipes.filter((r) => r.dynamicAudit !== undefined);
    const auditPassed = audited.filter((r) => r.dynamicAudit!.succeeded).length;
    const auditUndeclared = audited.filter((r) => r.dynamicAudit!.undeclaredOps.length > 0).length;

    const isCgra = report.profile.name === "scalar-cgra";

    // Build exact per-operator approximation root map by walking recipe dependencies
    const approxRootSet = new Set((report.approximationHotspots ?? []).map((h) => h.rootOp));
    const recipeByName = new Map(report.recipes.map((r) => [r.name, r]));
    const computeApproxRoots = (opType: string): string[] => {
        const entry = report.operators.get(opType);
        if (!entry || entry.status !== "fully-lowerable-approx") return [];
        const bestSet =
            entry.atlasDetail?.terminalSets.find(
                (ts) => ts.id === entry.atlasDetail?.bestTerminalSetId,
            ) ?? entry.atlasDetail?.terminalSets[0];
        const roots = new Set<string>();
        if (approxRootSet.has(opType)) roots.add(opType);
        if (bestSet) {
            for (const rName of bestSet.recipeChain) {
                const rec = recipeByName.get(rName);
                if (rec && rec.precision === "approximation") {
                    for (const tOp of rec.targetOps) {
                        if (approxRootSet.has(tOp)) roots.add(tOp);
                    }
                }
            }
        }
        // Fallback: check transitive hotspots sole-blocker/sample membership
        if (roots.size === 0) {
            for (const h of report.approximationHotspots ?? []) {
                if (h.soleBlockerOps.includes(opType) || h.rootOp === opType) {
                    roots.add(h.rootOp);
                }
            }
        }
        return Array.from(roots).sort((a, b) => a.localeCompare(b));
    };

    const existingOpByType = new Map((existing?.operators ?? []).map((o) => [o.opType, o]));
    const operators: OperatorWebEntry[] = ops
        .filter(
            (o) =>
                o.directRecipes.length > 0 || o.producedByRecipes.length > 0 || o.isNativePrimitive,
        )
        .sort((a, b) => a.opType.localeCompare(b.opType))
        .map((o) => {
            const beforeRel = `models/operators/${o.opType}/before.onnx`;
            const cgraRel = `models/operators/${o.opType}/after_scalar_cgra.onnx`;
            const dspRel = `models/operators/${o.opType}/after_vector_dsp.onnx`;
            const beforeSvgRel = `models/operators/${o.opType}/before.svg`;
            const cgraSvgRel = `models/operators/${o.opType}/after_scalar_cgra.svg`;
            const dspSvgRel = `models/operators/${o.opType}/after_vector_dsp.svg`;
            const hasBefore = fs.existsSync(path.join(outDir, beforeRel));
            const hasCgra = fs.existsSync(path.join(outDir, cgraRel));
            const hasDsp = fs.existsSync(path.join(outDir, dspRel));
            const hasBeforeSvg = fs.existsSync(path.join(outDir, beforeSvgRel));
            const hasCgraSvg = fs.existsSync(path.join(outDir, cgraSvgRel));
            const hasDspSvg = fs.existsSync(path.join(outDir, dspSvgRel));
            const models =
                hasBefore || hasCgra || hasDsp || hasBeforeSvg || hasCgraSvg || hasDspSvg
                    ? {
                          ...(hasBefore ? { before: beforeRel } : {}),
                          ...(hasCgra ? { scalarCgra: cgraRel } : {}),
                          ...(hasDsp ? { vectorDsp: dspRel } : {}),
                          ...(hasBeforeSvg ? { beforeSvg: beforeSvgRel } : {}),
                          ...(hasCgraSvg ? { scalarCgraSvg: cgraSvgRel } : {}),
                          ...(hasDspSvg ? { vectorDspSvg: dspSvgRel } : {}),
                      }
                    : undefined;

            const rawProbe = operatorProbes?.[o.opType];
            const profileProbe = isCgra ? rawProbe?.scalarCgra : rawProbe?.vectorDsp;
            const probe =
                rawProbe !== undefined && profileProbe !== undefined
                    ? {
                          inputShapes: rawProbe.inputShapes,
                          beforeOps: rawProbe.beforeOps,
                          totalOps: profileProbe.totalOps,
                          loopCount: profileProbe.loopCount,
                          maxLoopDepth: profileProbe.maxLoopDepth,
                          compileDurationMs: profileProbe.compileDurationMs,
                          ...(profileProbe.ort !== undefined ? { ort: profileProbe.ort } : {}),
                      }
                    : existingOpByType.get(o.opType)?.probe;

            return {
                opType: o.opType,
                ...(o.category !== undefined ? { category: o.category } : {}),
                status: o.status,
                isNativePrimitive: o.isNativePrimitive,
                level: o.hierarchyMetrics?.level ?? -1,
                maxLoweringDepth: o.maxLoweringDepth,
                ...(o.bestShapeSupport !== undefined
                    ? { bestShapeSupport: o.bestShapeSupport }
                    : {}),
                ...(o.atlasDetail !== undefined
                    ? {
                          scalarReadiness: o.atlasDetail.scalarReadiness,
                          bestScalarComputeRatio: o.atlasDetail.bestScalarComputeRatio,
                      }
                    : {}),
                blockingLeafGaps: o.blockingLeafGaps,
                directRecipes: o.directRecipes.map((r) => ({
                    name: r.name,
                    phase: r.phase,
                    precision: r.precision,
                    priority: r.priority,
                    shapeSupport: r.shapeSupport,
                })),
                hasTreeSvg: fs.existsSync(path.join(outDir, "trees", `${o.opType}.svg`)),
                approxRoots: computeApproxRoots(o.opType),
                ...(models !== undefined ? { models } : {}),
                ...(probe !== undefined ? { probe } : {}),
            };
        });

    return {
        name: report.profile.name,
        description: report.profile.description,
        nativePrimitives: Array.from(report.profile.nativePrimitives).sort((a, b) =>
            a.localeCompare(b),
        ),
        nativeTensorOps: Array.from(report.profile.nativeTensorOps ?? []).sort((a, b) =>
            a.localeCompare(b),
        ),
        kpis: {
            totalOps: ops.length,
            totalRecipes: report.recipes.length,
            nativeCount: ops.filter((o) => o.status === "native-primitive").length,
            exactCount: ops.filter((o) => o.status === "fully-lowerable-exact").length,
            approxCount: ops.filter((o) => o.status === "fully-lowerable-approx").length,
            blockedCount: ops.filter((o) => o.status === "partial-or-blocked").length,
            gapCount: ops.filter((o) => o.status === "unhandled-gap").length,
            decomposableCount: decomposable.length,
            fullScalarCount,
            dynamicShapeCount: decomposable.filter((o) => o.bestShapeSupport === "dynamic").length,
            cyclesCount: report.cycles.length,
            maxLevel: report.hierarchy.maxLevel,
            progressiveRatio: report.hierarchy.progressiveRatio,
            auditTotal: audited.length,
            auditPassed,
            auditUndeclared,
        },
        hierarchy: report.hierarchy,
        approximationHotspots: report.approximationHotspots ?? [],
        operators,
        fusedBenchmarks: report.fusedBenchmarks ?? existing?.fusedBenchmarks ?? [],
        scenarioBenchmarks: report.scenarioBenchmarks ?? existing?.scenarioBenchmarks ?? [],
        maps: isCgra
            ? {
                  fullAtlasSvg: "01_cgra_full_atlas.svg",
                  canonOnlySvg: "02_canonicalization_only.svg",
                  hierarchySvg: "04_cgra_abstraction_hierarchy.svg",
              }
            : {
                  fullAtlasSvg: "03_vector_dsp_atlas.svg",
                  hierarchySvg: "05_vector_dsp_abstraction_hierarchy.svg",
              },
    };
}

function resolveWebAssetsDir(): string | undefined {
    const thisDir = path.dirname(fileURLToPath(import.meta.url));
    const candidates = [
        path.resolve(thisDir, "../../web"),
        path.resolve(thisDir, "../../../web"),
        path.resolve(process.cwd(), "web"),
    ];
    return candidates.find((d) => fs.existsSync(path.join(d, "index.html")));
}

/**
 * Exports structured `<outDir>/data/atlas.json` (merging cleanly with prior runs so
 * modular `--only` executions never wipe unrelated sections) and copies the static
 * zero-server Atlas Web Observatory (`index.html`, `styles.css`, `app.js`) into `<outDir>/`.
 */
export function exportAtlasWebBundle(ctx: AnalysisContext): void {
    const dataDir = path.join(ctx.outDir, "data");
    const jsonPath = path.join(dataDir, "atlas.json");
    fs.mkdirSync(dataDir, { recursive: true });

    let existing: Partial<AtlasWebBundle> = {};
    if (fs.existsSync(jsonPath)) {
        try {
            existing = JSON.parse(fs.readFileSync(jsonPath, "utf8")) as Partial<AtlasWebBundle>;
        } catch {
            existing = {};
        }
    }

    const profiles: Record<string, ProfileWebBundle> = { ...(existing.profiles ?? {}) };
    if (ctx.cgraReport) {
        profiles["scalar-cgra"] = serializeProfile(
            ctx.cgraReport,
            ctx.outDir,
            profiles["scalar-cgra"],
            ctx.operatorProbes,
        );
    }
    if (ctx.dspReport) {
        profiles["vector-dsp"] = serializeProfile(
            ctx.dspReport,
            ctx.outDir,
            profiles["vector-dsp"],
            ctx.operatorProbes,
        );
    }

    const showcases: AtlasWebBundle["showcases"] = {
        ...(existing.showcases ?? {}),
        ...(ctx.showcaseExperiments.targets !== undefined
            ? { targets: ctx.showcaseExperiments.targets.map(serializeExperiment) }
            : {}),
        ...(ctx.showcaseExperiments.optimizations !== undefined
            ? { optimizations: ctx.showcaseExperiments.optimizations.map(serializeExperiment) }
            : {}),
        ...(ctx.showcaseExperiments.schedules !== undefined
            ? { schedules: ctx.showcaseExperiments.schedules.map(serializeExperiment) }
            : {}),
        ...(ctx.showcaseExperiments.model !== undefined
            ? { model: ctx.showcaseExperiments.model.map(serializeExperiment) }
            : {}),
    };

    const lineage = ctx.lineageData ?? existing.lineage;
    const walkthroughs = ctx.walkthroughs ?? existing.walkthroughs;
    const zoo = ctx.zooData ?? existing.zoo;

    const bundle: AtlasWebBundle = {
        schemaVersion: 1,
        generatedAt: new Date().toISOString(),
        profiles,
        showcases,
        ...(lineage !== undefined ? { lineage } : {}),
        ...(walkthroughs !== undefined ? { walkthroughs } : {}),
        ...(zoo !== undefined ? { zoo } : {}),
    };

    fs.writeFileSync(jsonPath, JSON.stringify(bundle, null, 2), "utf8");

    // Copy static web UI files into <outDir>/ so the folder works directly on GitHub Pages
    const webDir = resolveWebAssetsDir();
    if (webDir !== undefined && webDir.length > 0) {
        for (const asset of ["index.html", "styles.css", "app.js"]) {
            const src = path.join(webDir, asset);
            if (fs.existsSync(src)) {
                fs.copyFileSync(src, path.join(ctx.outDir, asset));
            }
        }
    }

    // Copy DOMPurify ES module locally so the zero-server UI has no external CDN dependency
    const req = createRequire(import.meta.url);
    const domPurifyDist = path.dirname(req.resolve("dompurify"));
    fs.copyFileSync(
        path.join(domPurifyDist, "purify.es.mjs"),
        path.join(ctx.outDir, "purify.es.js"),
    );
}
