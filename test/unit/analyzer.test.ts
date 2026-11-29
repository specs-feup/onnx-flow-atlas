import { describe, it, expect, beforeAll } from "vitest";
import {
    BUILTIN_PROFILES,
    type AnalyzedRecipe,
    type LibraryAnalysisReport,
} from "../../src/types.js";
import { RecipeGraphAnalyzer } from "../../src/RecipeGraphAnalyzer.js";
import { DynamicProbeVerifier } from "../../src/DynamicProbeVerifier.js";
import { DotFormatter } from "../../src/formatters/DotFormatter.js";
import { MarkdownReporter } from "../../src/formatters/MarkdownReporter.js";

describe("RecipeGraphAnalyzer, DynamicProbeVerifier, DotFormatter & MarkdownReporter", () => {
    let recipes: AnalyzedRecipe[];
    let verifier: DynamicProbeVerifier;
    let cgraReport: LibraryAnalysisReport;
    let dspReport: LibraryAnalysisReport;

    beforeAll(() => {
        const analyzer = new RecipeGraphAnalyzer();
        recipes = analyzer.loadRecipes();
        verifier = new DynamicProbeVerifier();
        verifier.verifyAllRecipes(recipes);
        cgraReport = analyzer.analyze(BUILTIN_PROFILES["scalar-cgra"], recipes);
        dspReport = analyzer.analyze(BUILTIN_PROFILES["vector-dsp"], recipes);
    });

    it("loads and dynamically audits all registered recipes with zero undeclared ops", () => {
        expect(recipes.length).toBeGreaterThanOrEqual(160);
        const audited = recipes.filter((r) => r.dynamicAudit !== undefined);
        expect(audited.length).toBe(recipes.length);
        const failed = audited.filter((r) => !r.dynamicAudit!.succeeded);
        const undeclared = audited.filter((r) => r.dynamicAudit!.undeclaredOps.length > 0);
        expect(failed).toHaveLength(0);
        expect(undeclared).toHaveLength(0);
    });

    it("computes coverage, emergent abstraction hierarchy, and approximation hotspots for both profiles", () => {
        expect(cgraReport.cycles).toHaveLength(0);
        expect(cgraReport.hierarchy.maxLevel).toBeGreaterThanOrEqual(4);
        expect(cgraReport.hierarchy.convergenceHubs.length).toBeGreaterThan(0);
        expect(cgraReport.approximationHotspots?.length ?? 0).toBeGreaterThan(0);

        const cgraSoftmax = cgraReport.operators.get("Softmax");
        const dspSoftmax = dspReport.operators.get("Softmax");
        expect(cgraSoftmax?.status).toBe("fully-lowerable-approx");
        expect(dspSoftmax?.status).toBe("fully-lowerable-exact");
    });

    it("measures end-to-end single-op and multi-op scenario benchmarks", () => {
        const single = verifier.measureFusedBenchmarks(
            ["Softmax", "Relu", "Conv", "ReduceSum"],
            BUILTIN_PROFILES["vector-dsp"],
            { skipHeavyUnfused: true },
        );
        expect(single).toHaveLength(4);
        expect(single.every((b) => b.succeeded)).toBe(true);
        expect(single.every((b) => b.unloweredNonNativeOps.length === 0)).toBe(true);

        const scenarios = verifier.measureScenarioBenchmarks(BUILTIN_PROFILES["vector-dsp"]);
        expect(scenarios.length).toBeGreaterThan(0);
        expect(scenarios.every((s) => s.succeeded)).toBe(true);

        const enriched: LibraryAnalysisReport = {
            ...dspReport,
            fusedBenchmarks: single,
            scenarioBenchmarks: scenarios,
        };
        const md = MarkdownReporter.generateReport(enriched);
        expect(md).toContain("vector-dsp");
        expect(md).toContain("Emergent Abstraction Hierarchy");
        expect(md).toContain("Softmax");

        const detail = dspReport.operators.get("Softmax")!.atlasDetail!;
        const detailMd = MarkdownReporter.renderOperatorDetail(detail).join("\n");
        expect(detailMd).toContain("### `Softmax`");
    });

    it("renders full atlas, canonicalization-only, single-op tree, and hierarchy DOTs with legends", () => {
        const fullDot = DotFormatter.toDot(cgraReport, { includeLoopLowering: true });
        expect(fullDot).toContain("digraph OnnxFlowRecipeAtlas");
        expect(fullDot).toContain("subgraph cluster_legend");

        const canonDot = DotFormatter.toDot(cgraReport, { includeLoopLowering: false });
        expect(canonDot).toContain("digraph OnnxFlowRecipeAtlas");
        expect(canonDot.length).toBeLessThan(fullDot.length);

        const treeDot = DotFormatter.toDot(cgraReport, {
            rootOp: "Softmax",
            includeLoopLowering: true,
        });
        expect(treeDot).toContain('"op_Softmax"');

        const hierDot = DotFormatter.toDot(cgraReport, { groupByLevel: true });
        expect(hierDot).toContain("digraph OnnxFlowAbstractionHierarchy");
        expect(hierDot).toContain("subgraph cluster_legend");
        expect(hierDot).toContain("hleg_hub");
        expect(hierDot).toContain("hleg_loop");
    });
});
