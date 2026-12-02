import fs from "fs";
import path from "path";
import {
    FixedPointPassGroup,
    DeadCodeEliminationPass,
    ConstantFoldingPass,
    AlgebraicSimplificationPass,
    CommonSubexpressionEliminationPass,
    ShapeOptimizationPass,
} from "@specs-feup/onnx-flow";
import {
    runExperiment,
    renderExperimentMarkdown,
    type ExperimentSpec,
} from "../showcase/ExperimentRunner.js";
import { SHOWCASE_WORKLOADS } from "../showcase/Workloads.js";
import { makeExperimentConfig, type AnalysisContext, type AnalysisModule } from "./types.js";

export const OptimizationsAnalysis: AnalysisModule = {
    id: "optimizations",
    title: "Optimization Pass Ablation & Fixed-Point Groups",
    description:
        "Isolates high-level optimization passes (Conv+BN folding, DCE, Constant Folding, Algebraic Simplification, CSE, Shape Optimization) and FixedPointPassGroup across the Reference Models and Extra Example.",

    async run(ctx: AnalysisContext): Promise<void> {
        const showcasesDir = path.join(ctx.outDir, "showcases");
        fs.mkdirSync(showcasesDir, { recursive: true });
        const expCfg = makeExperimentConfig(ctx, showcasesDir);

        const specs: ExperimentSpec[] = [
            // --- Canonical Reference Suite (3 shared models) ---
            {
                id: "opt_conv_bn",
                workloadId: SHOWCASE_WORKLOADS.cnnConvBnRelu.id,
                workloadName: SHOWCASE_WORKLOADS.cnnConvBnRelu.shortName,
                workloadRole: "reference",
                title: `[Reference] Conv+BN Folding on ${SHOWCASE_WORKLOADS.cnnConvBnRelu.title}`,
                summary:
                    "Shows `ConvBnFoldingPass` folding `BatchNormalization` scale/bias/mean/variance directly into `Conv`'s constant weights and bias — eliminating BN before lowering.",
                buildGraph: SHOWCASE_WORKLOADS.cnnConvBnRelu.build,
                renderIrSvg: true,
                maxSvgOps: 100,
                ortTol: 1e-4,
                variants: [
                    {
                        id: "no_fold_graph",
                        label: "convBnFolding: false (Graph-level)",
                        options: {
                            canonicalize: false,
                            loopLowering: false,
                            optimize: { convBnFolding: false },
                        },
                    },
                    {
                        id: "folded_graph",
                        label: "convBnFolding: true (Graph-level)",
                        options: {
                            canonicalize: false,
                            loopLowering: false,
                            optimize: { convBnFolding: true },
                        },
                        renderSvg: true,
                    },
                    {
                        id: "full_no_fold",
                        label: "Full scalar-cgra (convBnFolding: false)",
                        options: {
                            targetProfile: "scalar-cgra",
                            optimize: { convBnFolding: false },
                        },
                    },
                    {
                        id: "full_with_fold",
                        label: "Full scalar-cgra (convBnFolding: true)",
                        options: {
                            targetProfile: "scalar-cgra",
                            optimize: { convBnFolding: true },
                        },
                    },
                ],
            },
            {
                id: "opt_softmax",
                workloadId: SHOWCASE_WORKLOADS.softmaxBlock.id,
                workloadName: SHOWCASE_WORKLOADS.softmaxBlock.shortName,
                workloadRole: "reference",
                title: `[Reference] Post-Lowering Cleanup on ${SHOWCASE_WORKLOADS.softmaxBlock.title}`,
                summary:
                    "Measures how DCE, Constant Folding, Algebraic Simplification, CSE, and Shape Optimization prune scaffolding ops produced during `scalar-cgra` lowering of `Softmax`.",
                buildGraph: SHOWCASE_WORKLOADS.softmaxBlock.build,
                renderIrSvg: false,
                variants: [
                    {
                        id: "opt_false",
                        label: "scalar-cgra · optimize: false",
                        options: { targetProfile: "scalar-cgra", optimize: false },
                    },
                    {
                        id: "dce_only",
                        label: "scalar-cgra · DCE only",
                        options: {
                            targetProfile: "scalar-cgra",
                            optimize: {
                                convBnFolding: false,
                                dce: true,
                                constantFolding: false,
                                algebraicSimplification: false,
                                cse: false,
                                shapeOptimization: false,
                            },
                        },
                    },
                    {
                        id: "opt_true",
                        label: "scalar-cgra · optimize: true (All Passes)",
                        options: { targetProfile: "scalar-cgra", optimize: true },
                    },
                ],
            },
            {
                id: "opt_residual_fork",
                workloadId: SHOWCASE_WORKLOADS.residualFork.id,
                workloadName: SHOWCASE_WORKLOADS.residualFork.shortName,
                workloadRole: "reference",
                title: `[Reference] CSE & Cleanup on ${SHOWCASE_WORKLOADS.residualFork.title}`,
                summary:
                    "Shows how CSE deduplicates shared `Neg(Relu(x))` sub-expressions emitted when lowering both `Sigmoid` and `Neg` branches of the Residual Fork.",
                buildGraph: SHOWCASE_WORKLOADS.residualFork.build,
                renderIrSvg: true,
                maxSvgOps: 70,
                variants: [
                    {
                        id: "canon_opt_false",
                        label: "vector-dsp (Canon) · optimize: false",
                        options: {
                            targetProfile: "vector-dsp",
                            loopLowering: false,
                            optimize: false,
                        },
                        renderSvg: true,
                    },
                    {
                        id: "canon_opt_true",
                        label: "vector-dsp (Canon) · optimize: true (CSE deduplicates Neg)",
                        options: {
                            targetProfile: "vector-dsp",
                            loopLowering: false,
                            optimize: true,
                        },
                        renderSvg: true,
                    },
                    {
                        id: "full_opt_false",
                        label: "vector-dsp (Full) · optimize: false",
                        options: { targetProfile: "vector-dsp", optimize: false },
                    },
                    {
                        id: "full_opt_true",
                        label: "vector-dsp (Full) · optimize: true",
                        options: { targetProfile: "vector-dsp", optimize: true },
                    },
                ],
            },

            // --- Extra Example: Granular 6-pass ablation + FixedPointPassGroup ---
            {
                id: "opt_ablation",
                workloadId: SHOWCASE_WORKLOADS.redundantGraph.id,
                workloadName: SHOWCASE_WORKLOADS.redundantGraph.shortName,
                workloadRole: "spotlight",
                title: `[Extra Example] 6-Pass Granular Ablation (${SHOWCASE_WORKLOADS.redundantGraph.title})`,
                summary:
                    "Starts from a 10-op stress graph containing constant expressions, algebraic identities (`x+0`, `x*1`), a redundant `Identity`, duplicate pure ops (CSE), and a dead branch (DCE), enabling passes one by one via `OptimizationOptions` and finally running a custom `FixedPointPassGroup`.",
                buildGraph: SHOWCASE_WORKLOADS.redundantGraph.build,
                renderIrSvg: true,
                maxSvgOps: 40,
                ortTol: 1e-5,
                variants: [
                    {
                        id: "opt_off",
                        label: "optimize: false (Baseline)",
                        options: { canonicalize: false, loopLowering: false, optimize: false },
                    },
                    {
                        id: "dce_only",
                        label: "+ DCE only",
                        options: {
                            canonicalize: false,
                            loopLowering: false,
                            optimize: {
                                convBnFolding: false,
                                dce: true,
                                constantFolding: false,
                                algebraicSimplification: false,
                                cse: false,
                                shapeOptimization: false,
                            },
                        },
                    },
                    {
                        id: "dce_cf",
                        label: "+ Constant Folding + DCE",
                        options: {
                            canonicalize: false,
                            loopLowering: false,
                            optimize: {
                                convBnFolding: false,
                                dce: true,
                                constantFolding: true,
                                algebraicSimplification: false,
                                cse: false,
                                shapeOptimization: false,
                            },
                        },
                    },
                    {
                        id: "dce_cf_alg_shape",
                        label: "+ Algebraic Simplification + ShapeOpt",
                        options: {
                            canonicalize: false,
                            loopLowering: false,
                            optimize: {
                                convBnFolding: false,
                                dce: true,
                                constantFolding: true,
                                algebraicSimplification: true,
                                cse: false,
                                shapeOptimization: true,
                            },
                        },
                    },
                    {
                        id: "all_opts",
                        label: "optimize: true (All Passes + CSE)",
                        options: {
                            canonicalize: false,
                            loopLowering: false,
                            optimize: true,
                        },
                        renderSvg: true,
                    },
                    {
                        id: "fixed_point_group",
                        label: "Custom FixedPointPassGroup (via buildPassManager)",
                        options: {
                            canonicalize: false,
                            loopLowering: false,
                            optimize: false,
                        },
                        customizePasses: (pm) => {
                            pm.insertPassBefore(
                                "InferShapes",
                                new FixedPointPassGroup(
                                    "CleanupFixedPoint",
                                    [
                                        new DeadCodeEliminationPass(true),
                                        new ShapeOptimizationPass(true),
                                        new ConstantFoldingPass(4096, true),
                                        new AlgebraicSimplificationPass(4096, true),
                                        new CommonSubexpressionEliminationPass(true),
                                    ],
                                    5,
                                ),
                            );
                        },
                    },
                ],
            },
            {
                id: "opt_shape_and_layout",
                workloadId: SHOWCASE_WORKLOADS.nhwcSpatialBlock.id,
                workloadName: SHOWCASE_WORKLOADS.nhwcSpatialBlock.shortName,
                workloadRole: "spotlight",
                title: `[Extra Example] Shape Specialization & NHWC Layout Legalization (${SHOWCASE_WORKLOADS.nhwcSpatialBlock.shortName})`,
                summary:
                    "Isolates `SpecializeShapesPass` (resolving symbolic/dynamic dims) and `LayoutLegalizationPass` (`NHWC`): rewrites `1×1 Conv` to `NHWC MatMul`, remaps `Concat(axis=1 → 3)`, lowers `GlobalAveragePool → NHWC ReduceMean(axes=[1,2])`, and cancels all internal inverse layout transposes.",
                buildGraph: SHOWCASE_WORKLOADS.nhwcSpatialBlock.build,
                renderIrSvg: true,
                maxSvgOps: 60,
                ortTol: 1e-4,
                feedOptions: {
                    inputOverrides: {
                        sp_X: { dims: [1, 4, 3, 3] },
                    },
                },
                variants: [
                    {
                        id: "dynamic_baseline",
                        label: "Dynamic NCHW Baseline (No Specialization)",
                        options: { canonicalize: false, loopLowering: false, optimize: true },
                    },
                    {
                        id: "specialized_nchw",
                        label: "+ SpecializeShapes ([1,4,3,3] Static NCHW)",
                        options: {
                            canonicalize: false,
                            loopLowering: false,
                            optimize: true,
                            specializeShapes: { inputShapes: { sp_X: [1, 4, 3, 3] } },
                        },
                        renderSvg: true,
                    },
                    {
                        id: "specialized_nhwc",
                        label: '+ SpecializeShapes + preferredLayout: "NHWC"',
                        options: {
                            canonicalize: false,
                            loopLowering: false,
                            optimize: true,
                            specializeShapes: { inputShapes: { sp_X: [1, 4, 3, 3] } },
                            preferredLayout: "NHWC",
                        },
                        renderSvg: true,
                    },
                ],
            },
        ];

        const mdLines: string[] = [
            `# High-Level Optimization Pass Showcase`,
            ``,
            `[← Back to Atlas Landing Page](../README.md)`,
            ``,
            `Evaluates \`onnx-flow\`'s 6 high-level optimization passes (\`OptimizationOptions\`, \`FixedPointPassGroup\`, \`buildPassManager()\`) across the **3 Reference Models** plus a granular **6-Pass Ablation Extra Example**, all verified with ONNX Runtime.`,
            ``,
        ];

        const results = [];
        for (const spec of specs) {
            const res = await runExperiment(spec, expCfg);
            results.push(res);
            mdLines.push(...renderExperimentMarkdown(res));
        }
        ctx.showcaseExperiments.optimizations = results;

        const outPath = path.join(showcasesDir, "02_optimizations.md");
        fs.writeFileSync(outPath, mdLines.join("\n"), "utf8");
        ctx.showcaseLinks.push({
            moduleId: "optimizations",
            title: "Optimization Pass Ablation & Fixed-Point Groups",
            reportRelPath: "showcases/02_optimizations.md",
            summary:
                "Optimization impact across all 3 Reference Models + 6-pass granular ablation (`10 → 2` ops, `-80%`) and `FixedPointPassGroup`.",
        });
    },
};
