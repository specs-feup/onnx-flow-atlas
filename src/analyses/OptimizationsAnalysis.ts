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
        "Isolates each high-level optimization pass (Conv+BN folding, DCE, Constant Folding, Algebraic Simplification, CSE, Shape Optimization) and FixedPointPassGroup.",

    async run(ctx: AnalysisContext): Promise<void> {
        const showcasesDir = path.join(ctx.outDir, "showcases");
        fs.mkdirSync(showcasesDir, { recursive: true });
        const expCfg = makeExperimentConfig(ctx, showcasesDir);

        const specs: ExperimentSpec[] = [
            {
                id: "opt_ablation",
                title: `1. Granular Optimization Ablation (${SHOWCASE_WORKLOADS.redundantGraph.title})`,
                summary:
                    "Starts from a 10-op graph containing constant expressions, algebraic identities (`x+0`, `x*1`), a redundant `Identity`, duplicate pure ops (CSE), and a dead branch (DCE), enabling passes one by one via `OptimizationOptions` and finally running a custom `FixedPointPassGroup`.",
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
                id: "opt_conv_bn",
                title: `2. Pre-Canonicalization Conv+BN Weight Folding (${SHOWCASE_WORKLOADS.cnnConvBnRelu.title})`,
                summary:
                    "Shows `ConvBnFoldingPass` folding `BatchNormalization` scale/bias/mean/variance directly into `Conv`'s constant weights and bias — eliminating the BN op completely before lowering.",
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
        ];

        const mdLines: string[] = [
            `# High-Level Optimization Pass Showcase`,
            ``,
            `[← Back to Atlas Landing Page](../README.md)`,
            ``,
            `Isolates each of \`onnx-flow\`'s 6 high-level optimization passes using granular \`OptimizationOptions\`, \`FixedPointPassGroup\`, and \`OnnxGraphTransformer.buildPassManager()\`, with live ONNX Runtime numerical verification and before/after IR visualizations.`,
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
                "Step-by-step ablation of DCE, Constant Folding, Algebraic Simplification, CSE, Shape Optimization, `FixedPointPassGroup`, and Conv+BN folding (with before/after SVGs & ORT verification).",
        });
    },
};
