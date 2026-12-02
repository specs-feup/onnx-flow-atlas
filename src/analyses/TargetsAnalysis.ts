import fs from "fs";
import path from "path";
import { DataType, Schedule, type TargetProfile } from "@specs-feup/onnx-flow";
import {
    runExperiment,
    renderExperimentMarkdown,
    type ExperimentSpec,
} from "../showcase/ExperimentRunner.js";
import { SHOWCASE_WORKLOADS } from "../showcase/Workloads.js";
import { makeExperimentConfig, type AnalysisContext, type AnalysisModule } from "./types.js";

/** Custom dtype-aware target profile keeping INT8 MatMul native while lowering FP32 MatMul. */
const INT8_NPU_PROFILE: TargetProfile = {
    name: "int8-npu",
    description: "Mixed-precision NPU with native INT8 MatMul and scalar FP32 fallback",
    nativePrimitives: new Set([
        "MatMul",
        "Add",
        "Sub",
        "Mul",
        "And",
        "Or",
        "Xor",
        "Not",
        "Where",
        "Equal",
        "Greater",
        "Less",
        "Cast",
        "Loop",
        "If",
        "Gather",
        "ScatterElements",
        "Reshape",
        "Squeeze",
        "Unsqueeze",
        "Identity",
        "Constant",
        "ConstantOfShape",
        "Shape",
        "Size",
    ]),
    nativeTensorOps: new Set(["MatMul"]),
    nativeOpDataTypes: {
        MatMul: new Set([DataType.INT8, DataType.UINT8]),
    },
    defaultOptions: {
        recurse: true,
        fuse: true,
        coalesce: true,
    },
};

/**
 * Custom tensor-tile NPU profile with native `[4, 4, 4]` matrix micro-kernels,
 * `[V=4]` SIMD vector ops, `NHWC` channel-last layout, and DMA packing (`Pad`/`Slice`/`Transpose`).
 */
const MATRIX_NPU_PROFILE: TargetProfile = {
    name: "matrix-npu",
    description:
        "NHWC tensor-tile NPU with native [4,4,4] MatMul micro-kernels, [V=4] vector ALU, and DMA packing",
    preferredLayout: "NHWC",
    matrixTile: [4, 4, 4],
    vectorWidth: 4,
    nativePrimitives: new Set([
        "MatMul",
        "Add",
        "Sub",
        "Mul",
        "Div",
        "Max",
        "Min",
        "Abs",
        "Neg",
        "And",
        "Or",
        "Xor",
        "Not",
        "Where",
        "Equal",
        "Greater",
        "Less",
        "Cast",
        "Loop",
        "If",
        "Gather",
        "ScatterElements",
        "Reshape",
        "Squeeze",
        "Unsqueeze",
        "Transpose",
        "Pad",
        "Slice",
        "Identity",
        "Constant",
        "ConstantOfShape",
        "Shape",
        "Size",
    ]),
    nativeTensorOps: new Set(["Transpose", "Pad", "Slice"]),
    defaultOptions: {
        recurse: true,
        fuse: true,
        coalesce: true,
    },
};

export const TargetsAnalysis: AnalysisModule = {
    id: "targets",
    title: "Target Profiles & Recipe Policies",
    description:
        "Compares scalar-cgra, vector-dsp, custom dtype-aware INT8 NPU target profiles, and exactOnly recipe filtering across the shared Reference Models and Extra Examples.",

    async run(ctx: AnalysisContext): Promise<void> {
        const showcasesDir = path.join(ctx.outDir, "showcases");
        fs.mkdirSync(showcasesDir, { recursive: true });
        const expCfg = makeExperimentConfig(ctx, showcasesDir);

        const specs: ExperimentSpec[] = [
            // --- Canonical Reference Suite (3 shared models) ---
            {
                id: "targets_cnn",
                workloadId: SHOWCASE_WORKLOADS.cnnConvBnRelu.id,
                workloadName: SHOWCASE_WORKLOADS.cnnConvBnRelu.shortName,
                workloadRole: "reference",
                title: `[Reference] ${SHOWCASE_WORKLOADS.cnnConvBnRelu.title}`,
                summary:
                    "Shows how Conv+BN folding interacts with `vector-dsp` (native `Pad` preserved → 3 Loops) vs `scalar-cgra` (lowers `Pad` to scalar loops → 9 Loops).",
                buildGraph: SHOWCASE_WORKLOADS.cnnConvBnRelu.build,
                renderIrSvg: true,
                maxSvgOps: 100,
                variants: [
                    {
                        id: "opt_only",
                        label: "Optimize Only (Conv+BN Folded)",
                        options: { canonicalize: false, loopLowering: false, optimize: true },
                        renderSvg: true,
                    },
                    {
                        id: "vector_dsp",
                        label: 'targetProfile: "vector-dsp"',
                        options: { targetProfile: "vector-dsp" },
                        renderSvg: true,
                    },
                    {
                        id: "scalar_cgra",
                        label: 'targetProfile: "scalar-cgra"',
                        options: { targetProfile: "scalar-cgra" },
                    },
                ],
            },
            {
                id: "targets_softmax",
                workloadId: SHOWCASE_WORKLOADS.softmaxBlock.id,
                workloadName: SHOWCASE_WORKLOADS.softmaxBlock.shortName,
                workloadRole: "reference",
                title: `[Reference] ${SHOWCASE_WORKLOADS.softmaxBlock.title}`,
                summary:
                    "Shows how `TargetProfile` stops decomposition at each target's native primitives — and how `recipeFilter: { exactOnly: true }` forbids polynomial approximations.",
                buildGraph: SHOWCASE_WORKLOADS.softmaxBlock.build,
                renderIrSvg: true,
                maxSvgOps: 120,
                variants: [
                    {
                        id: "canon_only",
                        label: "Canonicalize Only (vector-dsp, No Loops)",
                        options: {
                            canonicalize: true,
                            loopLowering: false,
                            optimize: true,
                            targetProfile: "vector-dsp",
                        },
                        renderSvg: true,
                    },
                    {
                        id: "vector_dsp",
                        label: 'targetProfile: "vector-dsp"',
                        options: { targetProfile: "vector-dsp" },
                        renderSvg: true,
                    },
                    {
                        id: "scalar_cgra",
                        label: 'targetProfile: "scalar-cgra"',
                        options: { targetProfile: "scalar-cgra" },
                    },
                    {
                        id: "exact_only",
                        label: "exactOnly: true (No Approximations)",
                        options: {
                            canonicalize: true,
                            loopLowering: false,
                            optimize: true,
                            recipeFilter: { exactOnly: true },
                        },
                        renderSvg: true,
                    },
                ],
            },
            {
                id: "targets_residual_fork",
                workloadId: SHOWCASE_WORKLOADS.residualFork.id,
                workloadName: SHOWCASE_WORKLOADS.residualFork.shortName,
                workloadRole: "reference",
                title: `[Reference] ${SHOWCASE_WORKLOADS.residualFork.title}`,
                summary:
                    "Contrasts `vector-dsp` (native `Exp`/`Div`/`Neg` kept concise inside 2 loops) vs `scalar-cgra` (full scalar `Sigmoid` polynomial lowering) and `exactOnly: true`.",
                buildGraph: SHOWCASE_WORKLOADS.residualFork.build,
                renderIrSvg: true,
                maxSvgOps: 80,
                variants: [
                    {
                        id: "vector_dsp",
                        label: 'targetProfile: "vector-dsp"',
                        options: { targetProfile: "vector-dsp" },
                        renderSvg: true,
                    },
                    {
                        id: "scalar_cgra",
                        label: 'targetProfile: "scalar-cgra"',
                        options: { targetProfile: "scalar-cgra" },
                    },
                    {
                        id: "exact_only",
                        label: "exactOnly: true (Canonicalize Only)",
                        options: {
                            canonicalize: true,
                            loopLowering: false,
                            optimize: true,
                            recipeFilter: { exactOnly: true },
                        },
                        renderSvg: true,
                    },
                ],
            },

            // --- Extra Examples ---
            {
                id: "targets_mixed_precision",
                workloadId: SHOWCASE_WORKLOADS.mixedPrecisionMlp.id,
                workloadName: SHOWCASE_WORKLOADS.mixedPrecisionMlp.shortName,
                workloadRole: "spotlight",
                title: `[Extra Example] ${SHOWCASE_WORKLOADS.mixedPrecisionMlp.title}`,
                summary:
                    "Demonstrates dtype-aware `TargetProfile.nativeOpDataTypes`: the custom `int8-npu` profile preserves `INT8 MatMul` natively while lowering `FP32 MatMul` and `Relu` into scalar `Loop`s.",
                buildGraph: SHOWCASE_WORKLOADS.mixedPrecisionMlp.build,
                renderIrSvg: true,
                maxSvgOps: 100,
                variants: [
                    {
                        id: "int8_npu",
                        label: "Custom int8-npu (native INT8 MatMul)",
                        options: { targetProfile: INT8_NPU_PROFILE },
                        renderSvg: true,
                        skipOrt: true,
                    },
                    {
                        id: "scalar_cgra",
                        label: 'targetProfile: "scalar-cgra" (lowers both)',
                        options: { targetProfile: "scalar-cgra" },
                        renderSvg: true,
                        skipOrt: true,
                    },
                ],
            },
            {
                id: "targets_transformer",
                workloadId: SHOWCASE_WORKLOADS.transformerBlock.id,
                workloadName: SHOWCASE_WORKLOADS.transformerBlock.shortName,
                workloadRole: "spotlight",
                title: `[Extra Example] ${SHOWCASE_WORKLOADS.transformerBlock.title}`,
                summary:
                    "Modern Opset 21–24 LLM block (`RMSNormalization → Attention → Swish`) comparing `scalar-cgra`, `vector-dsp`, and `vector-dsp + Schedule.preset('sfu-loops')`.",
                buildGraph: SHOWCASE_WORKLOADS.transformerBlock.build,
                renderIrSvg: true,
                maxSvgOps: 15,
                variants: [
                    {
                        id: "scalar_cgra",
                        label: 'targetProfile: "scalar-cgra"',
                        options: { targetProfile: "scalar-cgra" },
                    },
                    {
                        id: "vector_dsp",
                        label: 'targetProfile: "vector-dsp"',
                        options: { targetProfile: "vector-dsp" },
                    },
                    {
                        id: "vector_dsp_sfu",
                        label: 'vector-dsp + Schedule.preset("sfu-loops")',
                        options: {
                            targetProfile: "vector-dsp",
                            schedule: Schedule.preset("sfu-loops"),
                        },
                    },
                ],
            },
            {
                id: "targets_hw_lowering",
                workloadId: SHOWCASE_WORKLOADS.mobileNetPointwiseBlock.id,
                workloadName: SHOWCASE_WORKLOADS.mobileNetPointwiseBlock.shortName,
                workloadRole: "spotlight",
                title: `[Extra Example] HW-Granularity Lowering (${SHOWCASE_WORKLOADS.mobileNetPointwiseBlock.shortName})`,
                summary:
                    "End-to-end showcase of the `hw-lowering-foundations` stack on a dynamic `NCHW` 1×1 pointwise residual block: compares dynamic `scalar-cgra` vs `SpecializeShapesPass` (static trips + AGU pointers), `LayoutLegalizationPass` (`NCHW → NHWC` + transpose cancellation), and full `NHWC + matrixTile:[4,4,4] + vectorWidth:4` (intact `[4,4]` matrix micro-kernels + `[V=4]` SIMD vector loops, all tagged with `LoopSemanticMeta` and ORT-verified).",
                buildGraph: SHOWCASE_WORKLOADS.mobileNetPointwiseBlock.build,
                renderIrSvg: true,
                maxSvgOps: 140,
                ortTol: 1e-4,
                feedOptions: {
                    inputOverrides: {
                        mb_X: { dims: [1, 8, 3, 3] },
                    },
                },
                variants: [
                    {
                        id: "scalar_dynamic",
                        label: "scalar-cgra (Dynamic Shapes)",
                        options: { targetProfile: "scalar-cgra" },
                    },
                    {
                        id: "scalar_specialized",
                        label: "scalar-cgra + SpecializeShapes ([1,8,3,3])",
                        options: {
                            targetProfile: "scalar-cgra",
                            specializeShapes: { inputShapes: { mb_X: [1, 8, 3, 3] } },
                        },
                    },
                    {
                        id: "nhwc_graph",
                        label: 'SpecializeShapes + preferredLayout: "NHWC" (Graph-level)',
                        options: {
                            canonicalize: false,
                            loopLowering: false,
                            optimize: true,
                            specializeShapes: { inputShapes: { mb_X: [1, 8, 3, 3] } },
                            preferredLayout: "NHWC",
                        },
                        renderSvg: true,
                    },
                    {
                        id: "nhwc_tile_vec",
                        label: "Custom matrix-npu (NHWC + [4,4,4] Tile + [V=4] Vector)",
                        options: {
                            targetProfile: MATRIX_NPU_PROFILE,
                            specializeShapes: { inputShapes: { mb_X: [1, 8, 3, 3] } },
                        },
                        renderSvg: true,
                    },
                ],
            },
        ];

        const mdLines: string[] = [
            `# Target Profiles & Recipe Policy Showcase`,
            ``,
            `[← Back to Atlas Landing Page](../README.md)`,
            ``,
            `Compares \`TargetProfile\` (\`nativePrimitives\`, \`nativeTensorOps\`, \`nativeOpDataTypes\`, \`defaultOptions\`) and \`RecipeFilterOptions\` (\`exactOnly\`) across the **3 Reference Models** (CNN Block, Softmax Block, Residual Fork) plus specialized **Extra Examples**.`,
            ``,
        ];

        const results = [];
        for (const spec of specs) {
            const res = await runExperiment(spec, expCfg);
            results.push(res);
            mdLines.push(...renderExperimentMarkdown(res));
        }
        ctx.showcaseExperiments.targets = results;

        const outPath = path.join(showcasesDir, "01_target_profiles.md");
        fs.writeFileSync(outPath, mdLines.join("\n"), "utf8");
        ctx.showcaseLinks.push({
            moduleId: "targets",
            title: "Target Profiles & Recipe Policies",
            reportRelPath: "showcases/01_target_profiles.md",
            summary:
                "`scalar-cgra` vs `vector-dsp` vs dtype-aware `int8-npu` vs `exactOnly` across all 3 Reference Models + Mixed-Precision & LLM Extra Examples.",
        });
    },
};
