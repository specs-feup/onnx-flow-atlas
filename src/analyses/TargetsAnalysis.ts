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

export const TargetsAnalysis: AnalysisModule = {
    id: "targets",
    title: "Target Profiles & Recipe Policies",
    description:
        "Compares scalar-cgra, vector-dsp, custom dtype-aware INT8 NPU profiles, and exactOnly recipe filtering across shared workloads.",

    async run(ctx: AnalysisContext): Promise<void> {
        const showcasesDir = path.join(ctx.outDir, "showcases");
        fs.mkdirSync(showcasesDir, { recursive: true });
        const expCfg = makeExperimentConfig(ctx, showcasesDir);

        const specs: ExperimentSpec[] = [
            {
                id: "targets_softmax",
                title: `1. ${SHOWCASE_WORKLOADS.softmaxBlock.title} Across Target Profiles`,
                summary:
                    "Shows how `TargetProfile` stops decomposition at each hardware target's native primitives — and how `recipeFilter: { exactOnly: true }` forbids polynomial approximations.",
                buildGraph: SHOWCASE_WORKLOADS.softmaxBlock.build,
                renderIrSvg: true,
                maxSvgOps: 120,
                variants: [
                    {
                        id: "canon_only",
                        label: "Canonicalize Only (No Loops)",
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
                id: "targets_mixed_precision",
                title: `2. ${SHOWCASE_WORKLOADS.mixedPrecisionMlp.title} (Dtype-Aware Profile)`,
                summary:
                    "Demonstrates `TargetProfile.nativeOpDataTypes`: the custom `int8-npu` profile preserves `INT8 MatMul` natively while lowering `FP32 MatMul` and `Relu` to explicit scalar `Loop`s.",
                buildGraph: SHOWCASE_WORKLOADS.mixedPrecisionMlp.build,
                renderIrSvg: true,
                maxSvgOps: 100,
                variants: [
                    {
                        id: "int8_npu",
                        label: "Custom int8-npu (native INT8 MatMul)",
                        options: { targetProfile: INT8_NPU_PROFILE },
                        renderSvg: true,
                        // ORT CPU/WASM lacks standalone MatMul(int8, int8) kernel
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
                id: "targets_cnn",
                title: `3. ${SHOWCASE_WORKLOADS.cnnConvBnRelu.title}`,
                summary:
                    "End-to-end 2D CNN inference block showing Conv+BN weight folding followed by target-aware lowering.",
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
                    },
                    {
                        id: "scalar_cgra",
                        label: 'targetProfile: "scalar-cgra"',
                        options: { targetProfile: "scalar-cgra" },
                    },
                ],
            },
            {
                id: "targets_transformer",
                title: `4. ${SHOWCASE_WORKLOADS.transformerBlock.title}`,
                summary:
                    "Modern Opset 21–24 LLM block (`RMSNormalization → Attention → Swish`) comparing `scalar-cgra`, `vector-dsp`, and `vector-dsp + Schedule.preset('sfu-loops')`.",
                buildGraph: SHOWCASE_WORKLOADS.transformerBlock.build,
                renderIrSvg: true,
                maxSvgOps: 15, // Baseline SVG only; lowered LLM block is large so inspect via Netron .onnx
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
        ];

        const mdLines: string[] = [
            `# Target Profiles & Recipe Policy Showcase`,
            ``,
            `[← Back to Atlas Landing Page](../README.md)`,
            ``,
            `Demonstrates how \`TargetProfile\` (\`nativePrimitives\`, \`nativeTensorOps\`, \`nativeOpDataTypes\`, \`defaultOptions\`) and \`RecipeFilterOptions\` (\`exactOnly\`, \`disabledRecipes\`) adapt compilation output to different hardware backends without modifying any recipes.`,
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
                "`scalar-cgra` vs `vector-dsp` vs dtype-aware `int8-npu` vs `exactOnly` across Softmax, Mixed-Precision MLP, CNN, and LLM blocks (with SVGs, Netron `.onnx`, and ORT checks).",
        });
    },
};
