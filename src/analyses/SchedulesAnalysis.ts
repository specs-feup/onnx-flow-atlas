import fs from "fs";
import path from "path";
import { IndexingMode, Schedule } from "@specs-feup/onnx-flow";
import {
    runExperiment,
    renderExperimentMarkdown,
    type ExperimentSpec,
} from "../showcase/ExperimentRunner.js";
import { SHOWCASE_WORKLOADS } from "../showcase/Workloads.js";
import { makeExperimentConfig, type AnalysisContext, type AnalysisModule } from "./types.js";

export const SchedulesAnalysis: AnalysisModule = {
    id: "schedules",
    title: "Schedules, Loop Fusion & Codegen Modes",
    description:
        "Showcases Schedule presets (flat-loops, sfu-loops, cgra-tiled), stopAt, cacheRead, Pointer vs Radix indexing, scan_outputs, tiling, and multi-output loop fusion across all 3 Reference Models.",

    async run(ctx: AnalysisContext): Promise<void> {
        const showcasesDir = path.join(ctx.outDir, "showcases");
        fs.mkdirSync(showcasesDir, { recursive: true });
        const expCfg = makeExperimentConfig(ctx, showcasesDir);

        const specs: ExperimentSpec[] = [
            // --- All 3 Canonical Reference Models ---
            {
                id: "sched_cnn",
                workloadId: SHOWCASE_WORKLOADS.cnnConvBnRelu.id,
                workloadName: SHOWCASE_WORKLOADS.cnnConvBnRelu.shortName,
                workloadRole: "reference",
                title: `[Reference] Tiling, Indexing & \`stopAt\` on ${SHOWCASE_WORKLOADS.cnnConvBnRelu.title}`,
                summary:
                    "Compares Pointer (AGU) vs Radix indexing, `tileSize: 4` loop strip-mining, `Schedule.split('Conv', 4)`, and `Schedule.stopAt('Relu', 'none')` on the CNN Block.",
                buildGraph: SHOWCASE_WORKLOADS.cnnConvBnRelu.build,
                renderIrSvg: false,
                variants: [
                    {
                        id: "dsp_pointer",
                        label: "vector-dsp · Pointer (Default)",
                        options: {
                            targetProfile: "vector-dsp",
                            indexingMode: IndexingMode.Pointer,
                        },
                    },
                    {
                        id: "dsp_radix",
                        label: "vector-dsp · Radix (div/mod)",
                        options: { targetProfile: "vector-dsp", indexingMode: IndexingMode.Radix },
                    },
                    {
                        id: "dsp_tiled_4",
                        label: "vector-dsp · tileSize: 4 (Strip-Mined)",
                        options: { targetProfile: "vector-dsp", tileSize: 4 },
                    },
                    {
                        id: "dsp_stop_relu",
                        label: 'vector-dsp · Schedule.stopAt("Relu", "none")',
                        options: {
                            targetProfile: "vector-dsp",
                            schedule: new Schedule().stopAt("Relu", "none"),
                        },
                    },
                ],
            },
            {
                id: "sched_softmax",
                workloadId: SHOWCASE_WORKLOADS.softmaxBlock.id,
                workloadName: SHOWCASE_WORKLOADS.softmaxBlock.shortName,
                workloadRole: "reference",
                title: `[Reference] Codegen & Presets on ${SHOWCASE_WORKLOADS.softmaxBlock.title}`,
                summary:
                    "Compares `flat-loops` vs `sfu-loops`, `IndexingMode.Pointer` (AGU) vs `IndexingMode.Radix` (div/mod), `useScanOutputs: true` vs carry-tensor `ScatterElements`, and `tileSize: 4`.",
                buildGraph: SHOWCASE_WORKLOADS.softmaxBlock.build,
                renderIrSvg: true,
                maxSvgOps: 60,
                variants: [
                    {
                        id: "dsp_flat_pointer",
                        label: "vector-dsp · flat-loops · Pointer",
                        options: {
                            targetProfile: "vector-dsp",
                            indexingMode: IndexingMode.Pointer,
                        },
                        renderSvg: true,
                    },
                    {
                        id: "dsp_flat_radix",
                        label: "vector-dsp · flat-loops · Radix",
                        options: {
                            targetProfile: "vector-dsp",
                            indexingMode: IndexingMode.Radix,
                        },
                    },
                    {
                        id: "dsp_scan_outputs",
                        label: "vector-dsp · useScanOutputs: true",
                        options: {
                            targetProfile: "vector-dsp",
                            useScanOutputs: true,
                        },
                        renderSvg: true,
                    },
                    {
                        id: "dsp_sfu_loops",
                        label: 'vector-dsp · Schedule.preset("sfu-loops")',
                        options: {
                            targetProfile: "vector-dsp",
                            schedule: Schedule.preset("sfu-loops"),
                        },
                        renderSvg: true,
                    },
                    {
                        id: "dsp_tiled_4",
                        label: "vector-dsp · tileSize: 4 (Strip-Mined)",
                        options: {
                            targetProfile: "vector-dsp",
                            tileSize: 4,
                        },
                    },
                ],
            },
            {
                id: "sched_residual_fork",
                workloadId: SHOWCASE_WORKLOADS.residualFork.id,
                workloadName: SHOWCASE_WORKLOADS.residualFork.shortName,
                workloadRole: "reference",
                title: `[Reference] Fusion, \`fuseMultiOutput\`, \`stopAt\` & \`cacheRead\` on ${SHOWCASE_WORKLOADS.residualFork.title}`,
                summary:
                    "Because this Reference Model has **2 distinct outputs** (`Sigmoid` and `Neg` sharing `Relu`), `fuseMultiOutput: true` visibly collapses both branches into a single multi-output `Loop` (`2L → 1L`), alongside `stopAt` and `cacheRead`.",
                buildGraph: SHOWCASE_WORKLOADS.residualFork.build,
                renderIrSvg: true,
                maxSvgOps: 70,
                variants: [
                    {
                        id: "unfused",
                        label: "vector-dsp · fuse: false (Unfused)",
                        options: { targetProfile: "vector-dsp", fuse: false },
                    },
                    {
                        id: "fused",
                        label: "vector-dsp · fuse: true (Single-Output Fusion)",
                        options: { targetProfile: "vector-dsp", fuse: true },
                        renderSvg: true,
                    },
                    {
                        id: "fuse_multi",
                        label: "vector-dsp · fuseMultiOutput: true (Multi-Output Fusion)",
                        options: {
                            targetProfile: "vector-dsp",
                            fuse: true,
                            fuseMultiOutput: true,
                        },
                        renderSvg: true,
                    },
                    {
                        id: "stop_at_sigmoid",
                        label: 'Schedule.stopAt("Sigmoid", "none")',
                        options: {
                            targetProfile: "vector-dsp",
                            schedule: new Schedule().stopAt("Sigmoid", "none"),
                        },
                        renderSvg: true,
                    },
                    {
                        id: "cache_read",
                        label: 'Schedule.cacheRead("res_X")',
                        options: {
                            targetProfile: "vector-dsp",
                            canonicalize: false,
                            loopLowering: false,
                            optimize: false,
                            schedule: new Schedule().cacheRead("res_X"),
                        },
                        renderSvg: true,
                    },
                ],
            },
            // --- Extra Example: Deep Scalar & Vector Loop Fusion ---
            {
                id: "sched_fusion_pipeline",
                workloadId: SHOWCASE_WORKLOADS.elementwiseFusionChain.id,
                workloadName: SHOWCASE_WORKLOADS.elementwiseFusionChain.shortName,
                workloadRole: "spotlight",
                title: `[Extra Example] Scalar & Vector Loop Fusion (${SHOWCASE_WORKLOADS.elementwiseFusionChain.shortName})`,
                summary:
                    "Highlights vertical loop fusion across a 6-op activation/skip chain (`Add → Mul → Relu → Add → Neg → Sigmoid`): compares unfused scalar loops (`fuse: false`) vs single fused scalar loop (`fuse: true`, with and without `useScanOutputs`) vs unfused and fused `[V=4]` SIMD vector loops (`vectorWidth: 4`).",
                buildGraph: SHOWCASE_WORKLOADS.elementwiseFusionChain.build,
                renderIrSvg: true,
                maxSvgOps: 90,
                ortTol: 1e-4,
                variants: [
                    {
                        id: "scalar_unfused",
                        label: "vector-dsp · fuse: false (Unfused Scalar Loops)",
                        options: { targetProfile: "vector-dsp", fuse: false },
                    },
                    {
                        id: "scalar_fused",
                        label: "vector-dsp · fuse: true (1 Fused Scalar Loop)",
                        options: { targetProfile: "vector-dsp", fuse: true },
                        renderSvg: true,
                    },
                    {
                        id: "scalar_fused_scan",
                        label: "vector-dsp · fuse: true + useScanOutputs: true",
                        options: {
                            targetProfile: "vector-dsp",
                            fuse: true,
                            useScanOutputs: true,
                        },
                        renderSvg: true,
                    },
                    {
                        id: "vec4_unfused",
                        label: "vector-dsp · vectorWidth: 4, fuse: false",
                        options: { targetProfile: "vector-dsp", vectorWidth: 4, fuse: false },
                    },
                    {
                        id: "vec4_fused",
                        label: "vector-dsp · vectorWidth: 4, fuse: true (1 Fused [V=4] Loop)",
                        options: { targetProfile: "vector-dsp", vectorWidth: 4, fuse: true },
                        renderSvg: true,
                    },
                ],
            },
        ];

        const mdLines: string[] = [
            `# Schedules, Loop Fusion & Codegen Showcase`,
            ``,
            `[← Back to Atlas Landing Page](../README.md)`,
            ``,
            `Explores \`onnx-flow\`'s \`Schedule\` API (\`preset\`, \`stopAt\`, \`split\`/\`tile\`, \`cacheRead\`), loop fusion modes (\`fuse\`, \`fuseMultiOutput\`), and code generation controls (\`IndexingMode.Pointer\` vs \`Radix\`, \`useScanOutputs\`, \`tileSize\`) across all **3 Canonical Reference Models**.`,
            ``,
        ];

        const results = [];
        for (const spec of specs) {
            const res = await runExperiment(spec, expCfg);
            results.push(res);
            mdLines.push(...renderExperimentMarkdown(res));
        }
        ctx.showcaseExperiments.schedules = results;

        const outPath = path.join(showcasesDir, "03_schedules_and_codegen.md");
        fs.writeFileSync(outPath, mdLines.join("\n"), "utf8");
        ctx.showcaseLinks.push({
            moduleId: "schedules",
            title: "Schedules, Loop Fusion & Codegen Modes",
            reportRelPath: "showcases/03_schedules_and_codegen.md",
            summary:
                "Compares `flat-loops` vs `sfu-loops`, Pointer vs Radix, `useScanOutputs`, `tileSize`, `fuseMultiOutput`, `Schedule.stopAt`, and `Schedule.cacheRead` across all 3 Reference Models.",
        });
    },
};
