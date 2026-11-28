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
        "Showcases Schedule presets (flat-loops, sfu-loops, cgra-tiled), stopAt, cacheRead, Pointer vs Radix indexing, scan_outputs, and multi-output loop fusion.",

    async run(ctx: AnalysisContext): Promise<void> {
        const showcasesDir = path.join(ctx.outDir, "showcases");
        fs.mkdirSync(showcasesDir, { recursive: true });
        const expCfg = makeExperimentConfig(ctx, showcasesDir);

        const specs: ExperimentSpec[] = [
            {
                id: "sched_softmax",
                title: `1. Codegen & Schedule Presets on ${SHOWCASE_WORKLOADS.softmaxBlock.title}`,
                summary:
                    "Compares `flat-loops` vs `sfu-loops`, `IndexingMode.Pointer` (AGU) vs `IndexingMode.Radix` (div/mod), `useScanOutputs: true` vs carry-tensor `ScatterElements`, and `tileSize: 4` loop strip-mining.",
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
                title: `2. Fusion, \`stopAt\`, and \`cacheRead\` on ${SHOWCASE_WORKLOADS.residualFork.title}`,
                summary:
                    "Contrasts unfused lowering (`fuse: false`), fused lowering (`fuse: true`), multi-output fork fusion (`fuseMultiOutput: true`), per-node `Schedule.stopAt('Sigmoid', 'none')`, and scratchpad staging via `Schedule.cacheRead`.",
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
                        label: "vector-dsp · fuse: true (Default)",
                        options: { targetProfile: "vector-dsp", fuse: true },
                        renderSvg: true,
                    },
                    {
                        id: "fuse_multi",
                        label: "vector-dsp · fuseMultiOutput: true",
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
        ];

        const mdLines: string[] = [
            `# Schedules, Loop Fusion & Codegen Showcase`,
            ``,
            `[← Back to Atlas Landing Page](../README.md)`,
            ``,
            `Explores \`onnx-flow\`'s \`Schedule\` API (\`preset\`, \`useRecipe\`, \`stopAt\`, \`split\`/\`tile\`, \`cacheRead\`), loop fusion modes (\`fuse\`, \`fuseMultiOutput\`), and code generation controls (\`IndexingMode.Pointer\` vs \`Radix\`, \`useScanOutputs\`, \`tileSize\`).`,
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
                "Compares `flat-loops` vs `sfu-loops`, Pointer vs Radix indexing, `useScanOutputs`, `tileSize`, `fuseMultiOutput`, `Schedule.stopAt`, and `Schedule.cacheRead`.",
        });
    },
};
