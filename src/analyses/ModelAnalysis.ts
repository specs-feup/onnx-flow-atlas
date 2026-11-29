import fs from "fs";
import path from "path";
import {
    onnx2json,
    createGraph,
    initializeSchemaRegistry,
    type RawOnnxModel,
} from "@specs-feup/onnx-flow";
import {
    runExperiment,
    renderExperimentMarkdown,
    type ExperimentSpec,
} from "../showcase/ExperimentRunner.js";
import { makeExperimentConfig, type AnalysisContext, type AnalysisModule } from "./types.js";

/**
 * Bring-your-own-model diagnostic module triggered via `--model <path/to/model.onnx>`.
 * Compiles any external `.onnx` (or `.json`) model across optimization modes and built-in
 * target profiles, exports Netron-ready `.onnx` artifacts, renders IR SVGs (for compact models),
 * and checks ONNX Runtime numerical equivalence.
 */
export const ModelAnalysis: AnalysisModule = {
    id: "model",
    title: "Custom ONNX Model Diagnostic",
    description:
        "Analyzes a user-supplied .onnx model across optimization modes and target profiles with Netron exports and ORT verification.",

    async run(ctx: AnalysisContext): Promise<void> {
        if (ctx.customModelPath === undefined || ctx.customModelPath.length === 0) return;
        initializeSchemaRegistry();

        const absPath = path.resolve(ctx.customModelPath);
        if (!fs.existsSync(absPath)) {
            throw new Error(`Custom model file not found: ${absPath}`);
        }

        const baseName = path.basename(absPath, path.extname(absPath));
        const rawModel: RawOnnxModel = absPath.endsWith(".json")
            ? (JSON.parse(fs.readFileSync(absPath, "utf8")) as RawOnnxModel)
            : await onnx2json(absPath);

        const showcasesDir = path.join(ctx.outDir, "showcases");
        fs.mkdirSync(showcasesDir, { recursive: true });
        const expCfg = makeExperimentConfig(ctx, showcasesDir);

        const spec: ExperimentSpec = {
            id: `model_${baseName.replace(/[^a-zA-Z0-9_-]+/g, "_")}`,
            title: `Custom Model Analysis: \`${path.basename(absPath)}\``,
            summary: `End-to-end diagnostic compilation of \`${path.basename(absPath)}\` across optimization levels and hardware target profiles.`,
            buildGraph: () => createGraph(structuredClone(rawModel)),
            renderIrSvg: true,
            maxSvgOps: 100,
            variants: [
                {
                    id: "opt_only",
                    label: "High-Level Optimization Only",
                    options: { canonicalize: false, loopLowering: false, optimize: true },
                    renderSvg: true,
                },
                {
                    id: "canon_vector_dsp",
                    label: 'Canonicalize Only ("vector-dsp")',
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
                    label: 'Full Lowering ("vector-dsp")',
                    options: { targetProfile: "vector-dsp" },
                    renderSvg: true,
                },
                {
                    id: "scalar_cgra",
                    label: 'Full Lowering ("scalar-cgra")',
                    options: { targetProfile: "scalar-cgra" },
                },
            ],
        };

        const res = await runExperiment(spec, expCfg);
        ctx.showcaseExperiments.model = [...(ctx.showcaseExperiments.model ?? []), res];
        const mdLines: string[] = [
            `# Custom ONNX Model Diagnostic — \`${path.basename(absPath)}\``,
            ``,
            `[← Back to Atlas Landing Page](../README.md)`,
            ``,
            ...renderExperimentMarkdown(res),
        ];

        const fileName = `model_${baseName.replace(/[^a-zA-Z0-9_-]+/g, "_")}.md`;
        const outPath = path.join(showcasesDir, fileName);
        fs.writeFileSync(outPath, mdLines.join("\n"), "utf8");
        ctx.showcaseLinks.push({
            moduleId: "model",
            title: `Custom Model: ${path.basename(absPath)}`,
            reportRelPath: `showcases/${fileName}`,
            summary: `Before/after analysis of \`${path.basename(absPath)}\` across optimizations, \`vector-dsp\`, and \`scalar-cgra\` with Netron \`.onnx\` outputs and ORT verification.`,
        });
    },
};
