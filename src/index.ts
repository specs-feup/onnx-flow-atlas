#!/usr/bin/env node
import fs from "fs";
import os from "os";
import path from "path";
import yargs from "yargs";
import { hideBin } from "yargs/helpers";
import { graphviz } from "node-graphviz";
import { BUILTIN_PROFILES } from "./types.js";
import { RecipeGraphAnalyzer } from "./RecipeGraphAnalyzer.js";
import { DynamicProbeVerifier } from "./DynamicProbeVerifier.js";
import { DotFormatter } from "./formatters/DotFormatter.js";
import { MarkdownReporter } from "./formatters/MarkdownReporter.js";

function resolveAllowedPath(rawPath: string): string {
    const resolved = path.resolve(rawPath);
    const allowedRoots = [path.resolve(process.cwd()), path.resolve(os.tmpdir())];
    const ok = allowedRoots.some(
        (root) => resolved === root || resolved.startsWith(root + path.sep),
    );
    if (!ok) {
        throw new Error(`Refusing to write outside workspace or tmpdir: ${resolved}`);
    }
    return resolved;
}

export async function runCli(rawArgs: string[] = hideBin(process.argv)): Promise<void> {
    const argv = await yargs(rawArgs)
        .usage("Usage: onnx-flow-analyze [options]")
        .option("profile", {
            alias: "p",
            describe: "Target hardware primitive profile",
            choices: Object.keys(BUILTIN_PROFILES),
            default: "scalar-cgra",
        })
        .option("op", {
            describe:
                "Focus DOT graph on a single root operator's transitive lowering tree (e.g., Softmax, LayerNormalization)",
            type: "string",
        })
        .option("noLoopLowering", {
            describe:
                "Exclude loop-lowering recipes from the DOT visualization (show only algebraic canonicalization)",
            type: "boolean",
            default: false,
        })
        .option("verifyDynamic", {
            alias: "vd",
            describe: "Run synthetic 1-op graphs through recipes to verify declared producedOps",
            type: "boolean",
            default: true,
        })
        .option("report", {
            alias: "r",
            describe: "Output path for the Markdown analysis report (e.g., analysis.md)",
            type: "string",
        })
        .option("dot", {
            alias: "d",
            describe: "Output path for the Graphviz DOT file (e.g., recipes.dot)",
            type: "string",
        })
        .option("svg", {
            alias: "s",
            describe: "Render the Graphviz DOT graph directly to an SVG file (e.g., recipes.svg)",
            type: "string",
        })
        .help("help")
        .alias("help", "h")
        .parseAsync();

    const profile = BUILTIN_PROFILES[argv.profile];
    const analyzer = new RecipeGraphAnalyzer();
    const recipes = analyzer.loadRecipes();

    if (argv.verifyDynamic) {
        const verifier = new DynamicProbeVerifier();
        verifier.verifyAllRecipes(recipes);
    }

    const report = analyzer.analyze(profile, recipes);
    const mdContent = MarkdownReporter.generateReport(report);

    if (argv.report !== undefined && argv.report.length > 0) {
        const safeReportPath = resolveAllowedPath(argv.report);
        fs.writeFileSync(safeReportPath, mdContent, "utf8");
        console.log(`Markdown analysis report written to ${safeReportPath}`);
    } else {
        console.log(mdContent);
    }

    const hasDot = argv.dot !== undefined && argv.dot.length > 0;
    const hasSvg = argv.svg !== undefined && argv.svg.length > 0;
    if (hasDot || hasSvg) {
        const dotContent = DotFormatter.toDot(report, {
            ...(argv.op !== undefined && argv.op.length > 0 ? { rootOp: argv.op } : {}),
            includeLoopLowering: !argv.noLoopLowering,
        });

        if (hasDot && argv.dot !== undefined) {
            const safeDotPath = resolveAllowedPath(argv.dot);
            fs.writeFileSync(safeDotPath, dotContent, "utf8");
            console.log(`DOT graph written to ${safeDotPath}`);
        }

        if (hasSvg && argv.svg !== undefined) {
            const safeSvgPath = resolveAllowedPath(argv.svg);
            const svgContent = await graphviz.layout(dotContent, "svg", "dot");
            fs.writeFileSync(safeSvgPath, svgContent, "utf8");
            console.log(`SVG diagram rendered to ${safeSvgPath}`);
        }
    }
}

const entryArg = process.argv.length > 1 ? process.argv[1] : "";
const isDirectIndexRun = entryArg.endsWith("index.js") || entryArg.endsWith("index.ts");

if (isDirectIndexRun) {
    runCli().catch((err) => {
        console.error(err);
        process.exit(1);
    });
}
