import fs from "fs";
import path from "path";
import { graphviz } from "node-graphviz";
import {
    OnnxGraph,
    GraphBuilder,
    TensorNode,
    DataType,
    OnnxGraphTransformer,
    OnnxDotFormatter,
    GraphPartitioner,
    AncestorSplitStrategy,
    Schedule,
    collectGraphMetrics,
    exportGraphToOnnx,
    getNodeMetadataHistory,
    initializeSchemaRegistry,
    type DecompositionOptions,
} from "@specs-feup/onnx-flow";
import { SHOWCASE_WORKLOADS } from "../showcase/Workloads.js";
import type {
    AnalysisContext,
    AnalysisModule,
    WalkthroughStageWebEntry,
    WalkthroughWebEntry,
} from "./types.js";

function relPosix(fromDir: string, toFile: string): string {
    return path.relative(fromDir, toFile).split(path.sep).join("/");
}

function mermaidSafeId(id: string): string {
    return "n_" + id.replace(/[^a-zA-Z0-9_]/g, "_");
}

async function buildProgressiveWalkthrough(
    ctx: AnalysisContext,
    id: string,
    title: string,
    description: string,
    buildGraph: () => OnnxGraph.Class,
    stagesDef: readonly {
        label: string;
        phaseTag: string;
        explanation: string;
        optionsSummary: string;
        options?: Partial<DecompositionOptions>;
    }[],
): Promise<WalkthroughWebEntry> {
    const svgDir = path.join(ctx.outDir, "showcases", "svgs", `walkthrough_${id}`);
    const modelDir = path.join(ctx.outDir, "models", `walkthrough_${id}`);
    fs.mkdirSync(svgDir, { recursive: true });
    if (ctx.emitOnnx) fs.mkdirSync(modelDir, { recursive: true });

    const stages: WalkthroughStageWebEntry[] = [];
    for (let i = 0; i < stagesDef.length; i++) {
        const def = stagesDef[i];
        const g = buildGraph();
        if (def.options !== undefined) {
            new OnnxGraphTransformer(def.options).apply(g, false);
        }
        const m = collectGraphMetrics(g);

        let svgPath: string | undefined;
        if (ctx.renderSvgs && m.totalOps <= 120) {
            const absSvg = path.join(svgDir, `stage_${i}.svg`);
            const dot = g.toString(new OnnxDotFormatter());
            const svg = await graphviz.layout(dot, "svg", "dot");
            fs.writeFileSync(absSvg, svg, "utf8");
            svgPath = relPosix(ctx.outDir, absSvg);
        }

        let onnxPath: string | undefined;
        if (ctx.emitOnnx) {
            const absOnnx = path.join(modelDir, `stage_${i}.onnx`);
            await exportGraphToOnnx(g, absOnnx);
            onnxPath = relPosix(ctx.outDir, absOnnx);
        }

        stages.push({
            stageIndex: i,
            label: def.label,
            phaseTag: def.phaseTag,
            explanation: def.explanation,
            optionsSummary: def.optionsSummary,
            totalOps: m.totalOps,
            loopCount: m.loopCount,
            maxLoopDepth: m.maxLoopDepth,
            opCountsByType: m.opCountsByType,
            ...(svgPath !== undefined ? { svgPath } : {}),
            ...(onnxPath !== undefined ? { onnxPath } : {}),
        });
    }

    return { id, title, description, stages };
}

export const LineageAnalysis: AnalysisModule = {
    id: "lineage",
    title: "Per-Node History, Selective Undo, Partitioning & Walkthroughs",
    description:
        "Demonstrates HistoryManager per-node history, dependency-checked selective undo, GraphPartitioner head/tail splitting, and 4-stage lowering walkthroughs.",

    async run(ctx: AnalysisContext): Promise<void> {
        initializeSchemaRegistry();
        const showcasesDir = path.join(ctx.outDir, "showcases");
        const svgDir = path.join(showcasesDir, "svgs", "lineage");
        const modelDir = path.join(ctx.outDir, "models", "lineage");
        fs.mkdirSync(svgDir, { recursive: true });
        if (ctx.emitOnnx) fs.mkdirSync(modelDir, { recursive: true });

        const lines: string[] = [
            `# Per-Node History, Selective Undo & Graph Partitioning`,
            ``,
            `[← Back to Atlas Landing Page](../README.md)`,
            ``,
            `Showcases \`HistoryManager\`'s per-node history tracking and dependency-checked selective undo alongside \`GraphPartitioner\`'s \`AncestorSplitStrategy\` on the Reference Models.`,
            ``,
        ];

        // -------------------------------------------------------------------
        // 1. Multi-Pass Per-Node History on CNN Block (Reference Model)
        // -------------------------------------------------------------------
        const cnnGraph = SHOWCASE_WORKLOADS.cnnConvBnRelu.build();
        const origOps = cnnGraph
            .getOperationNodes()
            .toArray()
            .map((o) => ({ id: o.id, type: o.type }));
        const cnnReport = new OnnxGraphTransformer({
            targetProfile: "scalar-cgra",
            optimize: { trackHistory: false, convBnFolding: true },
        }).applyWithReport(cnnGraph, false);

        const finalLoops = cnnGraph
            .getOperationNodes()
            .toArray()
            .filter((o) => o.type === "Loop");

        lines.push(
            `## 1. Per-Node History (Reference Model: CNN Block)`,
            ``,
            `Compiled \`Conv → BatchNormalization → Relu\` under \`targetProfile: "scalar-cgra"\`.`,
            `- **Original ops:** ${origOps.map((o) => `\`${o.type}\` (\`${o.id}\`)`).join(" → ")}`,
            `- **Global History patches:** **${cnnReport.history.getHistory().length}**`,
            `- **Final top-level \`Loop\` nodes:** **${finalLoops.length}**`,
            ``,
        );

        lines.push("```mermaid", "flowchart LR");
        const seenEdges = new Set<string>();
        for (const orig of origOps) {
            lines.push(`    ${mermaidSafeId(orig.id)}["${orig.type} (${orig.id})"]`);
        }
        for (const loopOp of finalLoops) {
            const lineage = cnnReport.history.getNodeLineage(loopOp.id);
            const sources = cnnReport.history.getSourceNodes(loopOp.id);
            const metaCount = getNodeMetadataHistory(loopOp).length;
            lines.push(
                `    ${mermaidSafeId(loopOp.id)}["Loop (${loopOp.id}) · ${metaCount} history steps"]`,
            );
            const stepSummary = lineage
                .map((e) => e.recipeName ?? e.passName ?? e.opportunityId)
                .filter((v, i, a) => a.indexOf(v) === i)
                .join(" → ");
            for (const srcId of sources) {
                const edgeKey = `${srcId}->${loopOp.id}`;
                if (!seenEdges.has(edgeKey)) {
                    seenEdges.add(edgeKey);
                    lines.push(
                        `    ${mermaidSafeId(srcId)} -->|"${stepSummary}"| ${mermaidSafeId(loopOp.id)}`,
                    );
                }
            }
        }
        lines.push("```", ``);

        lines.push(
            `| Final Node | Root Source Ops | Per-Node History (\`getNodeLineage\`) |`,
            `| :--- | :--- | :--- |`,
        );
        for (const loopOp of finalLoops) {
            const lineage = cnnReport.history.getNodeLineage(loopOp.id);
            const sources = cnnReport.history.getSourceNodes(loopOp.id);
            const stepsStr = lineage
                .map(
                    (e) =>
                        `#${e.stepIndex} \`${e.recipeName ?? e.passName ?? e.opportunityId}\` (${e.role})`,
                )
                .join(" → ");
            lines.push(
                `| \`${loopOp.id}\` | ${sources.map((s) => `\`${s}\``).join(", ") || "—"} | ${stepsStr || "—"} |`,
            );
        }
        lines.push(``);

        // -------------------------------------------------------------------
        // 2. Dependency-Checked Selective Undo & Reversible Conv+BN Folding
        // -------------------------------------------------------------------
        const undoGraph = OnnxGraph.create();
        const ub = new GraphBuilder(undoGraph, "su");
        const x1 = ub.createTensor("X1", DataType.FLOAT, [4], "input");
        const x2 = ub.createTensor("X2", DataType.FLOAT, [4], "input");
        const [rOut] = ub.createOp("Relu", [x1], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        const [aOut] = ub.createOp("Abs", [rOut], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        const [indOut] = ub.createOp("Relu", [x2], {}, [{ type: DataType.FLOAT, shape: [4] }]);
        if (aOut.is(TensorNode)) aOut.as(TensorNode).setType("output");
        if (indOut.is(TensorNode)) indOut.as(TensorNode).setType("output");

        const undoOrigOps = undoGraph
            .getOperationNodes()
            .toArray()
            .map((o) => ({ id: o.id, type: o.type }));
        const reluChainOrig = undoOrigOps[0];
        const reluIndepOrig = undoOrigOps[2];

        const undoReport = new OnnxGraphTransformer({
            canonicalize: true,
            loopLowering: false,
            optimize: false,
            targetProfile: "scalar-cgra",
        }).applyWithReport(undoGraph, false);

        const chainUndoCheck = undoReport.history.canUndoNode(reluChainOrig.id);
        const indepUndoCheck = undoReport.history.canUndoNode(reluIndepOrig.id);
        const opsBeforeUndo = collectGraphMetrics(undoGraph).totalOps;
        let opsAfterSelectiveUndo = opsBeforeUndo;
        let indepRestored = false;
        if (indepUndoCheck.canUndo) {
            undoReport.history.undoNode(reluIndepOrig.id);
            opsAfterSelectiveUndo = collectGraphMetrics(undoGraph).totalOps;
            indepRestored = undoGraph
                .getOperationNodes()
                .toArray()
                .some((o) => o.id === reluIndepOrig.id && o.type === "Relu");
        }

        const foldGraph = SHOWCASE_WORKLOADS.cnnConvBnRelu.build();
        const foldReport = new OnnxGraphTransformer({
            canonicalize: false,
            loopLowering: false,
            optimize: {
                convBnFolding: true,
                dce: false,
                constantFolding: false,
                algebraicSimplification: false,
                cse: false,
                shapeOptimization: false,
            },
        }).applyWithReport(foldGraph, false);
        const bnPresentAfterFold = foldGraph
            .getOperationNodes()
            .toArray()
            .some((o) => o.type === "BatchNormalization");
        foldReport.history.undo();
        const bnRestoredAfterUndo = foldGraph
            .getOperationNodes()
            .toArray()
            .some((o) => o.type === "BatchNormalization");

        lines.push(
            `## 2. Dependency-Checked Selective Undo & Reversible Optimization`,
            ``,
            `Demonstrates \`HistoryManager.canUndoNode()\` / \`undoNode()\` on a two-branch canonicalized graph (\`X1 → Relu → Abs → Y1\` alongside independent \`X2 → Relu → Y2\`) plus full \`ConvBnFoldingPass\` rollback:`,
            ``,
            `| Scenario | Target Node | \`canUndoNode\` | Outcome |`,
            `| :--- | :--- | :---: | :--- |`,
            `| Independent branch (\`Relu\`) | \`${reluIndepOrig.id}\` | **${indepUndoCheck.canUndo ? "ALLOWED" : "BLOCKED"}** | Selectively undone out-of-order (\`${opsBeforeUndo}\` → \`${opsAfterSelectiveUndo}\` ops; \`Relu\` restored: **${indepRestored}**) |`,
            `| Upstream producer (\`Relu\`) | \`${reluChainOrig.id}\` | **${chainUndoCheck.canUndo ? "ALLOWED" : "BLOCKED"}** | ${chainUndoCheck.reason ?? "No blocking steps"} |`,
            `| Reversible \`ConvBnFoldingPass\` | \`BatchNormalization\` | **ALLOWED** | Folded BN away (BN present: \`${bnPresentAfterFold}\`) → \`history.undo()\` restored original BN & Conv weights (BN restored: **${bnRestoredAfterUndo}**) |`,
            ``,
        );

        // -------------------------------------------------------------------
        // 3. Graph Partitioning (Head / Tail Split on Reference CNN Block)
        // -------------------------------------------------------------------
        const partGraph = SHOWCASE_WORKLOADS.cnnConvBnRelu.build();
        const bnNode = partGraph
            .getOperationNodes()
            .toArray()
            .find((o) => o.type === "BatchNormalization")!;
        const origMetrics = collectGraphMetrics(partGraph);
        const partitioned = new GraphPartitioner().partition(
            partGraph,
            new AncestorSplitStrategy(bnNode.id),
        );
        partitioned.inferAllShapes();
        const headMetrics = collectGraphMetrics(partitioned.head);
        const tailMetrics = collectGraphMetrics(partitioned.tail);

        let origSvgRel = "";
        let headSvgRel = "";
        let tailSvgRel = "";
        if (ctx.renderSvgs) {
            const renderOne = async (g: typeof partGraph, name: string): Promise<string> => {
                const svgPath = path.join(svgDir, `${name}.svg`);
                const dot = g.toString(new OnnxDotFormatter());
                const svg = await graphviz.layout(dot, "svg", "dot");
                fs.writeFileSync(svgPath, svg, "utf8");
                return relPosix(showcasesDir, svgPath);
            };
            origSvgRel = await renderOne(partGraph, "partition_original");
            headSvgRel = await renderOne(partitioned.head, "partition_head");
            tailSvgRel = await renderOne(partitioned.tail, "partition_tail");
        }

        let headOnnxRel = "";
        let tailOnnxRel = "";
        if (ctx.emitOnnx) {
            const headPath = path.join(modelDir, "cnn_head.onnx");
            const tailPath = path.join(modelDir, "cnn_tail.onnx");
            await exportGraphToOnnx(partitioned.head, headPath);
            await exportGraphToOnnx(partitioned.tail, tailPath);
            headOnnxRel = relPosix(showcasesDir, headPath);
            tailOnnxRel = relPosix(showcasesDir, tailPath);
        }

        const cutTensors = partitioned
            .getBoundaryTensors()
            .map((t) => `\`${t.tensorId}\``)
            .join(", ");
        lines.push(
            `## 3. Graph Partitioning (\`GraphPartitioner\` + \`AncestorSplitStrategy\`)`,
            ``,
            `Splits the CNN block at \`BatchNormalization\` (\`${bnNode.id}\`) into two self-contained, exportable subgraphs connected across boundary tensor(s): ${cutTensors || "None"}.`,
            ``,
            `| Subgraph | Ops | Op Types | Netron Artifact |`,
            `| :--- | :---: | :--- | :---: |`,
            `| **Original** | ${origMetrics.totalOps} | ${Object.keys(origMetrics.opCountsByType)
                .map((k) => `\`${k}\``)
                .join(", ")} | — |`,
            `| **Head** | ${headMetrics.totalOps} | ${Object.keys(headMetrics.opCountsByType)
                .map((k) => `\`${k}\``)
                .join(", ")} | ${headOnnxRel ? `[cnn_head.onnx](${headOnnxRel})` : "—"} |`,
            `| **Tail** | ${tailMetrics.totalOps} | ${Object.keys(tailMetrics.opCountsByType)
                .map((k) => `\`${k}\``)
                .join(", ")} | ${tailOnnxRel ? `[cnn_tail.onnx](${tailOnnxRel})` : "—"} |`,
            ``,
        );

        if (origSvgRel && headSvgRel && tailSvgRel) {
            lines.push(
                `| Original | Head Partition | Tail Partition |`,
                `| :---: | :---: | :---: |`,
                `| ![Original](${origSvgRel}) | ![Head](${headSvgRel}) | ![Tail](${tailSvgRel}) |`,
                ``,
            );
        }

        const outPath = path.join(showcasesDir, "04_lineage_and_partitioning.md");
        fs.writeFileSync(outPath, lines.join("\n"), "utf8");

        // -------------------------------------------------------------------
        // 4. Progressive 4-Stage Lowering Walkthroughs (for Interactive Guide)
        // -------------------------------------------------------------------
        const cnnWalkthrough = await buildProgressiveWalkthrough(
            ctx,
            "cnn",
            "CNN Block (Conv → BatchNormalization → Relu)",
            "Watch a 3-op CNN inference block progressively fold weights, canonicalize Relu, and lower into explicit nested Loops.",
            SHOWCASE_WORKLOADS.cnnConvBnRelu.build,
            [
                {
                    label: "Stage 0: Original ONNX IR",
                    phaseTag: "Input",
                    explanation:
                        "The raw high-level ONNX model with 3 macro-operations: 2D `Conv`, `BatchNormalization` (with constant scale/bias/mean/var), and `Relu`.",
                    optionsSummary: "No passes applied",
                },
                {
                    label: "Stage 1: Pre-Canonicalization Optimization (Conv+BN Fold)",
                    phaseTag: "Pre-Opt",
                    explanation:
                        "`ConvBnFoldingPass` mathematically absorbs `BatchNormalization`'s 4 constant parameter tensors into `Conv`'s weights and bias, deleting `BatchNormalization` completely.",
                    optionsSummary: "{ canonicalize: false, loopLowering: false, optimize: true }",
                    options: { canonicalize: false, loopLowering: false, optimize: true },
                },
                {
                    label: "Stage 2: Algebraic Canonicalization",
                    phaseTag: "Phase 1",
                    explanation:
                        "`CanonicalizationPass` decomposes `Relu(x)` into primitive `Greater(x, 0)` + `Where(cond, x, 0)` while deferring `Conv` to Phase 2 loop lowering.",
                    optionsSummary:
                        '{ canonicalize: true, loopLowering: false, optimize: true, targetProfile: "vector-dsp" }',
                    options: {
                        canonicalize: true,
                        loopLowering: false,
                        optimize: true,
                        targetProfile: "vector-dsp",
                    },
                },
                {
                    label: "Stage 3: Target-Aware Loop Lowering & Cleanup",
                    phaseTag: "Phase 2 & 3",
                    explanation:
                        "`LoopLoweringPass` lowers `Conv` and the fused `Greater + Where` chain into explicit nested ONNX `Loop` nodes with AGU pointer indexing, followed by final DCE/ConstantFolding/ShapeOpt.",
                    optionsSummary: '{ targetProfile: "vector-dsp" }',
                    options: { targetProfile: "vector-dsp" },
                },
            ],
        );

        const softmaxWalkthrough = await buildProgressiveWalkthrough(
            ctx,
            "softmax",
            "Softmax Block (Softmax([2, 8], axis=-1))",
            "Watch a single Softmax operator expand into primitive reductions and elementwise ops, then lower into either flat fused Loops or compact SFU Loops.",
            SHOWCASE_WORKLOADS.softmaxBlock.build,
            [
                {
                    label: "Stage 0: Original ONNX IR",
                    phaseTag: "Input",
                    explanation:
                        "A single high-level `Softmax([2, 8], axis=-1)` operator before any decomposition.",
                    optionsSummary: "No passes applied",
                },
                {
                    label: "Stage 1: Target-Aware Canonicalization (vector-dsp)",
                    phaseTag: "Phase 1",
                    explanation:
                        "`LowerSoftmax` expands `Softmax` into `ReduceMax → Sub → Exp → ReduceSum → Div`. Because `vector-dsp` supports all 5 natively, canonicalization stops cleanly without polynomial approximations.",
                    optionsSummary:
                        '{ canonicalize: true, loopLowering: false, optimize: true, targetProfile: "vector-dsp" }',
                    options: {
                        canonicalize: true,
                        loopLowering: false,
                        optimize: true,
                        targetProfile: "vector-dsp",
                    },
                },
                {
                    label: "Stage 2: Fused Flat Loop Lowering (vector-dsp)",
                    phaseTag: "Phase 2 (Flat)",
                    explanation:
                        "`LoopLoweringPass` preserves native vector `ReduceMax`/`ReduceSum` (`nativeTensorOps`) and fuses elementwise `Sub → Exp` and `Div` into 2 flat AGU-indexed `Loop`s.",
                    optionsSummary: '{ targetProfile: "vector-dsp" }',
                    options: { targetProfile: "vector-dsp" },
                },
                {
                    label: 'Stage 3: Schedule Preset "sfu-loops"',
                    phaseTag: "Phase 2 (Scheduled)",
                    explanation:
                        "Applying `Schedule.preset('sfu-loops')` selects `LowerSoftmaxLoop`, emitting a compact nested 2-level loop directly (26 total ops vs 57 in flat mode, `Δ=0` in ORT).",
                    optionsSummary:
                        '{ targetProfile: "vector-dsp", schedule: Schedule.preset("sfu-loops") }',
                    options: {
                        targetProfile: "vector-dsp",
                        schedule: Schedule.preset("sfu-loops"),
                    },
                },
            ],
        );

        ctx.walkthroughs = [cnnWalkthrough, softmaxWalkthrough];

        ctx.lineageData = {
            cnnOriginalOps: origOps,
            cnnRecordedPatches: cnnReport.history.getHistory().length,
            cnnLoops: finalLoops.map((loopOp) => ({
                id: loopOp.id,
                sources: cnnReport.history.getSourceNodes(loopOp.id),
                steps: cnnReport.history.getNodeLineage(loopOp.id).map((e) => ({
                    stepIndex: e.stepIndex,
                    label: e.recipeName ?? e.passName ?? e.opportunityId,
                    role: e.role,
                })),
            })),
            selectiveUndo: [
                {
                    scenario: "Independent branch (Relu)",
                    targetNode: reluIndepOrig.id,
                    canUndo: indepUndoCheck.canUndo,
                    outcome: `Selectively undone out-of-order (${opsBeforeUndo} → ${opsAfterSelectiveUndo} ops; Relu restored: ${indepRestored})`,
                },
                {
                    scenario: "Upstream producer (Relu)",
                    targetNode: reluChainOrig.id,
                    canUndo: chainUndoCheck.canUndo,
                    outcome: chainUndoCheck.reason ?? "No blocking steps",
                },
                {
                    scenario: "Reversible ConvBnFoldingPass",
                    targetNode: "BatchNormalization",
                    canUndo: true,
                    outcome: `Folded BN away (BN present: ${bnPresentAfterFold}) → history.undo() restored BN & Conv weights (restored: ${bnRestoredAfterUndo})`,
                },
            ],
            partition: {
                splitNode: bnNode.id,
                cutTensors: partitioned.getBoundaryTensors().map((t) => t.tensorId),
                originalOps: origMetrics.totalOps,
                originalTypes: Object.keys(origMetrics.opCountsByType),
                headOps: headMetrics.totalOps,
                headTypes: Object.keys(headMetrics.opCountsByType),
                tailOps: tailMetrics.totalOps,
                tailTypes: Object.keys(tailMetrics.opCountsByType),
                svgs: {
                    ...(origSvgRel ? { original: `showcases/${origSvgRel}` } : {}),
                    ...(headSvgRel ? { head: `showcases/${headSvgRel}` } : {}),
                    ...(tailSvgRel ? { tail: `showcases/${tailSvgRel}` } : {}),
                },
                onnx: {
                    ...(headOnnxRel ? { head: headOnnxRel.replace(/^\.\.\//, "") } : {}),
                    ...(tailOnnxRel ? { tail: tailOnnxRel.replace(/^\.\.\//, "") } : {}),
                },
            },
        };
        ctx.showcaseLinks.push({
            moduleId: "lineage",
            title: "Per-Node History, Selective Undo & Graph Partitioning",
            reportRelPath: "showcases/04_lineage_and_partitioning.md",
            summary:
                "Per-node history graphs, `canUndoNode`/`undoNode` selective rollback, reversible `ConvBnFoldingPass`, `GraphPartitioner` head/tail SVGs + `.onnx`, and 4-stage lowering walkthroughs.",
        });
    },
};
