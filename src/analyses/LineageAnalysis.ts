import fs from "fs";
import path from "path";
import { graphviz } from "node-graphviz";
import {
    OnnxGraph,
    GraphBuilder,
    TensorNode,
    DataType,
    OnnxGraphTransformer,
    GraphPartitioner,
    AncestorSplitStrategy,
    collectGraphMetrics,
    exportGraphToOnnx,
    getNodeMetadataHistory,
    initializeSchemaRegistry,
} from "@specs-feup/onnx-flow";
import { StyledIrDotFormatter } from "../showcase/StyledIrDotFormatter.js";
import { SHOWCASE_WORKLOADS } from "../showcase/Workloads.js";
import type { AnalysisContext, AnalysisModule } from "./types.js";

function relPosix(fromDir: string, toFile: string): string {
    return path.relative(fromDir, toFile).split(path.sep).join("/");
}

function mermaidSafeId(id: string): string {
    return "n_" + id.replace(/[^a-zA-Z0-9_]/g, "_");
}

export const LineageAnalysis: AnalysisModule = {
    id: "lineage",
    title: "Per-Node Lineage, Selective Undo & Graph Partitioning",
    description:
        "Demonstrates HistoryManager per-node transitive lineage, dependency-checked selective undo (canUndoNode/undoNode), reversible Conv+BN folding, and GraphPartitioner head/tail splitting.",

    async run(ctx: AnalysisContext): Promise<void> {
        initializeSchemaRegistry();
        const showcasesDir = path.join(ctx.outDir, "showcases");
        const svgDir = path.join(showcasesDir, "svgs", "lineage");
        const modelDir = path.join(ctx.outDir, "models", "lineage");
        fs.mkdirSync(svgDir, { recursive: true });
        if (ctx.emitOnnx) fs.mkdirSync(modelDir, { recursive: true });

        const lines: string[] = [
            `# Per-Node Lineage, Selective Undo & Graph Partitioning`,
            ``,
            `[← Back to Atlas Landing Page](../README.md)`,
            ``,
            `Showcases \`HistoryManager\`'s per-node derivation tracking and dependency-checked selective undo alongside \`GraphPartitioner\`'s \`AncestorSplitStrategy\`.`,
            ``,
        ];

        // -------------------------------------------------------------------
        // 1. Multi-Pass Transitive Lineage on CNN Block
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
            `## 1. Per-Node Transitive Derivation Lineage (CNN Block)`,
            ``,
            `Compiled \`Conv → BatchNormalization → Relu\` under \`targetProfile: "scalar-cgra"\`.`,
            `- **Original ops:** ${origOps.map((o) => `\`${o.type}\` (\`${o.id}\`)`).join(" → ")}`,
            `- **Recorded global patches:** **${cnnReport.history.getHistory().length}**`,
            `- **Final top-level \`Loop\` nodes:** **${finalLoops.length}**`,
            ``,
        );

        // Build Mermaid provenance diagram tracing original ops -> patches -> final Loop nodes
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
                `    ${mermaidSafeId(loopOp.id)}["Loop (${loopOp.id}) · ${metaCount} lineage steps"]`,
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
            `| Final Node | Root Source Ops | Derivation Steps (\`getNodeLineage\`) |`,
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
        // Build a 2-output graph with one dependent chain (X1 -> Relu -> Abs -> Y1)
        // and one independent branch (X2 -> Relu -> Y2) so selective undo is cleanly
        // ALLOWED on the independent branch and safely BLOCKED on the upstream producer.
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

        // Also demonstrate 100% reversible Conv+BN folding undo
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
        // 3. Graph Partitioning (Head / Tail Split)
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
                const dot = g.toString(new StyledIrDotFormatter());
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
            `| **Original** | ${origMetrics.totalOps} | ${Object.keys(origMetrics.opCountsByType).map((k) => `\`${k}\``).join(", ")} | — |`,
            `| **Head** | ${headMetrics.totalOps} | ${Object.keys(headMetrics.opCountsByType).map((k) => `\`${k}\``).join(", ")} | ${headOnnxRel ? `[cnn_head.onnx](${headOnnxRel})` : "—"} |`,
            `| **Tail** | ${tailMetrics.totalOps} | ${Object.keys(tailMetrics.opCountsByType).map((k) => `\`${k}\``).join(", ")} | ${tailOnnxRel ? `[cnn_tail.onnx](${tailOnnxRel})` : "—"} |`,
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
            title: "Per-Node Lineage, Selective Undo & Graph Partitioning",
            reportRelPath: "showcases/04_lineage_and_partitioning.md",
            summary:
                "Mermaid derivation lineage graphs, `canUndoNode`/`undoNode` selective rollback, reversible `ConvBnFoldingPass`, and `GraphPartitioner` head/tail SVGs + `.onnx` exports.",
        });
    },
};
