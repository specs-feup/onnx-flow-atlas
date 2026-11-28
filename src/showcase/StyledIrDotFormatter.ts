import {
    OnnxDotFormatter,
    OperationNode,
    TensorNode,
    ConstantNode,
    readTensorData,
    type OnnxGraph,
} from "@specs-feup/onnx-flow";

type FlowBaseNode = Parameters<typeof OnnxDotFormatter.defaultGetNodeAttrs>[0];
type FlowBaseEdge = Parameters<typeof OnnxDotFormatter.defaultGetEdgeAttrs>[0];

/**
 * Publication-ready Graphviz DOT formatter for `OnnxGraph` IR snapshots.
 * Uses a clean pastel palette with rounded op nodes, pill-shaped I/O tensors,
 * muted constants, and warm amber highlighting for `Loop` / `If` control-flow nodes.
 */
export class StyledIrDotFormatter extends OnnxDotFormatter<OnnxGraph.Class> {
    constructor(idPrefix: string = "") {
        super(
            idPrefix,
            (node: FlowBaseNode) => StyledIrDotFormatter.styledNodeAttrs(node),
            (edge: FlowBaseEdge) => StyledIrDotFormatter.styledEdgeAttrs(edge),
            undefined,
            () => ({
                rankdir: "LR",
                bgcolor: "white",
                fontname: "Helvetica, Arial, sans-serif",
                nodesep: "0.35",
                ranksep: "0.55",
                pad: "0.25",
            }),
        );
    }

    private static styledNodeAttrs(node: FlowBaseNode): Record<string, string> {
        const base: Record<string, string> = {
            fontname: "Helvetica, Arial, sans-serif",
            fontsize: "10",
            penwidth: "1.4",
            style: "filled",
        };

        if (node.is(TensorNode)) {
            const tn = node.as(TensorNode);
            const shapeStr =
                Array.isArray(tn.shape) && tn.shape.length > 0 ? `[${tn.shape.join("×")}]` : "0D";
            if (tn.type === "input") {
                return {
                    ...base,
                    shape: "ellipse",
                    fillcolor: "#DCFCE7",
                    color: "#15803D",
                    fontcolor: "#14532D",
                    label: `${tn.id}\n${shapeStr}`,
                };
            }
            if (tn.type === "output") {
                return {
                    ...base,
                    shape: "ellipse",
                    fillcolor: "#FEE2E2",
                    color: "#B91C1C",
                    fontcolor: "#7F1D1D",
                    label: `${tn.id}\n${shapeStr}`,
                };
            }
            return {
                ...base,
                shape: "ellipse",
                fillcolor: "#F8FAFC",
                color: "#94A3B8",
                fontcolor: "#475569",
                fontsize: "8",
                label: shapeStr,
            };
        }

        if (node.is(ConstantNode)) {
            const cn = node.as(ConstantNode);
            const vals = readTensorData(cn);
            const preview =
                vals && vals.length > 0
                    ? vals.length <= 4
                        ? `[${vals.map((v) => (Number.isInteger(v) ? v : Number(v.toFixed(2)))).join(", ")}]`
                        : `const[${cn.shape.join("×")}]`
                    : `const[${cn.shape.join("×")}]`;
            return {
                ...base,
                shape: "note",
                fillcolor: "#F1F5F9",
                color: "#64748B",
                fontcolor: "#334155",
                fontsize: "8",
                label: preview,
            };
        }

        if (node.is(OperationNode)) {
            const op = node.as(OperationNode);
            if (op.type === "Loop" || op.type === "If" || op.type === "Scan") {
                return {
                    ...base,
                    shape: "box",
                    style: "filled,rounded,bold",
                    fillcolor: "#FEF3C7",
                    color: "#B45309",
                    fontcolor: "#78350F",
                    label: op.type,
                };
            }
            if (
                op.type === "Gather" ||
                op.type === "ScatterElements" ||
                op.type === "Slice" ||
                op.type === "Concat" ||
                op.type === "Pad"
            ) {
                return {
                    ...base,
                    shape: "box",
                    style: "filled,rounded",
                    fillcolor: "#EDE9FE",
                    color: "#6D28D9",
                    fontcolor: "#4C1D95",
                    label: op.type,
                };
            }
            return {
                ...base,
                shape: "box",
                style: "filled,rounded",
                fillcolor: "#DBEAFE",
                color: "#1D4ED8",
                fontcolor: "#1E3A8A",
                label: op.type,
            };
        }

        return {
            ...base,
            shape: "box",
            fillcolor: "#F3F4F6",
            color: "#6B7280",
            label: node.id,
        };
    }

    private static styledEdgeAttrs(edge: FlowBaseEdge): Record<string, string> {
        const base = OnnxDotFormatter.defaultGetEdgeAttrs(edge);
        return {
            ...base,
            fontname: "Helvetica, Arial, sans-serif",
            fontsize: "8",
            color: "#64748B",
            fontcolor: "#475569",
            arrowsize: "0.7",
        };
    }
}
