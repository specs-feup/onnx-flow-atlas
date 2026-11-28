import {
    OnnxGraph,
    GraphBuilder,
    TensorNode,
    DataType,
    makeTensorProto,
    scalarFloat,
} from "@specs-feup/onnx-flow";

export interface ShowcaseWorkload {
    readonly id: string;
    readonly title: string;
    readonly description: string;
    readonly build: () => OnnxGraph.Class;
}

/**
 * Curated catalog of representative neural-network workloads shared across
 * Atlas showcase analyses (`targets`, `optimizations`, `schedules`, `lineage`).
 * Reusing the same recognizable models makes cross-feature comparisons intuitive.
 */
export const SHOWCASE_WORKLOADS = {
    cnnConvBnRelu: {
        id: "cnn_conv_bn_relu",
        title: "CNN Block (`Conv → BatchNormalization → Relu`)",
        description:
            "Classic 2D inference conv block with static weights and BN parameters — ideal for showcasing Conv+BN weight folding, canonicalization, loop lowering, per-node lineage, and graph partitioning.",
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "cnn");
            const x = b.createTensor("X", DataType.FLOAT, [1, 2, 4, 4], "input");
            const w = b.createConstant(
                "W",
                makeTensorProto(
                    DataType.FLOAT,
                    [2, 2, 3, 3],
                    Array.from({ length: 36 }, (_, i) => ((i % 7) - 3) * 0.1),
                ),
            );
            const bias = b.createConstant("B", makeTensorProto(DataType.FLOAT, [2], [0.1, -0.2]));
            const scale = b.createConstant(
                "BN_scale",
                makeTensorProto(DataType.FLOAT, [2], [1.2, 0.8]),
            );
            const bnB = b.createConstant(
                "BN_bias",
                makeTensorProto(DataType.FLOAT, [2], [0.05, -0.05]),
            );
            const mean = b.createConstant(
                "BN_mean",
                makeTensorProto(DataType.FLOAT, [2], [0.2, -0.1]),
            );
            const variance = b.createConstant(
                "BN_var",
                makeTensorProto(DataType.FLOAT, [2], [0.9, 1.1]),
            );

            const [convOut] = b.createOp(
                "Conv",
                [x, w, bias],
                { kernel_shape: [3, 3], strides: [1, 1], pads: [1, 1, 1, 1] },
                [{ type: DataType.FLOAT, shape: [1, 2, 4, 4] }],
            );
            const [bnOut] = b.createOp(
                "BatchNormalization",
                [convOut, scale, bnB, mean, variance],
                { epsilon: 1e-5 },
                [{ type: DataType.FLOAT, shape: [1, 2, 4, 4] }],
            );
            const [reluOut] = b.createOp("Relu", [bnOut], {}, [
                { type: DataType.FLOAT, shape: [1, 2, 4, 4] },
            ]);
            if (reluOut.is(TensorNode)) reluOut.as(TensorNode).setType("output");
            return g;
        },
    },

    redundantGraph: {
        id: "redundant_opt_graph",
        title: "Optimization Stress Graph (Constants + Identities + CSE + Dead Branch)",
        description:
            "Combines a foldable constant subgraph, algebraic identities (`x + 0`, `x * 1`), duplicate pure computations (CSE), a redundant `Identity`, and an unused dead branch (DCE) so every optimization pass's exact impact is visible.",
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "opt");
            const x = b.createTensor("X", DataType.FLOAT, [2, 4], "input");
            const c1 = b.createConstant("c1", makeTensorProto(DataType.FLOAT, [2, 4], [1, 2, 3, 4, 1, 2, 3, 4]));
            const c2 = b.createConstant("c2", makeTensorProto(DataType.FLOAT, [2, 4], [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]));
            const zero = b.createConstant("zero", scalarFloat(0));
            const one = b.createConstant("one", scalarFloat(1));

            // 1. Constant-foldable subgraph: Add(c1, c2) -> Mul(_, c2)
            const [cfAdd] = b.createOp("Add", [c1, c2], {}, [{ type: DataType.FLOAT, shape: [2, 4] }]);
            const [cfMul] = b.createOp("Mul", [cfAdd, c2], {}, [{ type: DataType.FLOAT, shape: [2, 4] }]);

            // 2. Algebraic identities: (x + 0) * 1
            const [xPlus0] = b.createOp("Add", [x, zero], {}, [{ type: DataType.FLOAT, shape: [2, 4] }]);
            const [xTimes1] = b.createOp("Mul", [xPlus0, one], {}, [{ type: DataType.FLOAT, shape: [2, 4] }]);

            // 3. Redundant Identity (ShapeOptimization)
            const [idOut] = b.createOp("Identity", [xTimes1], {}, [{ type: DataType.FLOAT, shape: [2, 4] }]);

            // 4. Duplicate pure ops (CSE): two identical Add(idOut, cfMul)
            const [dupA] = b.createOp("Add", [idOut, cfMul], {}, [{ type: DataType.FLOAT, shape: [2, 4] }]);
            const [dupB] = b.createOp("Add", [idOut, cfMul], {}, [{ type: DataType.FLOAT, shape: [2, 4] }]);
            const [y] = b.createOp("Mul", [dupA, dupB], {}, [{ type: DataType.FLOAT, shape: [2, 4] }]);

            // 5. Dead unused branch (DCE)
            const [dead1] = b.createOp("Sub", [x, c1], {}, [{ type: DataType.FLOAT, shape: [2, 4] }]);
            b.createOp("Mul", [dead1, c2], {}, [{ type: DataType.FLOAT, shape: [2, 4] }]);

            if (y.is(TensorNode)) y.as(TensorNode).setType("output");
            return g;
        },
    },

    softmaxBlock: {
        id: "softmax_2x8",
        title: "Softmax (`[2, 8], axis=-1`)",
        description:
            "Compact non-linear reduction block illustrating the dramatic difference between scalar-CGRA approximations, vector-DSP native ops, `exactOnly`, SFU loop recipes, and scan_outputs vs carry tensors.",
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "sm");
            const x = b.createTensor("X", DataType.FLOAT, [2, 8], "input");
            const [y] = b.createOp("Softmax", [x], { axis: -1 }, [
                { type: DataType.FLOAT, shape: [2, 8] },
            ]);
            if (y.is(TensorNode)) y.as(TensorNode).setType("output");
            return g;
        },
    },

    mixedPrecisionMlp: {
        id: "mixed_precision_mlp",
        title: "Mixed-Precision MLP (`INT8 MatMul → Cast → FP32 MatMul → Relu`)",
        description:
            "Showcases dtype-aware `TargetProfile.nativeOpDataTypes`: an INT8 NPU profile keeps `INT8 MatMul` native while still lowering `FP32 MatMul` and `Relu` into scalar loops.",
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "mix");
            const xInt8 = b.createTensor("X_i8", DataType.INT8, [2, 4], "input");
            const w1Int8 = b.createConstant(
                "W1_i8",
                makeTensorProto(DataType.INT8, [4, 4], [1, 0, -1, 1, 0, 1, 1, -1, 1, -1, 0, 1, -1, 1, 0, 1]),
            );
            const w2Fp32 = b.createConstant(
                "W2_f32",
                makeTensorProto(
                    DataType.FLOAT,
                    [4, 3],
                    [0.2, -0.1, 0.3, -0.2, 0.4, 0.1, 0.1, 0.2, -0.3, 0.3, -0.2, 0.2],
                ),
            );
            const [mm1] = b.createOp("MatMul", [xInt8, w1Int8], {}, [
                { type: DataType.INT8, shape: [2, 4] },
            ]);
            const [casted] = b.createOp("Cast", [mm1], { to: DataType.FLOAT }, [
                { type: DataType.FLOAT, shape: [2, 4] },
            ]);
            const [mm2] = b.createOp("MatMul", [casted, w2Fp32], {}, [
                { type: DataType.FLOAT, shape: [2, 3] },
            ]);
            const [out] = b.createOp("Relu", [mm2], {}, [{ type: DataType.FLOAT, shape: [2, 3] }]);
            if (out.is(TensorNode)) out.as(TensorNode).setType("output");
            return g;
        },
    },

    residualFork: {
        id: "residual_skip_fork",
        title: "Residual Skip-Fork DAG (`Relu → (Sigmoid || Neg) → Add`)",
        description:
            "Diamond fork/join graph showcasing single-output vs multi-output loop fusion, `Schedule.stopAt`, `Schedule.cacheRead`, selective undo on independent branches, and graph partitioning.",
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "res");
            const x = b.createTensor("X", DataType.FLOAT, [1, 4, 4], "input");
            const [r1] = b.createOp("Relu", [x], {}, [{ type: DataType.FLOAT, shape: [1, 4, 4] }]);
            const [s1] = b.createOp("Sigmoid", [r1], {}, [{ type: DataType.FLOAT, shape: [1, 4, 4] }]);
            const [n1] = b.createOp("Neg", [r1], {}, [{ type: DataType.FLOAT, shape: [1, 4, 4] }]);
            const [addOut] = b.createOp("Add", [s1, n1], {}, [
                { type: DataType.FLOAT, shape: [1, 4, 4] },
            ]);
            if (addOut.is(TensorNode)) addOut.as(TensorNode).setType("output");
            return g;
        },
    },

    transformerBlock: {
        id: "transformer_rms_attn_swish",
        title: "Modern LLM Block (`RMSNormalization → Attention → Swish`)",
        description:
            "End-to-end modern Transformer block combining Opset 21–24 operators (`RMSNormalization`, `Attention`, `Swish`), demonstrating multi-stage lowering across targets and schedule presets.",
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "llm");
            const x = b.createTensor("X", DataType.FLOAT, [1, 2, 4, 4], "input");
            const scale = b.createConstant(
                "Scale",
                makeTensorProto(DataType.FLOAT, [4], [1, 1, 1, 1]),
            );
            const [rn] = b.createOp("RMSNormalization", [x, scale], { axis: -1, epsilon: 1e-5 }, [
                { type: DataType.FLOAT, shape: [1, 2, 4, 4] },
            ]);
            const [att] = b.createOp(
                "Attention",
                [rn, rn, rn],
                { q_num_heads: 2, kv_num_heads: 2 },
                [{ type: DataType.FLOAT, shape: [1, 2, 4, 4] }],
            );
            const [sw] = b.createOp("Swish", [att], {}, [
                { type: DataType.FLOAT, shape: [1, 2, 4, 4] },
            ]);
            if (sw.is(TensorNode)) sw.as(TensorNode).setType("output");
            return g;
        },
    },
} as const satisfies Record<string, ShowcaseWorkload>;
