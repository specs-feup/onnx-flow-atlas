import {
    OnnxGraph,
    GraphBuilder,
    TensorNode,
    DataType,
    makeTensorProto,
    scalarFloat,
} from "@specs-feup/onnx-flow";

export type WorkloadRole = "reference" | "spotlight";

export interface ShowcaseWorkload {
    readonly id: string;
    readonly shortName: string;
    readonly role: WorkloadRole;
    readonly title: string;
    readonly description: string;
    readonly build: () => OnnxGraph.Class;
}

/**
 * Unified workload catalog shared across every Atlas showcase:
 * - **Reference Models (3 shared models)** repeated across Target Profiles, Optimizations,
 *   Schedules, and History so readers can compare how each compiler knob transforms
 *   the exact same graphs.
 * - **Extra Examples** clearly labeled specialized patterns (mixed-precision
 *   INT8/FP32, full 6-pass redundancy stress graph, modern Opset 21–24 LLM block).
 */
export const SHOWCASE_WORKLOADS = {
    // =========================================================================
    // Reference Models (shared across ALL showcase tabs)
    // =========================================================================
    cnnConvBnRelu: {
        id: "cnn_conv_bn_relu",
        shortName: "CNN Block",
        role: "reference",
        title: "CNN Block (`Conv → BatchNormalization → Relu`)",
        description:
            "Reference vision block with static Conv weights and BN parameters — demonstrates Conv+BN weight folding, target-aware lowering, loop tiling, per-node history, and graph partitioning.",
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

    softmaxBlock: {
        id: "softmax_2x8",
        shortName: "Softmax Block",
        role: "reference",
        title: "Softmax Block (`Softmax([2, 8], axis=-1)`)",
        description:
            "Reference non-linear reduction block showing the contrast between scalar-CGRA approximations, vector-DSP native math, `exactOnly`, SFU loop recipes, Pointer vs Radix indexing, and scan outputs.",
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

    residualFork: {
        id: "residual_fork",
        shortName: "Residual Fork",
        role: "reference",
        title: "Residual 2-Output Fork (`Relu → Sigmoid (Y1) || Neg (Y2)`)",
        description:
            "Reference branching DAG with a shared producer feeding two independent output branches — clearly separates single-output vs multi-output fusion (`fuseMultiOutput`), `Schedule.stopAt`, `cacheRead`, and selective undo.",
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "res");
            const x = b.createTensor("X", DataType.FLOAT, [1, 4, 4], "input");
            const [r1] = b.createOp("Relu", [x], {}, [{ type: DataType.FLOAT, shape: [1, 4, 4] }]);
            const [s1] = b.createOp("Sigmoid", [r1], {}, [
                { type: DataType.FLOAT, shape: [1, 4, 4] },
            ]);
            const [n1] = b.createOp("Neg", [r1], {}, [{ type: DataType.FLOAT, shape: [1, 4, 4] }]);
            if (s1.is(TensorNode)) s1.as(TensorNode).setType("output");
            if (n1.is(TensorNode)) n1.as(TensorNode).setType("output");
            return g;
        },
    },

    // =========================================================================
    // Feature Spotlights (specialized patterns isolating specific capabilities)
    // =========================================================================
    redundantGraph: {
        id: "redundant_opt_graph",
        shortName: "Redundant Stress Graph",
        role: "spotlight",
        title: "Optimization Stress Graph (Constants + Identities + CSE + Dead Branch)",
        description:
            "Feature Spotlight combining constant expressions, algebraic identities (`x + 0`, `x * 1`), duplicate pure ops (CSE), a redundant `Identity`, and a dead branch (DCE) so every optimization pass's exact delta is visible.",
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "opt");
            const x = b.createTensor("X", DataType.FLOAT, [2, 4], "input");
            const c1 = b.createConstant(
                "c1",
                makeTensorProto(DataType.FLOAT, [2, 4], [1, 2, 3, 4, 1, 2, 3, 4]),
            );
            const c2 = b.createConstant(
                "c2",
                makeTensorProto(DataType.FLOAT, [2, 4], [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]),
            );
            const zero = b.createConstant("zero", scalarFloat(0));
            const one = b.createConstant("one", scalarFloat(1));

            const [cfAdd] = b.createOp("Add", [c1, c2], {}, [
                { type: DataType.FLOAT, shape: [2, 4] },
            ]);
            const [cfMul] = b.createOp("Mul", [cfAdd, c2], {}, [
                { type: DataType.FLOAT, shape: [2, 4] },
            ]);

            const [xPlus0] = b.createOp("Add", [x, zero], {}, [
                { type: DataType.FLOAT, shape: [2, 4] },
            ]);
            const [xTimes1] = b.createOp("Mul", [xPlus0, one], {}, [
                { type: DataType.FLOAT, shape: [2, 4] },
            ]);

            const [idOut] = b.createOp("Identity", [xTimes1], {}, [
                { type: DataType.FLOAT, shape: [2, 4] },
            ]);

            const [dupA] = b.createOp("Add", [idOut, cfMul], {}, [
                { type: DataType.FLOAT, shape: [2, 4] },
            ]);
            const [dupB] = b.createOp("Add", [idOut, cfMul], {}, [
                { type: DataType.FLOAT, shape: [2, 4] },
            ]);
            const [y] = b.createOp("Mul", [dupA, dupB], {}, [
                { type: DataType.FLOAT, shape: [2, 4] },
            ]);

            const [dead1] = b.createOp("Sub", [x, c1], {}, [
                { type: DataType.FLOAT, shape: [2, 4] },
            ]);
            b.createOp("Mul", [dead1, c2], {}, [{ type: DataType.FLOAT, shape: [2, 4] }]);

            if (y.is(TensorNode)) y.as(TensorNode).setType("output");
            return g;
        },
    },

    mixedPrecisionMlp: {
        id: "mixed_precision_mlp",
        shortName: "Mixed-Precision MLP",
        role: "spotlight",
        title: "Mixed-Precision MLP (`INT8 MatMul → Cast → FP32 MatMul → Relu`)",
        description:
            "Feature Spotlight showcasing dtype-aware `TargetProfile.nativeOpDataTypes`: an INT8 NPU profile keeps `INT8 MatMul` native while lowering `FP32 MatMul` and `Relu` into scalar loops.",
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "mix");
            const xInt8 = b.createTensor("X_i8", DataType.INT8, [2, 4], "input");
            const w1Int8 = b.createConstant(
                "W1_i8",
                makeTensorProto(
                    DataType.INT8,
                    [4, 4],
                    [1, 0, -1, 1, 0, 1, 1, -1, 1, -1, 0, 1, -1, 1, 0, 1],
                ),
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

    transformerBlock: {
        id: "transformer_rms_attn_swish",
        shortName: "Modern LLM Block",
        role: "spotlight",
        title: "Modern LLM Block (`RMSNormalization → Attention → Swish`)",
        description:
            "Feature Spotlight combining Opset 21–24 operators (`RMSNormalization`, `Attention`, `Swish`), illustrating end-to-end scaling across hardware targets and schedule presets.",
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

    mobileNetPointwiseBlock: {
        id: "mobilenet_pointwise_residual",
        shortName: "Pointwise Residual",
        role: "spotlight",
        title: "Pointwise Residual Block (`1×1 Conv → Relu → 1×1 Conv + Skip`, Dynamic `NCHW`)",
        description:
            "Feature Spotlight demonstrating the full `hw-lowering-foundations` stack: static shape specialization (`SpecializeShapesPass`), `NCHW → NHWC` layout legalization (`LayoutLegalizationPass`), `[4, 4, 4]` matrix-tile micro-kernels (`MatrixTileLoweringPass`), `[V=4]` SIMD vector loops (`VectorLoopLoweringPass`), and `LoopSemanticMeta` annotations.",
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "mb");
            const x = b.createTensor("X", DataType.FLOAT, ["batch", 8, -1, -1], "input");
            const w1 = b.createConstant(
                "W1",
                makeTensorProto(
                    DataType.FLOAT,
                    [8, 8, 1, 1],
                    Array.from({ length: 64 }, (_, i) => ((i % 7) - 3) * 0.12),
                ),
            );
            const b1 = b.createConstant(
                "B1",
                makeTensorProto(
                    DataType.FLOAT,
                    [8],
                    Array.from({ length: 8 }, (_, i) => (i - 3) * 0.05),
                ),
            );
            const w2 = b.createConstant(
                "W2",
                makeTensorProto(
                    DataType.FLOAT,
                    [8, 8, 1, 1],
                    Array.from({ length: 64 }, (_, i) => ((i % 5) - 2) * 0.14),
                ),
            );
            const [c1] = b.createOp("Conv", [x, w1, b1], { kernel_shape: [1, 1] }, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            const [r1] = b.createOp("Relu", [c1], {}, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            const [c2] = b.createOp("Conv", [r1, w2], { kernel_shape: [1, 1] }, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            const [res] = b.createOp("Add", [c2, x], {}, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            if (res.is(TensorNode)) res.as(TensorNode).setType("output");
            return g;
        },
    },

    elementwiseFusionChain: {
        id: "elementwise_fusion_chain",
        shortName: "Fusion Pipeline",
        role: "spotlight",
        title: "Deep Elementwise Pipeline (`Add → Mul → Relu → Add → Neg → Sigmoid`, `[2, 8]`)",
        description:
            "Feature Spotlight highlighting horizontal and vertical loop fusion across a 6-op activation/skip pipeline — collapsing 6+ unfused loops into a single scalar or `[V=4]` SIMD vector `Loop` with zero intermediate materialization.",
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "fus");
            const x = b.createTensor("X", DataType.FLOAT, [2, 8], "input");
            const skip = b.createTensor("Skip", DataType.FLOAT, [2, 8], "input");
            const bias = b.createConstant(
                "Bias",
                makeTensorProto(
                    DataType.FLOAT,
                    [8],
                    [0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.15, -0.05],
                ),
            );
            const scale = b.createConstant(
                "Scale",
                makeTensorProto(DataType.FLOAT, [8], [1.2, 0.8, 1.1, 0.9, 1.3, 0.7, 1.0, 1.15]),
            );
            const [a1] = b.createOp("Add", [x, bias], {}, [
                { type: DataType.FLOAT, shape: [2, 8] },
            ]);
            const [m1] = b.createOp("Mul", [a1, scale], {}, [
                { type: DataType.FLOAT, shape: [2, 8] },
            ]);
            const [r1] = b.createOp("Relu", [m1], {}, [{ type: DataType.FLOAT, shape: [2, 8] }]);
            const [a2] = b.createOp("Add", [r1, skip], {}, [
                { type: DataType.FLOAT, shape: [2, 8] },
            ]);
            const [n1] = b.createOp("Neg", [a2], {}, [{ type: DataType.FLOAT, shape: [2, 8] }]);
            const [y] = b.createOp("Sigmoid", [n1], {}, [{ type: DataType.FLOAT, shape: [2, 8] }]);
            if (y.is(TensorNode)) y.as(TensorNode).setType("output");
            return g;
        },
    },

    nhwcSpatialBlock: {
        id: "nhwc_spatial_concat_gap",
        shortName: "NHWC Spatial Block",
        role: "spotlight",
        title: "Spatial Layout Block (`1×1 Conv → Relu → Concat → 1×1 Conv → GlobalAveragePool`)",
        description:
            "Feature Spotlight isolating `SpecializeShapesPass` and `LayoutLegalizationPass` (`NHWC`): rewrites `1×1 Conv` to `NHWC MatMul`, remaps `Concat(axis=1 → 3)`, sinks layout through `Relu` and `GlobalAveragePool → ReduceMean(axes=[1,2])`, and cancels all internal inverse transposes.",
        build: (): OnnxGraph.Class => {
            const g = OnnxGraph.create();
            const b = new GraphBuilder(g, "sp");
            const x = b.createTensor("X", DataType.FLOAT, ["batch", 4, -1, -1], "input");
            const w1 = b.createConstant(
                "W1",
                makeTensorProto(
                    DataType.FLOAT,
                    [4, 4, 1, 1],
                    Array.from({ length: 16 }, (_, i) => ((i % 7) - 3) * 0.15),
                ),
            );
            const b1 = b.createConstant(
                "B1",
                makeTensorProto(DataType.FLOAT, [4], [0.1, -0.1, 0.05, 0]),
            );
            const w2 = b.createConstant(
                "W2",
                makeTensorProto(
                    DataType.FLOAT,
                    [4, 8, 1, 1],
                    Array.from({ length: 32 }, (_, i) => ((i % 5) - 2) * 0.12),
                ),
            );
            const [c1] = b.createOp("Conv", [x, w1, b1], { kernel_shape: [1, 1] }, [
                { type: DataType.FLOAT, shape: ["batch", 4, -1, -1] },
            ]);
            const [r1] = b.createOp("Relu", [c1], {}, [
                { type: DataType.FLOAT, shape: ["batch", 4, -1, -1] },
            ]);
            const [cat] = b.createOp("Concat", [r1, c1], { axis: 1 }, [
                { type: DataType.FLOAT, shape: ["batch", 8, -1, -1] },
            ]);
            const [c2] = b.createOp("Conv", [cat, w2], { kernel_shape: [1, 1] }, [
                { type: DataType.FLOAT, shape: ["batch", 4, -1, -1] },
            ]);
            const [gap] = b.createOp("GlobalAveragePool", [c2], {}, [
                { type: DataType.FLOAT, shape: ["batch", 4, 1, 1] },
            ]);
            if (gap.is(TensorNode)) gap.as(TensorNode).setType("output");
            return g;
        },
    },
} as const satisfies Record<string, ShowcaseWorkload>;
