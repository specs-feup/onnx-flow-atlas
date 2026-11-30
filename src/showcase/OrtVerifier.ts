import * as ort from "onnxruntime-web";
import { DataType, type OnnxGraph } from "@specs-feup/onnx-flow";

// Prevent WASM pthread worker deadlocks in Node.js / Vitest workers
ort.env.wasm.numThreads = 1;

export type OrtGraphOptLevel = "disabled" | "all";

export interface OrtRuntimeModeMetrics {
    readonly graphOptLevel: OrtGraphOptLevel;
    readonly beforeMedianMs: number;
    readonly afterMedianMs: number;
    /** `beforeMedianMs / afterMedianMs` (>1 means compiled model is faster; <1 means slower). */
    readonly speedupRatio: number;
    readonly beforeSessionCreateMs: number;
    readonly afterSessionCreateMs: number;
    readonly iterations: number;
}

export interface OrtVerificationResult {
    readonly status: "pass" | "load_pass" | "fail" | "skipped";
    readonly mode?: "equivalence" | "load_only";
    readonly maxDiff?: number;
    readonly maxRelDiff?: number;
    readonly sessionCreateMs?: number;
    readonly message?: string;
    /** Primary runtime benchmark with ORT graph optimization disabled (isolates onnx-flow). */
    readonly runtimeDisabled?: OrtRuntimeModeMetrics;
    /** Secondary runtime benchmark with ORT graph optimization "all" (end-to-end ORT reality). */
    readonly runtimeAll?: OrtRuntimeModeMetrics;
}

export interface OrtVerifyOptions {
    /** Absolute tolerance for output equivalence (default: `1e-2`). */
    readonly tol?: number;
    /** ORT graphOptimizationLevels to benchmark (default: `["disabled"]`). */
    readonly optLevels?: readonly OrtGraphOptLevel[];
    /** Untimed warmup runs per session (default: `2`). */
    readonly warmupRuns?: number;
    /** Maximum timed runs per session (default: `10`). */
    readonly maxIterations?: number;
    /** Soft wall-clock budget in ms per session (default: `300`). */
    readonly timeBudgetMs?: number;
}

export interface InputFeedOverride {
    readonly dims?: readonly number[];
    readonly fill?: "float-unit" | "token-ids" | "zeros" | "ones" | "scalar-int64" | "constant";
    readonly value?: number;
}

export interface FeedBuildOptions {
    /** Named or fallback symbolic dimension overrides (e.g., `{ batch_size: 1, seq_len: 16 }`). */
    readonly dimOverrides?: Readonly<Record<string, number>>;
    /** Per-input shape / fill overrides keyed by ONNX input tensor name. */
    readonly inputOverrides?: Readonly<Record<string, InputFeedOverride>>;
    /** Default value for unresolved symbolic dimensions (default: `2`). */
    readonly defaultSymbolicDim?: number;
}

function createSeededRng(seedStr: string): () => number {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < seedStr.length; i++) {
        h ^= seedStr.charCodeAt(i);
        h = Math.imul(h, 16777619);
    }
    return () => {
        h += 0x6d2b79f5;
        let t = Math.imul(h ^ (h >>> 15), 1 | h);
        t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function resolveConcreteDims(
    shape: readonly (number | string)[],
    options?: FeedBuildOptions,
): number[] {
    const fallback = options?.defaultSymbolicDim ?? 2;
    const overrides = options?.dimOverrides;
    return shape.map((d) => {
        if (typeof d === "number" && Number.isFinite(d) && d > 0) return d;
        if (typeof d === "string" && overrides !== undefined && d in overrides) {
            return overrides[d];
        }
        return fallback;
    });
}

function makeFeedTensor(
    dtype: DataType,
    dims: number[],
    rng: () => number,
    override?: InputFeedOverride,
): ort.Tensor | undefined {
    const len = dims.reduce((a, b) => a * b, 1) || 1;
    const fill = override?.fill;

    if (fill === "scalar-int64") {
        const arr = new BigInt64Array(len);
        arr.fill(BigInt(override?.value ?? 0));
        return new ort.Tensor("int64", arr, dims);
    }

    switch (dtype) {
        case DataType.FLOAT: {
            const arr = new Float32Array(len);
            if (fill === "zeros") {
                arr.fill(0);
            } else if (fill === "ones") {
                arr.fill(1);
            } else if (fill === "constant") {
                arr.fill(override?.value ?? 0);
            } else if (fill === "float-unit") {
                for (let i = 0; i < len; i++) {
                    arr[i] = Number((rng() * 0.5).toFixed(4));
                }
            } else {
                for (let i = 0; i < len; i++) {
                    // Keep values well-conditioned in [-1.5, 1.5]
                    arr[i] = Number(((rng() - 0.5) * 3.0).toFixed(4));
                }
            }
            return new ort.Tensor("float32", arr, dims);
        }
        case DataType.DOUBLE: {
            const arr = new Float64Array(len);
            if (fill === "zeros") {
                arr.fill(0);
            } else if (fill === "ones") {
                arr.fill(1);
            } else {
                for (let i = 0; i < len; i++) arr[i] = (rng() - 0.5) * 3.0;
            }
            return new ort.Tensor("float64", arr, dims);
        }
        case DataType.INT64: {
            const arr = new BigInt64Array(len);
            if (fill === "zeros") {
                arr.fill(0n);
            } else if (fill === "ones") {
                arr.fill(1n);
            } else if (fill === "token-ids") {
                const vocabCap = override?.value ?? 1000;
                for (let i = 0; i < len; i++) {
                    arr[i] = BigInt(1 + Math.floor(rng() * Math.max(2, vocabCap - 1)));
                }
            } else {
                for (let i = 0; i < len; i++) arr[i] = BigInt(Math.floor(rng() * 4));
            }
            return new ort.Tensor("int64", arr, dims);
        }
        case DataType.INT32: {
            const arr = new Int32Array(len);
            if (fill === "zeros") {
                arr.fill(0);
            } else if (fill === "ones") {
                arr.fill(1);
            } else if (fill === "token-ids") {
                const vocabCap = override?.value ?? 1000;
                for (let i = 0; i < len; i++) {
                    arr[i] = 1 + Math.floor(rng() * Math.max(2, vocabCap - 1));
                }
            } else {
                for (let i = 0; i < len; i++) arr[i] = Math.floor(rng() * 8) - 4;
            }
            return new ort.Tensor("int32", arr, dims);
        }
        case DataType.INT8: {
            const arr = new Int8Array(len);
            for (let i = 0; i < len; i++) arr[i] = Math.floor(rng() * 9) - 4;
            return new ort.Tensor("int8", arr, dims);
        }
        case DataType.UINT8: {
            const arr = new Uint8Array(len);
            for (let i = 0; i < len; i++) arr[i] = Math.floor(rng() * 8);
            return new ort.Tensor("uint8", arr, dims);
        }
        case DataType.BOOL: {
            const arr = new Uint8Array(len);
            for (let i = 0; i < len; i++) arr[i] = rng() > 0.5 ? 1 : 0;
            return new ort.Tensor("bool", arr, dims);
        }
        default:
            return undefined;
    }
}

/**
 * Generates deterministic ONNX Runtime input feeds directly from `graph`'s
 * top-level input `TensorNode`s, honoring optional symbolic dimension and fill overrides.
 */
export function buildDeterministicFeeds(
    graph: OnnxGraph.Class,
    seedKey: string,
    options?: FeedBuildOptions,
): Record<string, ort.Tensor> | undefined {
    const rng = createSeededRng(seedKey);
    const feeds: Record<string, ort.Tensor> = {};
    for (const tn of graph.getTensorNodes()) {
        if (tn.type !== "input") continue;
        const override = options?.inputOverrides?.[tn.id];
        const dims =
            override?.dims !== undefined
                ? [...override.dims]
                : resolveConcreteDims(tn.shape as (number | string)[], options);
        const tensor = makeFeedTensor(tn.literalType, dims, rng, override);
        if (tensor === undefined) return undefined;
        feeds[tn.id] = tensor;
    }
    return feeds;
}

function computeMedian(values: readonly number[]): number {
    if (values.length === 0) return 0;
    const sorted = [...values].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    if (sorted.length % 2 === 1) return sorted[mid];
    return (sorted[mid - 1] + sorted[mid]) / 2;
}

interface SessionBenchmarkRun {
    readonly outputNames: readonly string[];
    readonly output: ort.InferenceSession.OnnxValueMapType;
    readonly medianMs: number;
    readonly sessionCreateMs: number;
    readonly iterations: number;
}

async function runAndMeasureSession(
    onnxPath: string,
    feeds: Record<string, ort.Tensor>,
    graphOptLevel: OrtGraphOptLevel,
    warmupRuns: number,
    maxIterations: number,
    timeBudgetMs: number,
): Promise<SessionBenchmarkRun> {
    const sessionOpts: ort.InferenceSession.SessionOptions = {
        executionProviders: ["wasm"],
        graphOptimizationLevel: graphOptLevel,
        intraOpNumThreads: 1,
        interOpNumThreads: 1,
        enableCpuMemArena: true,
        enableMemPattern: true,
    };

    const tCreate = performance.now();
    const sess = await ort.InferenceSession.create(onnxPath, sessionOpts);
    const sessionCreateMs = performance.now() - tCreate;

    try {
        const filteredFeeds: Record<string, ort.Tensor> = {};
        for (const name of sess.inputNames) {
            if (name in feeds) filteredFeeds[name] = feeds[name];
        }

        const tFirst = performance.now();
        const firstOutput = await sess.run(filteredFeeds);
        const firstMs = performance.now() - tFirst;

        // If a single run already exceeds the timing budget, report it without extra repeats
        if (firstMs >= timeBudgetMs || maxIterations <= 1) {
            return {
                outputNames: [...sess.outputNames],
                output: firstOutput,
                medianMs: firstMs,
                sessionCreateMs,
                iterations: 1,
            };
        }

        // Remaining warmup iterations (first run already acted as warmup #1)
        const warmupStart = performance.now();
        for (let w = 1; w < warmupRuns; w++) {
            if (performance.now() - warmupStart >= timeBudgetMs * 0.5) break;
            await sess.run(filteredFeeds);
        }

        const samples: number[] = [];
        const benchStart = performance.now();
        for (let i = 0; i < maxIterations; i++) {
            const t0 = performance.now();
            await sess.run(filteredFeeds);
            samples.push(performance.now() - t0);
            if (samples.length >= 3 && performance.now() - benchStart >= timeBudgetMs) {
                break;
            }
        }

        return {
            outputNames: [...sess.outputNames],
            output: firstOutput,
            medianMs: computeMedian(samples),
            sessionCreateMs,
            iterations: samples.length,
        };
    } finally {
        await sess.release();
    }
}

function compareOutputs(
    outNames: readonly string[],
    beforeOut: ort.InferenceSession.OnnxValueMapType,
    afterOut: ort.InferenceSession.OnnxValueMapType,
):
    | { readonly ok: true; readonly maxDiff: number; readonly maxRelDiff: number }
    | { readonly ok: false; readonly message: string } {
    let maxDiff = 0;
    let maxRelDiff = 0;

    for (const name of outNames) {
        if (!(name in beforeOut) || !(name in afterOut)) {
            return { ok: false, message: `Missing output '${name}'` };
        }
        const a = beforeOut[name];
        const b = afterOut[name];
        if (a.dims.join(",") !== b.dims.join(",")) {
            return {
                ok: false,
                message: `Shape mismatch on '${name}': [${a.dims}] vs [${b.dims}]`,
            };
        }
        const da = a.data as ArrayLike<number | bigint>;
        const db = b.data as ArrayLike<number | bigint>;
        if (da.length !== db.length) {
            return { ok: false, message: `Length mismatch on '${name}'` };
        }
        for (let i = 0; i < da.length; i++) {
            const va = Number(da[i]);
            const vb = Number(db[i]);
            if (!Number.isFinite(va) || !Number.isFinite(vb)) {
                if (va !== vb) {
                    return { ok: false, message: `Non-finite mismatch on '${name}'[${i}]` };
                }
                continue;
            }
            const diff = Math.abs(va - vb);
            if (diff > maxDiff) maxDiff = diff;
            const rel = diff / Math.max(1e-6, Math.abs(va));
            if (rel > maxRelDiff) maxRelDiff = rel;
        }
    }

    return { ok: true, maxDiff, maxRelDiff };
}

/**
 * Executes `beforeOnnxPath` and `afterOnnxPath` in ONNX Runtime (single-threaded WASM)
 * with identical deterministic inputs, checks numerical equivalence within `tol`, and
 * records warmup-stabilized median inference latency under the requested ORT graph
 * optimization levels (`"disabled"` and/or `"all"`).
 */
export async function verifyOnnxEquivalence(
    beforeOnnxPath: string,
    afterOnnxPath: string,
    feeds: Record<string, ort.Tensor>,
    tolOrOpts: number | OrtVerifyOptions = 1e-2,
): Promise<OrtVerificationResult> {
    const opts: OrtVerifyOptions = typeof tolOrOpts === "number" ? { tol: tolOrOpts } : tolOrOpts;
    const tol = opts.tol ?? 1e-2;
    const optLevels: readonly OrtGraphOptLevel[] = opts.optLevels ?? ["disabled"];
    const warmupRuns = opts.warmupRuns ?? 2;
    const maxIterations = opts.maxIterations ?? 10;
    const timeBudgetMs = opts.timeBudgetMs ?? 300;

    try {
        let maxDiff = 0;
        let maxRelDiff = 0;
        let runtimeDisabled: OrtRuntimeModeMetrics | undefined;
        let runtimeAll: OrtRuntimeModeMetrics | undefined;

        for (const level of optLevels) {
            const beforeRun = await runAndMeasureSession(
                beforeOnnxPath,
                feeds,
                level,
                warmupRuns,
                maxIterations,
                timeBudgetMs,
            );
            const afterRun = await runAndMeasureSession(
                afterOnnxPath,
                feeds,
                level,
                warmupRuns,
                maxIterations,
                timeBudgetMs,
            );

            const cmp = compareOutputs(beforeRun.outputNames, beforeRun.output, afterRun.output);
            if (!cmp.ok) {
                return { status: "fail", mode: "equivalence", message: cmp.message };
            }
            if (cmp.maxDiff > maxDiff) maxDiff = cmp.maxDiff;
            if (cmp.maxRelDiff > maxRelDiff) maxRelDiff = cmp.maxRelDiff;

            const safeAfter = Math.max(1e-6, afterRun.medianMs);
            const metrics: OrtRuntimeModeMetrics = {
                graphOptLevel: level,
                beforeMedianMs: Number(beforeRun.medianMs.toFixed(3)),
                afterMedianMs: Number(afterRun.medianMs.toFixed(3)),
                speedupRatio: Number((beforeRun.medianMs / safeAfter).toFixed(3)),
                beforeSessionCreateMs: Number(beforeRun.sessionCreateMs.toFixed(2)),
                afterSessionCreateMs: Number(afterRun.sessionCreateMs.toFixed(2)),
                iterations: Math.min(beforeRun.iterations, afterRun.iterations),
            };

            if (level === "disabled") {
                runtimeDisabled = metrics;
            } else {
                runtimeAll = metrics;
            }
        }

        if (maxDiff > tol) {
            return {
                status: "fail",
                mode: "equivalence",
                maxDiff,
                maxRelDiff,
                ...(runtimeDisabled !== undefined ? { runtimeDisabled } : {}),
                ...(runtimeAll !== undefined ? { runtimeAll } : {}),
                message: `maxDiff=${maxDiff.toExponential(2)} > tol=${tol}`,
            };
        }

        return {
            status: "pass",
            mode: "equivalence",
            maxDiff,
            maxRelDiff,
            ...(runtimeDisabled !== undefined ? { runtimeDisabled } : {}),
            ...(runtimeAll !== undefined ? { runtimeAll } : {}),
        };
    } catch (err) {
        return {
            status: "fail",
            mode: "equivalence",
            message: err instanceof Error ? err.message : String(err),
        };
    }
}

/**
 * Validates that `onnxPath` loads cleanly in ONNX Runtime (`InferenceSession.create`)
 * without executing inference. This runs ORT's protobuf deserialization, opset check,
 * subgraph capture & wiring verification, static type/shape inference, and kernel
 * lookup — catching structural IR and export errors on large loop-lowered models in
 * seconds without running thousands of scalar loop iterations in WASM.
 */
export async function verifyOnnxLoadOnly(
    onnxPath: string,
    graphOptLevel: OrtGraphOptLevel = "disabled",
): Promise<OrtVerificationResult> {
    const sessionOpts: ort.InferenceSession.SessionOptions = {
        executionProviders: ["wasm"],
        graphOptimizationLevel: graphOptLevel,
        intraOpNumThreads: 1,
        interOpNumThreads: 1,
        enableCpuMemArena: true,
        enableMemPattern: true,
    };

    try {
        const tCreate = performance.now();
        const sess = await ort.InferenceSession.create(onnxPath, sessionOpts);
        const sessionCreateMs = performance.now() - tCreate;
        try {
            return {
                status: "load_pass",
                mode: "load_only",
                sessionCreateMs: Number(sessionCreateMs.toFixed(2)),
            };
        } finally {
            await sess.release();
        }
    } catch (err) {
        return {
            status: "fail",
            mode: "load_only",
            message: err instanceof Error ? err.message : String(err),
        };
    }
}
