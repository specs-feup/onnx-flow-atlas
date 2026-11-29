import * as ort from "onnxruntime-web";
import { DataType, type OnnxGraph } from "@specs-feup/onnx-flow";

// Prevent WASM pthread worker deadlocks in Node.js / Vitest workers
ort.env.wasm.numThreads = 1;

export interface OrtVerificationResult {
    readonly status: "pass" | "fail" | "skipped";
    readonly maxDiff?: number;
    readonly message?: string;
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

function resolveConcreteDims(shape: readonly (number | string)[]): number[] {
    return shape.map((d) => {
        if (typeof d === "number" && Number.isFinite(d) && d > 0) return d;
        return 2;
    });
}

function makeFeedTensor(
    dtype: DataType,
    dims: number[],
    rng: () => number,
): ort.Tensor | undefined {
    const len = dims.reduce((a, b) => a * b, 1) || 1;

    switch (dtype) {
        case DataType.FLOAT: {
            const arr = new Float32Array(len);
            for (let i = 0; i < len; i++) {
                // Keep values well-conditioned in [-1.5, 1.5]
                arr[i] = Number(((rng() - 0.5) * 3.0).toFixed(4));
            }
            return new ort.Tensor("float32", arr, dims);
        }
        case DataType.DOUBLE: {
            const arr = new Float64Array(len);
            for (let i = 0; i < len; i++) arr[i] = (rng() - 0.5) * 3.0;
            return new ort.Tensor("float64", arr, dims);
        }
        case DataType.INT64: {
            const arr = new BigInt64Array(len);
            for (let i = 0; i < len; i++) arr[i] = BigInt(Math.floor(rng() * 4));
            return new ort.Tensor("int64", arr, dims);
        }
        case DataType.INT32: {
            const arr = new Int32Array(len);
            for (let i = 0; i < len; i++) arr[i] = Math.floor(rng() * 8) - 4;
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
 * top-level input `TensorNode`s.
 */
export function buildDeterministicFeeds(
    graph: OnnxGraph.Class,
    seedKey: string,
): Record<string, ort.Tensor> | undefined {
    const rng = createSeededRng(seedKey);
    const feeds: Record<string, ort.Tensor> = {};
    for (const tn of graph.getTensorNodes()) {
        if (tn.type !== "input") continue;
        const dims = resolveConcreteDims(tn.shape as (number | string)[]);
        const tensor = makeFeedTensor(tn.literalType, dims, rng);
        if (tensor === undefined) return undefined;
        feeds[tn.id] = tensor;
    }
    return feeds;
}

/**
 * Executes `beforeOnnxPath` and `afterOnnxPath` in ONNX Runtime (WASM) with
 * identical deterministic inputs and checks numerical equivalence within `tol`.
 */
export async function verifyOnnxEquivalence(
    beforeOnnxPath: string,
    afterOnnxPath: string,
    feeds: Record<string, ort.Tensor>,
    tol: number = 1e-2,
): Promise<OrtVerificationResult> {
    try {
        const beforeSess = await ort.InferenceSession.create(beforeOnnxPath);
        const afterSess = await ort.InferenceSession.create(afterOnnxPath);

        const beforeFeeds: Record<string, ort.Tensor> = {};
        for (const name of beforeSess.inputNames) {
            if (name in feeds) beforeFeeds[name] = feeds[name];
        }
        const afterFeeds: Record<string, ort.Tensor> = {};
        for (const name of afterSess.inputNames) {
            if (name in feeds) afterFeeds[name] = feeds[name];
        }

        const beforeOut = await beforeSess.run(beforeFeeds);
        const afterOut = await afterSess.run(afterFeeds);

        const outNames = beforeSess.outputNames;
        let maxDiff = 0;

        for (const name of outNames) {
            if (!(name in beforeOut) || !(name in afterOut)) {
                return { status: "fail", message: `Missing output '${name}'` };
            }
            const a = beforeOut[name];
            const b = afterOut[name];
            if (a.dims.join(",") !== b.dims.join(",")) {
                return {
                    status: "fail",
                    message: `Shape mismatch on '${name}': [${a.dims}] vs [${b.dims}]`,
                };
            }
            const da = a.data as ArrayLike<number | bigint>;
            const db = b.data as ArrayLike<number | bigint>;
            if (da.length !== db.length) {
                return { status: "fail", message: `Length mismatch on '${name}'` };
            }
            for (let i = 0; i < da.length; i++) {
                const va = Number(da[i]);
                const vb = Number(db[i]);
                if (!Number.isFinite(va) || !Number.isFinite(vb)) {
                    if (va !== vb) {
                        return {
                            status: "fail",
                            message: `Non-finite mismatch on '${name}'[${i}]`,
                        };
                    }
                    continue;
                }
                const diff = Math.abs(va - vb);
                if (diff > maxDiff) maxDiff = diff;
            }
        }

        if (maxDiff > tol) {
            return {
                status: "fail",
                maxDiff,
                message: `maxDiff=${maxDiff.toExponential(2)} > tol=${tol}`,
            };
        }

        return { status: "pass", maxDiff };
    } catch (err) {
        return {
            status: "fail",
            message: err instanceof Error ? err.message : String(err),
        };
    }
}
