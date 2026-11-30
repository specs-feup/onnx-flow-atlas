import fs from "fs";
import path from "path";
import { fileURLToPath } from "url";
import type { ZooModelTier } from "../analyses/types.js";
import type { InputFeedOverride } from "../showcase/OrtVerifier.js";
import { resolveAllowedPath } from "../utils/safePath.js";

export interface ZooManifestModelEntry {
    readonly id: string;
    readonly name: string;
    readonly domain: string;
    readonly architecture: string;
    readonly tier: ZooModelTier;
    readonly sourceUrl: string;
    readonly sha256: string;
    readonly sizeBytes: number;
    readonly opset: number;
    readonly defaultSymbolicDim?: number;
    readonly dimOverrides?: Readonly<Record<string, number>>;
    readonly inputOverrides?: Readonly<Record<string, InputFeedOverride>>;
    /** Variant IDs for which ONNX Runtime execution & latency benchmarking should run. */
    readonly ortVariants?: readonly string[];
    readonly ortTol?: number;
}

export interface ZooManifest {
    readonly schemaVersion: number;
    readonly models: readonly ZooManifestModelEntry[];
}

const VALID_MODEL_ID = /^[a-zA-Z0-9._-]+$/;
const VALID_SHA256 = /^[a-f0-9]{64}$/i;

export function resolveDefaultZooManifestPath(): string {
    const thisDir = path.dirname(fileURLToPath(import.meta.url));
    const candidates = [
        path.resolve(thisDir, "../../models/zoo-manifest.json"),
        path.resolve(thisDir, "../../../models/zoo-manifest.json"),
        path.resolve(process.cwd(), "models/zoo-manifest.json"),
    ];
    const found = candidates.find((p) => fs.existsSync(p));
    if (found === undefined) {
        throw new Error(`Could not locate models/zoo-manifest.json from ${thisDir}`);
    }
    return found;
}

export function loadZooManifest(manifestPath?: string): ZooManifest {
    const targetPath =
        manifestPath !== undefined && manifestPath.length > 0
            ? resolveAllowedPath(manifestPath)
            : resolveDefaultZooManifestPath();
    const raw = JSON.parse(fs.readFileSync(targetPath, "utf8")) as ZooManifest;
    if (!Array.isArray(raw.models)) {
        throw new Error(`Invalid zoo manifest at ${targetPath}: missing models array`);
    }
    for (const entry of raw.models) {
        if (!VALID_MODEL_ID.test(entry.id)) {
            throw new Error(`Invalid zoo model id "${entry.id}"`);
        }
        if (!VALID_SHA256.test(entry.sha256)) {
            throw new Error(`Invalid sha256 digest for zoo model "${entry.id}"`);
        }
    }
    return raw;
}

export function selectZooModels(
    manifest: ZooManifest,
    tier: ZooModelTier | "all" = "smoke",
    explicitIds?: readonly string[],
): ZooManifestModelEntry[] {
    if (explicitIds !== undefined && explicitIds.length > 0) {
        const wanted = new Set(explicitIds);
        const matched = manifest.models.filter((m) => wanted.has(m.id));
        const missing = explicitIds.filter((id) => !matched.some((m) => m.id === id));
        if (missing.length > 0) {
            throw new Error(
                `Unknown zoo model(s): ${missing.join(", ")}. Available: ${manifest.models.map((m) => m.id).join(", ")}`,
            );
        }
        return matched;
    }

    if (tier === "all") {
        return [...manifest.models];
    }
    if (tier === "standard") {
        return manifest.models.filter((m) => m.tier === "smoke" || m.tier === "standard");
    }
    return manifest.models.filter((m) => m.tier === tier);
}
