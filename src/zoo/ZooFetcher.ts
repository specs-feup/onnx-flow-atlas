import crypto from "crypto";
import fs from "fs";
import path from "path";
import { resolveAllowedPath } from "../utils/safePath.js";
import type { ZooManifestModelEntry } from "./ZooManifest.js";

export interface ZooFetchOptions {
    /** Directory where downloaded `.onnx` models are cached (default: `.cache/zoo`). */
    readonly cacheDir?: string;
    /** Refuse network downloads and require a verified cached file. */
    readonly offline?: boolean;
    /** Allow `http://127.0.0.1` / `http://localhost` URLs (for local unit tests only). */
    readonly allowLocalHttp?: boolean;
}

export interface ZooFetchResult {
    readonly localPath: string;
    readonly sizeBytes: number;
    readonly sha256: string;
    readonly fromCache: boolean;
}

export function computeFileSha256(filePath: string): string {
    const hash = crypto.createHash("sha256");
    hash.update(fs.readFileSync(filePath));
    return hash.digest("hex").toLowerCase();
}

function validateDownloadUrl(rawUrl: string, allowLocalHttp: boolean): URL {
    const parsed = new URL(rawUrl);
    if (parsed.protocol === "https:") {
        return parsed;
    }
    if (
        allowLocalHttp &&
        parsed.protocol === "http:" &&
        (parsed.hostname === "127.0.0.1" || parsed.hostname === "localhost")
    ) {
        return parsed;
    }
    throw new Error(`Refusing non-HTTPS zoo model URL: ${rawUrl}`);
}

/**
 * Ensures a manifest-declared ONNX model is present in `cacheDir` and matches
 * its expected SHA-256 digest before returning its local filesystem path.
 */
export async function ensureZooModelCached(
    entry: ZooManifestModelEntry,
    options: ZooFetchOptions = {},
): Promise<ZooFetchResult> {
    const cacheDir = resolveAllowedPath(options.cacheDir ?? path.join(".cache", "zoo"));
    fs.mkdirSync(cacheDir, { recursive: true });

    const expectedHash = entry.sha256.toLowerCase();
    const localPath = resolveAllowedPath(path.join(cacheDir, `${entry.id}.onnx`));

    if (fs.existsSync(localPath)) {
        const existingHash = computeFileSha256(localPath);
        if (existingHash === expectedHash) {
            return {
                localPath,
                sizeBytes: fs.statSync(localPath).size,
                sha256: existingHash,
                fromCache: true,
            };
        }
        if (options.offline === true) {
            throw new Error(
                `Cached zoo model "${entry.id}" failed SHA-256 verification (expected ${expectedHash}, got ${existingHash})`,
            );
        }
        fs.rmSync(localPath, { force: true });
    }

    if (options.offline === true) {
        throw new Error(
            `Zoo model "${entry.id}" is not present in offline cache (${localPath}). Run without --offline to download it.`,
        );
    }

    const validUrl = validateDownloadUrl(entry.sourceUrl, options.allowLocalHttp === true);
    const resp = await fetch(validUrl, { redirect: "follow" });
    if (!resp.ok) {
        throw new Error(
            `Failed to download zoo model "${entry.id}" from ${validUrl.href}: HTTP ${resp.status}`,
        );
    }

    const arrayBuf = await resp.arrayBuffer();
    const bytes = Buffer.from(arrayBuf);
    const actualHash = crypto.createHash("sha256").update(bytes).digest("hex").toLowerCase();
    if (actualHash !== expectedHash) {
        throw new Error(
            `SHA-256 mismatch for zoo model "${entry.id}": expected ${expectedHash}, got ${actualHash}`,
        );
    }

    const tmpPath = resolveAllowedPath(
        path.join(cacheDir, `.${entry.id}.${process.pid}.download.tmp`),
    );
    fs.writeFileSync(tmpPath, bytes);
    fs.renameSync(tmpPath, localPath);

    return {
        localPath,
        sizeBytes: bytes.byteLength,
        sha256: actualHash,
        fromCache: false,
    };
}
