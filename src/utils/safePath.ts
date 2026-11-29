import os from "os";
import path from "path";

/**
 * Resolves a CLI- or user-supplied filesystem path and verifies that it stays
 * inside either the current workspace directory or the OS temporary directory.
 */
export function resolveAllowedPath(rawPath: string): string {
    const cwdRoot = path.resolve(process.cwd());
    const cwdPrefix = cwdRoot.endsWith(path.sep) ? cwdRoot : cwdRoot + path.sep;
    const resolved = path.resolve(cwdRoot, rawPath);
    if (resolved === cwdRoot) {
        return cwdRoot;
    }
    if (resolved.startsWith(cwdPrefix)) {
        return resolved;
    }

    const tmpRoot = path.resolve(os.tmpdir());
    const tmpPrefix = tmpRoot.endsWith(path.sep) ? tmpRoot : tmpRoot + path.sep;
    if (resolved === tmpRoot) {
        return tmpRoot;
    }
    if (!resolved.startsWith(tmpPrefix)) {
        throw new Error(`Refusing path outside workspace or tmpdir: ${resolved}`);
    }
    return resolved;
}
