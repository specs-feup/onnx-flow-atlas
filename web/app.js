import DOMPurify from "dompurify";

const state = {
    data: null,
    activeTab: "overview",
    activeProfile: "scalar-cgra",
    selectedOp: null,
    opViewMode: "tree",
    opSearch: "",
    opStatusFilter: "all",
    opLevelFilter: "all",
    benchSearch: "",
    benchSort: "loops",
    zooDomainFilter: "all",
    activeMapKey: "fullAtlasSvg",
    /** Shared Reference Model filter across Targets / Optimizations / Schedules */
    modelFilter: "all",
    /** Per-experiment Variant A vs Variant B diff selection */
    diffPairs: {},
    /** Interactive Guide state */
    guideWalkthroughId: "cnn",
    guideStageIdx: 0,
    guidePhaseIdx: 0,
    whatIfSfu: new Set(),
    cfgExplorer: {
        targetProfile: "vector-dsp",
        exactOnly: false,
        optimizeMode: "all",
        trackHistory: false,
        schedulePreset: "default",
        indexingMode: "pointer",
        useScanOutputs: false,
        fuseMultiOutput: false,
        tileSize: 0,
    },
};

const el = (id) => document.getElementById(id);

function esc(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

function stripBackticks(str) {
    return String(str ?? "").replace(/`([^`]+)`/g, "<code>$1</code>");
}

async function copyText(text, btnEl) {
    try {
        await navigator.clipboard.writeText(text);
        if (btnEl) {
            const orig = btnEl.textContent;
            btnEl.textContent = "✓ Copied!";
            setTimeout(() => {
                btnEl.textContent = orig;
            }, 1400);
        }
    } catch {
        window.prompt("Copy to clipboard:", text);
    }
}

// =========================================================================
// Shareable URL Hash Deep-Links (#tab=...&profile=...&op=...&model=...)
// =========================================================================
function syncHashFromState() {
    const params = new URLSearchParams();
    params.set("tab", state.activeTab);
    if (state.activeProfile) params.set("profile", state.activeProfile);
    if (state.activeTab === "operators" && state.selectedOp) {
        params.set("op", state.selectedOp);
    }
    if (
        (state.activeTab === "targets" ||
            state.activeTab === "optimizations" ||
            state.activeTab === "schedules") &&
        state.modelFilter !== "all"
    ) {
        params.set("model", state.modelFilter);
    }
    const nextHash = `#${params.toString()}`;
    if (window.location.hash !== nextHash) {
        history.replaceState(null, "", nextHash);
    }
}

function applyHashToState() {
    const raw = window.location.hash.replace(/^#/, "");
    if (!raw) return;
    const params = new URLSearchParams(raw);
    const rawTab = params.get("tab");
    const normalizedTab = rawTab === "lineage" ? "history" : rawTab;
    const validTabs = [
        "overview",
        "guide",
        "targets",
        "optimizations",
        "schedules",
        "history",
        "operators",
        "benchmarks",
        "zoo",
        "maps",
        "model",
    ];
    const matchedTab = validTabs.find((t) => t === normalizedTab);
    if (matchedTab) state.activeTab = matchedTab;

    const rawProf = params.get("profile");
    const matchedProf = Object.keys(state.data?.profiles ?? {}).find((p) => p === rawProf);
    if (matchedProf) state.activeProfile = matchedProf;

    const rawOp = params.get("op");
    const ops = state.data?.profiles?.[state.activeProfile]?.operators ?? [];
    const matchedOp = ops.find((o) => o.opType === rawOp);
    if (matchedOp) state.selectedOp = matchedOp.opType;

    const rawModel = params.get("model");
    const validModels = ["all", "cnn_conv_bn_relu", "softmax_2x8", "residual_fork", "spotlight"];
    const matchedModel = validModels.find((m) => m === rawModel);
    if (matchedModel) state.modelFilter = matchedModel;
}

// =========================================================================
// CSV & LaTeX Export Helpers
// =========================================================================
function toCsv(headers, rows) {
    const cell = (v) => {
        const s = String(v ?? "");
        return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    return [headers.map(cell).join(","), ...rows.map((r) => r.map(cell).join(","))].join("\n");
}

function latexEsc(v) {
    return String(v ?? "").replace(/([_%&#${}])/g, "\\$1");
}

function toLatexTable(caption, headers, rows) {
    const colSpec = headers.map((_, i) => (i === 0 ? "l" : "r")).join("");
    return [
        "\\begin{table}[t]",
        "\\centering",
        `\\caption{${latexEsc(caption)}}`,
        `\\begin{tabular}{${colSpec}}`,
        "\\toprule",
        headers.map((h) => `\\textbf{${latexEsc(h)}}`).join(" & ") + " \\\\",
        "\\midrule",
        ...rows.map((r) => r.map(latexEsc).join(" & ") + " \\\\"),
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ].join("\n");
}

const exportRegistry = new Map();

function registerExportTable(key, caption, headers, rows) {
    exportRegistry.set(key, { caption, headers, rows });
    return `
        <button class="btn-sm" data-export-csv="${esc(key)}" title="Copy table as CSV">📋 CSV</button>
        <button class="btn-sm" data-export-latex="${esc(key)}" title="Copy table as LaTeX">📋 LaTeX</button>`;
}

// =========================================================================
// Badges & Netron Links
// =========================================================================
function makeNetronLinks(onnxPath, label = ".onnx") {
    if (!onnxPath) return "";
    const parts = [`<a class="btn-sm" href="./${esc(onnxPath)}" download>⬇ ${esc(label)}</a>`];
    if (window.location.protocol === "https:") {
        const absUrl = new URL(`./${onnxPath}`, window.location.href).toString();
        const netronUrl = `https://netron.app/?url=${encodeURIComponent(absUrl)}`;
        parts.push(
            `<a class="btn-sm" href="${esc(netronUrl)}" target="_blank" rel="noopener">↗ Netron</a>`,
        );
    }
    return parts.join(" ");
}

function formatOrtBadge(ort) {
    if (!ort || ort.status === "skipped") return `<span class="badge badge-muted">—</span>`;
    if (ort.status === "pass") {
        const diff =
            ort.maxDiff !== undefined
                ? ort.maxDiff === 0
                    ? "0"
                    : Number(ort.maxDiff).toExponential(1)
                : "ok";
        return `<span class="badge badge-pass">PASS Δ=${esc(diff)}</span>`;
    }
    if (ort.status === "load_pass") {
        const ms =
            ort.sessionCreateMs !== undefined ? ` (${Number(ort.sessionCreateMs).toFixed(0)} ms)` : "";
        return `<span class="badge badge-info" title="ORT InferenceSession.create() succeeded${esc(ms)} — protobuf, opset, subgraph wiring, static types &amp; shapes verified">LOAD OK</span>`;
    }
    const label = ort.mode === "load_only" ? "LOAD FAIL" : "FAIL";
    return `<span class="badge badge-fail" title="${esc(ort.message)}">${label}</span>`;
}

function formatSpeedupBadge(ratio) {
    if (typeof ratio !== "number" || !Number.isFinite(ratio)) return "";
    const cls = ratio >= 1.05 ? "badge-pass" : ratio >= 0.85 ? "badge-info" : "badge-warn";
    return `<span class="badge ${cls}">${ratio.toFixed(2)}×</span>`;
}

function formatOrtRuntimeSingle(rt) {
    if (!rt) return `<span style="color:var(--text-muted)">—</span>`;
    return `<code style="font-size:0.76rem">${rt.beforeMedianMs.toFixed(2)}→${rt.afterMedianMs.toFixed(2)} ms</code> ${formatSpeedupBadge(rt.speedupRatio)}`;
}

function formatOrtRuntimeDual(ort) {
    if (!ort || ort.status === "skipped") return `<span style="color:var(--text-muted)">—</span>`;
    const lines = [];
    if (ort.runtimeDisabled) {
        lines.push(`<div><span style="font-size:0.72rem;color:var(--text-muted)">off:</span> ${formatOrtRuntimeSingle(ort.runtimeDisabled)}</div>`);
    }
    if (ort.runtimeAll) {
        lines.push(`<div><span style="font-size:0.72rem;color:var(--text-muted)">all:</span> ${formatOrtRuntimeSingle(ort.runtimeAll)}</div>`);
    }
    return lines.length > 0 ? lines.join("") : `<span style="color:var(--text-muted)">—</span>`;
}

function formatStatusBadge(status) {
    const map = {
        "native-primitive": ["badge-info", "native"],
        "fully-lowerable-exact": ["badge-pass", "exact"],
        "fully-lowerable-approx": ["badge-warn", "≈ approx"],
        "partial-or-blocked": ["badge-fail", "blocked"],
        "unhandled-gap": ["badge-muted", "gap"],
    };
    const [cls, text] = map[status] ?? ["badge-muted", status];
    return `<span class="badge ${cls}">${esc(text)}</span>`;
}

function renderLegend(kind) {
    if (kind === "onnx-ir") {
        return `
            <div class="legend-bar" aria-label="ONNX IR graph color legend">
                <span class="legend-title">ONNX IR Legend:</span>
                <span class="legend-item"><span class="legend-swatch oval" style="background:#DCFCE7;border-color:#15803D"></span>Graph Input</span>
                <span class="legend-item"><span class="legend-swatch oval" style="background:#FEE2E2;border-color:#B91C1C"></span>Graph Output</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#DBEAFE;border-color:#1D4ED8"></span>Compute Op</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#EDE9FE;border-color:#6D28D9"></span>Data / Memory Op</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#F1F5F9;border-color:#64748B"></span>Constant</span>
                <span class="legend-item"><span class="legend-swatch dashed" style="background:#FFFBEB;border-color:#D97706"></span>Loop / If Region</span>
                <span class="legend-item"><span class="legend-swatch oval" style="background:#CCFBF1;border-color:#0F766E"></span>Region Arg</span>
                <span class="legend-item"><span class="legend-line dashed" style="color:#0F766E"></span>Captured Outer Tensor</span>
            </div>`;
    }
    if (kind === "recipe-tree") {
        return `
            <div class="legend-bar" aria-label="Lowering tree color legend">
                <span class="legend-title">Lowering Tree Legend:</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#E8F5E9;border-color:#2E7D32"></span>Native Primitive</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#E3F2FD;border-color:#1565C0"></span>Exact Op</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#FFF9C4;border-color:#F57F17"></span>Approx Op</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#FFCDD2;border-color:#C62828"></span>Gap / Blocked</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#E1F5FE;border-color:#0288D1"></span>Canonicalization Recipe</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#FFF3E0;border-color:#EF6C00"></span>Loop Lowering Recipe</span>
            </div>`;
    }
    if (kind === "hierarchy") {
        return `
            <div class="legend-bar" aria-label="Abstraction hierarchy color legend">
                <span class="legend-title">Hierarchy Legend (L5 → L0):</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#E8F5E9;border-color:#2E7D32"></span>Level 0 Native</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#FFF59D;border-color:#F57F17;border-width:2px"></span>Convergence Hub [Hub: N↑]</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#FFE0B2;border-color:#E65100"></span>Loop-Boundary Op</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#E3F2FD;border-color:#1565C0"></span>Canonicalization Op</span>
                <span class="legend-item"><span class="legend-line" style="color:#455A64"></span>Exact Canonicalization</span>
                <span class="legend-item"><span class="legend-line" style="color:#E65100"></span>Loop Lowering</span>
                <span class="legend-item"><span class="legend-line dashed" style="color:#455A64"></span>Approximation</span>
            </div>`;
    }
    if (kind === "history-flow") {
        return `
            <div class="legend-bar" aria-label="Per-node history trace legend">
                <span class="legend-title">Per-Node History Legend:</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#DBEAFE;border-color:#1D4ED8"></span>Original Graph Op</span>
                <span class="legend-item"><span class="legend-swatch" style="background:#FEF3C7;border-color:#B45309"></span>Lowered Output Loop</span>
                <span class="legend-item"><span class="legend-line" style="color:#94A3B8"></span>Recorded Rewrite Trace</span>
            </div>`;
    }
    return "";
}

// =========================================================================
// Pan & Zoom Controller (Modal SVG Inspector & Architecture Maps)
// =========================================================================
function createPanZoom(stageEl, canvasEl, zoomLabelEl) {
    let scale = 1;
    let tx = 16;
    let ty = 16;
    let dragging = false;
    let startX = 0;
    let startY = 0;

    const apply = () => {
        canvasEl.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
        if (zoomLabelEl) zoomLabelEl.textContent = `${Math.round(scale * 100)}%`;
    };

    const fit = () => {
        const svg = canvasEl.querySelector("svg");
        const rect = stageEl.getBoundingClientRect();
        if (!svg || rect.width === 0 || rect.height === 0) {
            scale = 1;
            tx = 16;
            ty = 16;
            apply();
            return;
        }
        const vb = svg.viewBox?.baseVal;
        const w = (vb && vb.width) || svg.getBoundingClientRect().width || 800;
        const h = (vb && vb.height) || svg.getBoundingClientRect().height || 600;
        const pad = 28;
        scale = Math.min((rect.width - pad) / w, (rect.height - pad) / h, 1.5);
        if (!Number.isFinite(scale) || scale <= 0) scale = 1;
        tx = Math.max(12, (rect.width - w * scale) / 2);
        ty = Math.max(12, (rect.height - h * scale) / 2);
        apply();
    };

    const zoomBy = (factor) => {
        const rect = stageEl.getBoundingClientRect();
        const cx = rect.width / 2;
        const cy = rect.height / 2;
        const next = Math.min(8, Math.max(0.08, scale * factor));
        tx = cx - ((cx - tx) * next) / scale;
        ty = cy - ((cy - ty) * next) / scale;
        scale = next;
        apply();
    };

    stageEl.addEventListener(
        "wheel",
        (e) => {
            e.preventDefault();
            const rect = stageEl.getBoundingClientRect();
            const mx = e.clientX - rect.left;
            const my = e.clientY - rect.top;
            const factor = e.deltaY < 0 ? 1.15 : 0.87;
            const next = Math.min(8, Math.max(0.08, scale * factor));
            tx = mx - ((mx - tx) * next) / scale;
            ty = my - ((my - ty) * next) / scale;
            scale = next;
            apply();
        },
        { passive: false },
    );

    stageEl.addEventListener("mousedown", (e) => {
        dragging = true;
        startX = e.clientX - tx;
        startY = e.clientY - ty;
    });
    window.addEventListener("mousemove", (e) => {
        if (!dragging) return;
        tx = e.clientX - startX;
        ty = e.clientY - startY;
        apply();
    });
    window.addEventListener("mouseup", () => {
        dragging = false;
    });

    return { apply, fit, zoomBy };
}

let modalPanZoom = null;

function sanitizeAssetPath(relPath) {
    if (typeof relPath !== "string" || relPath.includes("..") || !/^[a-zA-Z0-9_./-]+\.svg$/.test(relPath)) {
        return null;
    }
    return relPath;
}

function mountSafeSvg(container, svgText) {
    const doc = new DOMParser().parseFromString(svgText, "image/svg+xml");
    const svgEl = doc.documentElement;
    if (svgEl && svgEl.tagName.toLowerCase() === "svg") {
        container.replaceChildren(document.importNode(svgEl, true));
    } else {
        container.textContent = "Invalid SVG document.";
    }
}

async function openSvgModal(svgPath, title) {
    const safePath = sanitizeAssetPath(svgPath);
    if (!safePath) return;
    const modal = el("svgModal");
    const canvas = el("svgCanvas");
    el("svgModalTitle").textContent = title || safePath;
    el("svgRawLink").href = `./${safePath}`;
    canvas.innerHTML = `<div class="loading-state">Loading SVG…</div>`;
    modal.classList.remove("hidden");

    try {
        const resp = await fetch(`./${safePath}`);
        const text = await resp.text();
        mountSafeSvg(canvas, text);
        if (!modalPanZoom) {
            modalPanZoom = createPanZoom(el("svgStage"), canvas, el("zoomLabel"));
        }
        requestAnimationFrame(() => modalPanZoom.fit());
    } catch (err) {
        canvas.textContent = `Failed to load SVG: ${err.message}`;
    }
}

// =========================================================================
// Shared Experiment Renderer (with Variant A vs B Op-Type Diff & CSV/LaTeX)
// =========================================================================
function renderVariantDiffBox(exp) {
    const valid = exp.variants.filter((v) => !v.error);
    if (valid.length < 2) return "";

    const pair = state.diffPairs[exp.id] ?? {
        a: valid[0].id,
        b: valid[valid.length - 1].id,
    };
    const vA = valid.find((v) => v.id === pair.a) ?? valid[0];
    const vB = valid.find((v) => v.id === pair.b) ?? valid[valid.length - 1];

    const opDelta = vB.metrics.totalOps - vA.metrics.totalOps;
    const opPct =
        vA.metrics.totalOps > 0 ? Math.round((opDelta / vA.metrics.totalOps) * 100) : 0;
    const loopDelta = vB.metrics.loopCount - vA.metrics.loopCount;
    const timeRatio =
        vB.compileDurationMs > 0 && vA.compileDurationMs > 0
            ? (vA.compileDurationMs / vB.compileDurationMs).toFixed(1)
            : null;

    const allOps = new Set([
        ...Object.keys(vA.metrics.opCountsByType ?? {}),
        ...Object.keys(vB.metrics.opCountsByType ?? {}),
    ]);
    const diffs = [];
    for (const op of allOps) {
        const d = (vB.metrics.opCountsByType?.[op] ?? 0) - (vA.metrics.opCountsByType?.[op] ?? 0);
        if (d !== 0) diffs.push([op, d]);
    }
    diffs.sort((x, y) => Math.abs(y[1]) - Math.abs(x[1]) || x[0].localeCompare(y[0]));

    const chips =
        diffs.length > 0
            ? diffs
                  .slice(0, 14)
                  .map(([op, d]) => {
                      const cls = d < 0 ? "badge-pass" : "badge-warn";
                      return `<span class="badge ${cls}">${d > 0 ? "+" : ""}${d} ${esc(op)}</span>`;
                  })
                  .join("")
            : `<span class="badge badge-muted">Identical op counts</span>`;

    const optList = (selectedId) =>
        valid
            .map(
                (v) =>
                    `<option value="${esc(v.id)}" ${v.id === selectedId ? "selected" : ""}>${esc(v.label)}</option>`,
            )
            .join("");

    return `
        <div class="diff-box">
            <div style="display:flex;flex-wrap:wrap;gap:0.5rem;align-items:center;justify-content:space-between">
                <div style="display:flex;flex-wrap:wrap;gap:0.45rem;align-items:center;font-size:0.82rem">
                    <strong>Variant Diff:</strong>
                    <select class="filter-select" data-diff-exp="${esc(exp.id)}" data-diff-slot="a">${optList(vA.id)}</select>
                    <span>→</span>
                    <select class="filter-select" data-diff-exp="${esc(exp.id)}" data-diff-slot="b">${optList(vB.id)}</select>
                </div>
                <div style="display:flex;gap:0.4rem;flex-wrap:wrap;font-size:0.82rem">
                    <span class="badge ${opDelta < 0 ? "badge-pass" : opDelta > 0 ? "badge-warn" : "badge-muted"}">
                        Ops: ${opDelta > 0 ? "+" : ""}${opDelta} (${opPct > 0 ? "+" : ""}${opPct}%)
                    </span>
                    <span class="badge ${loopDelta < 0 ? "badge-pass" : loopDelta > 0 ? "badge-info" : "badge-muted"}">
                        Loops: ${loopDelta > 0 ? "+" : ""}${loopDelta}
                    </span>
                    ${timeRatio ? `<span class="badge badge-purple">${timeRatio}× compile speed</span>` : ""}
                </div>
            </div>
            <div class="diff-chips">${chips}</div>
        </div>`;
}

function renderExperimentCard(exp) {
    const baseOps = Math.max(1, exp.baselineMetrics.totalOps);
    const maxVariantOps = Math.max(baseOps, ...exp.variants.map((v) => v.metrics?.totalOps ?? 0));

    const exportHeaders = [
        "Configuration",
        "Total Ops",
        "Loops",
        "Max Depth",
        "Compile ms",
        "Leaks",
        "ORT",
        "ORT off (ms)",
        "ORT all (ms)",
    ];
    const exportRows = exp.variants.map((v) =>
        v.error
            ? [v.label, "ERROR", "-", "-", "-", "-", "FAIL", "-", "-"]
            : [
                  v.label,
                  v.metrics.totalOps,
                  v.metrics.loopCount,
                  v.metrics.maxLoopDepth,
                  v.compileDurationMs.toFixed(1),
                  v.nonNativeLeaks.join(", ") || "None",
                  v.ort?.status === "pass"
                      ? `PASS (${v.ort.maxDiff === 0 ? "0" : Number(v.ort.maxDiff).toExponential(1)})`
                      : (v.ort?.status ?? "-"),
                  v.ort?.runtimeDisabled
                      ? `${v.ort.runtimeDisabled.beforeMedianMs.toFixed(2)}->${v.ort.runtimeDisabled.afterMedianMs.toFixed(2)} (${v.ort.runtimeDisabled.speedupRatio.toFixed(2)}x)`
                      : "-",
                  v.ort?.runtimeAll
                      ? `${v.ort.runtimeAll.beforeMedianMs.toFixed(2)}->${v.ort.runtimeAll.afterMedianMs.toFixed(2)} (${v.ort.runtimeAll.speedupRatio.toFixed(2)}x)`
                      : "-",
              ],
    );
    const exportBtns = registerExportTable(`exp_${exp.id}`, exp.title, exportHeaders, exportRows);

    const roleBadge =
        exp.workloadRole === "reference"
            ? `<span class="badge badge-info">Reference Model · ${esc(exp.workloadName ?? "")}</span>`
            : exp.workloadRole === "spotlight"
              ? `<span class="badge badge-purple">Extra Example · ${esc(exp.workloadName ?? "")}</span>`
              : "";

    const rowsHtml = exp.variants
        .map((v) => {
            if (v.error) {
                return `<tr><td><strong>${esc(v.label)}</strong></td><td colspan="7"><span class="badge badge-fail">ERROR: ${esc(v.error)}</span></td></tr>`;
            }
            const deltaPct = Math.round(((v.metrics.totalOps - baseOps) / baseOps) * 100);
            const sign = deltaPct > 0 ? "+" : "";
            const pctCls = deltaPct < 0 ? "badge-pass" : deltaPct === 0 ? "badge-muted" : "badge-info";
            const leaksHtml =
                v.nonNativeLeaks.length > 0
                    ? v.nonNativeLeaks.map((l) => `<span class="badge badge-warn">${esc(l)}</span>`).join(" ")
                    : `<span class="badge badge-pass">None</span>`;
            const svgBtn = v.svgPath
                ? `<button class="btn-sm" data-open-svg="${esc(v.svgPath)}" data-svg-title="${esc(v.label)}">🔍 SVG</button>`
                : "";
            const ls = v.loopSummary;
            const metaPills = [];
            if (ls) {
                if (ls.tile > 0) {
                    metaPills.push(
                        `<span class="badge badge-purple" title="Blocked matrix-tile loops">${ls.tile} tile${ls.tileKernels > 0 ? ` (${ls.tileKernels}mm)` : ""}</span>`,
                    );
                }
                if (ls.vector > 0) {
                    metaPills.push(
                        `<span class="badge badge-info" title="SIMD [V] vector loops">${ls.vector} vec</span>`,
                    );
                }
                if (ls.aguPointers > 0) {
                    metaPills.push(
                        `<span class="badge badge-muted" title="LoopSemanticMeta AGU pointers">${ls.aguPointers} AGU</span>`,
                    );
                }
                if (ls.nhwcOps > 0) {
                    metaPills.push(
                        `<span class="badge badge-pass" title="Ops legalized to NHWC layout">${ls.nhwcOps} NHWC</span>`,
                    );
                }
            }
            const metaHtml = metaPills.length > 0 ? `<div style="margin-top:3px;display:flex;flex-wrap:wrap;gap:3px">${metaPills.join("")}</div>` : "";
            return `
                <tr>
                    <td><strong>${esc(v.label)}</strong></td>
                    <td><strong>${v.metrics.totalOps}</strong> <span class="badge ${pctCls}">${sign}${deltaPct}%</span></td>
                    <td>${v.metrics.loopCount > 0 ? `<strong>${v.metrics.loopCount}</strong> (d=${v.metrics.maxLoopDepth})` : "0"}${metaHtml}</td>
                    <td><code>${v.compileDurationMs.toFixed(1)} ms</code></td>
                    <td>${leaksHtml}</td>
                    <td>${formatOrtBadge(v.ort)}</td>
                    <td style="white-space:nowrap">${formatOrtRuntimeDual(v.ort)}</td>
                    <td style="white-space:nowrap">${svgBtn} ${makeNetronLinks(v.onnxPath)}</td>
                </tr>`;
        })
        .join("");

    const barsHtml = exp.variants
        .filter((v) => !v.error)
        .map((v) => {
            const pct = Math.max(2, Math.round((v.metrics.totalOps / maxVariantOps) * 100));
            const colorCls = v.metrics.totalOps <= baseOps ? "green" : "";
            return `
                <div class="bar-row">
                    <span title="${esc(v.label)}" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(v.label)}</span>
                    <div class="bar-track"><div class="bar-fill ${colorCls}" style="width:${pct}%"></div></div>
                    <span style="text-align:right"><strong>${v.metrics.totalOps}</strong> ops</span>
                </div>`;
        })
        .join("");

    const visualVariants = exp.variants.filter((v) => v.svgPath);
    let compareHtml = "";
    if (exp.beforeSvgPath && visualVariants.length > 0) {
        const cards = [
            `
            <div class="svg-frame">
                <div class="svg-frame-head">
                    <span>Before (${exp.baselineMetrics.totalOps} ops)</span>
                    <button class="btn-sm" data-open-svg="${esc(exp.beforeSvgPath)}" data-svg-title="Before: ${esc(exp.title)}">⤢ Pan/Zoom</button>
                </div>
                <div class="svg-preview" data-open-svg="${esc(exp.beforeSvgPath)}" data-svg-title="Before: ${esc(exp.title)}">
                    <img src="./${esc(exp.beforeSvgPath)}" alt="Before ${esc(exp.id)}" loading="lazy" />
                </div>
            </div>`,
            ...visualVariants.map(
                (v) => `
            <div class="svg-frame">
                <div class="svg-frame-head">
                    <span>After: ${esc(v.label)} (${v.metrics.totalOps} ops, ${v.metrics.loopCount}L)</span>
                    <button class="btn-sm" data-open-svg="${esc(v.svgPath)}" data-svg-title="${esc(v.label)}">⤢ Pan/Zoom</button>
                </div>
                <div class="svg-preview" data-open-svg="${esc(v.svgPath)}" data-svg-title="${esc(v.label)}">
                    <img src="./${esc(v.svgPath)}" alt="After ${esc(v.label)}" loading="lazy" />
                </div>
            </div>`,
            ),
        ].join("");
        compareHtml = `${renderLegend("onnx-ir")}<div class="svg-compare">${cards}</div>`;
    }

    const telemetryHtml = exp.variants
        .filter((v) => !v.error && v.passes && v.passes.length > 0)
        .map((v) => {
            const active = v.passes.filter((p) => p.changed || p.opCountBefore !== p.opCountAfter);
            if (active.length === 0) {
                return `<p style="font-size:0.82rem;color:var(--text-muted)"><strong>${esc(v.label)}:</strong> no pass mutated the graph (${v.passes.length} passes, ${v.compileDurationMs.toFixed(1)} ms).</p>`;
            }
            const pRows = active
                .map(
                    (p) =>
                        `<tr><td><code>${esc(p.name)}</code></td><td>${p.opCountBefore} → <strong>${p.opCountAfter}</strong></td><td>${p.patchesAdded}</td><td>${p.durationMs.toFixed(1)} ms</td></tr>`,
                )
                .join("");
            return `
                <h4 style="margin:0.75rem 0 0.35rem;font-size:0.85rem">${esc(v.label)}</h4>
                <div class="table-wrap"><table><thead><tr><th>Pass</th><th>Ops Before → After</th><th>Patches</th><th>Time</th></tr></thead><tbody>${pRows}</tbody></table></div>`;
        })
        .join("");

    return `
        <section class="card">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;flex-wrap:wrap">
                <div>
                    ${roleBadge ? `<div style="margin-bottom:0.3rem">${roleBadge}</div>` : ""}
                    <h2>${stripBackticks(esc(exp.title))}</h2>
                    <p class="section-desc">${stripBackticks(esc(exp.summary))}</p>
                </div>
                <div style="display:flex;gap:0.35rem;flex-wrap:wrap">
                    ${exportBtns}
                    ${makeNetronLinks(exp.beforeOnnxPath, "baseline.onnx")}
                </div>
            </div>

            <div style="margin-bottom:0.9rem">${barsHtml}</div>

            <div class="table-wrap">
                <table>
                    <thead>
                        <tr>
                            <th>Configuration</th>
                            <th>Total Ops</th>
                            <th>Loops</th>
                            <th>Compile Time</th>
                            <th>Leaks</th>
                            <th>ORT Equivalence</th>
                            <th>ORT Runtime (off / all)</th>
                            <th>Artifacts</th>
                        </tr>
                    </thead>
                    <tbody>${rowsHtml}</tbody>
                </table>
            </div>

            ${renderVariantDiffBox(exp)}
            ${compareHtml}

            ${
                telemetryHtml
                    ? `<details class="telemetry"><summary>Per-Pass Pipeline Telemetry (<code>applyWithReport()</code>)</summary>${telemetryHtml}</details>`
                    : ""
            }
        </section>`;
}

// =========================================================================
// Didactic "How It Works" Guide Tab
// =========================================================================
const PIPELINE_PHASES = [
    {
        tag: "Pre-Opt",
        title: "Conv+BN Folding & CacheRead",
        passes: ["CacheReadPass", "ConvBnFoldingPass"],
        knobs: "optimize.convBnFolding, schedule.cacheRead",
        desc: "Runs before canonicalization so BatchNormalization's constant scale/bias/mean/variance are mathematically absorbed into Conv weights before BN is decomposed into scalar math.",
        gotoTab: "optimizations",
    },
    {
        tag: "Phase 1",
        title: "Algebraic Canonicalization",
        passes: ["CanonicalizationPass (top-level & regionOnly)"],
        knobs: "canonicalize, targetProfile.nativePrimitives, recipeFilter.exactOnly, schedule.useRecipe, schedule.stopAt",
        desc: "Progressively rewrites macro-ops (Softmax, Attention, LayerNorm, LSTM, Relu, Exp...) into simpler primitive subgraphs, stopping whenever an op is natively supported by TargetProfile.",
        gotoTab: "targets",
    },
    {
        tag: "Phase 1.5",
        title: "Mid-Pipeline Simplification",
        passes: ["DeadCodeEliminationPass", "ConstantFoldingPass", "AlgebraicSimplificationPass", "CommonSubexpressionEliminationPass", "InferShapesPass"],
        knobs: "optimize.{dce, constantFolding, algebraicSimplification, cse, trackHistory}",
        desc: "Prunes dead trailing ops, folds constant expressions (including constant Range), simplifies identities (x+0, x*1, x*0), and deduplicates pure ops before fusion sees the graph.",
        gotoTab: "optimizations",
    },
    {
        tag: "Phase 2",
        title: "Loop Lowering & Fusion",
        passes: ["LoopLoweringPass (LoopChainFinder + LoopChainLowerer)"],
        knobs: "loopLowering, fuse, fuseMultiOutput, coalesce, indexingMode, useScanOutputs, recurse, targetProfile.nativeTensorOps",
        desc: "Discovers legal producer-consumer chains (respecting convexity & nativeTensorOps) and lowers tensors into explicit ONNX Loop nests with AGU Pointer or Radix indexing.",
        gotoTab: "schedules",
    },
    {
        tag: "Phase 2.5",
        title: "Post-Loop, Tiling & Schedule",
        passes: ["PostLoopLoweringPass", "CanonicalizationPass (scalar0DOnly)", "LoopTilingPass", "ScheduleLoopTransformsPass"],
        knobs: "recurse, tileSize, schedule.{split, unroll, reorder, vectorize}",
        desc: "Lowers any depth-0 helper ops or 0D scalar compute inside emitted Loop bodies (e.g., scalar Exp/Div for scalar-cgra), then strip-mines/tiles and applies loop schedule transforms.",
        gotoTab: "schedules",
    },
    {
        tag: "Phase 3",
        title: "Final Cleanup & Shape Propagation",
        passes: ["DCE", "ShapeOptimizationPass", "ConstantFolding", "AlgebraicSimplification", "CSE", "InferShapesPass"],
        knobs: "optimize.shapeOptimization, buildPassManager(), FixedPointPassGroup",
        desc: "Removes redundant Identity/no-op Reshape/Cast/Transpose ops, folds loop-indexing constants, and propagates final tensor shapes across every nested control-flow region.",
        gotoTab: "optimizations",
    },
];

function renderGuideTab(profile) {
    // 1. Progressive 4-Stage Lowering Slideshow
    const walkthroughs = state.data.walkthroughs ?? [];
    const currentWt =
        walkthroughs.find((w) => w.id === state.guideWalkthroughId) ?? walkthroughs[0];
    let walkthroughHtml = "";
    if (currentWt) {
        const idx = Math.min(state.guideStageIdx, currentWt.stages.length - 1);
        const stage = currentWt.stages[idx];
        const wtPills = walkthroughs
            .map(
                (w) =>
                    `<button class="pill-btn ${w.id === currentWt.id ? "active" : ""}" data-wt-select="${esc(w.id)}">${esc(w.title)}</button>`,
            )
            .join("");
        const stagePills = currentWt.stages
            .map(
                (s, i) =>
                    `<button class="pill-btn ${i === idx ? "active" : ""}" data-wt-stage="${i}">Stage ${i}: ${esc(s.phaseTag)}</button>`,
            )
            .join("");
        const topOps = Object.entries(stage.opCountsByType)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 8)
            .map(([op, c]) => `<span class="badge badge-info">${esc(op)}×${c}</span>`)
            .join(" ");

        walkthroughHtml = `
            <section class="card">
                <h2>1. Watch ONNX-Flow Lower a Model Step-by-Step</h2>
                <p class="section-desc">${esc(currentWt.description)}</p>
                <div class="pill-bar">${wtPills}</div>
                <div class="pill-bar">
                    <button class="btn-sm" data-wt-stage="${Math.max(0, idx - 1)}" ${idx === 0 ? "disabled" : ""}>← Prev</button>
                    ${stagePills}
                    <button class="btn-sm" data-wt-stage="${Math.min(currentWt.stages.length - 1, idx + 1)}" ${idx === currentWt.stages.length - 1 ? "disabled" : ""}>Next →</button>
                </div>
                <div class="grid-2" style="align-items:start">
                    <div>
                        <h3 style="margin-bottom:0.35rem">${esc(stage.label)}</h3>
                        <p class="section-desc">${stripBackticks(esc(stage.explanation))}</p>
                        <div style="display:flex;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.75rem">
                            <span class="badge badge-purple">Total Ops: ${stage.totalOps}</span>
                            <span class="badge badge-warn">Loops: ${stage.loopCount} (depth ${stage.maxLoopDepth})</span>
                            ${makeNetronLinks(stage.onnxPath, `stage_${idx}.onnx`)}
                        </div>
                        <div style="margin-bottom:0.65rem"><strong>Config:</strong> <code>${esc(stage.optionsSummary)}</code></div>
                        <div class="diff-chips">${topOps}</div>
                    </div>
                    <div>
                        ${
                            stage.svgPath
                                ? `
                            ${renderLegend("onnx-ir")}
                            <div class="svg-frame">
                                <div class="svg-frame-head">
                                    <span>${esc(stage.label)}</span>
                                    <button class="btn-sm" data-open-svg="${esc(stage.svgPath)}" data-svg-title="${esc(stage.label)}">⤢ Pan/Zoom</button>
                                </div>
                                <div class="svg-preview" data-open-svg="${esc(stage.svgPath)}" data-svg-title="${esc(stage.label)}">
                                    <img src="./${esc(stage.svgPath)}" alt="${esc(stage.label)}" />
                                </div>
                            </div>`
                                : `<p class="section-desc">Graph too large for inline SVG — inspect via Netron <code>.onnx</code> download.</p>`
                        }
                    </div>
                </div>
            </section>`;
    }

    // 2. Interactive Compiler Pipeline Architecture
    const activePhase = PIPELINE_PHASES[state.guidePhaseIdx] ?? PIPELINE_PHASES[0];
    const phaseButtons = PIPELINE_PHASES.map(
        (p, i) => `
        <button class="pipeline-stage ${i === state.guidePhaseIdx ? "active" : ""}" data-guide-phase="${i}">
            <div class="pipeline-stage-tag">${esc(p.tag)}</div>
            <div class="pipeline-stage-title">${esc(p.title)}</div>
        </button>`,
    ).join("");

    const pipelineHtml = `
        <section class="card">
            <h2>2. Interactive Compiler Pipeline (Click Any Phase)</h2>
            <p class="section-desc">ONNX-Flow transforms an <code>OnnxGraph</code> in place through an inspectable <code>PassManager</code> pipeline (editable via <code>transformer.buildPassManager()</code>).</p>
            <div class="pipeline-strip">${phaseButtons}</div>
            <div class="diff-box">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;flex-wrap:wrap">
                    <h3 style="margin:0">${esc(activePhase.tag)}: ${esc(activePhase.title)}</h3>
                    <button class="btn-sm" data-goto-tab="${esc(activePhase.gotoTab)}">See live results in ${esc(activePhase.gotoTab)} →</button>
                </div>
                <p style="margin:0.5rem 0;font-size:0.86rem">${esc(activePhase.desc)}</p>
                <div style="font-size:0.82rem;color:var(--text-muted)">
                    <strong>Passes:</strong> ${activePhase.passes.map((p) => `<code>${esc(p)}</code>`).join(", ")}
                    <br />
                    <strong>Key Controls:</strong> <code>${esc(activePhase.knobs)}</code>
                </div>
            </div>
        </section>`;

    // 3. Interactive Configuration & Codegen Explorer
    const c = state.cfgExplorer;
    const tsLines = [`const report = new OnnxGraphTransformer({`];
    const cliFlags = [`onnx-flow model.onnx`];
    if (c.targetProfile !== "none") {
        tsLines.push(`    targetProfile: "${c.targetProfile}",`);
        cliFlags.push(`--targetProfile ${c.targetProfile}`);
    }
    if (c.exactOnly) {
        tsLines.push(`    recipeFilter: { exactOnly: true },`);
        cliFlags.push(`--exactOnly`);
    }
    if (c.optimizeMode === "none") {
        tsLines.push(`    optimize: false,`);
        cliFlags.push(`--no-optimize`);
    } else if (c.trackHistory) {
        tsLines.push(`    optimize: { trackHistory: true },`);
        cliFlags.push(`--optTrackHistory`);
    }
    if (c.schedulePreset !== "default") {
        tsLines.push(`    schedule: Schedule.preset("${c.schedulePreset}"),`);
    }
    if (c.indexingMode !== "pointer") {
        tsLines.push(`    indexingMode: IndexingMode.Radix,`);
        cliFlags.push(`--indexingMode radix`);
    }
    if (c.useScanOutputs) {
        tsLines.push(`    useScanOutputs: true,`);
        cliFlags.push(`--useScanOutputs`);
    }
    if (c.fuseMultiOutput) {
        tsLines.push(`    fuseMultiOutput: true,`);
    }
    if (Number(c.tileSize) > 1) {
        tsLines.push(`    tileSize: ${Number(c.tileSize)},`);
        cliFlags.push(`--tileSize ${Number(c.tileSize)}`);
    }
    tsLines.push(`}).applyWithReport(graph);`);
    const tsSnippet = tsLines.join("\n");
    const cliSnippet = cliFlags.join(" ");

    const explorerHtml = `
        <section class="card">
            <h2>3. Interactive Configuration &amp; Codegen Builder</h2>
            <p class="section-desc">Explore how <code>TargetProfile</code>, <code>OptimizationOptions</code>, <code>RecipeFilterOptions</code>, and <code>Schedule</code> combine — and copy the ready-to-run TypeScript API or CLI command.</p>
            <div class="config-grid">
                <div class="config-field">
                    <label>Target Profile</label>
                    <select class="filter-select" data-cfg="targetProfile">
                        <option value="scalar-cgra" ${c.targetProfile === "scalar-cgra" ? "selected" : ""}>scalar-cgra (strict 0D ALU)</option>
                        <option value="vector-dsp" ${c.targetProfile === "vector-dsp" ? "selected" : ""}>vector-dsp (native Exp/Div/Reduce)</option>
                        <option value="none" ${c.targetProfile === "none" ? "selected" : ""}>none (default full lowering)</option>
                    </select>
                </div>
                <div class="config-field">
                    <label>Schedule Preset</label>
                    <select class="filter-select" data-cfg="schedulePreset">
                        <option value="default" ${c.schedulePreset === "default" ? "selected" : ""}>default (auto)</option>
                        <option value="sfu-loops" ${c.schedulePreset === "sfu-loops" ? "selected" : ""}>sfu-loops (compact fused SFU)</option>
                        <option value="flat-loops" ${c.schedulePreset === "flat-loops" ? "selected" : ""}>flat-loops (algebraic + flat)</option>
                        <option value="cgra-tiled" ${c.schedulePreset === "cgra-tiled" ? "selected" : ""}>cgra-tiled (sfu-loops + tile 8)</option>
                    </select>
                </div>
                <div class="config-field">
                    <label>Loop Indexing Mode</label>
                    <select class="filter-select" data-cfg="indexingMode">
                        <option value="pointer" ${c.indexingMode === "pointer" ? "selected" : ""}>Pointer (AGU counters, no Mod)</option>
                        <option value="radix" ${c.indexingMode === "radix" ? "selected" : ""}>Radix (Div/Mod coordinate decode)</option>
                    </select>
                </div>
                <div class="config-field">
                    <label>Optimization Mode</label>
                    <select class="filter-select" data-cfg="optimizeMode">
                        <option value="all" ${c.optimizeMode === "all" ? "selected" : ""}>All 6 passes enabled</option>
                        <option value="none" ${c.optimizeMode === "none" ? "selected" : ""}>Disabled (optimize: false)</option>
                    </select>
                </div>
                <div class="config-field">
                    <label>Loop Tile Size</label>
                    <select class="filter-select" data-cfg="tileSize">
                        <option value="0" ${Number(c.tileSize) === 0 ? "selected" : ""}>0 (no tiling)</option>
                        <option value="4" ${Number(c.tileSize) === 4 ? "selected" : ""}>4 (strip-mine by 4)</option>
                        <option value="8" ${Number(c.tileSize) === 8 ? "selected" : ""}>8 (strip-mine by 8)</option>
                    </select>
                </div>
            </div>
            <div class="sfu-grid">
                <label class="sfu-toggle ${c.exactOnly ? "checked" : ""}"><input type="checkbox" data-cfg-bool="exactOnly" ${c.exactOnly ? "checked" : ""}/> exactOnly (no approximations)</label>
                <label class="sfu-toggle ${c.useScanOutputs ? "checked" : ""}"><input type="checkbox" data-cfg-bool="useScanOutputs" ${c.useScanOutputs ? "checked" : ""}/> useScanOutputs (no ScatterElements)</label>
                <label class="sfu-toggle ${c.fuseMultiOutput ? "checked" : ""}"><input type="checkbox" data-cfg-bool="fuseMultiOutput" ${c.fuseMultiOutput ? "checked" : ""}/> fuseMultiOutput (multi-output Loops)</label>
                <label class="sfu-toggle ${c.trackHistory ? "checked" : ""}"><input type="checkbox" data-cfg-bool="trackHistory" ${c.trackHistory ? "checked" : ""}/> opt.trackHistory (reversible opts)</label>
            </div>
            <div class="grid-2">
                <div>
                    <div style="display:flex;justify-content:space-between;align-items:center">
                        <strong style="font-size:0.84rem">TypeScript API</strong>
                        <button class="btn-sm" data-copy-raw="${esc(tsSnippet)}">📋 Copy TS</button>
                    </div>
                    <pre class="code-block">${esc(tsSnippet)}</pre>
                </div>
                <div>
                    <div style="display:flex;justify-content:space-between;align-items:center">
                        <strong style="font-size:0.84rem">CLI Equivalent</strong>
                        <button class="btn-sm" data-copy-raw="${esc(cliSnippet)}">📋 Copy CLI</button>
                    </div>
                    <pre class="code-block">${esc(cliSnippet)}</pre>
                </div>
            </div>
        </section>`;

    // 4. Interactive "What-If Hardware SFU Explorer"
    let whatIfHtml = "";
    if (profile?.approximationHotspots && profile.approximationHotspots.length > 0) {
        const approxOps = profile.operators.filter((o) => o.status === "fully-lowerable-approx");
        const flippedOps = approxOps
            .filter(
                (o) =>
                    o.approxRoots &&
                    o.approxRoots.length > 0 &&
                    o.approxRoots.every((r) => state.whatIfSfu.has(r)),
            )
            .map((o) => o.opType)
            .sort();
        const baseExact = profile.kpis.exactCount;
        const newExact = baseExact + flippedOps.length;
        const remainingApprox = approxOps.length - flippedOps.length;

        const checkboxes = profile.approximationHotspots
            .map((h) => {
                const on = state.whatIfSfu.has(h.rootOp);
                return `
                    <label class="sfu-toggle ${on ? "checked" : ""}">
                        <input type="checkbox" data-sfu-root="${esc(h.rootOp)}" ${on ? "checked" : ""}/>
                        <code>${esc(h.rootOp)}</code>
                        <span style="font-size:0.75rem;opacity:0.8">(${h.approxClass})</span>
                    </label>`;
            })
            .join("");

        whatIfHtml = `
            <section class="card">
                <h2>4. Interactive "What-If" Hardware SFU Explorer (<code>${esc(profile.name)}</code>)</h2>
                <p class="section-desc">Select which transcendental/math primitives your target hardware supports natively to see how many operators immediately flip from <strong>≈ Approx</strong> to <strong>Exact</strong>:</p>
                <div class="sfu-grid">${checkboxes}</div>
                <div class="diff-box">
                    <div style="display:flex;gap:0.75rem;flex-wrap:wrap;align-items:center">
                        <span class="badge badge-info">Exact Ops: ${baseExact} → <strong>${newExact}</strong> (+${flippedOps.length})</span>
                        <span class="badge ${remainingApprox === 0 ? "badge-pass" : "badge-warn"}">Remaining Approx Ops: ${remainingApprox}</span>
                        ${state.whatIfSfu.size > 0 ? `<button class="btn-sm" data-sfu-clear="1">Reset</button>` : ""}
                    </div>
                    <div class="diff-chips">
                        ${
                            flippedOps.length > 0
                                ? flippedOps.map((op) => `<span class="badge badge-pass">✓ ${esc(op)}</span>`).join("")
                                : `<span style="font-size:0.82rem;color:var(--text-muted)">Toggle one or more hardware primitives above (e.g., <code>Exp</code> + <code>Sqrt</code>) to simulate flipping operators to exact.</span>`
                        }
                    </div>
                </div>
            </section>`;
    }

    // 5. Core Concepts Cheat Sheet
    const concepts = [
        ["Canonicalization vs. Loop Lowering", "Canonicalization rewrites high-level tensor ops into simpler tensor ops (e.g., Softmax → ReduceMax + Sub + Exp + ReduceSum + Div). Loop Lowering converts remaining tensor ops into explicit ONNX Loop nests with scalar bodies."],
        ["TargetProfile (Op, Rank & Dtype Nativity)", "A TargetProfile declares nativePrimitives (stop canonicalizing), optional nativeTensorOps (keep as vector ops without loop lowering), and nativeOpDataTypes (e.g., native INT8 MatMul, lowered FP32 MatMul)."],
        ["Emergent Abstraction Levels (L5 → L0)", "Instead of hardcoding dialects, Atlas stratifies all 164 recipes bottom-up from Level 0 (native hardware primitives) up to Level 5 (macro blocks like Attention and SoftmaxCrossEntropyLoss)."],
        ["Pointer (AGU) vs. Radix Indexing", "Pointer mode maintains incremental address counters inside Loops (avoiding integer Div/Mod hardware); Radix mode decodes flat loop indices via Div/Mod for fewer carry state variables."],
        ["Carry Tensors vs. scan_outputs", "Default lowering updates pre-allocated carry buffers with ScatterElements (supports in-place reductions/windows). useScanOutputs emits native ONNX Loop scan_outputs to remove ScatterElements on elementwise loops."],
        ["Per-Node History & Selective Undo", "Every tracked pass records Global History and stamps Per-Node History onto nodes. HistoryManager supports both global undo/redo and dependency-checked selective undo (canUndoNode / undoNode) on independent branches."],
    ]
        .map(
            ([t, body]) => `
            <div class="concept-card">
                <h4>${esc(t)}</h4>
                <p>${esc(body)}</p>
            </div>`,
        )
        .join("");

    return `
        ${walkthroughHtml}
        ${pipelineHtml}
        ${explorerHtml}
        ${whatIfHtml}
        <section class="card">
            <h2>5. Core Concepts Glossary</h2>
            <div class="grid-3">${concepts}</div>
        </section>`;
}

// =========================================================================
// Remaining Tabs
// =========================================================================
function renderOverview(profile) {
    const k = profile?.kpis;
    const bench = profile?.fusedBenchmarks ?? [];
    const benchLeaks = bench.filter((b) => (b.unloweredNonNativeOps ?? []).length > 0).length;

    const kpiHtml = k
        ? `
        <div class="grid-kpis">
            <div class="kpi-card">
                <div class="kpi-label">Registered Recipes</div>
                <div class="kpi-value">${k.totalRecipes}</div>
                <div class="kpi-sub">Dynamic audit: <strong>${k.auditPassed}/${k.auditTotal}</strong> PASS · ${k.auditUndeclared} undeclared</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">100% 0D Scalar Ops</div>
                <div class="kpi-value">${k.fullScalarCount} / ${k.decomposableCount}</div>
                <div class="kpi-sub">${k.dynamicShapeCount}/${k.decomposableCount} dynamic-shape capable</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Native / Exact / Approx</div>
                <div class="kpi-value">${k.nativeCount} / ${k.exactCount} / ${k.approxCount}</div>
                <div class="kpi-sub">${k.blockedCount} blocked · ${k.gapCount} unhandled gaps · ${k.cyclesCount} cycles</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">End-to-End Benchmarks</div>
                <div class="kpi-value">${bench.filter((b) => b.succeeded).length} / ${bench.length}</div>
                <div class="kpi-sub">Profile <code>${esc(profile.name)}</code> · <strong>${benchLeaks}</strong> non-native leaks</div>
            </div>
        </div>`
        : `<div class="card"><p>Run <code>npm run snapshot:fast</code> to populate full coverage KPIs alongside the feature showcases.</p></div>`;

    const showcaseCards = [
        ["guide", "How ONNX-Flow Works (Interactive Guide)", "4-stage lowering slideshow, clickable compiler pipeline, live Config Builder, and What-If SFU Explorer."],
        ["targets", "Target Profiles & Policies", "Compare scalar-cgra, vector-dsp, dtype-aware int8-npu, and exactOnly across the shared 3 Reference Models."],
        ["optimizations", "Optimization Pass Ablation", "See Conv+BN folding, DCE, Constant Folding, Algebraic Simplification, CSE, ShapeOpt, and FixedPointPassGroup."],
        ["schedules", "Schedules & Codegen Modes", "Compare flat-loops vs sfu-loops, Pointer vs Radix, scan_outputs, tiling, fuseMultiOutput, stopAt, and cacheRead."],
        ["history", "History & Partitioning", "Explore per-node history traces, selective undo safety checks, and GraphPartitioner head/tail splits."],
        ["operators", "Operator Atlas (139 Trees, IR SVGs & .onnx)", "Search all operators, switch between Lowering Tree and Before/After ONNX IR SVGs, and download isolated .onnx models."],
    ]
        .map(
            ([tab, title, desc]) => `
            <div class="showcase-link-card" data-goto-tab="${tab}">
                <h3 style="margin:0 0 0.35rem;font-size:0.96rem">${esc(title)} →</h3>
                <p style="margin:0;font-size:0.82rem;color:var(--text-muted)">${esc(desc)}</p>
            </div>`,
        )
        .join("");

    let hierarchyHtml = "";
    if (profile?.hierarchy?.levels) {
        const maxOps = Math.max(1, ...profile.hierarchy.levels.map((l) => l.operators.length));
        const bars = profile.hierarchy.levels
            .map((l) => {
                const pct = Math.max(4, Math.round((l.operators.length / maxOps) * 100));
                return `
                    <div class="bar-row">
                        <span><strong>L${l.level}</strong> · <span style="color:var(--text-muted)">${esc(l.signature.slice(0, 18))}</span></span>
                        <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
                        <span style="text-align:right"><strong>${l.operators.length}</strong> ops</span>
                    </div>`;
            })
            .join("");
        hierarchyHtml = `
            <div class="card">
                <h3>Emergent Abstraction Hierarchy (<code>${esc(profile.name)}</code>)</h3>
                <p class="section-desc">${profile.hierarchy.maxLevel + 1} bottom-up strata (<code>L${profile.hierarchy.maxLevel} → L0</code>), ${Math.round(profile.hierarchy.progressiveRatio * 100)}% progressive transitions.</p>
                ${bars}
            </div>`;
    }

    let approxHtml = "";
    if (profile?.approximationHotspots && profile.approximationHotspots.length > 0) {
        const maxDep = Math.max(1, ...profile.approximationHotspots.map((a) => a.transitiveDependentCount));
        const bars = profile.approximationHotspots
            .slice(0, 8)
            .map((a) => {
                const pct = Math.max(4, Math.round((a.transitiveDependentCount / maxDep) * 100));
                return `
                    <div class="bar-row">
                        <span><code>${esc(a.rootOp)}</code> <span class="badge badge-warn">+${a.soleBlockerOps.length} exact</span></span>
                        <div class="bar-track"><div class="bar-fill amber" style="width:${pct}%"></div></div>
                        <span style="text-align:right"><strong>${a.transitiveDependentCount}</strong> ops</span>
                    </div>`;
            })
            .join("");
        approxHtml = `
            <div class="card">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem">
                    <h3 style="margin:0">Hardware SFU ROI (Approximation Roots)</h3>
                    <button class="btn-sm" data-goto-tab="guide">Try What-If Explorer →</button>
                </div>
                <p class="section-desc" style="margin-top:0.35rem">Operators flipped to <strong>Exact</strong> if a single primitive is supported natively on <code>${esc(profile.name)}</code>.</p>
                ${bars}
            </div>`;
    }

    return `
        ${kpiHtml}
        <div class="card">
            <h2>Explore ONNX-Flow</h2>
            <p class="section-desc">Follow the same <strong>3 Reference Models</strong> (<code>CNN Block</code>, <code>Softmax Block</code>, <code>Residual Fork</code>) across every compiler feature, backed by live ORT numerical verification, unified <code>OnnxDotFormatter</code> SVGs, and Netron <code>.onnx</code> exports.</p>
            <div class="grid-3">${showcaseCards}</div>
        </div>
        <div class="grid-2">${hierarchyHtml}${approxHtml}</div>`;
}

function renderShowcaseTab(key, title, subtitle) {
    const allList = state.data.showcases?.[key] ?? [];
    if (allList.length === 0) {
        return `<div class="card"><h2>${esc(title)}</h2><p class="section-desc">No data found for <code>${esc(key)}</code>. Run <code>npm run showcase</code> to generate it.</p></div>`;
    }

    const filterPills =
        key !== "model"
            ? `
        <div class="pill-bar">
            <span style="font-size:0.8rem;color:var(--text-muted);font-weight:600">Follow Model:</span>
            ${[
                ["all", "All Models"],
                ["cnn_conv_bn_relu", "CNN Block"],
                ["softmax_2x8", "Softmax Block"],
                ["residual_fork", "Residual Fork"],
                ["spotlight", "Extra Examples"],
            ]
                .map(
                    ([id, lbl]) =>
                        `<button class="pill-btn ${state.modelFilter === id ? "active" : ""}" data-model-filter="${id}">${esc(lbl)}</button>`,
                )
                .join("")}
        </div>`
            : "";

    const filtered =
        key === "model" || state.modelFilter === "all"
            ? allList
            : state.modelFilter === "spotlight"
              ? allList.filter((e) => e.workloadRole === "spotlight")
              : allList.filter((e) => e.workloadId === state.modelFilter);

    return `
        <div style="margin-bottom:0.85rem">
            <h2 style="margin:0 0 0.25rem">${esc(title)}</h2>
            <p class="section-desc" style="margin:0">${stripBackticks(esc(subtitle))}</p>
        </div>
        ${filterPills}
        ${
            filtered.length > 0
                ? filtered.map(renderExperimentCard).join("")
                : `<div class="card"><p class="section-desc">No experiments match filter <code>${esc(state.modelFilter)}</code> in this tab. Click <strong>All Models</strong> to reset.</p></div>`
        }`;
}

function renderHistoryTab() {
    const lin = state.data.lineage;
    if (!lin) {
        return `<div class="card"><h2>History &amp; Partitioning</h2><p>Run <code>npm run atlas -- atlas --only lineage</code> to generate this view.</p></div>`;
    }

    const leftCount = lin.cnnOriginalOps.length;
    const rightCount = lin.cnnLoops.length;
    const rowH = 44;
    const svgH = Math.max(leftCount, rightCount) * rowH + 40;
    const svgW = 860;
    const leftPos = new Map();
    lin.cnnOriginalOps.forEach((op, idx) => {
        const y = 35 + ((idx + 0.5) * (svgH - 50)) / Math.max(1, leftCount);
        leftPos.set(op.id, { x: 20, y });
    });

    const svgParts = [
        `<svg class="lineage-svg" viewBox="0 0 ${svgW} ${svgH}" xmlns="http://www.w3.org/2000/svg">`,
        `<defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 0 L 10 5 L 0 10 z" fill="#64748b"/></marker></defs>`,
    ];

    lin.cnnLoops.forEach((lp, idx) => {
        const ry = 28 + idx * rowH;
        for (const src of lp.sources) {
            const p = leftPos.get(src);
            if (!p) continue;
            svgParts.push(
                `<path d="M 225 ${p.y} C 340 ${p.y}, 390 ${ry + 15}, 480 ${ry + 15}" fill="none" stroke="#94a3b8" stroke-width="1.6" marker-end="url(#arr)"/>`,
            );
        }
        const shortSteps = [...new Set(lp.steps.map((s) => s.label))].join(" → ");
        svgParts.push(
            `<rect x="485" y="${ry}" width="355" height="30" rx="7" fill="#FEF3C7" stroke="#B45309" stroke-width="1.4"/>`,
            `<text x="496" y="${ry + 13}" font-family="Helvetica,Arial,sans-serif" font-size="11" font-weight="700" fill="#78350F">${esc(lp.id)}</text>`,
            `<text x="496" y="${ry + 25}" font-family="Helvetica,Arial,sans-serif" font-size="9" fill="#92400E">${esc(shortSteps.slice(0, 62))}</text>`,
        );
    });

    lin.cnnOriginalOps.forEach((op) => {
        const p = leftPos.get(op.id);
        svgParts.push(
            `<rect x="20" y="${p.y - 16}" width="205" height="32" rx="8" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="1.5"/>`,
            `<text x="32" y="${p.y + 4}" font-family="Helvetica,Arial,sans-serif" font-size="11" font-weight="700" fill="#1E3A8A">${esc(op.type)} (${esc(op.id)})</text>`,
        );
    });
    svgParts.push(`</svg>`);

    const undoRows = lin.selectiveUndo
        .map(
            (u) => `
            <tr>
                <td><strong>${esc(u.scenario)}</strong></td>
                <td><code>${esc(u.targetNode)}</code></td>
                <td><span class="badge ${u.canUndo ? "badge-pass" : "badge-warn"}">${u.canUndo ? "ALLOWED" : "BLOCKED"}</span></td>
                <td>${esc(u.outcome)}</td>
            </tr>`,
        )
        .join("");

    const part = lin.partition;
    const partSvgs = [
        ["Original", part.svgs.original],
        ["Head Partition", part.svgs.head],
        ["Tail Partition", part.svgs.tail],
    ]
        .filter(([, p]) => Boolean(p))
        .map(
            ([label, p]) => `
            <div class="svg-frame">
                <div class="svg-frame-head">
                    <span>${esc(label)}</span>
                    <button class="btn-sm" data-open-svg="${esc(p)}" data-svg-title="Partition: ${esc(label)}">⤢ Pan/Zoom</button>
                </div>
                <div class="svg-preview" data-open-svg="${esc(p)}" data-svg-title="Partition: ${esc(label)}">
                    <img src="./${esc(p)}" alt="${esc(label)}" loading="lazy" />
                </div>
            </div>`,
        )
        .join("");

    return `
        <section class="card">
            <h2>1. Per-Node History (Reference Model: CNN Block)</h2>
            <p class="section-desc">Traced through <strong>${lin.cnnRecordedPatches}</strong> Global History patches from original <code>Conv → BatchNormalization → Relu</code> to <strong>${lin.cnnLoops.length}</strong> lowered <code>Loop</code> nodes.</p>
            ${renderLegend("history-flow")}
            ${svgParts.join("")}
        </section>

        <section class="card">
            <h2>2. Dependency-Checked Selective Undo &amp; Reversible Optimization</h2>
            <p class="section-desc">Live <code>HistoryManager.canUndoNode()</code> / <code>undoNode()</code> safety checks plus reversible <code>ConvBnFoldingPass</code> rollback.</p>
            <div class="table-wrap">
                <table>
                    <thead><tr><th>Scenario</th><th>Target Node</th><th>Check</th><th>Outcome</th></tr></thead>
                    <tbody>${undoRows}</tbody>
                </table>
            </div>
        </section>

        <section class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.6rem">
                <div>
                    <h2>3. Graph Partitioning (Reference Model: CNN Block · <code>AncestorSplitStrategy</code>)</h2>
                    <p class="section-desc">Split at <code>${esc(part.splitNode)}</code> across boundary tensor(s): ${part.cutTensors.map((t) => `<code>${esc(t)}</code>`).join(", ") || "None"}.</p>
                </div>
                <div>
                    ${part.onnx.head ? `<span style="margin-right:0.4rem">Head: ${makeNetronLinks(part.onnx.head, "head.onnx")}</span>` : ""}
                    ${part.onnx.tail ? `<span>Tail: ${makeNetronLinks(part.onnx.tail, "tail.onnx")}</span>` : ""}
                </div>
            </div>
            ${renderLegend("onnx-ir")}
            <div class="svg-compare">${partSvgs}</div>
        </section>`;
}

function renderOperatorsTab(profile) {
    if (!profile || !profile.operators) {
        return `<div class="card"><p>No operator coverage data available. Run <code>npm run snapshot:fast</code>.</p></div>`;
    }

    const q = state.opSearch.trim().toLowerCase();
    const filtered = profile.operators.filter((op) => {
        if (q && !op.opType.toLowerCase().includes(q) && !(op.category ?? "").toLowerCase().includes(q)) {
            return false;
        }
        if (state.opStatusFilter !== "all" && op.status !== state.opStatusFilter) return false;
        if (state.opLevelFilter !== "all" && String(op.level) !== state.opLevelFilter) return false;
        return true;
    });

    if (!state.selectedOp && filtered.length > 0) {
        state.selectedOp = filtered.find((o) => o.hasTreeSvg)?.opType ?? filtered[0].opType;
    }
    const detailOp = profile.operators.find((o) => o.opType === state.selectedOp) ?? filtered[0];

    const levels = [...new Set(profile.operators.map((o) => o.level))].sort((a, b) => b - a);
    const rows = filtered
        .map((op) => {
            const activeStyle = detailOp && op.opType === detailOp.opType ? 'style="background:var(--accent-soft)"' : "";
            const lvl = op.level >= 0 ? `<strong>L${op.level}</strong>` : "—";
            const ratio =
                op.bestScalarComputeRatio !== undefined
                    ? `${Math.round(op.bestScalarComputeRatio * 100)}%`
                    : "—";
            const modelDot = op.models?.before ? `<span class="badge badge-pass" title="Isolated .onnx models available">.onnx</span>` : "";
            const rt = op.probe?.ort?.runtimeDisabled;
            const rtCell = rt
                ? `<code style="font-size:0.75rem">${rt.beforeMedianMs.toFixed(2)}→${rt.afterMedianMs.toFixed(2)}ms</code>`
                : op.probe
                  ? `<code style="font-size:0.75rem">${op.probe.compileDurationMs.toFixed(1)}ms</code>`
                  : `<span style="color:var(--text-muted)">—</span>`;
            return `
                <tr class="clickable" data-select-op="${esc(op.opType)}" ${activeStyle}>
                    <td><code>${esc(op.opType)}</code> ${modelDot}</td>
                    <td>${lvl}</td>
                    <td>${formatStatusBadge(op.status)}</td>
                    <td>${ratio}</td>
                    <td>${rtCell}</td>
                    <td>${op.directRecipes.length}</td>
                </tr>`;
        })
        .join("");

    let detailHtml = `<div class="card detail-panel"><p class="section-desc">Select an operator to inspect its lowering tree, recipes, and isolated ONNX models.</p></div>`;
    if (detailOp) {
        const treePath = `trees/${detailOp.opType}.svg`;
        const recipesHtml =
            detailOp.directRecipes.length > 0
                ? detailOp.directRecipes
                      .map(
                          (r) =>
                              `<tr><td><code>${esc(r.name)}</code></td><td>${esc(r.phase)}</td><td><span class="badge ${r.precision === "exact" ? "badge-pass" : "badge-warn"}">${esc(r.precision)}</span></td><td>${r.priority}</td><td>${esc(r.shapeSupport)}</td></tr>`,
                      )
                      .join("")
                : `<tr><td colspan="5" style="color:var(--text-muted)">No direct recipes (native primitive or gap)</td></tr>`;

        const m = detailOp.models;
        const p = detailOp.probe;
        const probeBox = p
            ? `
            <div class="diff-box" style="margin:0 0 0.9rem">
                <div style="font-size:0.8rem;font-weight:700;margin-bottom:0.4rem">
                    Micro-Probe Telemetry (<code>${esc(profile.name)}</code> · ORT <code>graphOptimizationLevel: "disabled"</code>)
                </div>
                <div style="font-size:0.78rem;color:var(--text-muted);margin-bottom:0.45rem">
                    Synthetic inputs: ${p.inputShapes?.length ? p.inputShapes.map((s) => `<code>${esc(s)}</code>`).join(", ") : "none"}
                    · <em>Note: tiny probe shapes reflect JS↔WASM boundary overhead alongside op execution.</em>
                </div>
                <div class="table-wrap">
                    <table>
                        <thead>
                            <tr>
                                <th>Ops (Before → After)</th>
                                <th>Loops</th>
                                <th>Compile Time</th>
                                <th>ORT Check</th>
                                <th>ORT Latency (Before → After)</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td>${p.beforeOps} → <strong>${p.totalOps}</strong></td>
                                <td>${p.loopCount > 0 ? `<strong>${p.loopCount}</strong> (d=${p.maxLoopDepth})` : "0"}</td>
                                <td><code>${p.compileDurationMs.toFixed(1)} ms</code></td>
                                <td>${formatOrtBadge(p.ort)}</td>
                                <td>${formatOrtRuntimeSingle(p.ort?.runtimeDisabled)}</td>
                            </tr>
                        </tbody>
                    </table>
                </div>
            </div>`
            : "";

        const modelsBox = m
            ? `
            <div class="diff-box" style="margin:0 0 0.9rem">
                <div style="font-size:0.8rem;font-weight:700;margin-bottom:0.45rem">Isolated ONNX Models (Inspect in Netron)</div>
                <div style="display:flex;flex-wrap:wrap;gap:0.45rem">
                    ${m.before ? makeNetronLinks(m.before, "before.onnx") : ""}
                    ${m.vectorDsp ? makeNetronLinks(m.vectorDsp, "vector-dsp.onnx") : ""}
                    ${m.scalarCgra ? makeNetronLinks(m.scalarCgra, "scalar-cgra.onnx") : ""}
                </div>
            </div>`
            : "";

        const viewTabs = [
            { id: "tree", label: "Lowering Tree", svg: detailOp.hasTreeSvg ? treePath : null, legend: "recipe-tree", title: `${detailOp.opType} Lowering Tree` },
            ...(m
                ? [
                      { id: "before", label: "Before IR", svg: m.beforeSvg ?? null, legend: "onnx-ir", title: `${detailOp.opType} — Before ONNX IR` },
                      { id: "vectorDsp", label: "After (vector-dsp)", svg: m.vectorDspSvg ?? null, legend: "onnx-ir", title: `${detailOp.opType} — After vector-dsp IR` },
                      { id: "scalarCgra", label: "After (scalar-cgra)", svg: m.scalarCgraSvg ?? null, legend: "onnx-ir", title: `${detailOp.opType} — After scalar-cgra IR` },
                  ]
                : []),
        ];
        const activeView = viewTabs.find((v) => v.id === state.opViewMode) ?? viewTabs[0];
        const viewSwitchHtml =
            viewTabs.length > 1
                ? `<div class="pill-bar" style="margin-bottom:0.4rem">
                    ${viewTabs
                        .map(
                            (v) =>
                                `<button class="pill-btn ${v.id === activeView.id ? "active" : ""}" data-op-view="${esc(v.id)}">${esc(v.label)}${!v.svg && v.id !== "tree" ? " (large)" : ""}</button>`,
                        )
                        .join("")}
                   </div>`
                : "";

        const diagramHtml = activeView.svg
            ? `
                ${renderLegend(activeView.legend)}
                <div class="svg-frame">
                    <div class="svg-frame-head">
                        <span>${esc(activeView.title)}</span>
                        <button class="btn-sm" data-open-svg="${esc(activeView.svg)}" data-svg-title="${esc(activeView.title)}">⤢ Pan/Zoom</button>
                    </div>
                    <div class="svg-preview" data-open-svg="${esc(activeView.svg)}" data-svg-title="${esc(activeView.title)}">
                        <img src="./${esc(activeView.svg)}" alt="${esc(activeView.title)}" />
                    </div>
                </div>`
            : activeView.id === "tree"
              ? `<p style="font-size:0.84rem;color:var(--text-muted)">No per-operator tree SVG rendered for this native primitive.</p>`
              : `<p style="font-size:0.84rem;color:var(--text-muted)">This lowered ONNX IR exceeds 140 ops and was omitted as an inline SVG to keep the browser snappy — download the isolated <code>.onnx</code> file above to inspect it in Netron.</p>`;

        detailHtml = `
            <div class="card detail-panel">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:0.6rem;flex-wrap:wrap">
                    <h2 style="margin:0"><code>${esc(detailOp.opType)}</code></h2>
                    <div>
                        ${formatStatusBadge(detailOp.status)}
                        ${detailOp.level >= 0 ? `<span class="badge badge-purple">L${detailOp.level}</span>` : ""}
                        ${detailOp.bestShapeSupport ? `<span class="badge badge-info">${esc(detailOp.bestShapeSupport)}</span>` : ""}
                    </div>
                </div>
                <p class="section-desc" style="margin-top:0.35rem">
                    Category: <strong>${esc(detailOp.category ?? "—")}</strong> · Max Depth: <strong>${detailOp.maxLoweringDepth}</strong> · Readiness: <strong>${esc(detailOp.scalarReadiness ?? "—")}</strong>
                    ${detailOp.approxRoots?.length ? `<br/>Approx Roots: ${detailOp.approxRoots.map((r) => `<code>${esc(r)}</code>`).join(", ")}` : ""}
                </p>
                ${probeBox}
                ${modelsBox}
                <div class="table-wrap" style="margin-bottom:0.9rem">
                    <table>
                        <thead><tr><th>Recipe</th><th>Phase</th><th>Precision</th><th>Prio</th><th>Shapes</th></tr></thead>
                        <tbody>${recipesHtml}</tbody>
                    </table>
                </div>
                ${viewSwitchHtml}
                ${diagramHtml}
            </div>`;
    }

    return `
        <div class="toolbar">
            <input id="opSearchInput" class="search-input" type="search" placeholder="Search operators or categories (e.g., Softmax, Normalization)…" value="${esc(state.opSearch)}" />
            <select id="opStatusSelect" class="filter-select">
                <option value="all" ${state.opStatusFilter === "all" ? "selected" : ""}>All statuses (${profile.operators.length})</option>
                <option value="native-primitive" ${state.opStatusFilter === "native-primitive" ? "selected" : ""}>Native primitives</option>
                <option value="fully-lowerable-exact" ${state.opStatusFilter === "fully-lowerable-exact" ? "selected" : ""}>Fully lowerable (Exact)</option>
                <option value="fully-lowerable-approx" ${state.opStatusFilter === "fully-lowerable-approx" ? "selected" : ""}>Fully lowerable (Approx)</option>
                <option value="unhandled-gap" ${state.opStatusFilter === "unhandled-gap" ? "selected" : ""}>Unhandled gaps</option>
            </select>
            <select id="opLevelSelect" class="filter-select">
                <option value="all" ${state.opLevelFilter === "all" ? "selected" : ""}>All levels</option>
                ${levels.map((l) => `<option value="${l}" ${state.opLevelFilter === String(l) ? "selected" : ""}>${l >= 0 ? `Level L${l}` : "Unstratified"}</option>`).join("")}
            </select>
            <span style="font-size:0.84rem;color:var(--text-muted)">Showing <strong>${filtered.length}</strong> operators</span>
        </div>
        <div class="operator-layout">
            <div class="table-wrap">
                <table>
                    <thead><tr><th>Operator</th><th>Level</th><th>Status</th><th>0D Ratio</th><th>ORT (off)</th><th>Recipes</th></tr></thead>
                    <tbody>${rows}</tbody>
                </table>
            </div>
            ${detailHtml}
        </div>`;
}

function renderBenchmarksTab(profile) {
    const benches = profile?.fusedBenchmarks ?? [];
    const scenarios = profile?.scenarioBenchmarks ?? [];
    if (benches.length === 0 && scenarios.length === 0) {
        return `<div class="card"><p>No end-to-end benchmarks present yet. Run <code>npm run snapshot:fast</code>.</p></div>`;
    }

    const q = state.benchSearch.trim().toLowerCase();
    const filtered = benches
        .filter((b) => !q || b.opType.toLowerCase().includes(q))
        .sort((a, b) => {
            if (state.benchSort === "name") return a.opType.localeCompare(b.opType);
            if (state.benchSort === "ops") return b.totalOps - a.totalOps;
            if (state.benchSort === "compute") return b.scalarComputeCount - a.scalarComputeCount;
            return b.loopCount - a.loopCount || b.totalOps - a.totalOps;
        });

    const opProbeByType = new Map((profile.operators ?? []).map((o) => [o.opType, o.probe]));
    const benchHeaders = [
        "Operator",
        "Status",
        "Fused Loops",
        "Max Depth",
        "Unfused Loops",
        "0D Compute",
        "Infra Ops",
        "Total Ops",
        "Compile ms",
        "ORT off (ms)",
        "Leaks",
    ];
    const benchExportRows = filtered.map((b) => {
        const pr = opProbeByType.get(b.opType);
        const rt = pr?.ort?.runtimeDisabled;
        return [
            b.opType,
            b.succeeded ? "PASS" : "FAIL",
            b.loopCount,
            b.maxLoopDepth,
            b.unfusedLoopCount ?? "-",
            b.scalarComputeCount,
            b.indexingScalarCount + b.controlMemoryViewCount,
            b.totalOps,
            b.compileDurationMs !== undefined ? b.compileDurationMs.toFixed(1) : "-",
            rt ? `${rt.beforeMedianMs.toFixed(2)}->${rt.afterMedianMs.toFixed(2)} (${rt.speedupRatio.toFixed(2)}x)` : "-",
            (b.unloweredNonNativeOps ?? []).join(", ") || "None",
        ];
    });
    const benchExportBtns = registerExportTable(
        `bench_${profile.name}`,
        `ONNX-Flow End-to-End Benchmarks (${profile.name})`,
        benchHeaders,
        benchExportRows,
    );

    const renderRows = (list) =>
        list
            .map((b) => {
                const leaks =
                    (b.unloweredNonNativeOps ?? []).length > 0
                        ? b.unloweredNonNativeOps.map((l) => `<span class="badge badge-fail">${esc(l)}</span>`).join(" ")
                        : `<span class="badge badge-pass">None</span>`;
                const variants = (b.variants ?? [])
                    .map((v) => `<code>${esc(v.label)}</code>: ${v.loopCount}L, ${v.totalOps} ops`)
                    .join("<br>");
                const pr = opProbeByType.get(b.opType);
                const compileCell =
                    b.compileDurationMs !== undefined
                        ? `<code>${b.compileDurationMs.toFixed(1)} ms</code>`
                        : "—";
                return `
                    <tr>
                        <td><code>${esc(b.opType)}</code></td>
                        <td><span class="badge ${b.succeeded ? "badge-pass" : "badge-fail"}">${b.succeeded ? "PASS" : "FAIL"}</span></td>
                        <td><strong>${b.loopCount}</strong> (d=${b.maxLoopDepth})</td>
                        <td>${b.unfusedLoopCount !== undefined ? b.unfusedLoopCount : "—"}</td>
                        <td>${b.scalarComputeCount}</td>
                        <td>${b.indexingScalarCount + b.controlMemoryViewCount}</td>
                        <td><strong>${b.totalOps}</strong></td>
                        <td>${compileCell}</td>
                        <td style="white-space:nowrap">${formatOrtRuntimeSingle(pr?.ort?.runtimeDisabled)}</td>
                        <td>${leaks}</td>
                        <td style="font-size:0.78rem">${variants || "—"}</td>
                    </tr>`;
            })
            .join("");

    return `
        ${
            scenarios.length > 0
                ? `
            <section class="card">
                <h2>Multi-Op &amp; Dynamic-Shape Scenarios (<code>${esc(profile.name)}</code>)</h2>
                <div class="table-wrap">
                    <table>
                        <thead><tr><th>Scenario</th><th>Status</th><th>Fused Loops</th><th>Unfused</th><th>0D Compute</th><th>Infra Ops</th><th>Total Ops</th><th>Compile</th><th>ORT (off)</th><th>Leaks</th><th>Mode / Schedule Deltas</th></tr></thead>
                        <tbody>${renderRows(scenarios)}</tbody>
                    </table>
                </div>
            </section>`
                : ""
        }
        <section class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;flex-wrap:wrap;margin-bottom:0.6rem">
                <h2 style="margin:0">Single-Operator End-to-End Benchmarks (<code>${esc(profile.name)}</code>)</h2>
                <div style="display:flex;gap:0.4rem">${benchExportBtns}</div>
            </div>
            <div class="toolbar">
                <input id="benchSearchInput" class="search-input" type="search" placeholder="Filter benchmarked operators…" value="${esc(state.benchSearch)}" />
                <select id="benchSortSelect" class="filter-select">
                    <option value="loops" ${state.benchSort === "loops" ? "selected" : ""}>Sort by Fused Loops</option>
                    <option value="ops" ${state.benchSort === "ops" ? "selected" : ""}>Sort by Total Ops</option>
                    <option value="compute" ${state.benchSort === "compute" ? "selected" : ""}>Sort by 0D Compute</option>
                    <option value="name" ${state.benchSort === "name" ? "selected" : ""}>Sort Alphabetically</option>
                </select>
                <span style="font-size:0.84rem;color:var(--text-muted)">Showing <strong>${filtered.length}</strong> / ${benches.length} operators</span>
            </div>
            <div class="table-wrap">
                <table>
                    <thead><tr><th>Operator</th><th>Status</th><th>Fused Loops</th><th>Unfused</th><th>0D Compute</th><th>Infra Ops</th><th>Total Ops</th><th>Compile</th><th>ORT (off)</th><th>Leaks</th><th>Mode / Schedule Deltas</th></tr></thead>
                    <tbody>${renderRows(filtered)}</tbody>
                </table>
            </div>
        </section>`;
}

// =========================================================================
// Model Zoo Benchmark Tab (Real-World ONNX Models + Dual-Mode ORT Runtime)
// =========================================================================
function renderZooTab() {
    const zoo = state.data.zoo;
    if (!zoo || !Array.isArray(zoo.models) || zoo.models.length === 0) {
        return `
            <section class="card">
                <h2>Real-World ONNX Model Zoo Benchmarks</h2>
                <p class="section-desc">
                    No Model Zoo results are bundled in <code>data/atlas.json</code> yet. Run
                    <code>npm run zoo</code> (smoke tier) or <code>npm run zoo:standard</code> to download
                    verified ONNX models, compile them across target profiles, and measure dual-mode ORT runtimes.
                </p>
            </section>`;
    }

    const models = zoo.models;
    const domains = [...new Set(models.map((m) => m.domain))].sort((a, b) => a.localeCompare(b));
    const filtered =
        state.zooDomainFilter === "all"
            ? models
            : models.filter((m) => m.domain === state.zooDomainFilter);

    const okModels = models.filter((m) => !m.error);
    let ortChecked = 0;
    let ortPassed = 0;
    let ortLoadChecked = 0;
    let ortLoadPassed = 0;
    const optSpeedupsOff = [];
    const residualSet = new Set();

    for (const m of okModels) {
        for (const v of m.variants ?? []) {
            if (v.ort && v.ort.status !== "skipped") {
                const isLoadOnly = v.ort.mode === "load_only" || v.ort.status === "load_pass";
                if (isLoadOnly) {
                    ortLoadChecked++;
                    if (v.ort.status === "load_pass") ortLoadPassed++;
                } else {
                    ortChecked++;
                    if (v.ort.status === "pass") ortPassed++;
                }
            }
            if (v.id === "opt_only" && v.ort?.runtimeDisabled?.speedupRatio) {
                optSpeedupsOff.push(v.ort.runtimeDisabled.speedupRatio);
            }
            if (v.id === "scalar_cgra") {
                for (const r of v.residualNonNativeOps ?? []) residualSet.add(r);
            }
        }
    }

    const avgOptSpeedup =
        optSpeedupsOff.length > 0
            ? (optSpeedupsOff.reduce((a, b) => a + b, 0) / optSpeedupsOff.length).toFixed(2)
            : "—";

    const exportHeaders = [
        "Model",
        "Domain",
        "Variant",
        "Baseline Ops",
        "After Ops",
        "Loops",
        "Native %",
        "Compile (ms)",
        "ORT Check",
        "ORT off (ms)",
        "ORT all (ms)",
        "Residual Ops",
    ];
    const exportRows = [];
    for (const m of filtered) {
        for (const v of m.variants ?? []) {
            exportRows.push([
                m.name,
                m.domain,
                v.label,
                m.baselineOps,
                v.error ? "ERR" : v.totalOps,
                v.error ? "-" : v.loopCount > 0 ? `${v.loopCount} (d=${v.maxLoopDepth})` : "0",
                v.nativeCoveragePct !== undefined ? `${v.nativeCoveragePct.toFixed(1)}%` : "-",
                v.error ? "-" : v.compileDurationMs.toFixed(1),
                v.ort?.status ?? "skipped",
                v.ort?.runtimeDisabled
                    ? `${v.ort.runtimeDisabled.beforeMedianMs.toFixed(2)}->${v.ort.runtimeDisabled.afterMedianMs.toFixed(2)} (${v.ort.runtimeDisabled.speedupRatio.toFixed(2)}x)`
                    : "-",
                v.ort?.runtimeAll
                    ? `${v.ort.runtimeAll.beforeMedianMs.toFixed(2)}->${v.ort.runtimeAll.afterMedianMs.toFixed(2)} (${v.ort.runtimeAll.speedupRatio.toFixed(2)}x)`
                    : "-",
                (v.residualNonNativeOps ?? []).join(", ") || "None",
            ]);
        }
    }
    const exportBtns = registerExportTable(
        "model_zoo_all",
        "ONNX-Flow Real-World Model Zoo Benchmark Suite",
        exportHeaders,
        exportRows,
    );

    const domainPills = [
        `<button class="pill-btn ${state.zooDomainFilter === "all" ? "active" : ""}" data-zoo-domain="all">All Domains (${models.length})</button>`,
        ...domains.map((d) => {
            const cnt = models.filter((m) => m.domain === d).length;
            return `<button class="pill-btn ${state.zooDomainFilter === d ? "active" : ""}" data-zoo-domain="${esc(d)}">${esc(d)} (${cnt})</button>`;
        }),
    ].join("");

    const cardsHtml = filtered
        .map((m) => {
            const sizeMb = (m.sizeBytes / (1024 * 1024)).toFixed(2);
            if (m.error) {
                return `
                    <section class="card">
                        <h2>${esc(m.name)} <code>${esc(m.id)}</code></h2>
                        <p><span class="badge badge-fail">ERROR: ${esc(m.error)}</span></p>
                    </section>`;
            }
            const baseOps = Math.max(1, m.baselineOps);
            const topBaseline = Object.entries(m.baselineOpCounts ?? {})
                .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
                .slice(0, 10)
                .map(([op, cnt]) => `<span class="badge badge-muted"><code>${esc(op)}</code>×${cnt}</span>`)
                .join(" ");

            const rows = (m.variants ?? [])
                .map((v) => {
                    if (v.error) {
                        return `<tr><td><strong>${esc(v.label)}</strong></td><td colspan="7"><span class="badge badge-fail">ERROR: ${esc(v.error)}</span></td></tr>`;
                    }
                    const deltaPct = Math.round(((v.totalOps - baseOps) / baseOps) * 100);
                    const sign = deltaPct > 0 ? "+" : "";
                    const pctCls = deltaPct < 0 ? "badge-pass" : deltaPct === 0 ? "badge-muted" : "badge-info";
                    const covCell =
                        v.nativeCoveragePct !== undefined
                            ? `<span class="badge ${v.nativeCoveragePct >= 99.9 ? "badge-pass" : v.nativeCoveragePct >= 80 ? "badge-info" : "badge-warn"}">${v.nativeCoveragePct.toFixed(1)}%</span>`
                            : `<span style="color:var(--text-muted)">—</span>`;
                    const residualCell =
                        v.targetProfile === undefined
                            ? `<span style="color:var(--text-muted)">—</span>`
                            : (v.residualNonNativeOps ?? []).length > 0
                              ? v.residualNonNativeOps
                                    .map((r) => `<span class="badge badge-warn">${esc(r)}</span>`)
                                    .join(" ")
                              : `<span class="badge badge-pass">None</span>`;
                    return `
                        <tr>
                            <td><strong>${esc(v.label)}</strong></td>
                            <td><strong>${v.totalOps}</strong> <span class="badge ${pctCls}">${sign}${deltaPct}%</span></td>
                            <td>${v.loopCount > 0 ? `<strong>${v.loopCount}</strong> (d=${v.maxLoopDepth})` : "0"}</td>
                            <td>${covCell}</td>
                            <td><code>${v.compileDurationMs.toFixed(1)} ms</code></td>
                            <td>${formatOrtBadge(v.ort)}</td>
                            <td style="white-space:nowrap">${formatOrtRuntimeDual(v.ort)}</td>
                            <td>${residualCell}</td>
                        </tr>`;
                })
                .join("");

            return `
                <section class="card">
                    <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;flex-wrap:wrap;margin-bottom:0.55rem">
                        <div>
                            <div style="display:flex;gap:0.4rem;flex-wrap:wrap;margin-bottom:0.3rem">
                                <span class="badge badge-info">${esc(m.domain)}</span>
                                <span class="badge badge-purple">${esc(m.architecture)}</span>
                                <span class="badge badge-muted">Opset ${m.originalOpset} · ${sizeMb} MB · tier: ${esc(m.tier)}</span>
                            </div>
                            <h2 style="margin:0">${esc(m.name)} <code style="font-size:0.88rem">${esc(m.id)}</code></h2>
                        </div>
                        <a class="btn-sm" href="${esc(m.sourceUrl)}" target="_blank" rel="noopener">↗ Model Source</a>
                    </div>
                    <p class="section-desc" style="margin-bottom:0.55rem">
                        Inputs: ${m.inputShapes?.length ? m.inputShapes.map((s) => `<code>${esc(s)}</code>`).join(", ") : "—"}
                        · Baseline: <strong>${m.baselineOps}</strong> ops across <strong>${m.baselineUniqueOpTypes}</strong> unique op types
                    </p>
                    <div style="display:flex;flex-wrap:wrap;gap:0.35rem;margin-bottom:0.75rem">${topBaseline}</div>
                    <div class="table-wrap">
                        <table>
                            <thead>
                                <tr>
                                    <th>Configuration</th>
                                    <th>Ops (Δ)</th>
                                    <th>Loops</th>
                                    <th>Native %</th>
                                    <th>Compile</th>
                                    <th>ORT Check</th>
                                    <th>ORT Runtime (off / all)</th>
                                    <th>Residual Gaps</th>
                                </tr>
                            </thead>
                            <tbody>${rows}</tbody>
                        </table>
                    </div>
                </section>`;
        })
        .join("");

    const residualSummary =
        residualSet.size > 0
            ? [...residualSet]
                  .sort((a, b) => a.localeCompare(b))
                  .map((r) => `<span class="badge badge-warn">${esc(r)}</span>`)
                  .join(" ")
            : `<span class="badge badge-pass">None — 100% lowered</span>`;

    return `
        <section class="card">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;flex-wrap:wrap">
                <div>
                    <h2>Real-World ONNX Model Zoo Benchmarks</h2>
                    <p class="section-desc">
                        Manifest-driven evaluation on externally authored ONNX models (tier: <code>${esc(zoo.tier)}</code>).
                        ORT timing uses single-threaded WASM with warmup + adaptive median under both
                        <code>graphOptimizationLevel: "disabled"</code> (isolates <code>onnx-flow</code>) and <code>"all"</code> (end-to-end ORT).
                    </p>
                </div>
                <div style="display:flex;gap:0.4rem;flex-wrap:wrap">
                    ${exportBtns}
                    <a class="btn-sm" href="./showcases/05_model_zoo.tex" download>⬇ .tex</a>
                    <a class="btn-sm" href="./showcases/05_model_zoo.csv" download>⬇ .csv</a>
                </div>
            </div>
            <div class="kpi-grid" style="margin:0.8rem 0">
                <div class="kpi-card"><div class="kpi-val">${okModels.length}/${models.length}</div><div class="kpi-lbl">Real Models Evaluated</div></div>
                <div class="kpi-card"><div class="kpi-val">${ortPassed}/${ortChecked}</div><div class="kpi-lbl">ORT Numerical Checks Passed</div></div>
                ${
                    ortLoadChecked > 0
                        ? `<div class="kpi-card"><div class="kpi-val">${ortLoadPassed}/${ortLoadChecked}</div><div class="kpi-lbl">ORT Load-Only Checks Valid</div></div>`
                        : ""
                }
                <div class="kpi-card"><div class="kpi-val">${avgOptSpeedup}×</div><div class="kpi-lbl">Mean Opt-Only ORT Speedup (off)</div></div>
                <div class="kpi-card"><div class="kpi-val">${residualSet.size}</div><div class="kpi-lbl">Unique Scalar-CGRA Residual Gaps</div></div>
            </div>
            <div style="font-size:0.82rem;margin-bottom:0.75rem"><strong>Scalar-CGRA Residual Gaps Across Zoo:</strong> ${residualSummary}</div>
            <div class="pill-bar">${domainPills}</div>
        </section>
        ${cardsHtml}`;
}

let mapPanZoom = null;

async function renderMapsTab(profile) {
    const maps = [
        { key: "fullAtlasSvg", label: `${profile.name} Full Decomposition Map`, path: profile.maps.fullAtlasSvg },
        ...(profile.maps.canonOnlySvg
            ? [{ key: "canonOnlySvg", label: "Algebraic Canonicalization Only (No Loops)", path: profile.maps.canonOnlySvg }]
            : []),
        { key: "hierarchySvg", label: `${profile.name} Emergent Abstraction Hierarchy`, path: profile.maps.hierarchySvg },
    ];
    const current = maps.find((m) => m.key === state.activeMapKey) ?? maps[0];

    const buttons = maps
        .map(
            (m) =>
                `<button class="btn-sm" data-select-map="${esc(m.key)}" style="${m.key === current.key ? "border-color:var(--accent);color:var(--accent);font-weight:700" : ""}">${esc(m.label)}</button>`,
        )
        .join("");

    el("app").innerHTML = DOMPurify.sanitize(
        `
        <section class="card">
            <div class="toolbar" style="justify-content:space-between;margin-bottom:0.4rem">
                <div style="display:flex;gap:0.45rem;flex-wrap:wrap">${buttons}</div>
                <div style="display:flex;gap:0.4rem;align-items:center">
                    <button id="mapZoomOut" class="btn-sm">−</button>
                    <span id="mapZoomLabel" class="zoom-label">100%</span>
                    <button id="mapZoomIn" class="btn-sm">+</button>
                    <button id="mapZoomFit" class="btn-sm">Fit</button>
                    <a class="btn-sm" href="./${esc(current.path)}" target="_blank" rel="noopener">Open Raw SVG</a>
                </div>
            </div>
            ${renderLegend(current.key === "hierarchySvg" ? "hierarchy" : "recipe-tree")}
            <div id="mapViewport" class="map-viewport">
                <div id="mapCanvas" class="map-canvas"><div class="loading-state">Loading ${esc(current.path)}…</div></div>
            </div>
        </section>`,
        { ADD_ATTR: ["target"] },
    );

    try {
        const safeMapPath = sanitizeAssetPath(current.path);
        if (!safeMapPath) throw new Error("Invalid map path");
        const resp = await fetch(`./${safeMapPath}`);
        const svgText = await resp.text();
        const canvas = el("mapCanvas");
        if (!canvas) return;
        mountSafeSvg(canvas, svgText);
        mapPanZoom = createPanZoom(el("mapViewport"), canvas, el("mapZoomLabel"));
        el("mapZoomIn")?.addEventListener("click", () => mapPanZoom.zoomBy(1.25));
        el("mapZoomOut")?.addEventListener("click", () => mapPanZoom.zoomBy(0.8));
        el("mapZoomFit")?.addEventListener("click", () => mapPanZoom.fit());
        requestAnimationFrame(() => mapPanZoom.fit());
    } catch (err) {
        const canvas = el("mapCanvas");
        if (canvas) canvas.textContent = `Failed to load SVG: ${err.message}`;
    }
}

// =========================================================================
// Main Render Loop & Delegated Interactions
// =========================================================================
function render() {
    exportRegistry.clear();
    syncHashFromState();

    const profile = state.data.profiles[state.activeProfile] ?? Object.values(state.data.profiles)[0];

    document.querySelectorAll(".tab").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.tab === state.activeTab);
    });

    if (state.activeTab === "maps" && profile) {
        void renderMapsTab(profile);
        return;
    }

    let html = "";
    switch (state.activeTab) {
        case "overview":
            html = renderOverview(profile);
            break;
        case "guide":
            html = renderGuideTab(profile);
            break;
        case "targets":
            html = renderShowcaseTab(
                "targets",
                "Target Profiles & Recipe Policies",
                "Shows how `TargetProfile` (`nativePrimitives`, `nativeTensorOps`, `nativeOpDataTypes`) and `RecipeFilterOptions` (`exactOnly`) tailor lowering across the 3 Reference Models and Extra Examples.",
            );
            break;
        case "optimizations":
            html = renderShowcaseTab(
                "optimizations",
                "Optimization Pass Ablation & Fixed-Point Groups",
                "Evaluates `ConvBnFolding`, `DCE`, `ConstantFolding`, `AlgebraicSimplification`, `CSE`, `ShapeOptimization`, and `FixedPointPassGroup` across the 3 Reference Models + 6-Pass Extra Example.",
            );
            break;
        case "schedules":
            html = renderShowcaseTab(
                "schedules",
                "Schedules, Loop Fusion & Codegen Modes",
                "Compares `flat-loops` vs `sfu-loops`, `Pointer` vs `Radix`, `useScanOutputs`, `tileSize`, `fuseMultiOutput`, `Schedule.stopAt`, and `Schedule.cacheRead` across all 3 Reference Models.",
            );
            break;
        case "history":
            html = renderHistoryTab();
            break;
        case "operators":
            html = renderOperatorsTab(profile);
            break;
        case "benchmarks":
            html = renderBenchmarksTab(profile);
            break;
        case "zoo":
            html = renderZooTab();
            break;
        case "model":
            html = renderShowcaseTab(
                "model",
                "Custom ONNX Model Diagnostic",
                "Before/after compilation telemetry, IR SVGs, Netron `.onnx` exports, and ORT checks for user-supplied models (`--model`).",
            );
            break;
    }

    el("app").innerHTML = DOMPurify.sanitize(html, { ADD_ATTR: ["target"] });

    const opSearch = el("opSearchInput");
    if (opSearch) {
        opSearch.addEventListener("input", (e) => {
            state.opSearch = e.target.value;
            render();
            const restored = el("opSearchInput");
            if (restored) {
                restored.focus();
                restored.setSelectionRange(restored.value.length, restored.value.length);
            }
        });
    }
    el("opStatusSelect")?.addEventListener("change", (e) => {
        state.opStatusFilter = e.target.value;
        render();
    });
    el("opLevelSelect")?.addEventListener("change", (e) => {
        state.opLevelFilter = e.target.value;
        render();
    });
    const benchSearch = el("benchSearchInput");
    if (benchSearch) {
        benchSearch.addEventListener("input", (e) => {
            state.benchSearch = e.target.value;
            render();
            const restored = el("benchSearchInput");
            if (restored) {
                restored.focus();
                restored.setSelectionRange(restored.value.length, restored.value.length);
            }
        });
    }
    el("benchSortSelect")?.addEventListener("change", (e) => {
        state.benchSort = e.target.value;
        render();
    });
}

async function init() {
    el("tabbar").addEventListener("click", (e) => {
        const btn = e.target.closest(".tab");
        if (!btn) return;
        state.activeTab = btn.dataset.tab;
        render();
    });

    el("app").addEventListener("click", (e) => {
        const svgBtn = e.target.closest("[data-open-svg]");
        if (svgBtn) {
            void openSvgModal(svgBtn.dataset.openSvg, svgBtn.dataset.svgTitle);
            return;
        }
        const goto = e.target.closest("[data-goto-tab]");
        if (goto) {
            state.activeTab = goto.dataset.gotoTab;
            render();
            return;
        }
        const opRow = e.target.closest("[data-select-op]");
        if (opRow) {
            state.selectedOp = opRow.dataset.selectOp;
            render();
            return;
        }
        const opViewBtn = e.target.closest("[data-op-view]");
        if (opViewBtn) {
            state.opViewMode = opViewBtn.dataset.opView;
            render();
            return;
        }
        const mapBtn = e.target.closest("[data-select-map]");
        if (mapBtn) {
            state.activeMapKey = mapBtn.dataset.selectMap;
            render();
            return;
        }
        const modelBtn = e.target.closest("[data-model-filter]");
        if (modelBtn) {
            state.modelFilter = modelBtn.dataset.modelFilter;
            render();
            return;
        }
        const zooDomainBtn = e.target.closest("[data-zoo-domain]");
        if (zooDomainBtn) {
            state.zooDomainFilter = zooDomainBtn.dataset.zooDomain;
            render();
            return;
        }
        const wtSel = e.target.closest("[data-wt-select]");
        if (wtSel) {
            state.guideWalkthroughId = wtSel.dataset.wtSelect;
            state.guideStageIdx = 0;
            render();
            return;
        }
        const wtStage = e.target.closest("[data-wt-stage]");
        if (wtStage && !wtStage.disabled) {
            state.guideStageIdx = Number(wtStage.dataset.wtStage);
            render();
            return;
        }
        const phaseBtn = e.target.closest("[data-guide-phase]");
        if (phaseBtn) {
            state.guidePhaseIdx = Number(phaseBtn.dataset.guidePhase);
            render();
            return;
        }
        const sfuClear = e.target.closest("[data-sfu-clear]");
        if (sfuClear) {
            state.whatIfSfu.clear();
            render();
            return;
        }
        const copyRaw = e.target.closest("[data-copy-raw]");
        if (copyRaw) {
            void copyText(copyRaw.dataset.copyRaw, copyRaw);
            return;
        }
        const csvBtn = e.target.closest("[data-export-csv]");
        if (csvBtn) {
            const tbl = exportRegistry.get(csvBtn.dataset.exportCsv);
            if (tbl) void copyText(toCsv(tbl.headers, tbl.rows), csvBtn);
            return;
        }
        const texBtn = e.target.closest("[data-export-latex]");
        if (texBtn) {
            const tbl = exportRegistry.get(texBtn.dataset.exportLatex);
            if (tbl) void copyText(toLatexTable(tbl.caption, tbl.headers, tbl.rows), texBtn);
        }
    });

    el("app").addEventListener("change", (e) => {
        const diffSel = e.target.closest("[data-diff-exp]");
        if (diffSel) {
            const expId = diffSel.dataset.diffExp;
            const slot = diffSel.dataset.diffSlot;
            const cur = state.diffPairs[expId] ?? {};
            state.diffPairs[expId] = { ...cur, [slot]: diffSel.value };
            render();
            return;
        }
        const sfuChk = e.target.closest("[data-sfu-root]");
        if (sfuChk) {
            const root = sfuChk.dataset.sfuRoot;
            if (sfuChk.checked) state.whatIfSfu.add(root);
            else state.whatIfSfu.delete(root);
            render();
            return;
        }
        const cfgSel = e.target.closest("[data-cfg]");
        if (cfgSel) {
            state.cfgExplorer[cfgSel.dataset.cfg] = cfgSel.value;
            render();
            return;
        }
        const cfgBool = e.target.closest("[data-cfg-bool]");
        if (cfgBool) {
            state.cfgExplorer[cfgBool.dataset.cfgBool] = cfgBool.checked;
            render();
        }
    });

    el("shareLinkBtn").addEventListener("click", () => {
        syncHashFromState();
        void copyText(window.location.href, el("shareLinkBtn"));
    });

    el("themeToggle").addEventListener("click", () => {
        const root = document.documentElement;
        const next = root.dataset.theme === "dark" ? "light" : "dark";
        root.dataset.theme = next;
        el("themeToggle").textContent = next === "dark" ? "☀️ Light" : "🌙 Dark";
    });

    el("svgModalClose").addEventListener("click", () => el("svgModal").classList.add("hidden"));
    el("zoomInBtn").addEventListener("click", () => modalPanZoom?.zoomBy(1.25));
    el("zoomOutBtn").addEventListener("click", () => modalPanZoom?.zoomBy(0.8));
    el("zoomResetBtn").addEventListener("click", () => modalPanZoom?.fit());
    window.addEventListener("keydown", (e) => {
        if (e.key === "Escape") el("svgModal").classList.add("hidden");
    });
    window.addEventListener("hashchange", () => {
        if (!state.data) return;
        applyHashToState();
        el("profileSelect").value = state.activeProfile;
        render();
    });

    try {
        const resp = await fetch("./data/atlas.json");
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        state.data = await resp.json();

        const profileNames = Object.keys(state.data.profiles ?? {});
        const select = el("profileSelect");
        select.innerHTML = DOMPurify.sanitize(
            profileNames.map((p) => `<option value="${esc(p)}">${esc(p)}</option>`).join(""),
        );
        if (profileNames.length > 0) {
            state.activeProfile = profileNames[0];
        }
        applyHashToState();
        select.value = state.activeProfile;
        select.addEventListener("change", (e) => {
            state.activeProfile = e.target.value;
            state.whatIfSfu.clear();
            render();
        });

        if (state.data.showcases?.model && state.data.showcases.model.length > 0) {
            el("customModelTab").classList.remove("hidden");
        }

        if (state.data.generatedAt) {
            el("footerMeta").innerHTML = DOMPurify.sanitize(
                `Generated <code>${esc(new Date(state.data.generatedAt).toLocaleString())}</code> by <code>onnx-flow-atlas</code>`,
            );
        }

        render();
    } catch (err) {
        el("app").innerHTML = DOMPurify.sanitize(`
            <div class="card">
                <h2>Could not load <code>./data/atlas.json</code></h2>
                <p class="section-desc">${esc(err.message)}. Make sure you open this page via a local HTTP server (<code>npm run web</code>) or GitHub Pages rather than <code>file://</code>.</p>
            </div>`);
    }
}

void init();
