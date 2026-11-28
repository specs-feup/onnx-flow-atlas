const state = {
    data: null,
    activeTab: "overview",
    activeProfile: "scalar-cgra",
    selectedOp: null,
    opSearch: "",
    opStatusFilter: "all",
    opLevelFilter: "all",
    benchSearch: "",
    benchSort: "loops",
    activeMapKey: "fullAtlasSvg",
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

function makeNetronLinks(onnxPath) {
    if (!onnxPath) return "";
    const parts = [`<a class="btn-sm" href="./${esc(onnxPath)}" download>⬇ .onnx</a>`];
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
    return `<span class="badge badge-fail" title="${esc(ort.message)}">FAIL</span>`;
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

// =========================================================================
// Pan & Zoom Controller (reused by Modal SVG Inspector & Architecture Maps)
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

async function openSvgModal(svgPath, title) {
    const modal = el("svgModal");
    const canvas = el("svgCanvas");
    el("svgModalTitle").textContent = title || svgPath;
    el("svgRawLink").href = `./${svgPath}`;
    canvas.innerHTML = `<div class="loading-state">Loading SVG…</div>`;
    modal.classList.remove("hidden");

    try {
        const resp = await fetch(`./${svgPath}`);
        const text = await resp.text();
        canvas.innerHTML = text;
        if (!modalPanZoom) {
            modalPanZoom = createPanZoom(el("svgStage"), canvas, el("zoomLabel"));
        }
        requestAnimationFrame(() => modalPanZoom.fit());
    } catch (err) {
        canvas.innerHTML = `<div class="loading-state">Failed to load SVG: ${esc(err.message)}</div>`;
    }
}

window.openSvgModal = openSvgModal;

// =========================================================================
// Shared Experiment Renderer (Targets, Optimizations, Schedules, Model)
// =========================================================================
function renderExperimentCard(exp) {
    const baseOps = Math.max(1, exp.baselineMetrics.totalOps);
    const maxVariantOps = Math.max(baseOps, ...exp.variants.map((v) => v.metrics?.totalOps ?? 0));

    const rowsHtml = exp.variants
        .map((v) => {
            if (v.error) {
                return `<tr><td><strong>${esc(v.label)}</strong></td><td colspan="6"><span class="badge badge-fail">ERROR: ${esc(v.error)}</span></td></tr>`;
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
            return `
                <tr>
                    <td><strong>${esc(v.label)}</strong></td>
                    <td><strong>${v.metrics.totalOps}</strong> <span class="badge ${pctCls}">${sign}${deltaPct}%</span></td>
                    <td>${v.metrics.loopCount > 0 ? `<strong>${v.metrics.loopCount}</strong> (d=${v.metrics.maxLoopDepth})` : "0"}</td>
                    <td><code>${v.compileDurationMs.toFixed(1)} ms</code></td>
                    <td>${leaksHtml}</td>
                    <td>${formatOrtBadge(v.ort)}</td>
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
        compareHtml = `<div class="svg-compare">${cards}</div>`;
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
                    <h2>${stripBackticks(esc(exp.title))}</h2>
                    <p class="section-desc">${stripBackticks(esc(exp.summary))}</p>
                </div>
                <div>${makeNetronLinks(exp.beforeOnnxPath)}</div>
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
                            <th>Artifacts</th>
                        </tr>
                    </thead>
                    <tbody>${rowsHtml}</tbody>
                </table>
            </div>

            ${compareHtml}

            ${
                telemetryHtml
                    ? `<details class="telemetry"><summary>Per-Pass Pipeline Telemetry (<code>applyWithReport()</code>)</summary>${telemetryHtml}</details>`
                    : ""
            }
        </section>`;
}

// =========================================================================
// Tab Views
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
        ["targets", "Target Profiles & Policies", "Compare scalar-cgra, vector-dsp, custom dtype-aware int8-npu, and exactOnly with ORT verification."],
        ["optimizations", "Optimization Pass Ablation", "See DCE, Constant Folding, Algebraic Simplification, CSE, ShapeOpt, FixedPointPassGroup, and Conv+BN folding."],
        ["schedules", "Schedules & Codegen Modes", "Compare flat-loops vs sfu-loops, Pointer vs Radix indexing, scan_outputs, tiling, stopAt, and cacheRead."],
        ["lineage", "Lineage, Undo & Partitioning", "Explore per-node provenance graphs, dependency-checked selective undo, and GraphPartitioner head/tail splits."],
    ]
        .map(
            ([tab, title, desc]) => `
            <div class="showcase-link-card" data-goto-tab="${tab}">
                <h3 style="margin:0 0 0.35rem;font-size:0.98rem">${esc(title)} →</h3>
                <p style="margin:0;font-size:0.83rem;color:var(--text-muted)">${esc(desc)}</p>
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
                <h3>Hardware SFU ROI (Approximation Roots)</h3>
                <p class="section-desc">Operators flipped to <strong>Exact</strong> if a single hardware primitive is added to <code>${esc(profile.name)}</code>.</p>
                ${bars}
            </div>`;
    }

    return `
        ${kpiHtml}
        <div class="card">
            <h2>Explore ONNX-Flow Features</h2>
            <p class="section-desc">Every showcase below runs directly against <code>@specs-feup/onnx-flow</code> with live ONNX Runtime numerical checks, styled Graphviz SVGs, and Netron-compatible <code>.onnx</code> exports.</p>
            <div class="grid-2">${showcaseCards}</div>
        </div>
        <div class="grid-2">${hierarchyHtml}${approxHtml}</div>`;
}

function renderShowcaseTab(key, title, subtitle) {
    const list = state.data.showcases?.[key] ?? [];
    if (list.length === 0) {
        return `<div class="card"><h2>${esc(title)}</h2><p class="section-desc">No data found for <code>${esc(key)}</code>. Run <code>npm run showcase</code> to generate it.</p></div>`;
    }
    return `
        <div style="margin-bottom:1rem">
            <h2 style="margin:0 0 0.25rem">${esc(title)}</h2>
            <p class="section-desc" style="margin:0">${stripBackticks(esc(subtitle))}</p>
        </div>
        ${list.map(renderExperimentCard).join("")}`;
}

function renderLineageTab() {
    const lin = state.data.lineage;
    if (!lin) {
        return `<div class="card"><h2>Lineage &amp; Partitioning</h2><p>Run <code>npm run atlas -- atlas --only lineage</code> to generate this view.</p></div>`;
    }

    // Native offline SVG lineage diagram (left: original ops -> right: derived Loop nodes)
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
            <h2>1. Per-Node Transitive Derivation Lineage (CNN Block)</h2>
            <p class="section-desc">Traced through <strong>${lin.cnnRecordedPatches}</strong> recorded patches from original <code>Conv → BatchNormalization → Relu</code> to <strong>${lin.cnnLoops.length}</strong> lowered <code>Loop</code> nodes.</p>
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
                    <h2>3. Graph Partitioning (<code>AncestorSplitStrategy</code>)</h2>
                    <p class="section-desc">Split at <code>${esc(part.splitNode)}</code> across boundary tensor(s): ${part.cutTensors.map((t) => `<code>${esc(t)}</code>`).join(", ") || "None"}.</p>
                </div>
                <div>
                    ${part.onnx.head ? `<span style="margin-right:0.4rem">Head: ${makeNetronLinks(part.onnx.head)}</span>` : ""}
                    ${part.onnx.tail ? `<span>Tail: ${makeNetronLinks(part.onnx.tail)}</span>` : ""}
                </div>
            </div>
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
            return `
                <tr class="clickable" data-select-op="${esc(op.opType)}" ${activeStyle}>
                    <td><code>${esc(op.opType)}</code></td>
                    <td>${lvl}</td>
                    <td>${formatStatusBadge(op.status)}</td>
                    <td>${ratio}</td>
                    <td>${op.directRecipes.length}</td>
                </tr>`;
        })
        .join("");

    let detailHtml = `<div class="card detail-panel"><p class="section-desc">Select an operator to inspect its lowering tree and recipes.</p></div>`;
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
                </p>
                <div class="table-wrap" style="margin-bottom:0.9rem">
                    <table>
                        <thead><tr><th>Recipe</th><th>Phase</th><th>Precision</th><th>Prio</th><th>Shapes</th></tr></thead>
                        <tbody>${recipesHtml}</tbody>
                    </table>
                </div>
                ${
                    detailOp.hasTreeSvg
                        ? `
                    <div class="svg-frame">
                        <div class="svg-frame-head">
                            <span>Transitive Lowering Tree (${esc(detailOp.opType)})</span>
                            <button class="btn-sm" data-open-svg="${esc(treePath)}" data-svg-title="${esc(detailOp.opType)} Lowering Tree">⤢ Pan/Zoom</button>
                        </div>
                        <div class="svg-preview" data-open-svg="${esc(treePath)}" data-svg-title="${esc(detailOp.opType)} Lowering Tree">
                            <img src="./${esc(treePath)}" alt="${esc(detailOp.opType)} lowering tree" />
                        </div>
                    </div>`
                        : `<p style="font-size:0.84rem;color:var(--text-muted)">No per-operator tree SVG rendered for this native primitive.</p>`
                }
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
                    <thead><tr><th>Operator</th><th>Level</th><th>Status</th><th>0D Ratio</th><th>Recipes</th></tr></thead>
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
                return `
                    <tr>
                        <td><code>${esc(b.opType)}</code></td>
                        <td><span class="badge ${b.succeeded ? "badge-pass" : "badge-fail"}">${b.succeeded ? "PASS" : "FAIL"}</span></td>
                        <td><strong>${b.loopCount}</strong> (d=${b.maxLoopDepth})</td>
                        <td>${b.unfusedLoopCount !== undefined ? b.unfusedLoopCount : "—"}</td>
                        <td>${b.scalarComputeCount}</td>
                        <td>${b.indexingScalarCount + b.controlMemoryViewCount}</td>
                        <td><strong>${b.totalOps}</strong></td>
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
                        <thead><tr><th>Scenario</th><th>Status</th><th>Fused Loops</th><th>Unfused</th><th>0D Compute</th><th>Infra Ops</th><th>Total Ops</th><th>Leaks</th><th>Mode / Schedule Deltas</th></tr></thead>
                        <tbody>${renderRows(scenarios)}</tbody>
                    </table>
                </div>
            </section>`
                : ""
        }
        <section class="card">
            <h2>Single-Operator End-to-End Benchmarks (<code>${esc(profile.name)}</code>)</h2>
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
                    <thead><tr><th>Operator</th><th>Status</th><th>Fused Loops</th><th>Unfused</th><th>0D Compute</th><th>Infra Ops</th><th>Total Ops</th><th>Leaks</th><th>Mode / Schedule Deltas</th></tr></thead>
                    <tbody>${renderRows(filtered)}</tbody>
                </table>
            </div>
        </section>`;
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

    el("app").innerHTML = `
        <section class="card">
            <div class="toolbar" style="justify-content:space-between">
                <div style="display:flex;gap:0.45rem;flex-wrap:wrap">${buttons}</div>
                <div style="display:flex;gap:0.4rem;align-items:center">
                    <button id="mapZoomOut" class="btn-sm">−</button>
                    <span id="mapZoomLabel" class="zoom-label">100%</span>
                    <button id="mapZoomIn" class="btn-sm">+</button>
                    <button id="mapZoomFit" class="btn-sm">Fit</button>
                    <a class="btn-sm" href="./${esc(current.path)}" target="_blank" rel="noopener">Open Raw SVG</a>
                </div>
            </div>
            <div id="mapViewport" class="map-viewport">
                <div id="mapCanvas" class="map-canvas"><div class="loading-state">Loading ${esc(current.path)}…</div></div>
            </div>
        </section>`;

    try {
        const resp = await fetch(`./${current.path}`);
        const svgText = await resp.text();
        const canvas = el("mapCanvas");
        if (!canvas) return;
        canvas.innerHTML = svgText;
        mapPanZoom = createPanZoom(el("mapViewport"), canvas, el("mapZoomLabel"));
        el("mapZoomIn")?.addEventListener("click", () => mapPanZoom.zoomBy(1.25));
        el("mapZoomOut")?.addEventListener("click", () => mapPanZoom.zoomBy(0.8));
        el("mapZoomFit")?.addEventListener("click", () => mapPanZoom.fit());
        requestAnimationFrame(() => mapPanZoom.fit());
    } catch (err) {
        const canvas = el("mapCanvas");
        if (canvas) canvas.innerHTML = `<div class="loading-state">Failed to load SVG: ${esc(err.message)}</div>`;
    }
}

// =========================================================================
// App Render & Event Delegation
// =========================================================================
function render() {
    const profile = state.data.profiles[state.activeProfile] ?? Object.values(state.data.profiles)[0];

    document.querySelectorAll(".tab").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.tab === state.activeTab);
    });

    if (state.activeTab === "maps" && profile) {
        renderMapsTab(profile);
        return;
    }

    let html = "";
    switch (state.activeTab) {
        case "overview":
            html = renderOverview(profile);
            break;
        case "targets":
            html = renderShowcaseTab(
                "targets",
                "Target Profiles & Recipe Policies",
                "Shows how `TargetProfile` (`nativePrimitives`, `nativeTensorOps`, `nativeOpDataTypes`) and `RecipeFilterOptions` (`exactOnly`) tailor lowering to hardware architectures.",
            );
            break;
        case "optimizations":
            html = renderShowcaseTab(
                "optimizations",
                "Optimization Pass Ablation & Fixed-Point Groups",
                "Isolates each high-level pass (`ConvBnFolding`, `DCE`, `ConstantFolding`, `AlgebraicSimplification`, `CSE`, `ShapeOptimization`) and `FixedPointPassGroup` with live ORT equivalence.",
            );
            break;
        case "schedules":
            html = renderShowcaseTab(
                "schedules",
                "Schedules, Loop Fusion & Codegen Modes",
                "Compares `flat-loops` vs `sfu-loops`, `Pointer` vs `Radix` indexing, `useScanOutputs`, `tileSize`, `fuseMultiOutput`, `Schedule.stopAt`, and `Schedule.cacheRead`.",
            );
            break;
        case "lineage":
            html = renderLineageTab();
            break;
        case "operators":
            html = renderOperatorsTab(profile);
            break;
        case "benchmarks":
            html = renderBenchmarksTab(profile);
            break;
        case "model":
            html = renderShowcaseTab(
                "model",
                "Custom ONNX Model Diagnostic",
                "Before/after compilation telemetry, IR SVGs, Netron `.onnx` exports, and ORT checks for user-supplied models (`--model`).",
            );
            break;
    }

    el("app").innerHTML = html;

    // Bind live search/filter controls if rendered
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
    // Wire top-level listeners
    el("tabbar").addEventListener("click", (e) => {
        const btn = e.target.closest(".tab");
        if (!btn) return;
        state.activeTab = btn.dataset.tab;
        render();
    });

    el("app").addEventListener("click", (e) => {
        const svgBtn = e.target.closest("[data-open-svg]");
        if (svgBtn) {
            openSvgModal(svgBtn.dataset.openSvg, svgBtn.dataset.svgTitle);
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
        const mapBtn = e.target.closest("[data-select-map]");
        if (mapBtn) {
            state.activeMapKey = mapBtn.dataset.selectMap;
            render();
        }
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

    try {
        const resp = await fetch("./data/atlas.json");
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        state.data = await resp.json();

        const profileNames = Object.keys(state.data.profiles ?? {});
        const select = el("profileSelect");
        select.innerHTML = profileNames
            .map((p) => `<option value="${esc(p)}">${esc(p)}</option>`)
            .join("");
        if (profileNames.length > 0) {
            state.activeProfile = profileNames[0];
            select.value = state.activeProfile;
        }
        select.addEventListener("change", (e) => {
            state.activeProfile = e.target.value;
            render();
        });

        if (state.data.showcases?.model && state.data.showcases.model.length > 0) {
            el("customModelTab").classList.remove("hidden");
        }

        if (state.data.generatedAt) {
            el("footerMeta").innerHTML =
                `Generated <code>${esc(new Date(state.data.generatedAt).toLocaleString())}</code> by <code>onnx-flow-atlas</code>`;
        }

        render();
    } catch (err) {
        el("app").innerHTML = `
            <div class="card">
                <h2>Could not load <code>./data/atlas.json</code></h2>
                <p class="section-desc">${esc(err.message)}. Make sure you open this page via a local HTTP server (<code>npm run web</code>) or GitHub Pages rather than <code>file://</code>.</p>
            </div>`;
    }
}

init();
