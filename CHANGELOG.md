# Changelog

All notable changes to `@specs-feup/onnx-flow-atlas` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-29

### Added
- Dynamic 164-recipe coverage analysis, emergent abstraction hierarchy (`L5 → L0`), approximation hotspot SFU ROI analysis, and end-to-end single-op & scenario benchmarks.
- Modular showcase modules (`targets`, `optimizations`, `schedules`, `lineage`, `model`) built around 3 shared Reference Models + Extra Examples with ONNX Runtime (WASM) verification, Netron `.onnx` exports, and unified `OnnxDotFormatter` SVGs.
- Per-operator lowering trees, isolated before/after `.onnx` models, and ONNX IR SVGs for all 139 decomposable operators.
- Zero-server Atlas Web Observatory (`web/`) with interactive *How It Works* guide, Variant A vs. B diff, What-If SFU Explorer, Operator IR view switcher, diagram legends, shareable URL hash routing, and CSV/LaTeX export.
- Standardized `@specs-feup/onnx-flow-template` tooling (strict TS, ESLint 9, Prettier, Vitest with >80% coverage, CI, and GitHub Pages deployment).
