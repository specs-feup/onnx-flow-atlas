# @specs-feup/onnx-flow-atlas

**Compiler showcase, operator lowering atlas, coverage diagnostics, and zero-server Web Observatory for [`@specs-feup/onnx-flow`](https://github.com/specs-feup/onnx-flow).**

`onnx-flow-atlas` dynamically exercises every registered canonicalization and loop-lowering recipe in `@specs-feup/onnx-flow`, verifies numerical equivalence via ONNX Runtime (WASM), renders unified `OnnxDotFormatter` IR SVGs and operator lowering trees, exports Netron-ready `.onnx` models, and publishes both Markdown reports and an interactive static Web Observatory (`atlas/index.html`).

---

## Quickstart

```bash
npm install

# Fast feature showcases (~15s): Target Profiles, Optimizations, Schedules, History & Partitioning
npm run showcase

# Fast full snapshot (~2 min): Coverage, Showcases, Benchmarks (--fast), 139 Operator Trees + IR SVGs + .onnx
npm run snapshot:fast

# Launch the zero-server Atlas Web Observatory locally
npm run web
```

### Modular CLI Usage

```bash
# Run specific modules only
npm run atlas -- atlas --only targets,optimizations

# Inspect your own .onnx (or .json) model across optimizations and target profiles
npm run atlas -- atlas --only model --model path/to/model.onnx

# Filter operator trees / benchmarks to a subset of operators
npm run atlas -- atlas --only trees --ops Softmax,LayerNormalization,Conv
```

### Local Co-Development with `../onnx-flow`

```bash
npm run use:local   # Link against local sibling ../onnx-flow checkout
npm run use:npm     # Restore published @specs-feup/onnx-flow from npm
```

---

## Development & Testing

```bash
npm run typecheck    # Strict TypeScript check
npm run lint:check   # ESLint 9 + Prettier
npm run build        # Compile to out/
npm run test:ci      # Vitest suite with v8 coverage (>80%)
```

---

## License

Licensed under the **Apache 2.0 License**.
