# Model Topology Agent · v0.2.0 design record

## Task checklist

- [x] Freeze uploaded reference HTML/CSS and preserve model-topology section contract.
- [x] HF repository retrieval, revision SHA, bounded source artifact reads.
- [x] Evidence collection with stable config and source evidence IDs.
- [x] Dedicated DeepSeek MLA, Hybrid Attention, Multimodal, Encoder-Decoder specialist adapters.
- [x] Static Python AST Forward roots, call edges, local tensor definition/use dependencies.
- [x] Source operator and shape-operation cues with file/line locators.
- [x] Symbolic Prefill/Decode, GQA, MLA, and Encoder-Decoder shape equations.
- [x] L4 source call-graph and local tensor-dependency graph output.
- [x] DAG validation including cycle detection.
- [x] Chromium/Playwright screenshot golden suite based on the uploaded reference HTML.
- [x] Automatic node-overlap, text-overflow, edge-through-node, arrow-target-gap and JS error checks.
- [x] Interaction checks for phase switching, next-step, graph tabs, node inspector and keyboard activation.
- [x] Golden fixtures and screenshot coverage for Mixtral, MLA, Hybrid, Multimodal, Encoder-Decoder.
- [ ] Live end-to-end verification against a user-selected Hugging Face repository and pinned commit.
- [ ] Dynamic runtime graph extraction (`torch.export` / FX / ONNX) and full symbolic shape solver.

## Execution sequence

1. Confirm scope: model graph only; do not mix hardware mapping, tile planning or performance modeling.
2. Analyze evidence hierarchy and identify adapter misclassification paths.
3. Design specialist adapters, source-level graph representation and symbolic shape facts.
4. Implement adapters, AST call/dataflow extraction, shape equations, graph validator and renderer.
5. Run unit tests, browser screenshots, geometry checks and interaction checks.
6. Review unresolved semantics and state exactly what synthetic fixtures do/do not prove.
7. Deliver source package, golden screenshots, audit and validation reports.

## Evidence hierarchy

1. Forward implementation source (`modeling*.py`, custom model code): execution order, branching, operator calls.
2. `config.json`: dimensions, layer counts, architecture declarations and feature toggles.
3. Weight index/tensor names: module presence and parameter shape corroboration only.
4. Model card/docs: intended semantics and model-level context.
5. Architecture-family prior: inference only; never silently upgrades to source fact.

## Non-goals / safety boundaries

- Never execute remote model code or enable `trust_remote_code`.
- Do not infer every operator from parameter names.
- Do not fill missing dimensions with plausible concrete values.
- Do not call synthetic fixture tests real-model validation.
- Do not output hardware resource mapping or performance estimates.
