# Agent design notes

## Lifecycle / task checklist

- [x] Define input contract: Hugging Face model URL or repo ID, optional revision.
- [x] Define output contract: standalone HTML + machine-readable audit JSON.
- [x] Inspect and freeze the uploaded reference HTML/CSS.
- [x] Implement repository retrieval with revision metadata and bounded artifact reads.
- [x] Implement evidence collection and static source analysis.
- [x] Implement known-family topology adapter and optional LLM fallback.
- [x] Implement DAG integrity validation.
- [x] Implement HTML rendering with the reference visual system and interactive sections.
- [x] Bind graph nodes to stable evidence IDs and surface them in the formula inspector.
- [x] Add tests for supported and unsupported architectures.
- [ ] Expand model-family adapters and golden fixture coverage.
- [ ] Add source-line provenance on every graph edge/node.
- [ ] Add browser screenshot and overlap regression suite.

## Execution sequence

1. Confirm problem: distinguish model graph from hardware mapping, workload/performance, and serving scheduler.
2. Analyze: identify artifacts and source-of-truth priority; build graph IR before HTML.
3. Solution: orchestrator + specialist subagents + validator + renderer + audit.
4. Subagent implementation: each specialist has typed inputs/outputs and no hidden side effects.
5. System review: validate graph integrity, source confidence, template contract, security, and visual layout.
6. Delivery: HTML + audit JSON + source package + tests + docs.

## Evidence hierarchy

1. Forward implementation source (`modeling*.py`, config implementation, custom model code) for execution order and branching.
2. `config.json` for dimensions, layer counts, architecture declaration and feature toggles.
3. Weight index / tensor names for corroborating module presence and parameter shapes.
4. Model card / docs for intended semantics and model-level explanation.
5. Architecture-family prior only as an explicitly labeled inference.

A mismatch between sources is a review blocker. Do not auto-reconcile silently.
