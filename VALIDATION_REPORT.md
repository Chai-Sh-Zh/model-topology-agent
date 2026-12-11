# Validation report · v0.1.0

## Completed

- `python -m compileall -q model_topology_agent` — passed.
- `PYTHONPATH=. pytest -q` — **4 passed**.
- `python -m pip install -e . --no-build-isolation --no-deps` — passed in the build environment.
- `python -m model_topology_agent.cli --help` — passed; CLI entry point resolves.
- Generated HTML from a synthetic Mixtral-shaped fixture — passed structural checks for `#step2`, `#step3`, embedded JSON, evidence IDs, and KV Cache visual semantics.
- Embedded JavaScript extracted from generated HTML and checked with `node --check` — passed.
- Reference CSS byte content is embedded without modification.
- Unknown architecture test confirms fail-closed behavior when the optional LLM fallback is not configured.
- Mixtral fixture test confirms the generator does not invent a Shared Expert when config does not declare one.

## Not claimed as completed

- No real Hugging Face target model URL was supplied, so this delivery has not been validated against a live repository/model.
- Headless Chromium screenshot capture was attempted but stalled in the build container; pixel-level screenshot regression and visual overlap approval remain open.
- Source-line-level provenance and full interprocedural tensor-shape analysis are future increments.

## Review conclusion

The code package, CLI metadata, topology IR, conservative rule path, validator, reference-layout renderer, and automated unit tests are implemented. Treat v0.1.0 as a usable engineering baseline, not a universal model reverse-engineering solution. Add and test a dedicated adapter before claiming exact support for a new or hybrid architecture.
