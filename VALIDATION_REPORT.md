# Validation report · v0.2.0

## ViT image-classification end-to-end validation

The target is `google/vit-base-patch16-224` at fixed Hub commit `3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3`. The CLI also resolved the default `main` revision to this same commit in an earlier run. No model-repository Python code was executed. The optional BBuf lookup returned `no_match`, while topology generation completed normally.

Run these commands from the repository root.

```bash
.venv/bin/python -m model_topology_agent.cli \
  https://huggingface.co/google/vit-base-patch16-224 \
  --revision 3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3 \
  --output out/vit-base-patch16-224.html
.venv/bin/python -m pytest -q
.venv/bin/python tests/vit_runtime.py \
  out/vit-base-patch16-224.audit.json --output out/vit-runtime.json
.venv/bin/python tests/vit_browser_probe.py
FC_LANG=zh-cn .venv/bin/python tests/visual_regression.py
.venv/bin/python -m compileall -q model_topology_agent tests
git diff --check
```

- CLI generated `out/vit-base-patch16-224.html` and `out/vit-base-patch16-224.audit.json`, with 38 graphs and no topology validation errors. `out/vit-main.html` and `out/vit-main.audit.json` were also generated when testing the default `main` name.
- A separate invocation supplied the locally installed trusted BBuf resolver. It returned `no_match` and did not alter the topology. The machine-local resolver path is omitted here.
- The full unit suite passes with **102 passed**. `compileall` and `git diff --check` pass.
- With the explicitly supplied local BBuf resolver, the fixed-commit audit records `no_match` and hashes the resolver and index. That lookup does not alter the topology. The audit records 200 tensors and 86,567,656 parameters, corroborating the classifier weight `[1000,768]` and the 1,000 consecutive class IDs. There are 38 graphs, 437 node shapes and 447 edges. The final audit file SHA-256 is `052b649d9e81cf33da92ee03291a4d0280ec48eb84af14313d36243ad48be332`.
- The optional Transformers 4.57.3 / PyTorch 2.8.0 CPU runtime verifier runs offline with random weights and random input. It observes 358 tensor operations, confirms token shape `[1,197,768]` and logits shape `[1,1000]`, checks all 12 layers, and measures zero maximum error for the 24 residual additions. `out/vit-runtime.json` embeds the same audit SHA. No pretrained weights are loaded, so this is not an accuracy test.
- A dedicated Chrome/Playwright browser probe checked all 38 rendered graphs and navigation, drill-down, keyboard selection and return. It records one file URL, no network resources, no JS errors, and zero node overlaps, text overflows, edge hits or arrow issues. The report is `out/vit-browser-probe.json` with `pass: true`. The probe also checks the narrow-screen layer picker, compares the SVG nodes, shapes and connections with the audit, and records both file hashes. The HTML SHA-256 is `f2393ab165807b29cfd41c176bb2d69b790a0b9410dafe21cd82f684d4787206`. Screenshots are in `tests/artifacts/vit-*.png`.
- `tests/test_vit_renderer.py` covers a malicious `</script>` string in evidence and verifies safe JSON embedding as `\u003c` while retaining correct JSON decoding.
- The existing `tests/visual_regression.py` has also passed in this environment with `FC_LANG=zh-cn`, which chooses the font matching its golden images. Without that font setting, the pre-existing golden images differ in height by one pixel. ViT-specific browser results above come from the dedicated offline probe.

## Previously recorded project checks

## Unit and packaging checks

- `python3 -m compileall -q model_topology_agent tests` — passed.
- `PYTHONPATH=. pytest -q` — **17 passed** (including `minicpm5_moe` Dense+MoE split, Gated Attention, weight-index corroboration, collector duplicate-locator regression, and safe renderer JSON payload tests).
- `python3 -m model_topology_agent.cli --help` — passed.
- DAG validator checks edge endpoints, evidence IDs, parent/drill references, duplicate graph IDs and cycles.

## Live Hugging Face end-to-end checks

- `openbmb/MiniCPM5-15B-A2.5B` (commit `7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6`, public, no weight shards downloaded):
  - Generated 6 graphs (`root`, `block_dense`, `block`, `attention`, `dense_ffn`, `ffn`) with `validation_errors: []`.
  - Corroborated `model.safetensors.index.json` (13,269 tensors, 28 layers, Dense Layer `[0]`, MoE Layers `1–27`, 160 routed experts, 1 shared expert, router `e_score_correction_bias`, independent `embed_tokens` / `lm_head`).
  - Explicitly represented `first_k_dense_replace=1`, `intermediate_size=8192`, `moe_intermediate_size=512`, `routed_scaling_factor=3.66`, GQA 32Q/2KV (`head_dim=128`, `4096 → 2048`), `use_gated_attention=True`, and `tie_word_embeddings=False`.
  - Kept `confidence: "low"` and explicit `unresolved` items because the Hub repo has no custom `modeling*.py`.
  - Audited all 6 tabs, Prefill/Decode switching, drill-down (`stack_dense → block_dense → dense_ffn`, `stack_moe → block → ffn → route_scale`), and rendered screenshots in Google Chrome via Playwright: 0 overlaps, 0 text overflows, 0 edge hits, 0 arrow issues, 0 JS errors.
- `Qwen/Qwen2.5-0.5B` (commit `060db6499f32faf8b98477b0a26969ef7d8b9987`):
  - Generated 4 graphs cleanly with `validation_errors: []` (regression check for dense decoder models).
- `openai/clip-vit-large-patch14` (commit `32bd64288804d66eefd0ccbe215aa642df71cc41`):
  - Routed to `DualEncoderContrastiveAdapter` (not misclassified as a generative VLM decoder).
  - Generated 7 graphs (`root`, `vision_block`, `text_block`, `vision_attn`, `vision_mlp`, `text_attn`, `text_mlp`) with `validation_errors: []`, dual-tower Step 2 flow (no Decode / no KV Cache), audited in Chrome with 0 geometry or console errors.

## Adapter fixtures

Synthetic fixtures cover:

- Mixtral/MoE: Router, Top-K, routed experts and no invented Shared Expert.
- MiniCPM5-MoE: `first_k_dense_replace=1` Dense+MoE split, Gated GQA, `routed_scaling_factor=3.66`, `moe_intermediate_size=512`, Shared Expert, and `model.safetensors.index.json` corroboration.
- DeepSeek V2-style MLA: Q low-rank path, compressed KV latent, RoPE key cache, KV up-projection and MLA score/value path.
- Hybrid Attention: per-layer `layer_types` selector with local and global attention branches.
- LLaVA-style multimodal: declared text + vision configuration, fusion and language decoder; Whisper-style audio Seq2Seq has a separate audio-encoder-to-text-decoder path.
- T5-style Encoder-Decoder: source Encoder, target Decoder, Cross-Attention Memory and a dedicated Cross-Attention graph.
- Vision-only ViT fixture & `unknown_arch` / `NovelNet`: fail-closed preserved.

## Browser visual regression

Command: `python tests/visual_regression.py`

Browser: `/usr/bin/google-chrome` via Playwright, viewport 1600×1000.

- 10 screenshots (`reference-step2/3`, `generated-step2/3`, `deepseek-mla`, `hybrid-attention`, `multimodal`, `encoder-decoder`, `whisper-audio-seq2seq`, `minicpm5-moe`) — passed (`mean_abs_diff <= 0.015`).
- 33 audited graph views across Mixtral + 6 adapter fixtures:
  - Node rectangle overlaps — 0.
  - Text overflow outside node rectangles — 0.
  - Edge paths crossing non-endpoint node interiors — 0.
  - Arrow target-gap/occlusion issues — 0.
  - Browser JS runtime errors — 0.
- Phase switch, Next, graph tab (including inspector reset on tab change), node inspector and keyboard activation — passed.

## Not claimed as complete

- No runtime execution tracing (`torch.export` / FX / ONNX) or full interprocedural symbolic shape solver.
- Weight index corroborates module presence and layer split only; it does not replace Forward source verification when `modeling*.py` is absent from the Hub repo.
- Multimodal patch/crop/frame/audio chunking and exact fusion order still require model-specific source evidence.
- The static call graph is a best-effort AST view, not a complete Python execution graph.
