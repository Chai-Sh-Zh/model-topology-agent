# Validation report · v0.2.0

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
