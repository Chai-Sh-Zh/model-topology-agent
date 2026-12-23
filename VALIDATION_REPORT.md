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

## Whisper large-v3 topology validation · 2026-12-23

目标为 openai/whisper-large-v3，固定 Hub revision 为 06f233fe06e710322aca913c1bc4249a0d71fce1。采集了该 revision 的 config、preprocessor config、generation config、FP32 权重索引和有界读取的 model.safetensors 头部。没有执行模型仓库代码，没有启用 trust_remote_code，也没有下载完整权重。架构参考图解析到 OpenAI 原图 https://raw.githubusercontent.com/openai/whisper/86098128c0b4f24f0e2aa2994de830614b474227/approach.png。

适配器生成 228 张分层图，提供模块概览和可展开的算子细节。固定权重头含 1,259 个 safetensors 张量和 1,543,490,560 个参数。校验器将每个存储张量唯一归属到可见节点，检查遗漏和重复归属，验证 large-v3 形状常数，并拒绝错误的 FFN 或 KV cache 形状。交付物为 out/whisper-large-v3.html、out/whisper-large-v3.audit.json、out/whisper-large-v3.svg、out/whisper-large-v3.png、out/whisper-runtime.json 和 out/whisper-browser-probe.json。

Transformers 4.57.3 与 PyTorch 2.8.0+cpu 的离线 meta-tensor 检查通过，确认 encoder memory [1,1500,1280]、prefill logits [1,3,51866]、self KV [1,20,3,64]、cross KV [1,20,1500,64]、单 token decode self KV [1,20,4,64]、全部层的 cross KV 复用，以及 tied proj_out.weight alias。该检查没有载入预训练数值。

Chrome/Playwright 探针对全部 228 张图检查节点重叠、文本溢出、边穿越节点和箭头端点，均通过。探针还验证第 31 层下钻、cross KV 证据检查、Escape 返回、390px 窄屏、仅本地 HTML 请求以及零 JavaScript 错误。本轮修复后的全套测试为 230 passed，修改的 Python 文件通过 Ruff 检查，compileall 与 git diff --check 通过。复现命令如下。

~~~bash
.venv/bin/python -m model_topology_agent.cli \
  https://huggingface.co/openai/whisper-large-v3 \
  --revision 06f233fe06e710322aca913c1bc4249a0d71fce1 \
  --output out/whisper-large-v3.html \
  --diagram-resolver /home/chaishuangzhi/.agents/skills/model-architecture-diagram/scripts/model_architecture_diagram.py
.venv/bin/python tests/whisper_export.py
.venv/bin/python tests/whisper_runtime.py
.venv/bin/python tests/whisper_browser_probe.py
.venv/bin/pytest -q
~~~

产物 SHA-256 为 HTML e7c7ef3ecfb48bb5769777d40ab4121cc2e4688f7f06622bef9cee31af4baa6e、audit 4fbe8220fe38b6c5a14b67562383acd963102a09f181e795d26561a64f73ecb5、SVG b1f1fb789623cdf88bfc16c91023586a52d22a8b633302561b550d11b9e013ac、PNG dea6a6ccde32100a4b17e0d5d04fa5cf1c158451f8ff68a1c6e4f8c46f36b246。本验证不评估识别准确率、语言选择或时间戳质量。STFT/Mel 提取和 token sampling 均在可学习网络图边界之外。

### Whisper HTML 内嵌 SVG 修复验证

原模板只包含 JavaScript 绘制的交互图容器，独立 SVG 和 PNG 没有插入 HTML。SVG 又由导出脚本在 HTML 生成后才写出，因此相邻图片存在也不会自动显示。修复将总览生成逻辑移到包内共享模块，首次渲染就生成 SVG，并将同一份标记同时写入 HTML 和同名 SVG 文件。已有或过期的相邻 SVG 不参与读取。导出脚本复用生产渲染器，从已有审计记录离线重建三个展示文件。

本轮保留原有交互图，新增静态总览与算子细节跳转入口。SVG 样式限定在总览内，避免影响交互图。PNG 继续作为独立导出，无需在页面中重复嵌入相同的位图内容。禁用 JavaScript 时隐藏空的交互区域，静态总览仍可见。桌面端缩放到容器宽度，390px 窄屏在总览内部横向滚动。

新增 5 项回归测试覆盖首次生成、覆盖旧文件、revision 更新、权重头证据缺失或不匹配、可选元数据缺失及模型名转义。浏览器探针检查内嵌标记与独立 SVG 完全一致，只复制 HTML 到临时目录且禁用 JavaScript 时可见，启用时仍可操作 228 张分层图。两个模式均验证 390px 横向滚动到词表输出，页面整体无横向溢出。探针只观察到 HTML 自身的文件请求，外部资源请求与 JavaScript 错误均为零。

本轮直接使用已采集的固定 revision 审计数据，重建前验证拓扑与原审计记录完全一致，audit SHA-256 保持不变。PNG 已重新导出，其 SHA-256 也保持不变。Whisper 离线 meta-tensor 验证已重跑通过，检查模块结构、张量形状与缓存复用，不载入预训练数值，也不评估识别质量。

## SD3.5 Large topology validation · 2026-12-23

The target is `stabilityai/stable-diffusion-3.5-large` at fixed Hub commit `371acb7e6e7999a3f8b9e17e4582105f3633a0ef`. Direct official config reads and the live CLI returned HTTP 401 in this session without an HF token. The delivered visualization uses an explicit metadata snapshot. All seven configurations and the Transformer weight index were freshly fetched from the public copy `frankjoshua/stable-diffusion-3.5-large` at `ceddf0a7fdf2064ea28e2213e3b84e4afa170a0f`. Every file's Git blob OID matched the official tree at the pinned target commit. The offline loader also verifies SHA-256 and Git blob OID on the stored contents. The acquisition record is unsigned and can be rechecked with the provenance script.

Run the following from the repository root.

~~~bash
.venv/bin/python -m model_topology_agent.cli \
  https://huggingface.co/stabilityai/stable-diffusion-3.5-large \
  --revision 371acb7e6e7999a3f8b9e17e4582105f3633a0ef \
  --metadata-snapshot examples/sd35-large.metadata.json \
  --output out/stable-diffusion-3.5-large.html
.venv/bin/python tests/sd3_provenance.py
.venv/bin/python tests/sd3_runtime.py
.venv/bin/python tests/sd3_browser_probe.py
.venv/bin/python tests/sd3_export.py
.venv/bin/python -m pytest -q
~~~

The illustrated scenario uses a 16-channel 128×128 latent and T5 length 256, corresponding to 1024×1024 image output and 333 context tokens after CLIP/T5 concatenation. The model has 38 MMDiT blocks with 38 heads and 64 channels per head, yielding a hidden width of 2432. Q/K RMSNorm is explicit. Blocks 0–36 update both streams. Block 37 retains context for joint attention and returns only the image stream. The topology separates the velocity prediction from the Euler update and decodes the final updated latent.

With classifier-free guidance enabled, negative and positive text embeddings and duplicated latent batches are passed through one shared Transformer call at batch size 2B. The output batch is split into unconditional and text-conditioned predictions, combined into one guided velocity, then sent through one Euler update. This flow was checked against Diffusers 0.35.2 source and has a dedicated unit test.

The optional runtime check uses PyTorch 2.8.0 CPU, Transformers 4.57.3 and Diffusers 0.35.2. Meta execution checks all three text encoders, concatenation, 38 Transformer blocks and VAE decode. The Transformer state dictionary has exactly the same 1,227 names as the pinned weight index and 8,056,627,520 parameters. It has no dual-attention layers and only block 37 has context_pre_only. The observed outputs are CLIP-L sequence [1,77,768] with pooled [1,768], CLIP-G sequence [1,77,1280] with pooled [1,1280], T5 [1,256,4096], concatenated context [1,333,4096], pooled conditioning [1,2048], Transformer [1,16,128,128] and VAE [1,3,1024,1024]. Meta execution performs shape propagation without numerical tensor data.

The complete pretrained pipeline was not run and no model weights were downloaded. This validation does not measure image quality, numerical residual correctness or tokenizer behavior. Encoder and VAE repeated internals remain summarized. Optional adapters, training and hardware kernel schedules remain outside the delivered diagram.

Final checks on 2026-12-23 passed with **200 pytest tests**. Compileall, git diff check, SD3 metadata provenance, offline meta-tensor runtime, and a wheel install/CLI smoke test from outside the checkout passed. The installed wheel generated all 12 SD3 graphs from the bundled package templates. Chrome offline browser probe passed all 12 graphs, including module drill-down, Enter activation, back button and Escape navigation, all 38 layer selections in both block and attention views, final-block context-output omission, evidence display, and 390 px layout. It observed only the local HTML request and zero node overlaps, text overflow, edge hits, arrow issues, or JavaScript errors.

The generated overview is out/sd35-overview.png with editable vector out/sd35-overview.svg. The interactive page is out/stable-diffusion-3.5-large.html and its matching audit is out/stable-diffusion-3.5-large.audit.json. SHA-256 values are HTML a827bf01e60963ca7ff554ddadb8164a2d662f14e08277900b86b1eaf79cb9ee, audit 62955f88ec2934015e99336ffc41be79da286b78edc8912e2740d69fc0c86671, metadata snapshot 01bc56c12e720d4e11e20eec576ff5d459479d0c88786801b60582a0c0f09a5b, PNG 9ccccda3950148912689d3596d3b03809e16b9813ed2dfc802f2194a91984588, and SVG 183397c85a28b8e6dcd695d19f6ee2c2f06b20abb182f5af270fe6b954ed46e8.
