# Model Topology Agent · v0.2.0

输入 Hugging Face 模型链接，读取模型仓库证据，构建分层模型拓扑 DAG，并输出可离线打开的单文件 HTML 与 `.audit.json`。HTML 的视觉基线来自用户上传的 MiniCPM5-15B-A2.5B 参考 HTML：保留页面骨架、CSS 设计系统、`#step2` / `#step3`、Prefill/Decode 控件、分层 DAG、算子检查器和审计区域；不复制参考模型专属拓扑数据，也不输出 NPU 硬件映射、Tile 或性能分析。

**设计原则：源码证据优先、未知项显式保留、静态分析不执行远程代码。** 当前版本是可运行的工程基线，不承诺自动还原任意模型的全部动态执行语义。

## 1. Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
model-topology https://huggingface.co/meta-llama/Llama-3.2-1B -o out/model.html
```

私有或 gated 仓库：

```bash
export HF_TOKEN=hf_...
model-topology https://huggingface.co/org/private-model -o out/model.html
```

未知架构可选择启用 OpenAI-compatible LLM 专家（不是必需依赖）：

```bash
export OPENAI_API_KEY=...
# 可选：OPENAI_BASE_URL、MODEL_TOPOLOGY_LLM_MODEL
model-topology https://huggingface.co/org/custom-model -o out/model.html
```

输出：
- `out/model.html`：离线 HTML，不依赖 CDN、外部 JS 包或服务端。
- `out/model.audit.json`：拓扑 IR、配置/源码证据、调用链、局部张量依赖、符号 Shape、假设和待核验事项。

## 2. Agent 流水线

```text
HF URL + revision
       │
       ▼
Repository Scout ── Hub tree / commit / config / README / bounded source files
       │
       ▼
Evidence Collector ── config facts + stable evidence IDs
       │
       ├─────────────────────────────────────────────────────────┐
       ▼                                                         ▼
Source Analyzer                                          Shape Analyzer
AST functions / call graph                              config + AST shape ops
local variable dependencies                              symbolic B/S/H/head dims
operator / cache / modality cues                           equations / unknowns
       │                                                         │
       └──────────────────────┬──────────────────────────────────┘
                              ▼
                    Architecture Adapter Registry
                    ├── DeepSeek MLA
                    ├── Hybrid Attention
                    ├── Multimodal VLM / audio-video
                    ├── Encoder-Decoder
                    └── Dense / MoE decoder families
                              │
                              ▼
                     Topology IR + Validator
                     L1/L2/L3 model DAG
                     L4 source call/dataflow graphs
                              │
                              ▼
                     Reference HTML Renderer
                     screenshot + geometry + interaction tests
                              │
                              ▼
                     HTML + audit JSON + reports
```

## 3. Architecture Adapter coverage

| Adapter | Detection evidence | Rendered topology | Explicit unknowns |
|---|---|---|---|
| DeepSeek MLA | `deepseek_v2/v3`, `kv_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim` | Q low-rank path, compressed KV latent, RoPE key cache, KV up-projection, MLA score/value path | absorbed MLA kernel、真实 Cache 表示和融合细节需源码确认 |
| Hybrid Attention | `layer_types` / `layers_block_type` 的逐层类型列表 | Local/Sliding-Window 与 Global/Full Attention 分支、逐层 selector | 枚举含义、窗口边界、每层执行策略需源码确认 |
| Multimodal | 已知 VLM/音频视频模型标识，或模态配置 + text config | Text、Vision、Audio、Video encoder、Fusion/Resampler、Language Decoder | patch/crop/frame、音频分块、投影和融合顺序不从名称推断 |
| Encoder-Decoder | `is_encoder_decoder=true` 或 Seq2Seq 架构声明 | Source Encoder、Target Decoder、Cross-Attention Memory 与独立 Cross-Attention 算子图 | cross-attention 层分布、mask、embedding/head sharing 需源码确认 |
| Dense / MoE decoder | 已支持的 Llama/Mistral/Qwen2/Qwen3/Phi3/Gemma/Cohere/Mixtral/MiniCPM5-MoE 等声明 | Decoder Block、GQA/Gated GQA Attention、Dense FFN 或 MoE Router/Top-K/Scale/Routed+Shared Experts；支持 `first_k_dense_replace` 首层 Dense + 后续 MoE 分层与权重索引模块佐证 | 无 `modeling*.py` 时仍以低置信度显式保留 Forward 细节待核验 |
| ViT 图像分类 | `model_type=vit` 且唯一架构声明为 `ViTForImageClassification` | 像素输入、patch/CLS/位置嵌入、12 个可选编码层、Q/K/V 注意力、MLP、两条残差、最终归一化和分类 logits；节点关联权重头、形状和证据 | 当前精确实现标准 Hugging Face ViT 分类路径；不含预处理器、其他 ViT 变体、训练损失和硬件内核调度 |

架构匹配优先级：显式专用特征 > 已知架构族。纯 ViT 等 vision-only 模型不会仅因 `vision_config` 被误分类成带语言 Decoder 的 VLM；不满足已知条件的模型继续失败关闭。

## 4. 源码级分析与 Shape 推导

### 4.1 Source Analyzer

远程 Python 文件只做 AST 解析，不 import、不执行。提取：
- Class / method / `forward` 根节点与仓库内静态调用边。
- 可见的局部赋值定义-使用依赖，例如 `h = embed(x)`、`y = block(h)`。
- `view`、`reshape`、`transpose`、`permute`、`matmul`、`bmm` 等 Shape / 算子线索。
- Attention、FFN、Cache、MoE routing、Vision、Audio 等模块信号。
- 可定位到文件与行号的 `source_symbol`、`source_op`、`source_dataflow` 证据 ID。

HTML 中 L4 图层分别显示 Forward 调用关系和局部张量依赖。若调用是动态分派、继承覆盖、装饰器包装或 C++/CUDA 扩展，静态调用链可能不完整；报告会保留该限制。

### 4.2 Symbolic Shape Analyzer

统一保留符号维度：`B`（batch）、`S`（prompt）、`S_q`、`S_k`、`S_ctx`、`S_src`、`S_tgt`、`H`、`V`。当前输出包含：
- Prefill / Decode 的输入、Embedding、Q/K/V、Attention Score、Context、FFN 形状。
- GQA 中 `H_q != H_kv` 的分组/广播约束提示。
- MLA 的 `kv_lora_rank`、`q_lora_rank`、`qk_nope_head_dim`、`qk_rope_head_dim`、`v_head_dim`。
- Encoder-Decoder 的 source/target/cross-attention 形状表达式。
- 从源码静态识别出的 shape operators 与未知维度。

这些是符号化推导，不是运行时 shape tracing。控制流分支、动态 reshape、Tensor subclass、运行时配置和外部 Kernel 的实际形状仍需更深入分析或执行级 trace。

## 5. Topology IR

`Topology` 包含模型、多个 `Graph`、置信度、假设和待核验项。每个 Graph 包含 `Node[]`、`Edge[]` 和 parent/drill 关系。

- L1：模型端到端主干或模态/Encoder-Decoder 全局结构。
- L2：Block、Encoder Stack 等模块内部结构。
- L3：Attention、MLA、Hybrid Attention、FFN/MoE 算子结构。
- L4：静态源码 Forward 调用图与局部变量依赖图。

Validator 检查 graph/node ID、edge 端点、evidence 引用、parent/drill 引用以及 DAG 环。递归调用或循环局部变量依赖不会静默塞进 DAG；相应边会被省略并写入 unresolved。

## 6. HTML 视觉和交互回归

参考 HTML 原文件位于 `tests/fixtures/reference_original.html`，Golden 截图位于 `tests/golden/`。浏览器测试使用 Chromium + Playwright，验证：

- 参考 HTML 的 `#step2`、`#step3` 截图基线。
- 生成 HTML 的 Prefill/Decode 和拓扑章节截图。
- DeepSeek MLA、Hybrid Attention、多模态、Encoder-Decoder 四类 Adapter 的 Step03 截图。
- SVG 节点矩形两两重叠。
- 文本是否超出节点矩形。
- 箭头路径是否穿过非端点节点，以及箭头终点是否被节点遮挡。
- Prefill/Decode 切换、Next、Graph Tab、节点公式检查器、键盘激活。
- 浏览器运行时 JavaScript 错误。

安装测试依赖并运行：

```bash
pip install -e '.[test]'
python -m playwright install chromium  # 若没有系统 Chromium
pytest -q
python tests/visual_regression.py
```

如果本机 Chromium 不在 PATH：

```bash
CHROMIUM_EXECUTABLE=/path/to/chromium python tests/visual_regression.py
```

只有在有意更新视觉基线时才运行：

```bash
python tests/visual_regression.py --update-golden
```

回归报告：`tests/artifacts/visual-regression-report.json`（本次运行生成）。

## 7. 验证范围和限制

本版本已在合成 fixture 上覆盖五类拓扑路径：Mixtral/MoE、DeepSeek MLA、Hybrid Attention、LLaVA 风格多模态、T5 Encoder-Decoder。它们用于测试 Adapter 分流和图结构，不代表对同名线上模型仓库做过真实端到端核验。

当前仍未实现：
- Python 动态 dispatch、完整跨文件继承解析、`torch.fx`/`torch.export`/ONNX 图提取。
- 全量 Tensor shape propagation、符号表达式求解和运行时 shape tracing。
- 对任意视觉/视频/音频模型内部 patch/crop、帧采样、Resampler、cross-modal fusion 的通用还原。
- C++/CUDA/Triton 自定义算子内部语义反编译。
- 完整权重 shard 下载和 tensor metadata 扫描（默认不下载大权重）。

因此，HTML 中的架构模板分支不能自动视为源码事实；请结合 `.audit.json` 的 evidence、assumptions、unresolved 和 L4 源码图审阅。

### 7.1 ViT 图像分类示例

已为 `google/vit-base-patch16-224` 增加专用适配器。生成一个可离线打开的 HTML 和配套审计 JSON。若不使用可选 BBuf 解析器，可运行：

```bash
model-topology https://huggingface.co/google/vit-base-patch16-224 \
  --revision 3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3 \
  --output out/vit-base-patch16-224.html
```

需要记录 BBuf 查询结果时，可显式指定本地受信任解析器脚本：

```bash
model-topology https://huggingface.co/google/vit-base-patch16-224 \
  --revision 3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3 \
  --output out/vit-base-patch16-224.html \
  --diagram-resolver /path/to/model_architecture_diagram.py
```

HTML 包含模块级总览和可展开的算子级细节，可选编码层 0–11，并显示当前节点的形状、参数归属和证据。审计文件与 HTML 来自同一拓扑。若显式提供可信的本地 BBuf 解析器，目标模型查询结果为 `no_match`，该状态只作为参考记录，不会阻止生成。省略解析器时 BBuf 查询为 disabled。模型仓库代码不会被导入或执行。

生成固定版本的文件后，安装项目测试依赖和 Chromium 即可离线复核页面。脚本逐图比对 SVG 与审计数据，检查桌面和窄屏交互，将文件哈希和结果写入 `out/vit-browser-probe.json`，并在 `tests/artifacts/` 保存截图。可通过 `CHROMIUM_EXECUTABLE` 指定浏览器路径。

```bash
python tests/vit_browser_probe.py
```

如需离线交叉验证结构，可另外安装 Transformers 4.57.3 和 CPU PyTorch 2.8.0。脚本使用随机初始化权重和随机输入，验证结构、张量流和形状，不会下载预训练权重或评估分类准确率。

```bash
python tests/vit_runtime.py out/vit-base-patch16-224.audit.json \
  --output out/vit-runtime.json
```

截至 2026-12-22，固定提交生成结果为 38 张图，包含 437 个节点形状和 447 条边。审计核验 200 个张量，共 86,567,656 个参数。Chrome 离线探针检查了全部 38 张图、下钻和键盘交互，未发现外部请求、脚本错误、节点重叠、文本溢出、连线穿过非端点节点或箭头端点问题。详细测试命令和 SHA-256 见 `VALIDATION_REPORT.md`。

## 8. Security

- `HF_TOKEN` 只从环境变量读取，不写入输出。
- 不执行模型仓库代码，不启用 `trust_remote_code`。
- 源码文件数量和大小受限；默认不下载权重 shards。
- README、源码注释和模型配置均视为不可信数据，不作为 Agent 指令。
- 启用 LLM 专家时会向配置的服务商发送选定仓库材料；处理私有模型前应先审查数据治理要求。

### 7.2 Stable Diffusion 3.5 Large 拓扑

目标为 `stabilityai/stable-diffusion-3.5-large`，固定提交为 `371acb7e6e7999a3f8b9e17e4582105f3633a0ef`。离线页面支持流水线概览、三路文本条件拼接、MMDiT、联合注意力、最后一层、FlowMatch 调度及 VAE 解码的分层查看，并提供节点形状和证据。

在拥有官方仓库访问权限并设置 HF_TOKEN 的环境中，可以直接生成。

~~~bash
model-topology https://huggingface.co/stabilityai/stable-diffusion-3.5-large \
  --revision 371acb7e6e7999a3f8b9e17e4582105f3633a0ef \
  --output out/stable-diffusion-3.5-large.html
~~~

本次环境的官方文件下载端点返回 HTTP 401。为完成可视化，仓库提供显式的本地元数据快照。快照中的 7 份配置和 Transformer 权重索引取自固定版本公开副本，并逐项核对了官方固定提交公开文件树中的 Git blob OID。快照记录原始内容、SHA-256、Git blob OID、源 URL 及版本。生成时会再次校验本地完整性。获取记录保存在未签名的 JSON 中，可用单独脚本重新访问来源核对。

~~~bash
model-topology https://huggingface.co/stabilityai/stable-diffusion-3.5-large \
  --revision 371acb7e6e7999a3f8b9e17e4582105f3633a0ef \
  --metadata-snapshot examples/sd35-large.metadata.json \
  --output out/stable-diffusion-3.5-large.html
python tests/sd3_provenance.py
python tests/sd3_browser_probe.py
~~~

默认图形场景为 1024×1024 输出、128×128 的 16 通道 latent 和 T5 长度 256。CLIP-L 与 CLIP-G 的 77 个 token 在通道维拼接并补齐到 4096，再与 T5 沿序列维拼接为 333 个 token。MMDiT 为 38 层、38 个头、每头 64 维，隐藏维为 2432，使用 Q/K RMSNorm。前 37 层更新图像与文本流，最后一层仅输出图像流。SD3.5 Large 的配置和权重索引均未包含额外 attn2 分支。

本实现用于结构可视化，未下载完整权重，未执行 Hugging Face 模型仓库代码，未评测预训练文生图质量。文本编码器和 VAE 的重复层以摘要表示，页面给出覆盖范围。可选验证仅需安装 PyTorch、Transformers 及 Diffusers，使用 meta 张量检查三个文本编码器、条件拼接、Transformer 与 VAE 的结构和形状，不会分配完整参数数据。

~~~bash
python -m pip install 'diffusers==0.35.2'
python tests/sd3_runtime.py
~~~

### 7.3 Whisper large-v3 语音到文本拓扑

已为 openai/whisper-large-v3 增加专用 Encoder-Decoder 适配器。固定 Hub revision 为 06f233fe06e710322aca913c1bc4249a0d71fce1。生成过程只读取 config、预处理配置、生成配置、FP32 权重索引和 model.safetensors 头部，不执行 Hub 远程代码，也不下载完整权重。

交付物包括 out/whisper-large-v3.html、out/whisper-large-v3.audit.json、out/whisper-large-v3.svg、out/whisper-large-v3.png、out/whisper-runtime.json 和 out/whisper-browser-probe.json。页面同时提供模块级总览和可展开的算子级细节，共 228 张图。固定权重头包含 1,259 个唯一 safetensors 张量和 1,543,490,560 个参数，每个存储张量都有唯一节点归属。proj_out.weight 是与 model.decoder.embed_tokens.weight 共享存储的 tied alias，不作为第二个 safetensors 张量。

HTML 首次生成时即内嵌与独立 SVG 文件完全一致的静态总览，直接复制单个 HTML 到其他目录后仍可离线查看。关闭 JavaScript 时显示静态总览，启用时同时保留原有模块下钻和算子细节。桌面端按可用宽度显示，窄屏在图内横向滚动。PNG 保留为独立导出，页面使用可缩放的 SVG 显示同一份内容，无需加载相邻图片文件。

运行以下命令可使用已固定版本的审计数据离线重建 HTML、SVG 和 PNG，并检查页面。导出脚本会重新校验拓扑与审计记录完全一致，不访问 Hub 或载入模型权重。

~~~bash
.venv/bin/python tests/whisper_export.py
.venv/bin/python tests/whisper_browser_probe.py
~~~

离线 meta-tensor 检查确认 Encoder memory [1,1500,1280]、prefill logits [1,3,51866]、self/cross KV [1,20,3,64] / [1,20,1500,64]，单 token decode self/cross KV [1,20,4,64] / [1,20,1500,64]，以及 cross KV 在所有层复用。Chrome/Playwright 探针遍历 228 张图，验证层 31 下钻、cross KV 检查、Escape 返回、390px 窄屏、无外部请求和无 JavaScript 错误。官方 OpenAI 原始架构图为 https://raw.githubusercontent.com/openai/whisper/86098128c0b4f24f0e2aa2994de830614b474227/approach.png。

本验证没有加载预训练权重，也没有评估识别准确率、语言识别或时间戳质量。STFT、Mel 特征和 token sampling 属于模型边界外。
