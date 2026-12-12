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

## 8. Security

- `HF_TOKEN` 只从环境变量读取，不写入输出。
- 不执行模型仓库代码，不启用 `trust_remote_code`。
- 源码文件数量和大小受限；默认不下载权重 shards。
- README、源码注释和模型配置均视为不可信数据，不作为 Agent 指令。
- 启用 LLM 专家时会向配置的服务商发送选定仓库材料；处理私有模型前应先审查数据治理要求。
