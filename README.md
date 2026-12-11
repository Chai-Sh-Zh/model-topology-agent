# Model Topology Agent

输入 Hugging Face 模型链接，读取模型仓库证据，构建分层算子拓扑 DAG，输出单文件、离线可打开的 HTML。HTML 的 CSS 设计系统直接取自随包提供的 `templates/reference_layout.html`（用户上传的 MiniCPM5-15B-A2.5B 模型拓扑 HTML）；输出保留其页面骨架与关键约定：顶部渐变标题、吸顶章节导航、`#step2` 数据流面板、`#step3` 拓扑面板、蓝/紫/绿/红语义色、Prefill/Decode 阶段切换、时间线播放控制、分层图、节点公式抽屉和核验清单。

> 这是可运行的第一版 Agent 工程骨架，不承诺对任意模型自动恢复全部源码级语义。遇到未知架构时默认失败关闭；配置 `OPENAI_API_KEY` 后才启用可选 LLM 架构专家，且输出仍经过 DAG 完整性校验。远程仓库 Python 文件只读取、静态 AST 分析，绝不执行 `trust_remote_code`。

## 1. Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
model-topology https://huggingface.co/meta-llama/Llama-3.2-1B -o out/model.html
```

Private / gated repository:

```bash
export HF_TOKEN=hf_...
model-topology https://huggingface.co/org/private-model -o out/model.html
```

Unknown architecture (optional LLM specialist):

```bash
pip install -e .
export OPENAI_API_KEY=...
# Optional: OPENAI_BASE_URL, MODEL_TOPOLOGY_LLM_MODEL
model-topology https://huggingface.co/org/custom-model -o out/model.html
```

Output:

- `out/model.html`: standalone HTML; no CDN, JavaScript package or runtime service required.
- `out/model.audit.json`: normalized topology, source signals, evidence and review checklist.

## 2. Agent organization

```text
User / CLI
   │ HF URL + revision
   ▼
Orchestrator (TopologyAgent)
   ├── ① Repository Scout       Hub tree, revision SHA, config/model card/index/code
   ├── ② Evidence Collector      typed facts + source locators; no invented defaults
   ├── ③ Source Analyzer         Python AST + identifier signals; never imports remote code
   ├── ④ Architecture Specialist
   │      ├── Rule adapters      known architecture family / config-driven DAG
   │      └── LLM adapter        optional; only unknown architecture fallback
   ├── ⑤ Shape Analyzer           config-driven symbolic Prefill/Decode dimensions
   ├── ⑥ Topology Validator      node/edge/parent/drill referential integrity
   ├── ⑦ HTML Renderer          reference CSS + fixed section contract + interactions
   └── ⑧ Audit Reporter         audit.json: facts, assumptions, unresolved checks
```

### Subagent contracts

| Agent | Input | Output | Hard boundary |
|---|---|---|---|
| Repository Scout | HF URL, revision, token | config, README, source files, commit SHA, file tree | Do not download weight shards by default; no code execution |
| Evidence Collector | Hub artifacts | `ModelSpec`, `Evidence[]` | Keep exact source file + JSON path; missing values remain missing |
| Source Analyzer | `ModelSpec.source_files` | AST class/method + operator/cache signals | Static inspection only; signals are not proof of execution order |
| Shape Analyzer | config dimensions | symbolic Prefill/Decode shapes | Missing dimensions remain symbolic/unknown |
| Architecture Specialist | config + source evidence | `Topology` (graphs/nodes/edges) | Separate confirmed facts, inference and unknowns |
| Validator | `Topology` | validation errors | Reject dangling edges, duplicate IDs, invalid drill targets |
| Renderer | validated topology + reference CSS | standalone HTML | Presentation must not change model semantics |
| Audit Reporter | all stage artifacts | `.audit.json` | Every uncertain point must remain visible to reviewers |

## 3. Core design decisions

1. **Evidence-first, not prompt-first**: `config.json` establishes dimensions and architecture declaration; model card is contextual; custom `modeling*.py` is statically inspected for actual forward structure; weight index is metadata corroboration, not a substitute for forward source.
2. **Three truth levels**: `confirmed` (direct config/source evidence), `inferred` (architecture-family or tensor-semantic deduction), `unknown` (unresolved). Unknown is not silently filled.
3. **DAG as canonical IR**: graph nodes and directed edges are the source of truth. HTML is only a renderer. Avoid asking an LLM to directly author 100KB HTML.
4. **Architecture plug-ins**: add a new family adapter implementing `ArchitectureAdapter` under `agents/adapters/` and test it with a small pinned HF fixture. Generic adapter must not pretend to understand custom multimodal/hybrid blocks.
5. **No weight download by default**: weight shards are large. For tensor-name inspection, later add opt-in safetensors index parsing / safetensors metadata reader; never load full parameter tensors just to draw a graph.
6. **Revision pinning**: save repo revision and resolved commit SHA in the audit artifact so diagrams can be reproduced.
7. **Output boundary**: model topology only. Hardware mapping, SRAM tiling, scheduling and performance modeling are deliberately excluded from this agent.

## 4. Topology IR

A `Topology` has one `ModelSpec`, several `Graph` levels, confidence, assumptions and unresolved checks. A `Graph` contains `Node[]` and `Edge[]`.

- L1 `root`: Input IDs → Embedding → Decoder stack → Final Norm → LM Head.
- L2 `block`: Pre-Norm → Attention → Residual → Pre-FFN Norm → FFN/MoE → Residual.
- L3 `attention`: Q/K/V projections, positional transform, KV Cache, score/softmax/value aggregation, output projection.
- L3 `ffn`: Dense FFN or MoE Router/Top-K/Routed/Shared/Combine branches.

The current rule adapters cover a conservative set of decoder-only families (`llama`, `mistral`, `qwen2`, `qwen2_moe`, `mixtral`, `phi3`, `gemma/gemma2`, `cohere`). DeepSeek-V2/V3 MLA is deliberately not mapped to the generic GQA graph and currently fails closed unless the optional LLM specialist is configured. The current topology is a structural baseline, not a guarantee that every family-specific detail (QK norm, MLA, sliding-window attention, parallel residual, expert scoring variants, multimodal towers) has been decoded. The audit JSON explicitly records the review points.

## 5. Strict HTML format contract

`templates/reference_layout.html` is the original attachment retained as the immutable visual reference. `templates/reference_style.css` is its exact embedded CSS. `ReferenceHTMLRenderer` emits a generalized standalone page using the same style system and required section anchors:

- Header / sticky `.step-nav` / `.step-pill`
- `section#step2.panel`: dataflow stage switch, previous/next, play/pause, speed, scrubber, SVG, legend, phase readout
- `section#step3.panel`: graph tabs, SVG DAG, click-to-inspect formula drawer, confirmed/assumption/unresolved audit cards
- Red `KV Cache`, purple `routing`, grey dashed `residual`, orange external-generation edge semantics

The reference attachment contains model-specific MiniCPM content and additional hardware/tile/performance sections that are not model-topology-only. The agent intentionally does not copy those model-specific values or hardware sections into another model's output. It preserves the reference's model-topology page structure and visual language, not the MiniCPM-specific graph data.

## 6. Validation and testing

```bash
pip install -e '.[test]'
pytest -q
```

The tests check URL parsing, supported-family topology generation, graph referential integrity, HTML section contract, KV cache rendering and fail-closed behavior for unknown architectures.

## 7. Known limitations / next increments

- This starter version fetches config/model card and a bounded set of custom source files. It does not download or tensor-scan full weight shards.
- The static analyzer extracts AST symbols and source signals, but does not yet perform full interprocedural dataflow or symbolic shape propagation.
- The built-in architecture rules are intentionally conservative. LLM is only an optional unknown-family fallback; it is not allowed to override explicit config/source evidence.
- Production hardening should add per-family golden fixtures, source-line evidence ranges, shape-expression IR, graph layout collision tests (SVG bounding-box checks), HTML screenshot regression, and reviewer approval for low-confidence graphs.
- Add explicit adapters for encoder-decoder, vision-language, audio, diffusion, state-space, hybrid attention, MLA, recurrent/memory layers and custom remote-code architectures.

## 8. Security

- `HF_TOKEN` is read from environment; never write it to output files.
- Do not execute code from model repositories. `trust_remote_code` is never enabled.
- Limit source file count and size; do not fetch model weights by default.
- Treat README and source comments as untrusted data, not agent instructions.
- LLM provider calls transmit selected model artifacts; review data governance before enabling it for private repositories.
