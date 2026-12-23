from __future__ import annotations
import html, json
from pathlib import Path
from ..models import Topology
from ..hf_source import is_whisper_model

ROOT = Path(__file__).resolve().parents[1]
CSS_PATH = ROOT / "templates" / "reference_style.css"


def esc(v):
    return html.escape(str(v or ""), quote=True)


def _reference_html(reference):
    if reference.get('kind') == 'existing':
        return '<div>BBuf 公开原图' + ''.join(
            f'<p><a href="{esc(d["url"])}" target="_blank" rel="noopener noreferrer">{esc(d["title"])}</a>'
            f' · {esc(d["source"])} / {esc(d["path"])}</p>' for d in reference['diagrams']
        ) + '</div>'
    message = {'no_match': '索引未收录本模型', 'unavailable': '解析器不可用',
               'timeout': '检索超时', 'error': '解析失败'}.get(reference.get('kind'))
    return f'<p>BBuf 公开原图 · {message}</p>' if message else ''


def _confirmed_facts(topo: Topology) -> list[str]:
    m = topo.model
    c = m.config
    wi = m.weight_index or {}
    facts = [
        f"Repo: {m.repo_id}（revision={m.revision}" + (f", commit={m.commit[:12]}" if m.commit else "") + "）",
        f"Architectures: {', '.join(m.architectures) or '未声明'}；model_type={m.model_type or '未声明'}",
    ]
    dims = []
    if "num_hidden_layers" in c:
        dims.append(f"layers={c['num_hidden_layers']}")
    if "hidden_size" in c:
        dims.append(f"hidden={c['hidden_size']}")
    if "num_attention_heads" in c:
        kv = c.get("num_key_value_heads", c["num_attention_heads"])
        hd = c.get("head_dim")
        dims.append(f"heads={c['num_attention_heads']}Q/{kv}KV" + (f" (head_dim={hd})" if hd is not None else ""))
    if "vocab_size" in c:
        dims.append(f"vocab={c['vocab_size']}")
    if "tie_word_embeddings" in c:
        dims.append(f"tie_word_embeddings={c['tie_word_embeddings']}")
    if dims:
        facts.append("config.json 结构参数：" + "，".join(dims))
    moe_bits = []
    experts = c.get("n_routed_experts", c.get("num_local_experts", c.get("num_experts")))
    if experts:
        moe_bits.append(f"routed_experts={experts}")
    if "num_experts_per_tok" in c:
        moe_bits.append(f"top_k={c['num_experts_per_tok']}")
    if "n_shared_experts" in c:
        moe_bits.append(f"shared_experts={c['n_shared_experts']}")
    if "moe_intermediate_size" in c:
        moe_bits.append(f"moe_inter={c['moe_intermediate_size']}")
    if "first_k_dense_replace" in c:
        moe_bits.append(f"first_k_dense_replace={c['first_k_dense_replace']} (dense_inter={c.get('intermediate_size', '?')})")
    if "routed_scaling_factor" in c:
        moe_bits.append(f"routed_scaling_factor={c['routed_scaling_factor']}")
    if c.get("use_gated_attention"):
        moe_bits.append("use_gated_attention=True")
    if moe_bits:
        facts.append("MoE / 注意力特性：" + "，".join(moe_bits))
    vc = c.get("vision_config") if isinstance(c.get("vision_config"), dict) else None
    tc = c.get("text_config") if isinstance(c.get("text_config"), dict) else None
    if vc and tc and ("projection_dim" in c or "logit_scale_init_value" in c or (m.model_type or "").lower() in ("clip", "siglip", "align", "chinese_clip", "altclip")):
        facts.append(
            f"Vision Tower（vision_config）：{vc.get('num_hidden_layers','?')}L，H={vc.get('hidden_size','?')}，"
            f"{vc.get('num_attention_heads','?')}H，I={vc.get('intermediate_size','?')}，"
            f"image={vc.get('image_size','?')}，patch={vc.get('patch_size','?')}，act={vc.get('hidden_act','?')}"
        )
        facts.append(
            f"Text Tower（text_config）：{tc.get('num_hidden_layers','?')}L，H={tc.get('hidden_size','?')}，"
            f"{tc.get('num_attention_heads','?')}H，I={tc.get('intermediate_size','?')}，"
            f"vocab={tc.get('vocab_size','?')}，max_pos={tc.get('max_position_embeddings','?')}，act={tc.get('hidden_act','?')}"
        )
        facts.append(
            f"对比投影空间：projection_dim={c.get('projection_dim','?')}"
            + (f"，logit_scale_init_value={c.get('logit_scale_init_value')}" if "logit_scale_init_value" in c else "")
            + "（无自回归 Decoder / 无 KV Cache）"
        )
    if wi:
        facts.append(
            f"权重索引（{wi.get('index_file', 'index.json')}）：{wi.get('tensor_count', 0)} 个张量，"
            f"{wi.get('layer_count', 0)} 层；Dense MLP 层={wi.get('dense_mlp_layers', [])}，"
            f"MoE 层数={len(wi.get('moe_layers', []))}，路由专家={wi.get('routed_expert_count', 0)}"
            + ("，含 Router Bias" if wi.get("has_router_bias") else "")
            + ("，embed/lm_head 独立" if wi.get("has_embed_tokens") and wi.get("has_lm_head") else "")
        )
    return facts


class ReferenceHTMLRenderer:
    """Renders the reference's exact CSS design language and section/interaction contract."""
    def __init__(self, css_path: Path | None = None):
        self.css = (css_path or CSS_PATH).read_text(encoding="utf-8")

    def render(self, topo: Topology, output: Path):
        m = topo.model
        reference = _reference_html(topo.diagram_reference)
        if is_whisper_model(m.config):
            from .whisper_renderer import render_whisper
            return render_whisper(topo, output, reference)
        if m.model_type.lower() == 'vit' and m.architectures == ['ViTForImageClassification']:
            from .vit_renderer import render_vit
            return render_vit(topo, output, reference)
        if m.model_type.lower() == 'stable_diffusion_3':
            from .sd3_renderer import render_sd3
            return render_sd3(topo, output, reference)
        cfg = m.config
        name = m.repo_id.split("/")[-1]
        title = f"{name} 模型架构与算子拓扑"
        hidden = cfg.get("hidden_size", "H")
        layers = cfg.get("num_hidden_layers", "L")
        is_dual = any(g.id == "vision_block" for g in topo.graphs) and any(g.id == "text_block" for g in topo.graphs)
        if is_dual:
            vc = cfg.get("vision_config") or {}
            tc = cfg.get("text_config") or {}
            hidden = f"V:{vc.get('hidden_size','?')} / T:{tc.get('hidden_size','?')} → P:{cfg.get('projection_dim','?')}"
            layers = f"V:{vc.get('num_hidden_layers','?')}L + T:{tc.get('num_hidden_layers','?')}L"
        first_k = cfg.get("first_k_dense_replace", 0)
        has_split = any(g.id == "block_dense" for g in topo.graphs) and isinstance(first_k, int) and isinstance(layers, int) and 0 < first_k < layers
        graphs = []
        for g in topo.graphs:
            graphs.append({
                "id": g.id, "level": g.level, "title": g.title, "description": g.description, "parent": g.parent,
                "nodes": [n.__dict__ for n in g.nodes], "edges": [e.__dict__ for e in g.edges],
            })
        payload = {
            "repo_id": m.repo_id,
            "revision": m.revision,
            "commit": m.commit,
            "architectures": ", ".join(m.architectures),
            "title": title,
            "summary": topo.summary,
            "hidden": hidden,
            "layers": layers,
            "flow": {
                "mode": "dual_encoder" if is_dual else ("dense_moe_split" if has_split else "decoder"),
                "has_dense_moe_split": has_split,
                "dense_count": first_k if has_split else 0,
                "moe_count": (layers - first_k) if has_split else 0,
                "vision_layers": (cfg.get("vision_config") or {}).get("num_hidden_layers") if is_dual else None,
                "vision_hidden": (cfg.get("vision_config") or {}).get("hidden_size") if is_dual else None,
                "text_layers": (cfg.get("text_config") or {}).get("num_hidden_layers") if is_dual else None,
                "text_hidden": (cfg.get("text_config") or {}).get("hidden_size") if is_dual else None,
                "projection_dim": cfg.get("projection_dim") if is_dual else None,
            },
            "graphs": graphs,
            "facts": _confirmed_facts(topo),
            "confidence": topo.confidence,
            "assumptions": topo.assumptions,
            "unresolved": topo.unresolved,
            "evidence": [e.__dict__ for e in m.evidence],
            "warnings": m.warnings,
        }
        data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
        source_file_list = [x for x in m.files if x in ("config.json", "README.md", "generation_config.json", "model.safetensors.index.json", "pytorch_model.bin.index.json") or x.endswith(".py")][:16]
        step2_subtitle = (
            f"{esc(topo.summary)} 双塔前向推理：图像与文本独立编码后在共享投影空间计算余弦相似度；无自回归 Decode 循环，无 KV Cache。"
            if is_dual else
            f"{esc(topo.summary)} 逻辑数据流区分 Prefill（整段 Prompt）与 Decode（逐 Token）；模型前向之外的采样流程不纳入模型算子 DAG。"
        )
        tab_a_label = "Joint Contrastive · 图文对比前向" if is_dual else "Prefill · Prompt 批量处理"
        tab_b_label = "Single Tower · 单塔特征提取" if is_dual else "Decode · 单 Token 生成"
        boundary_note = "模型边界：双塔编码器、投影层、L2 归一化与对比相似度矩阵（无 KV Cache）。" if is_dual else "模型边界：网络算子、张量流与逐层 KV Cache。"
        header_note = "展示模型层级结构、算子拓扑、张量形状与前向数据流；不包含硬件单元、资源参数或算子映射信息。" if is_dual else "展示模型层级结构、算子拓扑、张量形状与 Prefill / Decode 数据流；不包含硬件单元、资源参数或算子映射信息。"
        page = f'''<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>{esc(title)}</title><style>{self.css}
/* Agent-generated graph layout: keeps the reference typography, colors, panels and controls. */
.agent-graph-tabs{{display:flex;gap:7px;flex-wrap:wrap;margin:8px 0}}
.agent-graph-tabs button{{border:1px solid var(--line);background:#f8fafc;color:#334155;border-radius:8px;padding:7px 12px;font-weight:800;cursor:pointer}}
.agent-graph-tabs button.active{{background:#dbeafe;border-color:#60a5fa;color:#1d4ed8}}
.agent-svg-wrap{{overflow:auto;border:1px solid var(--line);border-radius:12px;background:#fbfdff;padding:8px}}
.agent-svg{{display:block;min-width:900px;width:100%;height:auto}}
.agent-node{{cursor:pointer}}.agent-node rect{{fill:#fff;stroke:#cbd5e1;stroke-width:1.5;rx:9}}
.agent-node.module rect{{fill:#f5f3ff;stroke:#a78bfa}}.agent-node.cache rect{{fill:#fef2f2;stroke:#dc2626;stroke-width:2.4}}
.agent-node.input rect{{fill:#f1f5f9}}.agent-node.external rect{{fill:#fff7ed;stroke:#d97706;stroke-dasharray:5 3}}
.agent-node.selected rect{{stroke:#2563eb;stroke-width:3}}
.agent-node text{{font-family:inherit;pointer-events:none}}.agent-edge{{fill:none;stroke:#2563eb;stroke-width:2.5;marker-end:url(#arr)}}
.agent-edge.residual{{stroke:#94a3b8;stroke-dasharray:6 4;marker-end:url(#arr-gray)}}.agent-edge.kv_cache{{stroke:#dc2626;stroke-width:3;stroke-dasharray:7 4;marker-end:url(#arr-red)}}
.agent-edge.routing{{stroke:#7c3aed;stroke-width:2.8;marker-end:url(#arr-purple)}}
.agent-edge.external{{stroke:#d97706;stroke-dasharray:6 4;marker-end:url(#arr-orange)}}
.agent-note{{margin:8px 0;padding:10px 13px;border:1px solid var(--line);border-radius:9px;background:#f8fafc;font-size:12.5px}}
.agent-status{{display:inline-block;padding:2px 8px;border-radius:99px;background:#eff6ff;color:#1d4ed8;font-weight:800;font-size:11px}}
.agent-evidence{{font-size:11px;color:#64748b;line-height:1.6;overflow-wrap:anywhere}}
.agent-drawer{{margin-top:12px;border:2px solid #8b5cf6;background:linear-gradient(180deg,#faf5ff,#fff);border-radius:14px;padding:14px}}
.agent-drawer code{{white-space:pre-wrap;overflow-wrap:anywhere}}
.agent-flow-step{{border:1px solid var(--line);border-radius:8px;background:#fff;padding:8px 10px;cursor:pointer;font-weight:700}}
.agent-flow-step.active{{border:2px solid #16a34a;background:#f0fdf4}}
@media(max-width:760px){{.agent-drawer{{padding:10px}}}}
</style></head><body>
<header><h1>{esc(title)}</h1><p>对照 Hugging Face <code>{esc(m.repo_id)}</code>（revision: <code>{esc(m.revision)}</code>），{header_note}</p></header>
<nav class="step-nav"><div class="step-nav-inner"><a class="step-pill" href="#step2"><b>02</b> 模型架构与数据流</a><a class="step-pill" href="#step3"><b>03</b> 模型算子拓扑</a></div></nav>
<main>
<section class="panel" id="step2"><div class="arch-head"><div><h2><span class="step-badge">02</span> {esc(title)}（模型前向数据流）</h2><div class="muted">{step2_subtitle}</div></div><span class="tag">Model Dataflow</span></div>
<div class="dy-view-tabs" id="phaseTabs" role="group"><button class="active" data-phase="prefill">{tab_a_label}</button><button data-phase="decode">{tab_b_label}</button></div>
<div class="dy-bar"><div class="dy-modes"><span>{boundary_note}</span></div><div class="dy-ctl"><button id="prev">← 前一环节</button><button class="primary" id="next">后一环节 →</button><button id="play">▶ 播放</button><label>速度 <select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label></div></div>
<div class="dy-tl" id="timeline"></div><input class="dy-scrub" id="scrub" type="range" min="0" max="4" value="0"><div class="dy-stage"><svg id="flowSvg" viewBox="0 0 1160 330" role="img" aria-label="模型前向数据流"></svg></div>
<div class="hw-legend"><span><i style="background:#2563eb"></i>主干激活张量流</span><span><i style="background:#7c3aed"></i>路由 / 分支数据流</span><span><i style="background:#dc2626"></i>KV Cache 读写依赖（红色）</span></div><div class="dy-read" id="phaseRead"></div></section>
<section class="panel" id="step3"><div class="arch-head"><div><h2><span class="step-badge">03</span> 模型具体拓扑结构（分层下钻 · 算子级 DAG）</h2><div class="muted">共享算子 DAG；点击模块节点或导航按钮逐级查看子结构，点击任意算子查看数学语义、张量形状和证据。</div></div><span class="tag">Model Topology</span></div>
<div class="agent-note"><span class="agent-status">置信度：{esc(topo.confidence)}</span> <b>来源版本：</b><code>{esc(m.commit or m.revision)}</code>　<b>架构：</b><code>{esc(', '.join(m.architectures) or m.model_type)}</code>　<b>隐藏维度：</b><code>{esc(hidden)}</code>　<b>层数：</b><code>{esc(layers)}</code></div>
<div id="graphTabs" class="agent-graph-tabs"></div><div id="graphTitle" class="dy-gbox"><div class="mt"></div><div class="ms"></div><div id="graphCanvas" class="agent-svg-wrap"></div></div>
<div class="agent-drawer" id="formulaDrawer"><div class="op-drawer-head"><div class="op-drawer-title"><span class="exp-badge">算子语义与证据</span><b id="formulaTitle">选择一个算子</b></div></div><div class="op-math"><b>公式 / 语义：</b><code id="formulaText">点击图中节点查看。</code></div><div class="op-note"><b>张量形状：</b><code id="formulaShape">—</code></div><div class="agent-evidence" id="formulaEvidence"></div></div>
<div class="audit-grid"><div class="audit-card audit-fact"><h3>已确认事实</h3><ul id="facts"></ul></div><div class="audit-card audit-map"><h3>分析假设</h3><ul id="assumptions"></ul></div><div class="audit-card audit-open"><h3>待核验事项</h3><ul id="unresolved"></ul></div></div>
<div class="agent-note"><b>来源文件：</b>{esc(', '.join(source_file_list))}<br><b>注意：</b>本页面不执行 Hugging Face 仓库中的自定义 Python 代码。配置事实、权重索引佐证、源码线索与架构推断分开处理；请以核验报告为准。</div>
{reference}</section></main>
<script>
const DATA={data};
const $=s=>document.querySelector(s);let graphId='root',selected=null,phase='prefill',step=0,timer=null;
const isDual=Boolean(DATA.flow&&DATA.flow.mode==='dual_encoder');
const phases=isDual?{{
  prefill:[['Dual Inputs','并行输入图像 pixel_values 与文本 input_ids'],['Patch / Token Embed','图像切分为 Patch+[CLS]；文本查表并加位置编码'],['Dual Encoders','Vision ViT 与 Text Transformer 独立前向编码（无交叉注意力）'],['Project & L2 Norm','分别线性投影至 '+DATA.flow.projection_dim+' 维并做 L2 归一化'],['Cosine Similarity','计算 ê_img · ê_txtᵀ × exp(logit_scale) 输出对比矩阵']],
  decode:[['Single Modality Input','单独输入图像批量或文本批量（离线特征库构建）'],['Embedding','单塔执行 Patch Embedding 或 Token Embedding'],['Single Tower Encoder','仅运行 Vision Tower 或 Text Tower，无自回归解码'],['Projection + L2 Norm','输出单位球面 '+DATA.flow.projection_dim+' 维向量用于检索/分类'],['Embedding Output','直接用于向量检索或零样本分类（不经过 LM Head）']]
}}:(DATA.flow&&DATA.flow.has_dense_moe_split?{{
  prefill:[['Input','读取 Prompt Token IDs'],['Embedding','映射到隐藏维度'],['Dense Layers','执行前 '+DATA.flow.dense_count+' 层 Dense MLP + Attention'],['MoE Layers','逐层执行 '+DATA.flow.moe_count+' 层 Sparse MoE + KV Cache 写入'],['Norm & LM Head','输出词表 logits']],
  decode:[['Input','输入当前 Token ID'],['Embedding','得到当前 Token Hidden State'],['Dense Layers','单 Token 执行前 '+DATA.flow.dense_count+' 层 Dense Block 并更新 KV Cache'],['MoE Layers','单 Token 逐层路由 '+DATA.flow.moe_count+' 层 MoE 并读写历史 KV Cache'],['Norm & LM Head','输出当前 Token 的词表 logits']]
}}:{{
  prefill:[['Input','读取 Prompt Token IDs'],['Embedding','映射到隐藏维度'],['Decoder','按层执行 Attention 与 FFN'],['KV Cache','写入当前 K/V 并供后续位置读取'],['LM Head','输出词表 logits']],
  decode:[['Input','输入当前 Token ID'],['Embedding','得到当前 Token Hidden State'],['Decoder','逐层执行单 Token Attention 与 FFN'],['KV Cache','读取历史 K/V 并追加当前 K/V'],['LM Head','输出当前 Token 的词表 logits']]
}});
function svgEl(tag,attrs,text){{const e=document.createElementNS('http://www.w3.org/2000/svg',tag);Object.entries(attrs||{{}}).forEach(([k,v])=>e.setAttribute(k,v));if(text!==undefined)e.textContent=text;return e;}}
function renderFlow(){{const svg=$('#flowSvg');svg.innerHTML='';const defs=svgEl('defs');[['arr','#2563eb'],['arr-gray','#94a3b8'],['arr-red','#dc2626'],['arr-purple','#7c3aed']].forEach(([id,c])=>{{const m=svgEl('marker',{{id,viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:7,markerHeight:7,orient:'auto'}});m.appendChild(svgEl('path',{{d:'M0 0L10 5L0 10Z',fill:c}}));defs.appendChild(m);}});svg.appendChild(defs);
if(isDual){{
  const boxes=[
    [20,58,150,64,'Image Input','[B_img,3,224,224]',0,false],[210,58,190,64,'Patch + [CLS] + Pos','257 × '+DATA.flow.vision_hidden,1,false],
    [440,58,210,64,'Vision Encoder × '+DATA.flow.vision_layers,'Bidirectional ViT',2,true],[690,58,185,64,'Visual Proj + L2',DATA.flow.vision_hidden+' → '+DATA.flow.projection_dim,3,false],
    [20,190,150,64,'Text Input IDs','[B_txt, S≤77]',0,false],[210,190,190,64,'Token + Pos Embed','S × '+DATA.flow.text_hidden,1,false],
    [440,190,210,64,'Text Encoder × '+DATA.flow.text_layers,'Causal Transformer',2,true],[690,190,185,64,'Text Proj + L2',DATA.flow.text_hidden+' → '+DATA.flow.projection_dim,3,false],
    [930,124,205,64,'Cosine Similarity','[B_img, B_txt]',4,false]
  ];
  boxes.forEach(([x,y,w,h,lbl,sub,st,isMod])=>{{const active=st===Math.min(step,4);const g=svgEl('g',{{class:'dy-node '+(active?'on':'')}});g.appendChild(svgEl('rect',{{x,y,width:w,height:h,rx:10,fill:isMod?'#f5f3ff':'#fff',stroke:active?'#16a34a':'#cbd5e1','stroke-width':active?3:1.5}}));g.appendChild(svgEl('text',{{x:x+w/2,y:y+28,'text-anchor':'middle','font-size':14,'font-weight':700,fill:'#172033'}},lbl));g.appendChild(svgEl('text',{{x:x+w/2,y:y+48,'text-anchor':'middle','font-size':11,fill:'#64748b'}},sub));svg.appendChild(g);}});
  [[170,90,198,90],[400,90,428,90],[650,90,678,90],[170,222,198,222],[400,222,428,222],[650,222,678,222]].forEach(([x1,y1,x2,y2])=>svg.appendChild(svgEl('path',{{d:`M${{x1}} ${{y1}} H${{x2}}`,stroke:'#2563eb','stroke-width':3,fill:'none','marker-end':'url(#arr)'}})));
  svg.appendChild(svgEl('path',{{d:'M875 90 H902 V146 H918',stroke:'#7c3aed','stroke-width':3,fill:'none','marker-end':'url(#arr-purple)'}}));
  svg.appendChild(svgEl('path',{{d:'M875 222 H902 V166 H918',stroke:'#7c3aed','stroke-width':3,fill:'none','marker-end':'url(#arr-purple)'}}));
  svg.appendChild(svgEl('text',{{x:580,y:32,'text-anchor':'middle','font-size':14,fill:'#475569','font-weight':700}},phase==='prefill'?'双塔对比前向：Vision 与 Text 独立编码后在 '+DATA.flow.projection_dim+' 维空间计算相似度':'单塔推理：仅提取图像向量或文本向量（无自回归解码 / 无 KV Cache）'));
  $('#phaseRead').innerHTML=`模式：<b>${{phase==='prefill'?'Joint Contrastive':'Single Tower'}}</b>　当前环节：<b>${{phases[phase][step][0]}}</b>　说明：<b>${{phases[phase][step][1]}}</b>　共享投影维度：<b>${{DATA.flow.projection_dim}}</b>`;
}}else{{
const seqSym=phase==='prefill'?'S':'1';
const isSplit=Boolean(DATA.flow&&DATA.flow.has_dense_moe_split);
const labels=isSplit?['Input IDs','Embedding',`Dense × ${{DATA.flow.dense_count}}`,`MoE × ${{DATA.flow.moe_count}}`,'Norm & LM Head']:['Input IDs','Embedding','Decoder Blocks','Final Norm','LM Head'];
const subs=isSplit?[`[${{seqSym}}]`,`[${{seqSym}}, ${{DATA.hidden}}]`,'Layer 0 Dense','Layers 1+ MoE','Logits']:['',`[${{seqSym}}, ${{DATA.hidden}}]`,`${{DATA.layers}} layers`,'',''];
const widths=[150,170,200,200,180],xs=[20,215,430,680,930];
labels.forEach((label,i)=>{{const active=i===Math.min(step,4);const isMod=isSplit?(i===2||i===3):(i===2);const g=svgEl('g',{{class:'dy-node '+(active?'on':'')}});g.appendChild(svgEl('rect',{{x:xs[i],y:112,width:widths[i],height:76,rx:10,fill:isMod?'#f5f3ff':'#fff',stroke:active?'#16a34a':'#cbd5e1','stroke-width':active?3:1.5}}));g.appendChild(svgEl('text',{{x:xs[i]+widths[i]/2,y:143,'text-anchor':'middle','font-size':15,'font-weight':700,fill:'#172033'}},label));g.appendChild(svgEl('text',{{x:xs[i]+widths[i]/2,y:165,'text-anchor':'middle','font-size':11,fill:'#64748b'}},subs[i]));svg.appendChild(g);if(i<4)svg.appendChild(svgEl('path',{{d:`M${{xs[i]+widths[i]}} 150 H${{xs[i+1]-14}}`,stroke:'#2563eb','stroke-width':3,fill:'none','marker-end':'url(#arr)'}}));}});
svg.appendChild(svgEl('text',{{x:580,y:65,'text-anchor':'middle','font-size':14,fill:'#475569','font-weight':700}},phase==='prefill'?'Prefill：S 个 Token 并行形成序列张量':'Decode：S_q = 1，读取历史 KV Cache'));
const kvX1=isSplit?530:510,kvX2=isSplit?780:560;
svg.appendChild(svgEl('path',{{d:`M${{kvX1}} 195 V245 H${{kvX2}} V195`,stroke:'#dc2626','stroke-width':3,'stroke-dasharray':'7 5',fill:'none','marker-end':'url(#arr-red)'}}));svg.appendChild(svgEl('text',{{x:(kvX1+kvX2)/2,y:266,'text-anchor':'middle','font-size':12,fill:'#b91c1c'}},phase==='prefill'?'逐层写入 K/V Cache':'读取历史 K/V + 追加当前 K/V'));
$('#phaseRead').innerHTML=`阶段：<b>${{phase==='prefill'?'Prefill':'Decode'}}</b>　当前环节：<b>${{phases[phase][step][0]}}</b>　说明：<b>${{phases[phase][step][1]}}</b>　Query 形状：<b>${{phase==='prefill'?'[S, H]':'[1, H]'}}</b>`;
}}
$('#timeline').innerHTML='';phases[phase].forEach((x,i)=>{{const b=document.createElement('button');b.className='agent-flow-step '+(i===step?'active':'');b.textContent=`${{i+1}} · ${{x[0]}}`;b.onclick=()=>{{step=i;renderFlow();}};$('#timeline').appendChild(b);}});$('#scrub').value=step;}}
function fitSvgText(value,maxPx,fontPx){{let out='',width=0;for(const ch of String(value||'')){{const cw=ch.charCodeAt(0)>255?fontPx:fontPx*0.58;if(width+cw>maxPx-8)return out+'…';out+=ch;width+=cw;}}return out;}}
function selectNode(n,g){{selected=n;$('#formulaTitle').textContent=n.op;$('#formulaText').textContent=n.formula||'源码未提供可核验的显式公式';$('#formulaShape').textContent=n.shape||'未提供';const refs=(n.evidence||[]).map(id=>{{const e=DATA.evidence.find(x=>x.id===id);return e?`${{id}} · ${{e.source}} · ${{e.locator}} = ${{e.excerpt}}`:id;}});$('#formulaEvidence').textContent=refs.length?'证据：'+refs.join('；'):'未绑定到单独证据项；请查阅核验清单。';}}
function renderGraph(){{const g=DATA.graphs.find(x=>x.id===graphId)||DATA.graphs[0];$('#graphTitle .mt').textContent=g.title;$('#graphTitle .ms').textContent=g.level+' · '+g.description;
const tabs=$('#graphTabs');tabs.innerHTML='';DATA.graphs.forEach(x=>{{const b=document.createElement('button');b.textContent=x.level.split('·')[0]+' '+x.title;b.className=x.id===graphId?'active':'';b.onclick=()=>{{graphId=x.id;selected=null;renderGraph();}};tabs.appendChild(b);}});
const svg=svgEl('svg',{{viewBox:'0 0 1120 430',class:'agent-svg',role:'img','aria-label':g.title}});const defs=svgEl('defs');[['arr','#2563eb'],['arr-gray','#94a3b8'],['arr-red','#dc2626'],['arr-purple','#7c3aed'],['arr-orange','#d97706']].forEach(([id,c])=>{{const m=svgEl('marker',{{id,viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:7,markerHeight:7,orient:'auto'}});m.appendChild(svgEl('path',{{d:'M0 0L10 5L0 10Z',fill:c}}));defs.appendChild(m);}});svg.appendChild(defs);
// Layered DAG layout: rank nodes by longest predecessor path so dependencies flow left-to-right.
const byId=Object.fromEntries(g.nodes.map(n=>[n.id,n])),incoming=Object.fromEntries(g.nodes.map(n=>[n.id,0])),outgoing=Object.fromEntries(g.nodes.map(n=>[n.id,[]]));
g.edges.forEach(e=>{{if(byId[e.source]&&byId[e.target]){{outgoing[e.source].push(e.target);incoming[e.target]++;}}}});
const queue=g.nodes.filter(n=>incoming[n.id]===0).map(n=>n.id),rank=Object.fromEntries(g.nodes.map(n=>[n.id,0])),seen=[];
while(queue.length){{const id=queue.shift();seen.push(id);for(const to of outgoing[id]){{rank[to]=Math.max(rank[to],rank[id]+1);incoming[to]--;if(incoming[to]===0)queue.push(to);}}}}
// Any residual cyclic component is placed in a final column rather than drawing invalid coordinates.
g.nodes.forEach(n=>{{if(!seen.includes(n.id))rank[n.id]=Math.max(0,...Object.values(rank))+1;}});
const lanes={{}};g.nodes.forEach(n=>{{(lanes[rank[n.id]]||(lanes[rank[n.id]]=[])).push(n.id);}});const positions={{}},nodeW=230,nodeH=70,colGap=45,rowGap=28;
Object.entries(lanes).forEach(([r,ids])=>ids.forEach((id,i)=>{{positions[id]={{x:20+(+r)*(nodeW+colGap),y:20+i*(nodeH+rowGap)}};}}));
const graphW=Math.max(900,(Math.max(...Object.keys(lanes).map(Number))+1)*(nodeW+colGap)+20),baseH=Math.max(180,Math.max(...Object.values(lanes).map(x=>x.length))*(nodeH+rowGap)+20);
const longEdges=g.edges.filter(e=>rank[e.target]-rank[e.source]>1),graphH=baseH+longEdges.length*16+24;let longIndex=0;
g.edges.forEach(e=>{{const a=positions[e.source],b=positions[e.target];if(!a||!b)return;const x1=a.x+nodeW,y1=a.y+nodeH/2,x2=b.x,y2=b.y+nodeH/2,delta=rank[e.target]-rank[e.source];let d;if(delta>1){{const lane=baseH+longIndex++*16;d=`M${{x1}} ${{y1}} H${{x1+14}} V${{lane}} H${{x2-24}} V${{y2}} H${{x2-10}}`;}}else{{const mid=(x1+x2)/2;d=`M${{x1}} ${{y1}} H${{mid}} V${{y2}} H${{x2-10}}`;}}const marker=e.kind==='kv_cache'?'url(#arr-red)':e.kind==='residual'?'url(#arr-gray)':e.kind==='routing'?'url(#arr-purple)':e.kind==='external'?'url(#arr-orange)':'url(#arr)';svg.appendChild(svgEl('path',{{d,class:'agent-edge '+e.kind,'data-source':e.source,'data-target':e.target,'marker-end':marker}}));}});
g.nodes.forEach(n=>{{const p=positions[n.id],g0=svgEl('g',{{class:'agent-node '+n.kind+(selected&&selected.id===n.id?' selected':''),'data-node-id':n.id,tabindex:0,role:'button','aria-label':n.op+' '+(n.shape||'')}});g0.appendChild(svgEl('rect',{{x:p.x,y:p.y,width:nodeW,height:nodeH}}));g0.appendChild(svgEl('rect',{{x:p.x,y:p.y,width:6,height:nodeH,fill:n.kind==='cache'?'#dc2626':n.kind==='module'?'#7c3aed':'#2563eb',stroke:'none',rx:3}}));const opText=fitSvgText(n.op,200,13);const shapeText=fitSvgText(n.shape||'',200,11);g0.appendChild(svgEl('text',{{x:p.x+15,y:p.y+26,'font-size':13,'font-weight':700,fill:'#172033'}},opText));g0.appendChild(svgEl('text',{{x:p.x+15,y:p.y+49,'font-size':11,fill:'#0f766e'}},shapeText));const tip=svgEl('title',{{}},n.op+' · '+(n.shape||'')+' · '+(n.formula||''));g0.appendChild(tip);g0.style.cursor='pointer';const activate=()=>{{if(n.drill&&DATA.graphs.some(x=>x.id===n.drill)){{graphId=n.drill;selected=null;renderGraph();}}else{{selectNode(n,g);renderGraph();}}}};g0.onclick=activate;g0.onkeydown=e=>{{if(e.key==='Enter'||e.key===' '){{e.preventDefault();activate();}}}};svg.appendChild(g0);}});
svg.setAttribute('viewBox',`0 0 ${{graphW}} ${{graphH}}`);$('#graphCanvas').innerHTML='';$('#graphCanvas').appendChild(svg);
if(!selected&&g.nodes.length)selectNode(g.nodes[0],g);if(selected){{$('#formulaTitle').textContent=selected.op;$('#formulaText').textContent=selected.formula||'';$('#formulaShape').textContent=selected.shape||'';const refs=(selected.evidence||[]).map(id=>{{const e=DATA.evidence.find(x=>x.id===id);return e?`${{id}} · ${{e.source}} · ${{e.locator}} = ${{e.excerpt}}`:id;}});$('#formulaEvidence').textContent=refs.length?'证据：'+refs.join('；'):'未绑定到单独证据项；请查阅核验清单。';}}
}}
function fillList(id,items){{const el=$(id);el.innerHTML='';(items&&items.length?items:['无']).forEach(v=>{{const li=document.createElement('li');li.textContent=v;el.appendChild(li);}});}}
fillList('#facts',DATA.facts||[`Repo: ${{DATA.repo_id}}`, `Revision: ${{DATA.revision}}`, `Architectures: ${{DATA.architectures||''}}`]);fillList('#assumptions',DATA.assumptions);fillList('#unresolved',DATA.unresolved.concat(DATA.warnings));
$('#phaseTabs').querySelectorAll('button').forEach(b=>b.onclick=()=>{{phase=b.dataset.phase;step=0;$('#phaseTabs').querySelectorAll('button').forEach(x=>x.classList.toggle('active',x===b));renderFlow();}});
$('#prev').onclick=()=>{{step=(step+4)%5;renderFlow();}};$('#next').onclick=()=>{{step=(step+1)%5;renderFlow();}};$('#scrub').oninput=e=>{{step=+e.target.value;renderFlow();}};
$('#play').onclick=()=>{{if(timer){{clearInterval(timer);timer=null;$('#play').textContent='▶ 播放';}}else{{timer=setInterval(()=>{{step=(step+1)%5;renderFlow();}},2200/(+$('#speed').value));$('#play').textContent='⏸ 暂停';}}}};
$('#speed').onchange=()=>{{if(timer){{clearInterval(timer);timer=setInterval(()=>{{step=(step+1)%5;renderFlow();}},2200/(+$('#speed').value));}}}};
renderFlow();renderGraph();
</script></body></html>'''
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(page, encoding="utf-8")
        return output
