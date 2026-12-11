from __future__ import annotations
from ..models import ModelSpec, Topology, Graph, Node, Edge
from .adapters.registry import identify_family

class UnsupportedArchitecture(RuntimeError): pass

class RuleTopologyBuilder:
    """Conservative adapter for common decoder-only Transformer families.

    This adapter only creates a topology when config/source evidence identifies the
    architecture family. It intentionally does not guess model-specific special ops.
    """
    def run(self, m: ModelSpec, signals: dict, shape_facts: dict | None = None) -> Topology:
        mt = (m.model_type or "").lower()
        key, family = identify_family(mt, m.architectures)
        if not key:
            raise UnsupportedArchitecture(f"暂不支持自动规则适配 model_type={mt!r}, architectures={m.architectures!r}；请启用 LLM 适配器或新增架构插件")
        c = m.config
        evidence_by_locator={e.locator:e.id for e in m.evidence if e.id}
        ev_arch=[evidence_by_locator.get('$.architectures','E001'), evidence_by_locator.get('$.model_type','E002')]
        ev_hidden=[evidence_by_locator.get('$.hidden_size','')]
        ev_layers=[evidence_by_locator.get('$.num_hidden_layers','')]
        ev_attn=[evidence_by_locator.get('$.num_attention_heads',''),evidence_by_locator.get('$.num_key_value_heads','')]
        ev_ffn=[evidence_by_locator.get('$.intermediate_size',''),evidence_by_locator.get('$.num_local_experts',''),evidence_by_locator.get('$.num_experts_per_tok','')]
        ev_vocab=[evidence_by_locator.get('$.vocab_size','')]
        clean=lambda xs:[x for x in xs if x]
        hidden = c.get("hidden_size", "H")
        layers = c.get("num_hidden_layers", "L")
        shape_facts = shape_facts or {}
        qh = shape_facts.get("query_heads", c.get("num_attention_heads", "n_q"))
        kvh = shape_facts.get("kv_heads", c.get("num_key_value_heads", qh))
        hd = shape_facts.get("head_dim", c.get("head_dim", (hidden // qh if isinstance(hidden,int) and isinstance(qh,int) and qh else "d")))
        inter = c.get("intermediate_size", "I")
        vocab = c.get("vocab_size", "V")
        experts = c.get("num_local_experts", c.get("n_routed_experts", c.get("num_experts", 0)))
        topk = c.get("num_experts_per_tok", c.get("num_experts_per_token", 0))
        shared_count = c.get("n_shared_experts", 0)
        has_shared = bool(shared_count or c.get("shared_expert_intermediate_size"))
        has_gated_ffn = {"gate_proj", "up_proj"}.issubset(set(signals.get("ffn_terms", [])))
        is_moe = family == "moe" or bool(experts)
        qshape = f"[{qh}, S_q, {hd}]"; kvshape = f"[{kvh}, S_k, {hd}]"
        attn_label = "GQA Attention" if kvh != qh else "MHA Attention"
        graphs = []
        root_nodes = [
            Node("input", "Input Token IDs", "[S]", "token_ids ∈ ℕ^S", "input", evidence=clean(ev_arch)),
            Node("embed", "Token Embedding", f"[S, {hidden}]", f"X₀ = Embedding(token_ids); vocab={vocab}", "module", "block", clean(ev_hidden+ev_vocab)),
            Node("stack", f"Decoder Layers × {layers}", f"[{layers} × Block]", f"X_L = Block_(L-1)(…Block_0(X₀)); L={layers}", "module", "block", clean(ev_layers)),
            Node("norm", "Final RMSNorm / LayerNorm", f"[S, {hidden}]", "H = Norm(X_L)", "op", evidence=clean(ev_hidden)),
            Node("head", "LM Head Linear", f"[S, {vocab}]", f"logits = H · W_vocabᵀ; vocab={vocab}", "op", evidence=clean(ev_vocab+ev_hidden)),
        ]
        root_edges = [Edge("input","embed"), Edge("embed","stack"), Edge("stack","norm"), Edge("norm","head")]
        graphs.append(Graph("root", "L1 · 全模型宏观拓扑", f"{m.repo_id} · 端到端模型拓扑", "从输入 Token 到词表 logits 的模型主干。层数与维度来自 config；模块细节由下钻图展开。", root_nodes, root_edges))
        block_nodes = [
            Node("x", "Block Input", f"[S, {hidden}]", "X_l", "input"),
            Node("n1", "Pre-Attention Norm", f"[S, {hidden}]", "Z₁ = Norm(X_l)"),
            Node("attn", attn_label, f"Q={qshape}; K/V={kvshape}", f"Attention(Q,K,V); heads={qh}/{kvh}; head_dim={hd}", "module", "attention", clean(ev_attn+ev_hidden)),
            Node("res1", "Residual Add #1", f"[S, {hidden}]", "H_l = X_l + Attn(Z₁)"),
            Node("n2", "Pre-FFN Norm", f"[S, {hidden}]", "Z₂ = Norm(H_l)"),
        ]
        if is_moe:
            block_nodes += [Node("ffn", "MoE FFN", f"experts={experts}; top-k={topk}; I={inter}", "Y = Combine(Experts(Route(Z₂)))", "module", "ffn")]
        else:
            block_nodes += [Node("ffn", "Dense FFN / MLP", f"intermediate={inter}", "Y = Down(Act(Gate(Z₂)) ⊙ Up(Z₂))", "module", "ffn", clean(ev_ffn+ev_hidden))]
        block_nodes += [Node("res2", "Residual Add #2", f"[S, {hidden}]", "X_(l+1) = H_l + Y")]
        block_edges = [Edge("x","n1"), Edge("n1","attn"), Edge("attn","res1"), Edge("res1","n2"), Edge("n2","ffn"), Edge("ffn","res2"), Edge("x","res1","residual","Residual #1"), Edge("res1","res2","residual","Residual #2")]
        graphs.append(Graph("block", "L2 · Decoder Block 内部拓扑", "单个 Decoder Layer 的有向拓扑", "展示 Pre-Norm、Attention、FFN 与两处残差；具体实现以源码为准。", block_nodes, block_edges, "root"))
        attn_nodes = [
            Node("norm_in","Normalized Input",f"[S_q, {hidden}]","Z = Norm(X_l)","input"),
            Node("q","Q Projection",f"[{qh}, S_q, {hd}]","Q = Linear_Q(Z) → reshape / transpose"),
            Node("k","K Projection",f"[{kvh}, S_q, {hd}]","K = Linear_K(Z) → reshape / transpose"),
            Node("v","V Projection",f"[{kvh}, S_q, {hd}]","V = Linear_V(Z) → reshape / transpose"),
            Node("rope","RoPE / Position Encoding","Q/K position-aware","Q′, K′ = RoPE(Q,K)"),
            Node("cache_k","KV Cache · K","[n_kv, S_k, d]","K_cache ← append(K′); read visible K","cache"),
            Node("cache_v","KV Cache · V","[n_kv, S_k, d]","V_cache ← append(V); read visible V","cache"),
            Node("score","QKᵀ + Scale + Mask",f"[{qh}, S_q, S_k]","Scores = Q′ · K_cacheᵀ / √d + mask"),
            Node("softmax","Softmax","Attention probabilities","P = softmax(Scores)"),
            Node("pv","P × V","[n_q, S_q, d]","A = P · V_cache"),
            Node("out","Output Projection",f"[S_q, {hidden}]","Y_attn = Linear_O(Concat(A))"),
        ]
        attn_edges = [Edge("norm_in","q"), Edge("norm_in","k"), Edge("norm_in","v"), Edge("q","rope"), Edge("k","rope"), Edge("rope","cache_k","kv_cache"), Edge("v","cache_v","kv_cache"), Edge("rope","score"), Edge("cache_k","score","kv_cache"), Edge("score","softmax"), Edge("softmax","pv"), Edge("cache_v","pv","kv_cache"), Edge("pv","out")]
        graphs.append(Graph("attention", "L3 · Attention 算子拓扑", "Attention：Q/K/V 投影、KV Cache 与上下文聚合", "KV Cache 以红色标记。Prefill: S_q=S；Decode: S_q=1，S_k=S_ctx+1。具体是否 RoPE、Bias、Gate 等需由源码证实。", attn_nodes, attn_edges, "block"))
        ffn_nodes = [Node("ffn_in","FFN Input",f"[S, {hidden}]","Z₂", "input")]
        ffn_edges=[]
        if is_moe:
            ffn_nodes += [Node("router","Router Linear",f"[S, {experts}]","scores = Router(Z₂)"), Node("topk","Top-K Dispatch",f"[S, {topk}]","expert_ids = TopK(scores)"), Node("experts","Routed Experts",f"{experts} experts; top-k={topk}","Y_routed = Combine(Expert_i(tokens), routing_weights)")]
            ffn_edges=[Edge("ffn_in","router"),Edge("router","topk","routing"),Edge("topk","experts","routing")]
            if has_shared:
                ffn_nodes += [Node("shared","Shared Expert",f"shared experts={shared_count or 'configured'}","Y_shared = SharedFFN(Z₂)"), Node("combine","Routed + Shared Combine",f"[S, {hidden}]","Y = Y_routed + Y_shared")]
                ffn_edges += [Edge("ffn_in","shared"),Edge("experts","combine"),Edge("shared","combine")]
            else:
                ffn_nodes += [Node("combine","Expert Combine / Scatter-Add",f"[S, {hidden}]","Y = Combine(Y_routed); no shared expert is declared by config")]
                ffn_edges += [Edge("experts","combine")]
        elif has_gated_ffn:
            ffn_nodes += [Node("gate","Gate Projection",f"[S, {inter}]","G = W_g Z₂"),Node("up","Up Projection",f"[S, {inter}]","U = W_u Z₂"),Node("act","Activation + Elementwise Multiply",f"[S, {inter}]","A = Act(G) ⊙ U"),Node("down","Down Projection",f"[S, {hidden}]","Y = W_d A")]
            ffn_edges=[Edge("ffn_in","gate"),Edge("ffn_in","up"),Edge("gate","act"),Edge("up","act"),Edge("act","down")]
        else:
            ffn_nodes += [Node("ffn_op","Feed Forward Network",f"intermediate={inter}","Y = FFN(Z₂); internal decomposition not confirmed by available source")]
            ffn_edges=[Edge("ffn_in","ffn_op")]
        graphs.append(Graph("ffn", "L3 · FFN 算子拓扑", "MoE 路由 / Dense FFN 内部算子拓扑", "若配置包含专家参数则展示 MoE 的 Router、Top-K、Routed/Shared 分支；否则展示 Dense FFN。未从源码确认的算子细节在核验报告中标注。", ffn_nodes, ffn_edges, "block"))
        assumptions=[]
        if not signals.get("attention_terms"): assumptions.append("未从模型源码识别到标准 Q/K/V 投影命名；Attention 子图为基于架构族的逻辑推断，需人工核验")
        if not signals.get("cache_terms"): assumptions.append("源码中未识别到 KV Cache 关键词；Cache 节点仅适用于自回归 decoder 运行语义，需核对实现")
        if is_moe and not has_shared: assumptions.append("config 未声明 Shared Expert；MoE 图仅展示 Routed Experts 与 Combine，不虚构共享专家分支")
        if not has_gated_ffn and not is_moe: assumptions.append("未从仓库源码确认 Gate/Up/Down 三分支；FFN 子图保持为抽象模块，不臆造 SwiGLU 等分解")
        if not m.source_files: assumptions.append("未读取自定义 modeling 源码；拓扑由 config.json 与架构族规则推导，不等同于源码级确认")
        unresolved = ["核实 Attention 是否包含额外 Gate、QK Norm、Sliding Window、RoPE 变体或特殊融合算子",
                      "核实 FFN 激活函数、Bias、MoE 权重归一化/缩放、Shared Expert 与 Scatter-Add 语义",
                      "核实模型是否有跨层共享参数、Hybrid Attention、额外 embedding/head 或多模态分支"]
        confidence = "medium" if m.source_files and signals.get("attention_terms") and signals.get("ffn_terms") else "low"
        return Topology(m, f"{m.repo_id}：{layers} 层 {key} decoder-only Transformer；隐藏维度 {hidden}。", graphs, confidence, assumptions, unresolved)
