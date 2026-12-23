from __future__ import annotations
import re
from ..models import ModelSpec, Topology, Graph, Node, Edge
from .adapters.registry import identify_family, identify_adapter

class UnsupportedArchitecture(RuntimeError): pass


def _layer_range_label(start: int, count: int) -> str:
    if count == 1:
        return f"Layer {start}"
    return f"Layers {start}–{start + count - 1}"


class RuleTopologyBuilder:
    """Conservative adapter for supported Transformer families.

    This adapter only creates a topology when config/source evidence identifies the
    architecture family. It intentionally does not guess model-specific special ops.
    """
    def run(self, m: ModelSpec, signals: dict, shape_facts: dict | None = None) -> Topology:
        mt = (m.model_type or "").lower()
        adapter, family = identify_adapter(m.config, mt, m.architectures)
        if adapter == "vit":
            from .vit import build_vit
            return build_vit(m, shape_facts)
        if adapter == "stable_diffusion_3":
            from .sd3 import build_sd3
            return build_sd3(m, shape_facts)
        if adapter == "whisper":
            from .whisper import build_whisper
            return build_whisper(m)
        key = adapter
        if not key:
            raise UnsupportedArchitecture(f"暂不支持自动规则适配 model_type={mt!r}, architectures={m.architectures!r}；请启用 LLM 适配器或新增架构插件")
        c = m.config
        wi = m.weight_index or {}
        evidence_by_locator = {e.locator: e.id for e in m.evidence if e.id}
        ev_arch = [evidence_by_locator.get('$.architectures', 'E001'), evidence_by_locator.get('$.model_type', 'E002')]
        ev_hidden = [evidence_by_locator.get('$.hidden_size', '')]
        ev_layers = [evidence_by_locator.get('$.num_hidden_layers', '')]
        ev_attn = [
            evidence_by_locator.get('$.num_attention_heads', ''),
            evidence_by_locator.get('$.num_key_value_heads', ''),
            evidence_by_locator.get('$.head_dim', ''),
            evidence_by_locator.get('$.rope_theta', ''),
            evidence_by_locator.get('$.weight_map::self_attn', ''),
        ]
        ev_gated_attn = [evidence_by_locator.get('$.use_gated_attention', '')]
        ev_ffn = [
            evidence_by_locator.get('$.intermediate_size', ''),
            evidence_by_locator.get('$.hidden_act', ''),
            evidence_by_locator.get('$.weight_map::dense_mlp', ''),
        ]
        ev_moe = [
            evidence_by_locator.get('$.num_local_experts', ''),
            evidence_by_locator.get('$.n_routed_experts', ''),
            evidence_by_locator.get('$.num_experts', ''),
            evidence_by_locator.get('$.num_experts_per_tok', ''),
            evidence_by_locator.get('$.num_experts_per_token', ''),
            evidence_by_locator.get('$.n_shared_experts', ''),
            evidence_by_locator.get('$.moe_intermediate_size', ''),
            evidence_by_locator.get('$.shared_expert_intermediate_size', ''),
            evidence_by_locator.get('$.routed_scaling_factor', ''),
            evidence_by_locator.get('$.weight_map::moe', ''),
        ]
        ev_dense_replace = [
            evidence_by_locator.get('$.first_k_dense_replace', ''),
            evidence_by_locator.get('$.weight_map::dense_mlp', ''),
            evidence_by_locator.get('$.weight_map::moe', ''),
        ]
        ev_vocab = [
            evidence_by_locator.get('$.vocab_size', ''),
            evidence_by_locator.get('$.tie_word_embeddings', ''),
            evidence_by_locator.get('$.weight_map::summary', ''),
        ]
        ev_norm = [evidence_by_locator.get('$.rms_norm_eps', '')]
        clean = lambda xs: list(dict.fromkeys(x for x in xs if x))

        hidden = c.get("hidden_size", "H")
        layers = c.get("num_hidden_layers", "L")
        shape_facts = shape_facts or {}
        qh = shape_facts.get("query_heads", c.get("num_attention_heads", "n_q"))
        kvh = shape_facts.get("kv_heads", c.get("num_key_value_heads", qh))
        hd = shape_facts.get("head_dim", c.get("head_dim", (hidden // qh if isinstance(hidden, int) and isinstance(qh, int) and qh else "d")))
        attn_dim = qh * hd if isinstance(qh, int) and isinstance(hd, int) else f"{qh}×{hd}"
        inter = c.get("intermediate_size", "I")
        moe_inter = c.get("moe_intermediate_size", inter)
        shared_inter = c.get("shared_expert_intermediate_size", moe_inter)
        vocab = c.get("vocab_size", "V")
        experts = c.get("num_local_experts", c.get("n_routed_experts", c.get("num_experts", 0)))
        topk = c.get("num_experts_per_tok", c.get("num_experts_per_token", 0))
        shared_count = c.get("n_shared_experts", 0)
        has_shared = bool(shared_count or c.get("shared_expert_intermediate_size"))
        routed_scale = c.get("routed_scaling_factor")
        first_k_dense = c.get("first_k_dense_replace", 0)
        use_gated_attn = bool(c.get("use_gated_attention"))
        rope_theta = c.get("rope_theta")
        hidden_act = c.get("hidden_act")
        tie_emb = c.get("tie_word_embeddings")
        norm_name = "RMSNorm" if "rms_norm_eps" in c else "RMSNorm / LayerNorm"
        act_name = {"silu": "SiLU", "gelu": "GELU", "gelu_pytorch_tanh": "GELU"}.get(str(hidden_act or "").lower(), str(hidden_act or "Act"))

        has_source_gated_ffn = {"gate_proj", "up_proj"}.issubset(set(signals.get("ffn_terms", [])))
        has_index_dense_gated_ffn = {"gate_proj", "up_proj"}.issubset(set(wi.get("dense_mlp_projections", [])))
        has_gated_ffn = has_source_gated_ffn or has_index_dense_gated_ffn
        is_moe = family == "moe" or bool(experts)
        has_dense_moe_split = (
            is_moe
            and isinstance(first_k_dense, int)
            and isinstance(layers, int)
            and 0 < first_k_dense < layers
        )

        qshape = f"[{qh}, S_q, {hd}]"
        kvshape = f"[{kvh}, S_k, {hd}]"
        base_attn_label = "GQA Attention" if kvh != qh else "MHA Attention"
        attn_label = f"Gated {base_attn_label}" if use_gated_attn else base_attn_label
        tie_note = "；不共享 lm_head 权重 (tie_word_embeddings=False)" if tie_emb is False else (
            "；与 lm_head 共享权重 (tie_word_embeddings=True)" if tie_emb is True else ""
        )

        graphs: list[Graph] = []

        # L1: Root model topology
        if has_dense_moe_split:
            moe_count = layers - first_k_dense
            dense_range = _layer_range_label(0, first_k_dense)
            moe_range = _layer_range_label(first_k_dense, moe_count)
            root_nodes = [
                Node("input", "Input Token IDs", "[S]", "token_ids ∈ ℕ^S", "input", evidence=clean(ev_arch)),
                Node("embed", "Token Embedding", f"[S, {hidden}]", f"X₀ = Embedding(token_ids); vocab={vocab}{tie_note}", "module", "block_dense", clean(ev_hidden + ev_vocab)),
                Node("stack_dense", f"{dense_range} · Dense × {first_k_dense}", f"[{first_k_dense} × Dense, I={inter}]", f"首 {first_k_dense} 层采用 Dense MLP (first_k_dense_replace={first_k_dense}, intermediate={inter})", "module", "block_dense", clean(ev_layers + ev_dense_replace + ev_ffn)),
                Node("stack_moe", f"{moe_range} · MoE × {moe_count}", f"[{moe_count} × MoE, {experts}E/{topk}A]", f"后 {moe_count} 层采用 Sparse MoE ({experts} routed, top-{topk}" + (f", +{shared_count} shared" if has_shared else "") + f", expert_inter={moe_inter})", "module", "block", clean(ev_layers + ev_dense_replace + ev_moe)),
                Node("norm", f"Final {norm_name}", f"[S, {hidden}]", f"H = {norm_name}(X_L)" + (f"; eps={c['rms_norm_eps']}" if "rms_norm_eps" in c else ""), "op", evidence=clean(ev_hidden + ev_norm)),
                Node("head", "LM Head Linear", f"[S, {vocab}]", f"logits = H · W_vocabᵀ; vocab={vocab}{tie_note}", "op", evidence=clean(ev_vocab + ev_hidden)),
            ]
            root_edges = [
                Edge("input", "embed"),
                Edge("embed", "stack_dense"),
                Edge("stack_dense", "stack_moe"),
                Edge("stack_moe", "norm"),
                Edge("norm", "head"),
            ]
        else:
            root_nodes = [
                Node("input", "Input Token IDs", "[S]", "token_ids ∈ ℕ^S", "input", evidence=clean(ev_arch)),
                Node("embed", "Token Embedding", f"[S, {hidden}]", f"X₀ = Embedding(token_ids); vocab={vocab}{tie_note}", "module", "block", clean(ev_hidden + ev_vocab)),
                Node("stack", f"Decoder Layers × {layers}", f"[{layers} × Block]", f"X_L = Block_(L-1)(…Block_0(X₀)); L={layers}", "module", "block", clean(ev_layers)),
                Node("norm", f"Final {norm_name}", f"[S, {hidden}]", f"H = {norm_name}(X_L)" + (f"; eps={c['rms_norm_eps']}" if "rms_norm_eps" in c else ""), "op", evidence=clean(ev_hidden + ev_norm)),
                Node("head", "LM Head Linear", f"[S, {vocab}]", f"logits = H · W_vocabᵀ; vocab={vocab}{tie_note}", "op", evidence=clean(ev_vocab + ev_hidden)),
            ]
            root_edges = [Edge("input", "embed"), Edge("embed", "stack"), Edge("stack", "norm"), Edge("norm", "head")]
        graphs.append(Graph("root", "L1 · 全模型宏观拓扑", f"{m.repo_id} · 端到端模型拓扑", "从输入 Token 到词表 logits 的模型主干。层数与维度来自 config；模块细节由下钻图展开。", root_nodes, root_edges))

        # L2 (optional): Dense Decoder Block when first_k_dense_replace splits Dense and MoE layers
        if has_dense_moe_split:
            dense_range = _layer_range_label(0, first_k_dense)
            dense_block_nodes = [
                Node("x", "Block Input", f"[S, {hidden}]", "X_l", "input"),
                Node("n1", f"Pre-Attention {norm_name}", f"[S, {hidden}]", f"Z₁ = {norm_name}(X_l)", evidence=clean(ev_norm)),
                Node("attn", attn_label, f"Q={qshape}; K/V={kvshape}", f"{attn_label}(Q,K,V); heads={qh}/{kvh}; head_dim={hd}; attn_dim={attn_dim}", "module", "attention", clean(ev_attn + ev_gated_attn + ev_hidden)),
                Node("res1", "Residual Add #1", f"[S, {hidden}]", "H_l = X_l + Attn(Z₁)"),
                Node("n2", f"Pre-FFN {norm_name}", f"[S, {hidden}]", f"Z₂ = {norm_name}(H_l)", evidence=clean(ev_norm)),
                Node("dense_ffn", "Dense FFN / MLP", f"intermediate={inter}", f"Y = Down({act_name}(Gate(Z₂)) ⊙ Up(Z₂)); I={inter}", "module", "dense_ffn", clean(ev_ffn + ev_hidden + ev_dense_replace)),
                Node("res2", "Residual Add #2", f"[S, {hidden}]", "X_(l+1) = H_l + Y"),
            ]
            dense_block_edges = [
                Edge("x", "n1"), Edge("n1", "attn"), Edge("attn", "res1"),
                Edge("res1", "n2"), Edge("n2", "dense_ffn"), Edge("dense_ffn", "res2"),
                Edge("x", "res1", "residual", "Residual #1"), Edge("res1", "res2", "residual", "Residual #2"),
            ]
            graphs.append(Graph("block_dense", f"L2 · Dense Decoder Block ({dense_range})", f"{dense_range} Dense Block 有向拓扑", f"首 {first_k_dense} 层使用 Dense MLP（intermediate={inter}），其余组件与主干一致。", dense_block_nodes, dense_block_edges, "root"))

        # L2: Main Decoder Block (MoE layers k..L-1 if split, otherwise all layers)
        block_nodes = [
            Node("x", "Block Input", f"[S, {hidden}]", "X_l", "input"),
            Node("n1", f"Pre-Attention {norm_name}", f"[S, {hidden}]", f"Z₁ = {norm_name}(X_l)", evidence=clean(ev_norm)),
            Node("attn", attn_label, f"Q={qshape}; K/V={kvshape}", f"{attn_label}(Q,K,V); heads={qh}/{kvh}; head_dim={hd}; attn_dim={attn_dim}", "module", "attention", clean(ev_attn + ev_gated_attn + ev_hidden)),
            Node("res1", "Residual Add #1", f"[S, {hidden}]", "H_l = X_l + Attn(Z₁)"),
            Node("n2", f"Pre-FFN {norm_name}", f"[S, {hidden}]", f"Z₂ = {norm_name}(H_l)", evidence=clean(ev_norm)),
        ]
        if is_moe:
            moe_shape = f"experts={experts}; top-k={topk}; I_exp={moe_inter}" + (f"; +{shared_count} shared" if has_shared else "")
            moe_formula = "Y = Combine(RoutedExperts(Route(Z₂))" + (" + SharedExpert(Z₂)" if has_shared else "") + ")" + (f"; scale={routed_scale}" if routed_scale is not None else "")
            block_nodes += [Node("ffn", "MoE FFN", moe_shape, moe_formula, "module", "ffn", clean(ev_moe + ev_hidden))]
        else:
            block_nodes += [Node("ffn", "Dense FFN / MLP", f"intermediate={inter}", f"Y = Down({act_name}(Gate(Z₂)) ⊙ Up(Z₂))", "module", "ffn", clean(ev_ffn + ev_hidden))]
        block_nodes += [Node("res2", "Residual Add #2", f"[S, {hidden}]", "X_(l+1) = H_l + Y")]
        block_edges = [Edge("x", "n1"), Edge("n1", "attn"), Edge("attn", "res1"), Edge("res1", "n2"), Edge("n2", "ffn"), Edge("ffn", "res2"), Edge("x", "res1", "residual", "Residual #1"), Edge("res1", "res2", "residual", "Residual #2")]
        if has_dense_moe_split:
            moe_range = _layer_range_label(first_k_dense, layers - first_k_dense)
            block_level = f"L2 · MoE Decoder Block ({moe_range})"
            block_title = f"{moe_range} MoE Block 有向拓扑"
        else:
            block_level = "L2 · Decoder Block 内部拓扑"
            block_title = "单个 Decoder Layer 的有向拓扑"
        graphs.append(Graph("block", block_level, block_title, "展示 Pre-Norm、Attention、FFN 与两处残差；具体实现以源码为准。", block_nodes, block_edges, "root"))

        # L3: Attention
        rope_op = f"RoPE (θ={rope_theta})" if rope_theta else "RoPE / Position Encoding"
        out_shape = f"{attn_dim} → {hidden}" if attn_dim != hidden else f"[S_q, {hidden}]"
        if use_gated_attn:
            attn_nodes = [
                Node("norm_in", "Normalized Input", f"[S_q, {hidden}]", f"Z = {norm_name}(X_l)", "input", evidence=clean(ev_hidden)),
                Node("q", "Q + Gate Projection", f"Q={qshape}; Gate=[S_q,{attn_dim}]", f"Q, Gate = Split(Linear_Q(Z)); use_gated_attention=True (attn_dim={attn_dim})", evidence=clean(ev_attn + ev_gated_attn)),
                Node("k", "K Projection", kvshape, "K = Linear_K(Z) → reshape / transpose", evidence=clean(ev_attn)),
                Node("v", "V Projection", kvshape, "V = Linear_V(Z) → reshape / transpose", evidence=clean(ev_attn)),
                Node("rope", rope_op, "Q/K position-aware", f"Q′, K′ = RoPE(Q, K)" + (f"; theta={rope_theta}" if rope_theta else ""), evidence=clean(ev_attn)),
                Node("attn_gate", "Sigmoid · Gate", f"[S_q, {attn_dim}]", "G = sigmoid(Gate); Gate 分支不经过 RoPE", evidence=clean(ev_gated_attn)),
                Node("cache_k", "KV Cache · K", kvshape, "K_cache ← append(K′); read visible K", "cache", evidence=clean(ev_attn)),
                Node("cache_v", "KV Cache · V", kvshape, "V_cache ← append(V); read visible V", "cache", evidence=clean(ev_attn)),
                Node("score", "QKᵀ + Scale + Mask", f"[{qh}, S_q, S_k]", f"Scores = Q′ · K_cacheᵀ / √{hd} + causal_mask", evidence=clean(ev_attn)),
                Node("softmax", "Softmax", f"[{qh}, S_q, S_k]", "P = softmax(Scores)"),
                Node("pv", "P × V", qshape, "A = P · V_cache → concat heads", evidence=clean(ev_attn)),
                Node("gate_mul", "Gated Attn Multiply", f"[S_q, {attn_dim}]", "A_gated = Concat(A) ⊙ sigmoid(Gate)", evidence=clean(ev_gated_attn)),
                Node("out", "Output Projection", out_shape, f"Y_attn = Linear_O(A_gated); {attn_dim} → {hidden}", evidence=clean(ev_attn + ev_hidden)),
            ]
            attn_edges = [
                Edge("norm_in", "q"), Edge("norm_in", "k"), Edge("norm_in", "v"),
                Edge("q", "rope"), Edge("k", "rope"), Edge("q", "attn_gate", "routing", "Gate"),
                Edge("rope", "cache_k", "kv_cache"), Edge("v", "cache_v", "kv_cache"),
                Edge("rope", "score"), Edge("cache_k", "score", "kv_cache"),
                Edge("score", "softmax"), Edge("softmax", "pv"), Edge("cache_v", "pv", "kv_cache"),
                Edge("pv", "gate_mul"), Edge("attn_gate", "gate_mul", "routing", "σ(Gate)"),
                Edge("gate_mul", "out"),
            ]
            attn_title = f"{attn_label}：Q/K/V/Gate 投影、KV Cache 与门控输出"
            attn_desc = "config 声明 use_gated_attention=true，显式展示 Gate 门控与主干输出逐元素相乘；KV Cache 以红色标记。Prefill: S_q=S；Decode: S_q=1，S_k=S_ctx+1。"
        else:
            attn_nodes = [
                Node("norm_in", "Normalized Input", f"[S_q, {hidden}]", "Z = Norm(X_l)", "input"),
                Node("q", "Q Projection", qshape, "Q = Linear_Q(Z) → reshape / transpose", evidence=clean(ev_attn)),
                Node("k", "K Projection", kvshape, "K = Linear_K(Z) → reshape / transpose", evidence=clean(ev_attn)),
                Node("v", "V Projection", kvshape, "V = Linear_V(Z) → reshape / transpose", evidence=clean(ev_attn)),
                Node("rope", rope_op, "Q/K position-aware", "Q′, K′ = RoPE(Q,K)" + (f"; theta={rope_theta}" if rope_theta else ""), evidence=clean(ev_attn)),
                Node("cache_k", "KV Cache · K", kvshape, "K_cache ← append(K′); read visible K", "cache", evidence=clean(ev_attn)),
                Node("cache_v", "KV Cache · V", kvshape, "V_cache ← append(V); read visible V", "cache", evidence=clean(ev_attn)),
                Node("score", "QKᵀ + Scale + Mask", f"[{qh}, S_q, S_k]", f"Scores = Q′ · K_cacheᵀ / √{hd} + mask", evidence=clean(ev_attn)),
                Node("softmax", "Softmax", "Attention probabilities", "P = softmax(Scores)"),
                Node("pv", "P × V", qshape, "A = P · V_cache", evidence=clean(ev_attn)),
                Node("out", "Output Projection", out_shape, f"Y_attn = Linear_O(Concat(A))", evidence=clean(ev_attn + ev_hidden)),
            ]
            attn_edges = [Edge("norm_in", "q"), Edge("norm_in", "k"), Edge("norm_in", "v"), Edge("q", "rope"), Edge("k", "rope"), Edge("rope", "cache_k", "kv_cache"), Edge("v", "cache_v", "kv_cache"), Edge("rope", "score"), Edge("cache_k", "score", "kv_cache"), Edge("score", "softmax"), Edge("softmax", "pv"), Edge("cache_v", "pv", "kv_cache"), Edge("pv", "out")]
            attn_title = "Attention：Q/K/V 投影、KV Cache 与上下文聚合"
            attn_desc = "KV Cache 以红色标记。Prefill: S_q=S；Decode: S_q=1，S_k=S_ctx+1。具体是否 RoPE、Bias、Gate 等需由源码证实。"
        graphs.append(Graph("attention", "L3 · Attention 算子拓扑", attn_title, attn_desc, attn_nodes, attn_edges, "block"))

        # L3 (optional): Dense FFN for first_k_dense_replace layers
        if has_dense_moe_split:
            dense_range = _layer_range_label(0, first_k_dense)
            dense_nodes = [Node("ffn_in", "Dense FFN Input", f"[S, {hidden}]", "Z₂", "input", evidence=clean(ev_hidden))]
            if has_gated_ffn:
                dense_nodes += [
                    Node("gate", "Gate Projection", f"[S, {inter}]", f"G = W_g Z₂; I={inter}", evidence=clean(ev_ffn)),
                    Node("up", "Up Projection", f"[S, {inter}]", f"U = W_u Z₂; I={inter}", evidence=clean(ev_ffn)),
                    Node("act", f"{act_name} + Elementwise Multiply", f"[S, {inter}]", f"A = {act_name}(G) ⊙ U", evidence=clean(ev_ffn)),
                    Node("down", "Down Projection", f"[S, {hidden}]", f"Y = W_d A; {inter} → {hidden}", evidence=clean(ev_ffn + ev_hidden)),
                ]
                dense_edges = [Edge("ffn_in", "gate"), Edge("ffn_in", "up"), Edge("gate", "act"), Edge("up", "act"), Edge("act", "down")]
            else:
                dense_nodes += [Node("ffn_op", "Dense Feed Forward Network", f"intermediate={inter}", f"Y = DenseFFN(Z₂); I={inter}", evidence=clean(ev_ffn))]
                dense_edges = [Edge("ffn_in", "ffn_op")]
            graphs.append(Graph("dense_ffn", f"L3 · Dense FFN 算子拓扑 ({dense_range})", f"{dense_range} Dense FFN（intermediate={inter}）", "展示首层 Dense MLP 分支；门控投影由源码或权重索引佐证，不与 MoE Routed Expert 混淆。", dense_nodes, dense_edges, "block_dense"))

        # L3: FFN / MoE FFN
        ffn_nodes = [Node("ffn_in", "FFN Input", f"[S, {hidden}]", "Z₂", "input", evidence=clean(ev_hidden))]
        ffn_edges: list[Edge] = []
        if is_moe:
            router_formula = "scores = Router(Z₂)"
            if wi.get("has_router_bias"):
                router_formula += " + e_score_correction_bias (weight index corroborated)"
            ffn_nodes += [
                Node("router", "Router Linear", f"[S, {experts}]", router_formula, evidence=clean(ev_moe)),
                Node("topk", "Top-K Dispatch", f"[S, {topk}]", f"expert_ids, weights = TopK(scores, k={topk})", evidence=clean(ev_moe)),
            ]
            ffn_edges = [Edge("ffn_in", "router"), Edge("router", "topk", "routing")]
            prev_route = "topk"
            if routed_scale is not None:
                ffn_nodes += [Node("route_scale", f"Route Scale × {routed_scale}", f"[S, {topk}]", f"w = w_norm × {routed_scale} (routed_scaling_factor={routed_scale})", evidence=clean(ev_moe))]
                ffn_edges += [Edge("topk", "route_scale", "routing")]
                prev_route = "route_scale"
            routed_projs = wi.get("routed_mlp_projections", [])
            routed_proj_note = ""
            if {"gate_proj", "up_proj", "down_proj"}.issubset(set(routed_projs)):
                routed_proj_note = "；权重索引证实独立 gate_proj / up_proj / down_proj"
            ffn_nodes += [
                Node("experts", "Routed Experts", f"{experts} experts; top-{topk}; I={moe_inter}", f"Y_routed = Combine(Expert_i(tokens), w); expert_inter={moe_inter}{routed_proj_note}", evidence=clean(ev_moe)),
            ]
            ffn_edges += [Edge(prev_route, "experts", "routing")]
            if has_shared:
                shared_projs = wi.get("shared_mlp_projections", [])
                shared_proj_note = "；独立 gate/up/down" if {"gate_proj", "up_proj", "down_proj"}.issubset(set(shared_projs)) else ""
                ffn_nodes += [
                    Node("shared", "Shared Expert", f"shared={shared_count or 'configured'}; I={shared_inter}", f"Y_shared = SharedFFN(Z₂); inter={shared_inter}{shared_proj_note}", evidence=clean(ev_moe)),
                    Node("combine", "Routed + Shared Combine", f"[S, {hidden}]", "Y = Y_routed + Y_shared", evidence=clean(ev_moe + ev_hidden)),
                ]
                ffn_edges += [Edge("ffn_in", "shared"), Edge("experts", "combine"), Edge("shared", "combine")]
            else:
                ffn_nodes += [Node("combine", "Expert Combine / Scatter-Add", f"[S, {hidden}]", "Y = Combine(Y_routed); no shared expert is declared by config", evidence=clean(ev_moe + ev_hidden))]
                ffn_edges += [Edge("experts", "combine")]
        elif has_gated_ffn:
            ffn_nodes += [
                Node("gate", "Gate Projection", f"[S, {inter}]", "G = W_g Z₂", evidence=clean(ev_ffn)),
                Node("up", "Up Projection", f"[S, {inter}]", "U = W_u Z₂", evidence=clean(ev_ffn)),
                Node("act", f"{act_name} + Elementwise Multiply", f"[S, {inter}]", f"A = {act_name}(G) ⊙ U", evidence=clean(ev_ffn)),
                Node("down", "Down Projection", f"[S, {hidden}]", "Y = W_d A", evidence=clean(ev_ffn + ev_hidden)),
            ]
            ffn_edges = [Edge("ffn_in", "gate"), Edge("ffn_in", "up"), Edge("gate", "act"), Edge("up", "act"), Edge("act", "down")]
        else:
            ffn_nodes += [Node("ffn_op", "Feed Forward Network", f"intermediate={inter}", "Y = FFN(Z₂); internal decomposition not confirmed by available source", evidence=clean(ev_ffn))]
            ffn_edges = [Edge("ffn_in", "ffn_op")]
        graphs.append(Graph("ffn", "L3 · FFN 算子拓扑", "MoE 路由 / Dense FFN 内部算子拓扑", "若配置包含专家参数则展示 MoE 的 Router、Top-K、Routed/Shared 分支；否则展示 Dense FFN。未从源码确认的算子细节在核验报告中标注。", ffn_nodes, ffn_edges, "block"))

        def replace_graph(gid: str, new_graph: Graph):
            for idx, g in enumerate(graphs):
                if g.id == gid:
                    graphs[idx] = new_graph
                    return
            graphs.append(new_graph)

        def find_graph(gid: str) -> Graph | None:
            return next((g for g in graphs if g.id == gid), None)

        # Dedicated architecture paths: do not force MLA / hybrid / multimodal /
        # encoder-decoder models through the plain decoder-only GQA template.
        if adapter == "deepseek_mla":
            qrank = c.get("q_lora_rank", "r_q")
            krank = c.get("kv_lora_rank", "r_kv")
            nope = c.get("qk_nope_head_dim", "d_nope")
            rope_dim = c.get("qk_rope_head_dim", "d_rope")
            vdim = c.get("v_head_dim", hd)
            mla_nodes = [
                Node("norm_in", "Normalized Input", f"[B, S_q, {hidden}]", "Z = Norm(X_l)", "input"),
                Node("q_a", "Q Down Projection", f"[B, S_q, {qrank}]", "Q_latent = W_QA · Z"),
                Node("q_b", "Q Up Projection + Split", f"[B, H_q, S_q, {nope}+{rope_dim}]", "Q_nope, Q_rope = Split(W_QB · Q_latent)"),
                Node("kv_a", "KV Down Projection + RoPE Key", f"KV_latent=[B,S_k,{krank}]; K_rope=[B,H_kv,S_k,{rope_dim}]", "KV_latent, K_rope = Split(W_KVA · Z); K_rope = RoPE(K_rope)"),
                Node("cache_latent", "KV Cache · Compressed Latent", f"[B,S_k,{krank}]", "KV_latent_cache ← append(KV_latent)", "cache"),
                Node("cache_k_rope", "KV Cache · RoPE Key", f"[B,H_kv,S_k,{rope_dim}]", "K_rope_cache ← append(K_rope)", "cache"),
                Node("kv_b", "KV Up Projection", f"K_nope=[B,H_kv,S_k,{nope}]; V=[B,H_kv,S_k,{vdim}]", "K_nope, V = Split(W_KVB · KV_latent_cache)"),
                Node("q_rope", "Apply RoPE to Q", f"[B,H_q,S_q,{rope_dim}]", "Q_rope′ = RoPE(Q_rope)"),
                Node("score", "MLA QK Score", "[B,H_q,S_q,S_k]", "Score = (Q_nope·K_nopeᵀ + Q_rope′·K_ropeᵀ) / √d"),
                Node("softmax", "Softmax + Mask", "[B,H_q,S_q,S_k]", "P = softmax(Score + mask)"),
                Node("pv", "Weighted Value", f"[B,H_q,S_q,{vdim}]", "A = P · V"),
                Node("out", "Output Projection", f"[B,S_q,{hidden}]", "Y = W_O · Concat(A)"),
            ]
            mla_edges = [Edge("norm_in", "q_a"), Edge("q_a", "q_b"), Edge("norm_in", "kv_a"), Edge("kv_a", "cache_latent", "kv_cache"), Edge("kv_a", "cache_k_rope", "kv_cache"), Edge("cache_latent", "kv_b", "kv_cache"), Edge("q_b", "q_rope"), Edge("q_b", "score"), Edge("cache_k_rope", "score", "kv_cache"), Edge("kv_b", "score", "activation", "K_nope"), Edge("q_rope", "score"), Edge("score", "softmax"), Edge("softmax", "pv"), Edge("kv_b", "pv", "activation", "V"), Edge("pv", "out")]
            replace_graph("attention", Graph("attention", "L3 · DeepSeek MLA 算子拓扑", "DeepSeek Multi-head Latent Attention (MLA)", "显式展示 Q 低秩压缩/恢复、KV 潜变量缓存、解耦 RoPE 与 NoPE 两路打分。KV Cache 的具体存储张量以源码实现为准。", mla_nodes, mla_edges, "block"))
            for gid in ("block", "block_dense"):
                bg = find_graph(gid)
                if bg:
                    bg.nodes = [Node(n.id, "MLA · " + n.op if n.id == "attn" else n.op, n.shape, n.formula, n.kind, n.drill, n.evidence) for n in bg.nodes]

        elif adapter == "hybrid_attention":
            layer_types = c.get("layer_types") or c.get("layers_block_type") or []
            counts = {str(t): list(map(str, layer_types)).count(str(t)) for t in dict.fromkeys(map(str, layer_types))}
            schedule = "; ".join(f"{k}: {v}" for k, v in counts.items())
            for gid in ("block", "block_dense"):
                bg = find_graph(gid)
                if bg:
                    bg.nodes = [Node(n.id, "Hybrid Attention · " + n.op if n.id == "attn" else n.op, n.shape, n.formula, n.kind, n.drill, n.evidence) for n in bg.nodes]
            hybrid_nodes = [
                Node("norm_in", "Normalized Input", f"[B,S_q,{hidden}]", "Z = Norm(X_l)", "input"),
                Node("layer_select", "Per-Layer Attention Selector", f"L={layers}", f"Layer schedule: {schedule}"),
                Node("local_attn", "Local / Sliding-Window Attention", f"window={c.get('sliding_window','W')}", "A_local = Attention(Q, K[max(0,t-W):t], V[max(0,t-W):t])"),
                Node("global_attn", "Global / Full Attention", "full context", "A_global = Attention(Q, K_all, V_all)"),
                Node("merge", "Layer Output", f"[B,S_q,{hidden}]", "A_l = SelectByLayerType(A_local, A_global)"),
            ]
            replace_graph("attention", Graph("attention", "L3 · Hybrid Attention 算子拓扑", "Hybrid Attention：局部窗口与全局注意力", "分支由 config 的逐层 layer_types/layers_block_type 声明；本图描述层类型选择，不代表同一层并行执行两条分支。", hybrid_nodes, [Edge("norm_in", "layer_select"), Edge("layer_select", "local_attn", "routing", "local layer"), Edge("layer_select", "global_attn", "routing", "global layer"), Edge("local_attn", "merge"), Edge("global_attn", "merge")], "block"))

        elif adapter == "dual_encoder":
            vc = c.get("vision_config") if isinstance(c.get("vision_config"), dict) else {}
            tc = c.get("text_config") if isinstance(c.get("text_config"), dict) else {}
            ev_vis = clean([evidence_by_locator.get("$.vision_config", ""), evidence_by_locator.get("$.projection_dim", "")])
            ev_txt = clean([evidence_by_locator.get("$.text_config", ""), evidence_by_locator.get("$.projection_dim", "")])
            ev_sim = clean([evidence_by_locator.get("$.projection_dim", ""), evidence_by_locator.get("$.logit_scale_init_value", "")])

            img_sz = vc.get("image_size", "H_img"); patch = vc.get("patch_size", "P")
            v_h = vc.get("hidden_size", "H_v"); v_l = vc.get("num_hidden_layers", "L_v")
            v_heads = vc.get("num_attention_heads", "n_v"); v_inter = vc.get("intermediate_size", "I_v")
            v_hd = v_h // v_heads if isinstance(v_h, int) and isinstance(v_heads, int) and v_heads else "D_v"
            v_act = {"quick_gelu": "QuickGELU", "gelu": "GELU", "gelu_pytorch_tanh": "GELU", "silu": "SiLU"}.get(str(vc.get("hidden_act", "")).lower(), str(vc.get("hidden_act", "Act")))
            n_patches = (img_sz // patch) ** 2 if isinstance(img_sz, int) and isinstance(patch, int) and patch else "N_p"
            v_seq = n_patches + 1 if isinstance(n_patches, int) else "N_p+1"
            v_eps = vc.get("layer_norm_eps", "1e-5")

            t_h = tc.get("hidden_size", "H_t"); t_l = tc.get("num_hidden_layers", "L_t")
            t_heads = tc.get("num_attention_heads", "n_t"); t_inter = tc.get("intermediate_size", "I_t")
            t_hd = t_h // t_heads if isinstance(t_h, int) and isinstance(t_heads, int) and t_heads else "D_t"
            t_act = {"quick_gelu": "QuickGELU", "gelu": "GELU", "gelu_pytorch_tanh": "GELU", "silu": "SiLU"}.get(str(tc.get("hidden_act", "")).lower(), str(tc.get("hidden_act", "Act")))
            t_vocab = tc.get("vocab_size", "V"); t_maxpos = tc.get("max_position_embeddings", "S_max")
            t_eps = tc.get("layer_norm_eps", "1e-5")

            proj_dim = c.get("projection_dim", vc.get("projection_dim", tc.get("projection_dim", "D_proj")))
            logit_scale = c.get("logit_scale_init_value")
            scale_txt = f"; init={logit_scale}" if logit_scale is not None else ""

            root_nodes = [
                Node("pixel_values", "Image Input", f"[B_img, 3, {img_sz}, {img_sz}]", f"pixel_values ∈ ℝ^(B_img×3×{img_sz}×{img_sz})", "input", evidence=clean(ev_arch + ev_vis)),
                Node("vision_embed", f"Patch Conv{patch} + [CLS] + Pos", f"[B_img, {v_seq}, {v_h}]", f"Conv2d(3→{v_h}, k={patch}, s={patch}) → {n_patches} patches + [CLS] + Pos[{v_seq},{v_h}] + Pre-LN", "op", evidence=ev_vis),
                Node("vision_encoder", f"Vision Encoder × {v_l}", f"[{v_l} × ViT Block, H={v_h}]", f"H_vis = VisionEncoder(X_vis); {v_l} layers, {v_heads} heads, d={v_hd}", "module", "vision_block", ev_vis),
                Node("vision_pool", "Post-LN + [CLS] Pool", f"[B_img, {v_h}]", f"p_img = LayerNorm(H_vis[:, 0]); eps={v_eps}", "op", evidence=ev_vis),
                Node("visual_proj", "Visual Projection", f"{v_h} → {proj_dim}", f"z_img = p_img · W_vis; projection_dim={proj_dim}", "op", evidence=ev_vis),
                Node("norm_img", "L2 Normalize · Image", f"[B_img, {proj_dim}]", "ê_img = z_img / ‖z_img‖₂", "op", evidence=ev_sim),
                Node("input_ids", "Text Token IDs", f"[B_txt, S≤{t_maxpos}]", f"input_ids ∈ ℕ^(B_txt×S); vocab={t_vocab}", "input", evidence=clean(ev_arch + ev_txt)),
                Node("text_embed", "Token + Pos Embedding", f"[B_txt, S, {t_h}]", f"X_txt = TokenEmbed({t_vocab}×{t_h}) + PosEmbed({t_maxpos}×{t_h})", "op", evidence=ev_txt),
                Node("text_encoder", f"Text Encoder × {t_l}", f"[{t_l} × Text Block, H={t_h}]", f"H_txt = TextEncoder(X_txt); {t_l} layers, {t_heads} heads, d={t_hd}", "module", "text_block", ev_txt),
                Node("text_pool", "Final LN + [EOS] Pool", f"[B_txt, {t_h}]", f"p_txt = LayerNorm(H_txt[eos_pos]); eps={t_eps}", "op", evidence=ev_txt),
                Node("text_proj", "Text Projection", f"{t_h} → {proj_dim}", f"z_txt = p_txt · W_txt; projection_dim={proj_dim}", "op", evidence=ev_txt),
                Node("norm_txt", "L2 Normalize · Text", f"[B_txt, {proj_dim}]", "ê_txt = z_txt / ‖z_txt‖₂", "op", evidence=ev_sim),
                Node("sim_head", "Cosine Similarity × Scale", "[B_img, B_txt]", f"logits = exp(logit_scale) · (ê_img · ê_txtᵀ){scale_txt}", "op", evidence=ev_sim),
            ]
            root_edges = [
                Edge("pixel_values", "vision_embed"), Edge("vision_embed", "vision_encoder"), Edge("vision_encoder", "vision_pool"),
                Edge("vision_pool", "visual_proj"), Edge("visual_proj", "norm_img"), Edge("norm_img", "sim_head"),
                Edge("input_ids", "text_embed"), Edge("text_embed", "text_encoder"), Edge("text_encoder", "text_pool"),
                Edge("text_pool", "text_proj"), Edge("text_proj", "norm_txt"), Edge("norm_txt", "sim_head"),
            ]
            g_root = Graph("root", "L1 · 双塔对比全模型拓扑", f"{m.repo_id} · 双塔视觉-文本对比架构", "Vision Encoder 与 Text Encoder 独立编码，经线性投影与 L2 归一化进入共享对比空间；无自回归 Language Decoder，无 KV Cache。", root_nodes, root_edges)

            vb_nodes = [
                Node("v_x", "Vision Block Input", f"[B, {v_seq}, {v_h}]", "X_l", "input", evidence=ev_vis),
                Node("v_ln1", "Pre-Attn LayerNorm", f"[B, {v_seq}, {v_h}]", f"Z₁ = LayerNorm(X_l); eps={v_eps}", evidence=ev_vis),
                Node("v_attn", f"Bidirectional MHA · {v_heads}H", f"[{v_heads}, {v_seq}, {v_hd}]", f"双向全序列 Multi-Head Self-Attention ({v_heads} heads, d={v_hd})；无因果 Mask", "module", "vision_attn", ev_vis),
                Node("v_res1", "Residual Add #1", f"[B, {v_seq}, {v_h}]", "H_l = X_l + Attn(Z₁)"),
                Node("v_ln2", "Pre-MLP LayerNorm", f"[B, {v_seq}, {v_h}]", f"Z₂ = LayerNorm(H_l); eps={v_eps}", evidence=ev_vis),
                Node("v_mlp", f"Vision MLP ({v_act})", f"{v_h} → {v_inter} → {v_h}", f"Y = fc2({v_act}(fc1(Z₂))); I={v_inter}", "module", "vision_mlp", ev_vis),
                Node("v_res2", "Residual Add #2", f"[B, {v_seq}, {v_h}]", "X_(l+1) = H_l + Y"),
            ]
            vb_edges = [Edge("v_x", "v_ln1"), Edge("v_ln1", "v_attn"), Edge("v_attn", "v_res1"), Edge("v_res1", "v_ln2"), Edge("v_ln2", "v_mlp"), Edge("v_mlp", "v_res2"), Edge("v_x", "v_res1", "residual", "Residual #1"), Edge("v_res1", "v_res2", "residual", "Residual #2")]
            g_vb = Graph("vision_block", f"L2 · Vision Encoder Block (×{v_l})", f"Vision ViT Block（H={v_h}, {v_heads}H, I={v_inter}）", "Pre-LayerNorm 双向自注意力 + 两层 MLP；点击模块可下钻至 L3 算子图。", vb_nodes, vb_edges, "root")

            tb_nodes = [
                Node("t_x", "Text Block Input", f"[B, S, {t_h}]", "X_l", "input", evidence=ev_txt),
                Node("t_ln1", "Pre-Attn LayerNorm", f"[B, S, {t_h}]", f"Z₁ = LayerNorm(X_l); eps={t_eps}", evidence=ev_txt),
                Node("t_attn", f"Causal MHA · {t_heads}H", f"[{t_heads}, S, {t_hd}]", f"因果自注意力 ({t_heads} heads, d={t_hd})；整句单次前向编码，无 KV Cache", "module", "text_attn", ev_txt),
                Node("t_res1", "Residual Add #1", f"[B, S, {t_h}]", "H_l = X_l + Attn(Z₁)"),
                Node("t_ln2", "Pre-MLP LayerNorm", f"[B, S, {t_h}]", f"Z₂ = LayerNorm(H_l); eps={t_eps}", evidence=ev_txt),
                Node("t_mlp", f"Text MLP ({t_act})", f"{t_h} → {t_inter} → {t_h}", f"Y = fc2({t_act}(fc1(Z₂))); I={t_inter}", "module", "text_mlp", ev_txt),
                Node("t_res2", "Residual Add #2", f"[B, S, {t_h}]", "X_(l+1) = H_l + Y"),
            ]
            tb_edges = [Edge("t_x", "t_ln1"), Edge("t_ln1", "t_attn"), Edge("t_attn", "t_res1"), Edge("t_res1", "t_ln2"), Edge("t_ln2", "t_mlp"), Edge("t_mlp", "t_res2"), Edge("t_x", "t_res1", "residual", "Residual #1"), Edge("t_res1", "t_res2", "residual", "Residual #2")]
            g_tb = Graph("text_block", f"L2 · Text Encoder Block (×{t_l})", f"Text Transformer Block（H={t_h}, {t_heads}H, I={t_inter}）", "Pre-LayerNorm 因果自注意力 + 两层 MLP；无自回归解码循环。", tb_nodes, tb_edges, "root")

            va_nodes = [
                Node("va_in", "Normalized Vision Tokens", f"[B, {v_seq}, {v_h}]", "Z₁ = LayerNorm(X_l)", "input", evidence=ev_vis),
                Node("va_q", "Q Projection", f"[{v_heads}, {v_seq}, {v_hd}]", "Q = Linear_Q(Z₁) + b_q → reshape/transpose", evidence=ev_vis),
                Node("va_k", "K Projection", f"[{v_heads}, {v_seq}, {v_hd}]", "K = Linear_K(Z₁) + b_k → reshape/transpose", evidence=ev_vis),
                Node("va_v", "V Projection", f"[{v_heads}, {v_seq}, {v_hd}]", "V = Linear_V(Z₁) + b_v → reshape/transpose", evidence=ev_vis),
                Node("va_score", "QKᵀ / √d (Bidirectional)", f"[{v_heads}, {v_seq}, {v_seq}]", f"Scores = Q · Kᵀ / √{v_hd}；全图 Patch 双向可见，无因果 Mask", evidence=ev_vis),
                Node("va_softmax", "Softmax", f"[{v_heads}, {v_seq}, {v_seq}]", "P = softmax(Scores)"),
                Node("va_pv", "P × V", f"[{v_heads}, {v_seq}, {v_hd}]", "A = P · V → concat heads", evidence=ev_vis),
                Node("va_out", "out_proj Linear", f"[B, {v_seq}, {v_h}]", "Y_attn = Linear_O(Concat(A)) + b_o", evidence=ev_vis),
            ]
            va_edges = [Edge("va_in", "va_q"), Edge("va_in", "va_k"), Edge("va_in", "va_v"), Edge("va_q", "va_score"), Edge("va_k", "va_score"), Edge("va_score", "va_softmax"), Edge("va_softmax", "va_pv"), Edge("va_v", "va_pv"), Edge("va_pv", "va_out")]
            g_va = Graph("vision_attn", "L3 · Vision MHA 算子拓扑", f"Vision Bidirectional MHA（{v_heads}H, d={v_hd}）", "256 个 Patch + 1 个 [CLS] 执行双向多头自注意力，不涉及 KV Cache。", va_nodes, va_edges, "vision_block")

            vm_nodes = [
                Node("vm_in", "Vision MLP Input", f"[B, {v_seq}, {v_h}]", "Z₂ = LayerNorm(H_l)", "input", evidence=ev_vis),
                Node("vm_fc1", "fc1 Linear", f"{v_h} → {v_inter}", f"U = Z₂ W₁ + b₁; I={v_inter}", evidence=ev_vis),
                Node("vm_act", v_act, f"[B, {v_seq}, {v_inter}]", f"A = {v_act}(U)" + (" = U · σ(1.702 U)" if v_act == "QuickGELU" else ""), evidence=ev_vis),
                Node("vm_fc2", "fc2 Linear", f"{v_inter} → {v_h}", f"Y = A W₂ + b₂; {v_inter} → {v_h}", evidence=ev_vis),
            ]
            g_vm = Graph("vision_mlp", "L3 · Vision MLP 算子拓扑", f"Vision MLP（{v_h} → {v_inter} → {v_h}, {v_act}）", "标准两层全连接前馈网络（非 SwiGLU 三投影）。", vm_nodes, [Edge("vm_in", "vm_fc1"), Edge("vm_fc1", "vm_act"), Edge("vm_act", "vm_fc2")], "vision_block")

            ta_nodes = [
                Node("ta_in", "Normalized Text Tokens", f"[B, S, {t_h}]", "Z₁ = LayerNorm(X_l)", "input", evidence=ev_txt),
                Node("ta_q", "Q Projection", f"[{t_heads}, S, {t_hd}]", "Q = Linear_Q(Z₁) + b_q → reshape/transpose", evidence=ev_txt),
                Node("ta_k", "K Projection", f"[{t_heads}, S, {t_hd}]", "K = Linear_K(Z₁) + b_k → reshape/transpose", evidence=ev_txt),
                Node("ta_v", "V Projection", f"[{t_heads}, S, {t_hd}]", "V = Linear_V(Z₁) + b_v → reshape/transpose", evidence=ev_txt),
                Node("ta_score", "QKᵀ / √d + Causal Mask", f"[{t_heads}, S, S]", f"Scores = Q · Kᵀ / √{t_hd} + causal_mask；文本编码单次前向，无 KV Cache", evidence=ev_txt),
                Node("ta_softmax", "Softmax", f"[{t_heads}, S, S]", "P = softmax(Scores)"),
                Node("ta_pv", "P × V", f"[{t_heads}, S, {t_hd}]", "A = P · V → concat heads", evidence=ev_txt),
                Node("ta_out", "out_proj Linear", f"[B, S, {t_h}]", "Y_attn = Linear_O(Concat(A)) + b_o", evidence=ev_txt),
            ]
            ta_edges = [Edge("ta_in", "ta_q"), Edge("ta_in", "ta_k"), Edge("ta_in", "ta_v"), Edge("ta_q", "ta_score"), Edge("ta_k", "ta_score"), Edge("ta_score", "ta_softmax"), Edge("ta_softmax", "ta_pv"), Edge("ta_v", "ta_pv"), Edge("ta_pv", "ta_out")]
            g_ta = Graph("text_attn", "L3 · Text MHA 算子拓扑", f"Text Causal MHA（{t_heads}H, d={t_hd}）", "文本编码器使用因果下三角 Mask 保护 [EOS] 聚合特征，不执行自回归逐 Token Decode。", ta_nodes, ta_edges, "text_block")

            tm_nodes = [
                Node("tm_in", "Text MLP Input", f"[B, S, {t_h}]", "Z₂ = LayerNorm(H_l)", "input", evidence=ev_txt),
                Node("tm_fc1", "fc1 Linear", f"{t_h} → {t_inter}", f"U = Z₂ W₁ + b₁; I={t_inter}", evidence=ev_txt),
                Node("tm_act", t_act, f"[B, S, {t_inter}]", f"A = {t_act}(U)" + (" = U · σ(1.702 U)" if t_act == "QuickGELU" else ""), evidence=ev_txt),
                Node("tm_fc2", "fc2 Linear", f"{t_inter} → {t_h}", f"Y = A W₂ + b₂; {t_inter} → {t_h}", evidence=ev_txt),
            ]
            g_tm = Graph("text_mlp", "L3 · Text MLP 算子拓扑", f"Text MLP（{t_h} → {t_inter} → {t_h}, {t_act}）", "标准两层全连接前馈网络（非 SwiGLU）。", tm_nodes, [Edge("tm_in", "tm_fc1"), Edge("tm_fc1", "tm_act"), Edge("tm_act", "tm_fc2")], "text_block")

            graphs = [g_root, g_vb, g_tb, g_va, g_vm, g_ta, g_tm]

        elif adapter == "multimodal":
            mm_nodes = [Node("input", "Multimodal Inputs", "text / image / audio / video", "Inputs = modality-specific tensors", "input", evidence=clean(ev_arch))]
            mm_edges = []
            modalities = []
            for key_name, label in (("vision_config", "Vision Encoder"), ("visual_config", "Visual Encoder"), ("audio_config", "Audio Encoder")):
                if key_name in c:
                    modalities.append((key_name, label, c[key_name]))
            mm_identity = mt + " " + " ".join(m.architectures).lower()
            if any(x in mm_identity for x in ("llava", "qwen2_vl", "qwen2_5_vl", "idefics", "paligemma", "minicpmv", "mllama", "florence", "internvl", "pixtral", "smolvlm", "phi4mm", "visionencoderdecoder")):
                if not any(x[0] in ("vision_config", "visual_config") for x in modalities):
                    modalities.append(("vision_config", "Vision Encoder", {}))
            if "audio_config" in c or any(x in mm_identity for x in ("whisper", "audio", "phi4mm")):
                if not any(x[0] == "audio_config" for x in modalities):
                    modalities.append(("audio_config", "Audio Encoder", {}))
            if "whisper" in mm_identity:
                mm_nodes = [
                    Node("audio_input", "Audio Features", "[B,F,T_audio]", "input_features", "input"),
                    Node("audio_encoder", "Audio Encoder", "[B,T_audio,H_a]", "Memory = AudioEncoder(input_features)", "module"),
                    Node("decoder_input", "Decoder Token IDs", "[B,S_tgt]", "decoder_input_ids", "input"),
                    Node("decoder", "Text Decoder", "[B,S_tgt,H]", "Y = Decoder(decoder_input_ids, audio_memory)", "module", "decoder_module"),
                    Node("norm", "Final Norm", f"[B,S_tgt,{hidden}]", "H = Norm(Y)"),
                    Node("head", "LM Head", f"[B,S_tgt,{vocab}]", "logits = H · Wᵀ"),
                ]
                mm_edges = [Edge("audio_input", "audio_encoder"), Edge("audio_encoder", "decoder", "activation", "audio encoder memory / cross-attention K,V"), Edge("decoder_input", "decoder"), Edge("decoder", "norm"), Edge("norm", "head")]
            else:
                mm_nodes.append(Node("text_embedding", "Text Embedding", "[B,S_text,H]", "T = Embed(input_ids)", "module"))
                mm_edges.append(Edge("input", "text_embedding"))
                if "video_config" in c:
                    modalities.append(("video_config", "Video Encoder", c["video_config"]))
                for cfg_key, label, mcfg in modalities:
                    nid = "vision_encoder" if "vision" in cfg_key or "visual" in cfg_key else ("video_encoder" if "video" in cfg_key else "audio_encoder")
                    mm_nodes.append(Node(nid, label, str(mcfg.get("hidden_size", "modality feature")), f"F_{nid} = Encoder({cfg_key})", "module"))
                    mm_edges.append(Edge("input", nid))
                mm_nodes += [
                    Node("fusion", "Cross-Modal Fusion / Resampler", "joint token sequence", "Z = Fuse(text_features, modality_features)", "module"),
                    Node("decoder", "Language Decoder", "[B,S,H]", "Y = Decoder(Z)", "module", "decoder_module"),
                    Node("norm", "Final Norm", f"[B,S,{hidden}]", "H = Norm(Y)"),
                    Node("head", "Output Head", f"[B,S,{vocab}]", "logits = H · Wᵀ"),
                ]
                mm_edges += [Edge("text_embedding", "fusion"), Edge("fusion", "decoder"), Edge("decoder", "norm"), Edge("norm", "head")]
                for n in mm_nodes:
                    if n.id.endswith("encoder"):
                        mm_edges.append(Edge(n.id, "fusion"))
            root_g = Graph("root", "L1 · 多模态全模型拓扑", f"{m.repo_id} · 多模态架构拓扑", "模态分支依据配置/架构声明生成；未识别到的模态输入不自动补齐。Whisper 类音频 Seq2Seq 单独显示 Audio Encoder 到 Text Decoder 的路径。", mm_nodes, mm_edges)
            decoder_graph = Graph("decoder_module", "L2 · Language Decoder 模块", "语言 Decoder 模块边界", "只展示已确认的 Decoder 模块边界；内部 Attention/FFN 细节未由当前证据证明时不套用通用 Decoder Block 模板。", [
                Node("decoder_input", "Decoder Input", "[B,S_tgt]", "decoder tokens / fused multimodal sequence", "input"),
                Node("decoder", "Language / Text Decoder", "[B,S,H]", "Y = Decoder(decoder_input, modality_memory)", "module"),
                Node("decoder_output", "Decoder Output", "[B,S,H]", "hidden_states = Decoder(...)"),
            ], [Edge("decoder_input", "decoder"), Edge("decoder", "decoder_output")], "root")
            graphs = [root_g, decoder_graph]

        elif adapter == "encoder_decoder":
            enc_nodes = [Node("src", "Source Tokens", "[B,S_src]", "source_ids", "input"), Node("embed", "Encoder Embedding", f"[B,S_src,{hidden}]", "X_src = Embed(src)"), Node("enc_stack", "Encoder Stack × L_enc", "[L_enc,B,S_src,H]", "H_enc = Encoder(X_src)", "module"), Node("enc_norm", "Encoder Output", "[B,S_src,H]", "Memory = Norm(H_enc)")]
            enc_edges = [Edge("src", "embed"), Edge("embed", "enc_stack"), Edge("enc_stack", "enc_norm")]
            graphs.append(Graph("encoder", "L2 · Encoder Stack", "Encoder 主干拓扑", "Source 序列经 Encoder 得到 Cross-Attention Memory。具体层数和算子由源码补证。", enc_nodes, enc_edges, "root"))
            cross_nodes = [
                Node("decoder_state", "Decoder Hidden State", f"[B,S_tgt,{hidden}]", "Q input = DecoderHidden", "input"),
                Node("q_proj", "Cross-Attention Q Projection", "[B,H_q,S_tgt,D]", "Q = W_Q · DecoderHidden"),
                Node("memory", "Encoder Memory", f"[B,S_src,{hidden}]", "Memory = Encoder(source)", "input"),
                Node("k_proj", "Memory K Projection", "[B,H_kv,S_src,D]", "K = W_K · Memory"),
                Node("v_proj", "Memory V Projection", "[B,H_kv,S_src,D]", "V = W_V · Memory"),
                Node("scores", "Cross-Attention Scores", "[B,H_q,S_tgt,S_src]", "Scores = Q · Kᵀ / √D"),
                Node("softmax", "Softmax + Source Mask", "[B,H_q,S_tgt,S_src]", "P = softmax(Scores + source_mask)"),
                Node("context", "Weighted Source Context", "[B,H_q,S_tgt,D]", "Context = P · V"),
                Node("out", "Cross-Attention Output", f"[B,S_tgt,{hidden}]", "Y = W_O · Concat(Context)"),
            ]
            cross_edges = [Edge("decoder_state", "q_proj"), Edge("memory", "k_proj"), Edge("memory", "v_proj"), Edge("q_proj", "scores"), Edge("k_proj", "scores"), Edge("scores", "softmax"), Edge("softmax", "context"), Edge("v_proj", "context"), Edge("context", "out")]
            graphs.append(Graph("cross_attention", "L3 · Cross-Attention 算子拓扑", "Encoder-Decoder Cross-Attention", "Q 来自 Decoder 当前状态；K/V 来自 Encoder Memory。该结构为标准逻辑模板，具体投影与层分布需源码确认。", cross_nodes, cross_edges, "block"))
            root_nodes = [Node("src", "Source Token IDs", "[B,S_src]", "source_ids", "input"), Node("encoder", "Encoder Stack", f"[L_enc,B,S_src,{hidden}]", "Memory = Encoder(source)", "module", "encoder"), Node("tgt", "Decoder Input IDs", "[B,S_tgt]", "decoder_input_ids", "input"), Node("decoder", "Decoder Stack", f"[L_dec,B,S_tgt,{hidden}]", "Y = Decoder(tgt, Memory)", "module", "block"), Node("norm", "Final Norm", f"[B,S_tgt,{hidden}]", "H = Norm(Y)"), Node("head", "LM Head", f"[B,S_tgt,{vocab}]", "logits = H · Wᵀ")]
            root_edges = [Edge("src", "encoder"), Edge("encoder", "decoder", "activation", "encoder memory / cross-attention K,V"), Edge("tgt", "decoder"), Edge("decoder", "norm"), Edge("norm", "head")]
            replace_graph("root", Graph("root", "L1 · Encoder-Decoder 全模型拓扑", f"{m.repo_id} · Encoder-Decoder", "显式区分 Source Encoder、Target Decoder 与跨注意力 Memory。", root_nodes, root_edges))
            bg = find_graph("block")
            if bg:
                bg.title = "Decoder Stack 内部拓扑"
                bg.description += " Cross-Attention Memory 由 Encoder 输出提供；需结合源码确认每层 cross-attention 的具体位置。"

        # Expose source-derived call and local tensor-dependency graphs separately
        # from the architecture-level logical DAG.
        def stable_id(value):
            return re.sub(r"[^a-zA-Z0-9_]+", "_", value).strip("_")[:72] or "symbol"

        source_graph_warnings = []

        def would_cycle(edges, source_id, target_id):
            adjacency = {}
            for edge in edges:
                adjacency.setdefault(edge.source, []).append(edge.target)
            stack = [target_id]; seen = set()
            while stack:
                cur = stack.pop()
                if cur == source_id:
                    return True
                if cur in seen:
                    continue
                seen.add(cur); stack.extend(adjacency.get(cur, []))
            return False

        chains = signals.get("forward_chains", [])
        if chains:
            chain_nodes = []; chain_edges = []; seen_symbols = set()
            for chain in chains[:3]:
                for item in chain.get("nodes", [])[:80]:
                    symbol = item.get("symbol", "unknown")
                    if symbol not in seen_symbols:
                        seen_symbols.add(symbol)
                        ev = [e.id for e in m.evidence if e.kind == "source_symbol" and symbol in e.locator]
                        chain_nodes.append(Node(stable_id(symbol), symbol, "", "Python AST function/method", "op", evidence=ev[:2]))
            for edge in signals.get("call_edges", []):
                if edge.get("source") in seen_symbols and edge.get("target") in seen_symbols:
                    src_id = stable_id(edge["source"]); dst_id = stable_id(edge["target"])
                    if would_cycle(chain_edges, src_id, dst_id):
                        source_graph_warnings.append(f"递归/循环调用边已从可视 DAG 中省略：{edge.get('source')} -> {edge.get('target')}")
                    else:
                        existing = next((x for x in chain_edges if x.source == src_id and x.target == dst_id), None)
                        if existing:
                            existing.label += f", {edge.get('line')}"
                        else:
                            chain_edges.append(Edge(src_id, dst_id, "activation", f"call · {edge.get('file')}:{edge.get('line')}"))
            if chain_nodes:
                graphs.append(Graph("source_callgraph", "L4 · 源码 Forward 调用链", "源码级 Forward 调用关系", "基于 Python AST 的仓库内静态调用关系；继承分派、动态 getattr、装饰器包装、C++/CUDA 扩展调用可能缺失。", chain_nodes, chain_edges, "root"))

        dependencies = signals.get("tensor_dependencies", [])
        if dependencies:
            dep_nodes = {}; dep_edges = []
            for dep in dependencies[:160]:
                fn = dep.get("function", "function")
                for var in (dep.get("source"), dep.get("target")):
                    dkey = (fn, var); nid = stable_id(fn + "__" + str(var))
                    if dkey not in dep_nodes:
                        ev = [e.id for e in m.evidence if e.kind == "source_dataflow" and f"{var}" in e.locator and f"{dep.get('source')}->{dep.get('target')}" in e.locator]
                        dep_nodes[dkey] = Node(nid, f"{fn} · {var}", "", "局部变量定义-使用依赖", "op", evidence=ev[:1])
                src_id = stable_id(fn + "__" + str(dep.get("source"))); dst_id = stable_id(fn + "__" + str(dep.get("target")))
                if would_cycle(dep_edges, src_id, dst_id):
                    source_graph_warnings.append(f"循环局部变量依赖边已从可视 DAG 中省略：{fn}:{dep.get('source')} -> {dep.get('target')}")
                else:
                    existing = next((x for x in dep_edges if x.source == src_id and x.target == dst_id), None)
                    if existing:
                        existing.label += f", {dep.get('line')}"
                    else:
                        dep_edges.append(Edge(src_id, dst_id, "activation", f"tensor use · {dep.get('file')}:{dep.get('line')}"))
            if dep_nodes:
                graphs.append(Graph("source_dataflow", "L4 · 源码局部张量依赖", "局部张量变量定义与使用关系", "只覆盖 AST 可见的局部变量赋值链；不等同于完整运行时张量图，跨函数别名/容器/框架追踪不在静态覆盖范围内。", list(dep_nodes.values()), dep_edges, "root"))

        source_evidence = [e for e in m.evidence if e.kind in ("source_symbol", "source_op")]
        node_terms = {
            "q": ("q_proj", "q_a_proj", "q_b_proj", "query", "q_gate_proj"), "q_a": ("q_a_proj",), "q_b": ("q_b_proj",),
            "k": ("k_proj", "kv_a", "kv_b", "key"), "k_proj": ("k_proj",), "kv_a": ("kv_a_proj", "kv_a_proj_with_mqa"),
            "kv_b": ("kv_b_proj",), "v": ("v_proj", "kv_b", "value"), "v_proj": ("v_proj",),
            "rope": ("rotary", "rope"), "q_rope": ("rotary", "rope"),
            "cache_latent": ("past_key_value", "kv_cache", "cache_position", "update"),
            "cache_k_rope": ("past_key_value", "kv_cache", "cache_position", "update"),
            "score": ("matmul", "bmm", "mm", "attention", "einsum"), "scores": ("matmul", "bmm", "mm", "attention", "einsum"), "softmax": ("softmax",),
            "pv": ("matmul", "bmm", "mm", "attention"), "context": ("matmul", "bmm", "mm", "attention"),
            "out": ("o_proj", "out_proj", "linear"),
            "gate": ("gate_proj",), "up": ("up_proj",), "act": ("silu", "gelu", "activation"),
            "down": ("down_proj",), "router": ("router",), "topk": ("topk",), "experts": ("experts",),
        }
        for graph in graphs:
            for node in graph.nodes:
                terms = node_terms.get(node.id, ())
                matches = [e.id for e in source_evidence if any(t in (e.locator + " " + e.excerpt).lower() for t in terms)]
                if matches:
                    node.evidence = list(dict.fromkeys(node.evidence + matches[:6]))

        assumptions = []
        unresolved = list(source_graph_warnings)
        if adapter == "dual_encoder":
            if not m.source_files:
                assumptions.append("未读取自定义 modeling 源码（由上游 transformers CLIP/SigLIP 实现）；拓扑由 config.json 双向视觉/文本配置与标准双塔结构推导")
            assumptions.append("双塔对比模型不含自回归 Language Decoder、不含跨模态 Resampler，也不使用生成式 KV Cache")
            unresolved += [
                "核实 Vision/Text 池化位置（[CLS] / [EOS] / attention pooling）与 Projection 是否含 Bias",
                "核实文本编码器因果 Mask、padding mask 以及图像预处理（Resize / CenterCrop / Normalize）边界",
                "核实对比头是否使用 CLIP InfoNCE（exp(logit_scale)）或 SigLIP Sigmoid 损失及 logit_bias",
            ]
        else:
            if not signals.get("attention_terms"):
                if wi.get("attention_projections"):
                    assumptions.append(f"未读取到 modeling 源码；权重索引证实 self_attn 含 {', '.join(wi['attention_projections'])}，算子连线基于 config 与架构族规则")
                else:
                    assumptions.append("未从模型源码识别到标准 Q/K/V 投影命名；Attention 子图为基于架构族的逻辑推断，需人工核验")
            if not signals.get("cache_terms"):
                assumptions.append("源码中未识别到 KV Cache 关键词；Cache 节点仅适用于自回归 decoder 运行语义，需核对实现")
            if is_moe and not has_shared:
                assumptions.append("config 未声明 Shared Expert；MoE 图仅展示 Routed Experts 与 Combine，不虚构共享专家分支")
            if not has_gated_ffn and not is_moe:
                assumptions.append("未从仓库源码确认 Gate/Up/Down 三分支；FFN 子图保持为抽象模块，不臆造 SwiGLU 等分解")
            if not m.source_files:
                if wi:
                    assumptions.append("未读取自定义 modeling 源码；拓扑由 config.json 与权重索引联合推导，权重索引仅作模块存在性佐证，不等同于 Forward 源码级确认")
                else:
                    assumptions.append("未读取自定义 modeling 源码；拓扑由 config.json 与架构族规则推导，不等同于源码级确认")
            unresolved += [
                "核实 Attention 是否包含额外 Gate、QK Norm、Sliding Window、RoPE 变体或特殊融合算子",
                "核实 FFN 激活函数、Bias、MoE 权重归一化/缩放、Shared Expert 与 Scatter-Add 语义",
                "核实模型是否有跨层共享参数、Hybrid Attention、额外 embedding/head 或多模态分支",
            ]
            if use_gated_attn and not m.source_files:
                unresolved.append("config 声明 use_gated_attention=true，但未读取到 modeling 源码；需核实 Q/Gate 联合投影打包方式（如 q_proj 输出 2×attn_dim 拆分）及门控粒度")
            if has_dense_moe_split and not m.source_files:
                unresolved.append(f"config 声明 first_k_dense_replace={first_k_dense}；需结合上游 modeling 源码核实 {_layer_range_label(0, first_k_dense)} Dense 与后续 MoE 层的路由及权重归一化细节")
            if adapter == "deepseek_mla":
                unresolved.append("核实 MLA 的 KV Cache 实际缓存 latent 还是展开后的 K/V，以及吸收式 Attention 是否融合到线性层")
            if adapter == "hybrid_attention":
                unresolved.append("核实 layer_types 的枚举含义、窗口边界、全局层周期及是否存在额外稀疏模式")
            if adapter == "multimodal":
                unresolved.append("核实图像切块/视频帧/音频分块策略、模态投影、Resampler 与跨模态融合的真实 Forward 顺序")
            if adapter == "encoder_decoder":
                unresolved.append("核实 Encoder/Decoder 层数、Cross-Attention 层分布、因果 Mask 与共享 Embedding/LM Head")

        has_forward_evidence = bool(signals.get("forward_roots")) and bool(signals.get("operator_events"))
        confidence = "medium" if has_forward_evidence and signals.get("attention_terms") and signals.get("ffn_terms") else "low"
        vc_sum = c.get("vision_config") if isinstance(c.get("vision_config"), dict) else {}
        tc_sum = c.get("text_config") if isinstance(c.get("text_config"), dict) else {}
        summaries = {
            "deepseek_mla": f"{m.repo_id}：DeepSeek MLA 架构；KV latent rank={c.get('kv_lora_rank','unknown')}，层数={layers}。",
            "hybrid_attention": f"{m.repo_id}：Hybrid Attention 架构；逐层注意力类型由 layer_types 声明，共 {layers} 层。",
            "dual_encoder": f"{m.repo_id}：双塔对比视觉-文本架构；Vision {vc_sum.get('num_hidden_layers','?')}L/H={vc_sum.get('hidden_size','?')}/patch={vc_sum.get('patch_size','?')}，Text {tc_sum.get('num_hidden_layers','?')}L/H={tc_sum.get('hidden_size','?')}，共享投影维度 {c.get('projection_dim','?')}。",
            "multimodal": f"{m.repo_id}：多模态模型；依据仓库声明的模态配置构建模态分支，语言隐藏维度={hidden}。",
            "encoder_decoder": f"{m.repo_id}：Encoder-Decoder 架构；显式区分 Source Encoder、Target Decoder 与 Cross-Attention Memory。",
        }
        if adapter in summaries:
            summary = summaries[adapter]
        elif has_dense_moe_split:
            summary = (
                f"{m.repo_id}：{layers} 层 {key} 架构（{_layer_range_label(0, first_k_dense)} Dense I={inter} + "
                f"{_layer_range_label(first_k_dense, layers - first_k_dense)} MoE {experts}选{topk}"
                + (f"+{shared_count}共享" if has_shared else "")
                + f", I_exp={moe_inter}）；隐藏维度 {hidden}。"
            )
        else:
            summary = f"{m.repo_id}：{layers} 层 {key} decoder Transformer；隐藏维度 {hidden}。"
        return Topology(m, summary, graphs, confidence, assumptions, unresolved)
