"""Static ViT classification DAGs grounded in a versioned Transformers implementation."""
from __future__ import annotations

from math import isqrt, prod

from ..models import Edge, Evidence, Graph, ModelSpec, Node, Topology
from .vit_shapes import vit_shapes


_UPSTREAM = ("https://github.com/huggingface/transformers/blob/"
             "4fdf58afb72b0754da30037fc800b6044e7d9c99/src/transformers/models/vit/")
# Each ID identifies a forward rule, distinct from measured tensor metadata.
_RULES = {
    "V001": ("ViTModel.forward", 565, 583, "像素转为投影权重类型，经过嵌入和编码器后对全序列做 LayerNorm。"),
    "V002": ("ViTPatchEmbeddings", 150, 179, "卷积的核与步长均为 patch_size，随后展平二维网格并交换轴。"),
    "V003": ("ViTEmbeddings.forward", 112, 140, "将扩展到批次的 CLS 放在 patch 序列之前，叠加位置向量，再做 dropout。"),
    "V004": ("ViTEncoder", 372, 409, "逐个调用独立的编码层，上一层输出作为下一层输入。"),
    "V005": ("ViTLayer", 330, 369, "注意力和前馈网络各有一次前置 LayerNorm 及一次残差加法。"),
    "V006": ("ViTSelfAttention", 182, 214, "Q、K、V 分别投影，按头拆分并置换维度。"),
    "V007": ("ViTSelfAttention.forward", 215, 231, "Q 与 K 的转置相乘后缩放，按最后一维归一化，再与 V 相乘。"),
    "V008": ("ViTSelfAttention.forward / ViTSelfOutput", 233, 257, "置换和合并各头，执行输出投影与 dropout。"),
    "V009": ("ViTIntermediate / ViTOutput", 299, 327, "两次线性映射之间应用激活，dropout 后加上第一条残差的输出。"),
    "V010": ("ViTForImageClassification", 753, 802, "关闭池化，直接用序列首向量执行分类线性映射。"),
    "V011": ("ViTEmbeddings.__init__", 68, 76, "可学习的 CLS 向量和位置参数。"),
    "V012": ("ViTConfig.__init__", 92, 125, "标准 ViT 配置的默认激活、偏置、归一化和 dropout 选项。"),
}


def _references():
    for key, (symbol, start, end, detail) in _RULES.items():
        file = "configuration_vit.py" if key == "V012" else "modeling_vit.py"
        lines = f"L{start}-L{end}"
        yield Evidence(_UPSTREAM + file + "#" + lines, f"{symbol} · {lines}", detail, "framework_reference", key)


class _Plan:
    """Use the same typed input ports for rendering, audit and contract checks."""
    def __init__(self, model: ModelSpec, facts: dict):
        self.f = facts
        self.graphs = []
        self.shapes = {}
        self.fields = {e.locator[2:]: e.id for e in model.evidence if e.kind == "config"}
        self.header = [e.id for e in model.evidence if e.kind == "safetensors_header"]
        self.seq = facts["tokens"]
        self.h = facts["hidden_size"]
        self.n = facts["seq_len"]
        self.norm = f"LayerNorm(x, ε={facts['layer_norm_eps']})"
        self.dropout = f"Dropout(p={facts['hidden_dropout_prob']})，推理时恒等"
        self._root()
        self._embeddings()
        for i in range(facts["layers"]):
            self._block(i)
            self._attention(i)
            self._mlp(i)

    def _graph(self, gid, level, title, description, parent=None):
        self.graph = Graph(gid, level, title, description, parent=parent)
        self.graphs.append(self.graph)

    def _node(self, name, op, shape, formula, rule, inputs="", *, keys=(), params=None, drill=None):
        refs = rule.split()
        refs.extend(self.fields[k] for k in keys if k in self.fields)
        if set(keys).intersection(self.f["defaulted_fields"]):
            refs.append("V012")
        if params:
            self.shapes.update(params)
            refs.extend(self.header)
        kind = "module" if drill else "op" if inputs else "input"
        node = Node(name, op, shape, formula, kind, drill, refs, list(params or {}))
        self.graph.nodes.append(node)
        for source in inputs.split():
            residual = (name, source) in (("residual_1", "input"), ("residual_2", "residual_1"))
            self.graph.edges.append(Edge(source, name, "residual" if residual else "activation",
                                         "Residual" if residual else "", rule.split()))

    @staticmethod
    def _affine(prefix, *dims, bias=True):
        result = {prefix + ".weight": list(dims)}
        if bias:
            result[prefix + ".bias"] = [dims[0]]
        return result

    def _root(self):
        f, h, n = self.f, self.h, self._node
        self._graph("root", "L1", "ViT 图像分类", "预处理后的图像经视觉编码与分类头输出各类别的原始分数。")
        n("pixels", "Pixel values", f["input"], "pixel_values，输入类型按投影权重对齐", "V001",
          keys=("model_type", "architectures", "image_size", "num_channels"))
        n("embeddings", "Patch + CLS + Pos", self.seq, f"{f['num_patches']} 个图像块加 1 个 CLS", "V001 V003", "pixels",
          keys=("image_size", "patch_size", "hidden_size"), drill="embeddings")
        n("encoder", f"Encoder × {f['layers']}", self.seq, f"依次执行 vit.encoder.layer.0 到 .{f['layers']-1}",
          "V001 V004", "embeddings", keys=("num_hidden_layers",), drill="block_0")
        n("norm", "Final LayerNorm", self.seq, self.norm, "V001", "encoder", keys=("layer_norm_eps",),
          params=self._affine("vit.layernorm", h))
        n("cls", "Select CLS", f"[B,{h}]", "sequence_output[:, 0, :]", "V010", "norm")
        n("classifier", "Classifier", f["logits"], f"Linear({h} → {f['num_labels']})", "V010", "cls",
          keys=("id2label", "num_labels"), params=self._affine("classifier", f["num_labels"], h))
        n("logits", "Logits", f["logits"], "每个类别的原始分类分数", "V010", "classifier", keys=("id2label", "num_labels"))

    def _embeddings(self):
        f, h, n = self.f, self.h, self._node
        ph, pw = f["patch_size"]
        rows, cols = f["grid"]
        count = f["num_patches"]
        self._graph("embeddings", "L2", "图像嵌入", f"{rows} × {cols} 图像块与分类标记组成序列。", "root")
        n("input", "Image", f["input"], "← root.pixels", "V001")
        n("conv", "Conv2d", f"[B,{h},{rows},{cols}]", f"kernel = stride = ({ph}, {pw})", "V002", "input",
          keys=("image_size", "patch_size", "num_channels", "hidden_size"),
          params=self._affine("vit.embeddings.patch_embeddings.projection", h, f["num_channels"], ph, pw))
        n("flatten", "Flatten", f"[B,{h},{count}]", "x.flatten(2)", "V002", "conv")
        n("transpose", "Transpose", f"[B,{count},{h}]", "x.transpose(1, 2)", "V002", "flatten")
        n("cls_token", "Expand CLS", f"[B,1,{h}]", "cls_token.expand(B, -1, -1)", "V011 V003",
          params={"vit.embeddings.cls_token": [1, 1, h]})
        n("concat", "Prepend CLS", self.seq, "cat([CLS, patches], dim=1)", "V003", "cls_token transpose")
        n("position_embedding", "Position embedding", f"[1,{self.n},{h}]", "学习的位置向量，沿批次轴广播", "V011",
          params={"vit.embeddings.position_embeddings": [1, self.n, h]})
        n("position_add", "Add position", self.seq, "tokens + position_embeddings", "V003", "concat position_embedding")
        n("dropout", "Dropout", self.seq, self.dropout, "V003", "position_add", keys=("hidden_dropout_prob",))
        n("output", "Tokens", self.seq, "→ block_0.input", "V003 V004", "dropout")

    def _block(self, i):
        n, s = self._node, self.seq
        ports = self.f["ports"][f"block_{i}"]
        path = ports["module"]
        self._graph(f"block_{i}", "L2", f"Encoder · 第 {i} 层", path, "root")
        n("input", "Layer input", s, "← " + ports["input"], "V004")
        n("ln1", "LayerNorm 1", s, self.norm, "V005", "input", keys=("layer_norm_eps",),
          params=self._affine(path + ".layernorm_before", self.h))
        n("attention", "Self-attention", s, "Attention(LN₁(x))", "V005", "ln1", drill=f"attention_{i}")
        n("residual_1", "Residual Add 1", s, "u = x + Attention(LN₁(x))", "V005", "input attention")
        n("ln2", "LayerNorm 2", s, self.norm, "V005", "residual_1", keys=("layer_norm_eps",),
          params=self._affine(path + ".layernorm_after", self.h))
        n("mlp", "MLP", s, "MLP(LN₂(u))", "V005 V009", "ln2", drill=f"mlp_{i}")
        n("residual_2", "Residual Add 2", s, "y = u + MLP(LN₂(u))", "V005 V009", "residual_1 mlp")
        n("output", "Layer output", s, "→ " + ports["output"], "V004 V005", "residual_2")

    def _attention(self, i):
        n, f, h, s = self._node, self.f, self.h, self.seq
        ports = f["ports"][f"attention_{i}"]
        path = ports["module"]
        heads, dim = f["heads"], f["head_dim"]
        split = f"[B,{self.n},{heads},{dim}]"
        self._graph(f"attention_{i}", "L3", f"Self-attention · 第 {i} 层", f"{path} · {heads} 个双向注意力头", f"block_{i}")
        n("input", "Normalized input", s, "← " + ports["input"], "V005 V006")
        for proj in ("query", "key", "value"):
            key = proj[0]
            label = key.upper()
            n(key + "_proj", label + " projection", s, f"{label} = Linear(x, bias={f['qkv_bias']})", "V006", "input",
              keys=("qkv_bias", "hidden_size"), params=self._affine(path + ".attention." + proj, h, h, bias=f["qkv_bias"]))
            n(key + "_reshape", label + " split heads", split, f"view(B, {self.n}, {heads}, {dim})", "V006", key + "_proj",
              keys=("num_attention_heads", "hidden_size"))
            n(key + "_transpose", label + " permute", f["qkv"], "permute(0, 2, 1, 3)", "V006", key + "_reshape")
        n("k_t", "Transpose K", f"[B,{heads},{dim},{self.n}]", "K.transpose(-1, -2)", "V007", "k_transpose")
        n("score", "Q × Kᵀ", f["scores"], "S = matmul(Q, Kᵀ)", "V007", "q_transpose k_t")
        divisor = isqrt(dim)
        scale = f"S / √{dim}" + (f" = S / {divisor}" if divisor**2 == dim else "")
        n("scale", "Scale", f["scores"], scale, "V007", "score", keys=("num_attention_heads", "hidden_size"))
        n("softmax", "Softmax", f["scores"], "P = softmax(S / √d, dim=-1)", "V007", "scale")
        n("attn_dropout", "Attention dropout", f["scores"], f"Dropout(p={f['attention_probs_dropout_prob']})，推理时恒等",
          "V007", "softmax", keys=("attention_probs_dropout_prob",))
        n("context", "P × V", f["qkv"], "context = matmul(P, V)", "V007", "attn_dropout v_transpose")
        n("transpose", "Permute", split, "context.permute(0, 2, 1, 3).contiguous()", "V008", "context")
        n("merge", "Merge heads", s, f"view(B, {self.n}, {heads} × {dim})", "V008", "transpose")
        n("dense", "Output projection", s, f"Linear({h} → {h})", "V008", "merge", params=self._affine(path + ".output.dense", h, h))
        n("dropout", "Dropout", s, self.dropout, "V008", "dense", keys=("hidden_dropout_prob",))
        n("output", "Attention output", s, "→ " + ports["output"], "V008 V005", "dropout")

    def _mlp(self, i):
        n, s, h, inter = self._node, self.seq, self.h, self.f["intermediate_size"]
        ports = self.f["ports"][f"mlp_{i}"]
        first, second = ports["modules"]
        wide = f"[B,{self.n},{inter}]"
        self._graph(f"mlp_{i}", "L3", f"MLP · 第 {i} 层", "第二次残差加法显示在所属编码层。", f"block_{i}")
        n("input", "Normalized input", s, "← " + ports["input"], "V005 V009")
        n("fc1", "Linear 1", wide, f"Linear({h} → {inter})", "V009", "input", keys=("intermediate_size",),
          params=self._affine(first + ".dense", inter, h))
        n("gelu", "GELU", wide, "GELU(x) = x Φ(x)", "V009", "fc1", keys=("hidden_act",))
        n("fc2", "Linear 2", s, f"Linear({inter} → {h})", "V009", "gelu", params=self._affine(second + ".dense", h, inter))
        n("dropout", "Dropout", s, self.dropout, "V009", "fc2", keys=("hidden_dropout_prob",))
        n("output", "MLP output", s, "→ " + ports["output"], "V009 V005", "dropout")


def _check_header(model, plan):
    header = model.weight_index
    if "tensors" not in header:
        return False
    if header.get("commit") and model.commit and header["commit"] != model.commit:
        raise ValueError("ViT 权重头 commit 与配置不一致")
    tensors = header["tensors"]
    for key, shape in plan.shapes.items():
        if key not in tensors:
            raise ValueError(f"ViT 权重缺失 {key}")
        actual = tensors[key].get("shape")
        if actual != shape:
            raise ValueError(f"ViT {key} 形状冲突，期望 {shape}，实际 {actual}")
    other = tensors.keys() - plan.shapes.keys()
    if other:
        raise ValueError(f"ViT 存在无法归属的权重 {min(other)}")
    return True


def build_vit(model: ModelSpec, shape_facts: dict | None = None) -> Topology:
    facts = vit_shapes(model.config)
    if shape_facts and shape_facts.get("vit") != facts:
        raise ValueError("ViT shape_facts 与配置推导的形状或层间端口不一致")
    plan = _Plan(model, facts)
    verified = _check_header(model, plan)
    ids = {e.id for e in model.evidence}
    model.evidence.extend(e for e in _references() if e.id not in ids)
    count = sum(prod(v) for v in plan.shapes.values())
    summary = (f"ViT 图像分类 · {facts['num_patches']} 个 patch + CLS · {facts['layers']} 层 · "
               f"{facts['heads']} 头 · {facts['num_labels']:,} 类 · {count:,} 参数" +
               ("（已核对权重头）" if verified else "（配置推导）"))
    assumptions = ["标准 Transformers ViT 分类推理，无标签、遮罩或位置插值。按参考源码给出逻辑算子，未执行预训练模型。",
                   "框架参考实现固定为 4fdf58a，原始训练环境的具体代码快照未核实。"]
    if facts["defaulted_fields"]:
        assumptions.append("、".join(facts["defaulted_fields"]) + " 使用 ViTConfig 默认值（V012）。")
    unresolved = [] if verified else ["未获取可核验的 safetensors 头，图中参数名和形状按标准实现及配置推导。"]
    return Topology(model, summary, plan.graphs, "medium" if verified else "low", assumptions, unresolved)


def validate_vit(topo: Topology) -> list[str]:
    """Check the exact typed classification contract, including acyclic miswirings."""
    errors = []
    try:
        plan = _Plan(topo.model, vit_shapes(topo.model.config))
        _check_header(topo.model, plan)
    except ValueError as exc:
        return [str(exc)]
    graphs = {graph.id: graph for graph in topo.graphs}
    if graphs.keys() != {graph.id for graph in plan.graphs}:
        errors.append("ViT 图实例与配置层数不匹配")
    for expected in plan.graphs:
        graph = graphs.get(expected.id)
        if not graph:
            continue
        if graph.parent != expected.parent:
            errors.append(f"{graph.id}: parent 应为 {expected.parent}")
        nodes = {node.id: node for node in graph.nodes}
        if nodes.keys() != {node.id for node in expected.nodes}:
            errors.append(f"{graph.id}: 算子节点与预期不一致")
        for spec in expected.nodes:
            item = nodes.get(spec.id)
            if item is None:
                continue
            for key in ("shape", "parameters", "drill", "kind", "op", "formula"):
                if getattr(spec, key) != getattr(item, key):
                    errors.append(f"{graph.id}.{spec.id}: {key} 与配置或参考实现冲突")
            if not set(spec.evidence).issubset(item.evidence):
                errors.append(f"{graph.id}.{spec.id}: 缺少节点证据")
        edges = {(e.source, e.target, e.kind): e for e in graph.edges}
        if len(graph.edges) != len(expected.edges):
            errors.append(f"{graph.id}: 边数量错误")
        for spec in expected.edges:
            edge = edges.get((spec.source, spec.target, spec.kind))
            if not edge or not set(spec.evidence).issubset(edge.evidence):
                errors.append(f"{graph.id}: {spec.source}→{spec.target} 缺失、接错或缺少证据")
    return errors
