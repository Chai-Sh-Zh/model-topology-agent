"""Evidence-grounded topology for the standard Transformers Whisper model.

The graph intentionally describes model forward operators. Feature extraction and
generation control tokens are shown as boundaries and evidence, without pretending
that they are learned network layers.
"""
from __future__ import annotations

from ..models import Edge, Graph, Node, Topology, ModelSpec


def _positive(c, key):
    value = c.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"Whisper {key} 必须是正整数")
    return value


def whisper_shapes(config: dict) -> dict:
    """Derive the symbolic shapes used by the graph, rejecting inconsistent configs."""
    # This renderer is evidence-pinned to openai/whisper-large-v3.  Keeping the
    # contract explicit prevents a large-v3 page from silently being reused for a
    # different Whisper checkpoint with a different operator graph.
    expected = {
        "d_model": 1280, "encoder_layers": 32, "decoder_layers": 32,
        "encoder_attention_heads": 20, "decoder_attention_heads": 20,
        "encoder_ffn_dim": 5120, "decoder_ffn_dim": 5120,
        "num_mel_bins": 128, "max_source_positions": 1500,
        "max_target_positions": 448, "vocab_size": 51866,
        "scale_embedding": False, "use_cache": True,
    }
    for key, wanted in expected.items():
        if config.get(key) != wanted:
            raise ValueError(f"Whisper large-v3 {key} 必须是 {wanted!r}")
    d = _positive(config, "d_model")
    enc, dec = _positive(config, "encoder_layers"), _positive(config, "decoder_layers")
    eh, dh = _positive(config, "encoder_attention_heads"), _positive(config, "decoder_attention_heads")
    if d % eh or d % dh:
        raise ValueError("Whisper d_model 必须能被 encoder/decoder attention heads 整除")
    mel = _positive(config, "num_mel_bins")
    source = _positive(config, "max_source_positions")
    target = _positive(config, "max_target_positions")
    vocab = _positive(config, "vocab_size")
    ei, di = _positive(config, "encoder_ffn_dim"), _positive(config, "decoder_ffn_dim")
    if config.get("is_encoder_decoder") is not True:
        raise ValueError("Whisper 必须声明 is_encoder_decoder=true")
    if config.get("activation_function", "gelu") != "gelu":
        raise ValueError("当前 Whisper 拓扑只支持 GELU 激活")
    pre = config.get("preprocessor_config") or {}
    sample_rate, n_samples = pre.get("sampling_rate", 16000), pre.get("n_samples", 480000)
    frames = pre.get("nb_max_frames", source * 2)
    if type(frames) is not int or frames != source * 2:
        raise ValueError("Whisper 预处理帧数必须是 max_source_positions 的两倍")
    return {
        "d_model": d, "encoder_layers": enc, "decoder_layers": dec,
        "encoder_heads": eh, "decoder_heads": dh, "encoder_head_dim": d // eh,
        "decoder_head_dim": d // dh, "encoder_ffn_dim": ei, "decoder_ffn_dim": di,
        "mel_bins": mel, "source_positions": source, "target_positions": target,
        "frames": frames, "vocab_size": vocab, "sample_rate": sample_rate,
        "n_samples": n_samples, "input_features": f"[B,{mel},{frames}]",
        "conv_features": f"[B,{d},{source}]", "memory": f"[B,{source},{d}]",
        "token_ids": "[B,T]", "decoder_states": f"[B,T,{d}]",
        "self_kv": f"[B,{dh},P+T,{d // dh}]", "cross_kv": f"[B,{dh},{source},{d // dh}]",
        "logits": f"[B,T,{vocab}]",
    }


class _Builder:
    def __init__(self, model: ModelSpec):
        self.model, self.c = model, model.config
        self.f = whisper_shapes(self.c)
        self.by_locator = {e.locator: e.id for e in model.evidence}
        self.header = [e.id for e in model.evidence if e.kind == "safetensors_header"]
        self.graphs: list[Graph] = []

    def refs(self, *locators, header=False):
        result = [self.by_locator[x] for x in locators if x in self.by_locator]
        if header:
            result += self.header
        return list(dict.fromkeys(result))

    def graph(self, gid, level, title, description, parent=None):
        g = Graph(gid, level, title, description, parent=parent)
        self.graphs.append(g)
        return g

    def node(self, g, nid, op, shape, formula, kind="op", drill=None, refs=(), params=()):
        # W001 is the pinned safetensors-header evidence.  Every visible node is
        # evidence-linked even when its fact comes from the architecture contract.
        refs = list(refs) or (self.header or self.refs("$.architectures", "$.model_type"))
        g.nodes.append(Node(nid, op, shape, formula, kind, drill, refs, list(params)))

    def edge(self, g, src, dst, kind="activation", label="", refs=()):
        refs = list(refs) or (self.header or self.refs("$.architectures", "$.model_type"))
        g.edges.append(Edge(src, dst, kind, label, refs))

    def params(self, prefix):
        """Return stored checkpoint tensors below an exact module prefix."""
        tensors = (self.model.weight_index or {}).get("tensors", {})
        dot = prefix + "."
        return sorted(name for name in tensors if name == prefix or name.startswith(dot))

    def p(self, prefix, bias=True):
        names = self.params(prefix)
        if not bias:
            names = [name for name in names if not name.endswith(".bias")]
        return names

    def linear_params(self, prefix, bias=True):
        keys = [prefix + ".weight"]
        if bias: keys.append(prefix + ".bias")
        return keys

    def root(self):
        f = self.f; g = self.graph("root", "L1", "Whisper large-v3 · 音频到文本", "外部音频特征进入双向 Encoder，Decoder 通过 Cross-Attention 读取音频 memory 并输出词表 logits。")
        r = self.refs("$.architectures", "$.model_type")
        self.node(g, "audio_input", "音频波形（边界）", f"[B,{f['n_samples']}]", "16 kHz 单声道波形，模型外部输入", "external", "preprocessing", self.refs("$.preprocessor_config"))
        self.node(g, "preprocessing", "STFT + Log-Mel（边界）", f["input_features"], "外部特征提取：STFT → Mel filterbank → log10 / dynamic-range normalization", "module", "preprocessing", self.refs("$.preprocessor_config"))
        self.node(g, "audio_encoder", f"Audio Encoder × {f['encoder_layers']}", f["memory"], "Conv1d 下采样 + 固定正弦位置 + 双向 Transformer Encoder", "module", "encoder", r + self.refs("$.encoder_layers", "$.max_source_positions"))
        self.node(g, "decoder_input", "Decoder token IDs", f["token_ids"], "控制 token 与已生成 token，由 generation 流程提供", "external", "decoder_module", self.refs("$.decoder_start_token_id", "$.max_target_positions"))
        self.node(g, "decoder", f"Causal Decoder × {f['decoder_layers']}", f["decoder_states"], "因果 Self-Attention + Encoder-Decoder Cross-Attention + GELU FFN，输出 decoder hidden states", "module", "decoder_module", r + self.refs("$.decoder_layers", "$.vocab_size"))
        self.node(g, "logits", "Vocabulary logits", f["logits"], "Final LayerNorm → tied projection to vocabulary", "output", None, self.refs("$.vocab_size", header=True))
        self.edge(g, "audio_input", "preprocessing", "external", "waveform")
        self.edge(g, "preprocessing", "audio_encoder")
        self.edge(g, "audio_encoder", "decoder", "activation", "encoder memory", self.refs("$.d_model"))
        self.edge(g, "decoder_input", "decoder", "external", "token IDs")
        self.edge(g, "decoder", "logits")

    def preprocessing(self):
        f = self.f; g = self.graph("preprocessing", "L2", "外部音频预处理", "WhisperFeatureExtractor 产生 128-bin Log-Mel 特征；这些步骤不属于可学习网络参数。", "root")
        self.node(g, "waveform", "Waveform", f"[B,{f['n_samples']}]", "单声道 16 kHz 波形", "external", None, self.refs("$.preprocessor_config"))
        self.node(g, "stft", "STFT", "[B,F,3001]", "torch.stft(n_fft=400, hop_length=160)", "op", None, self.refs("$.preprocessor_config"))
        self.node(g, "power", "Power spectrum", "[B,F,3000]", "abs(STFT[..., :-1])²", "op")
        self.node(g, "mel", "Mel filterbank", f["input_features"], f"Mel.T @ power → {f['mel_bins']} bins", "op", None, self.refs("$.num_mel_bins", "$.preprocessor_config"))
        self.node(g, "log", "Log + normalize", f["input_features"], "clamp(log10(mel), dynamic range 8) → (x + 4) / 4", "op")
        self.node(g, "features", "Input features", f["input_features"], "→ encoder.conv1", "output")
        for a,b in (("waveform","stft"),("stft","power"),("power","mel"),("mel","log"),("log","features")): self.edge(g,a,b)

    def encoder(self):
        f=self.f; g=self.graph("encoder", "L2", "Audio Encoder", "两次 Conv1d 将 3000 帧降采样到 1500 个位置，随后执行 32 层双向 Transformer Encoder。", "root")
        nodes=[("input","Log-Mel input",f["input_features"],"← preprocessing.features","boundary"),("conv1","Conv1d 1",f"[B,{f['d_model']},3000]",f"Conv1d({f['mel_bins']}→{f['d_model']}, kernel=3, stride=1, padding=1)","op"),("gelu1","GELU","[B,1280,3000]","GELU(conv1)","op"),("conv2","Conv1d 2",f"[B,{f['d_model']},{f['source_positions']}]",f"Conv1d({f['d_model']}→{f['d_model']}, kernel=3, stride=2, padding=1)","op"),("gelu2","GELU","[B,1280,1500]","GELU(conv2)","op"),("transpose","Transpose",f["memory"],"x.transpose(1, 2)","op"),("position","Fixed sinusoidal position","[1500,1280] parameter → [B,1500,1280]","x + embed_positions(arange(1500)); requires_grad=False","op"),("blocks", "Encoder blocks × 32", f["memory"], "sequentially apply encoder_block_i", "module"),("norm","Final LayerNorm",f["memory"],"LayerNorm(eps)","op"),("output","Encoder memory",f["memory"],"→ decoder cross-attention K/V","output")]
        top_params = {
            "conv1": self.p("model.encoder.conv1"),
            "conv2": self.p("model.encoder.conv2"),
            "position": self.p("model.encoder.embed_positions"),
            "norm": self.p("model.encoder.layer_norm"),
        }
        for n,o,s,form,k in nodes:
            self.node(g,n,o,s,form,k, (f"encoder_block_0" if n=="blocks" else None),
                      self.refs("$.d_model","$.encoder_layers","$.max_source_positions") if n in ("blocks","position") else (),
                      top_params.get(n, ()))
        for a,b in zip(["input","conv1","gelu1","conv2","gelu2","transpose","position","blocks","norm"],["conv1","gelu1","conv2","gelu2","transpose","position","blocks","norm","output"]): self.edge(g,a,b)

    def decoder(self):
        f=self.f; g=self.graph("decoder_module", "L2", "Causal Text Decoder", "Token embedding and learned positions feed 32 decoder blocks. Each block has causal self-attention, audio cross-attention and FFN.", "root")
        nodes=[("tokens","Token IDs",f["token_ids"],"← root.decoder_input","boundary"),("embed","Token embedding",f["decoder_states"],"Embedding(vocab=51866, d_model=1280)","op"),("position","Learned position embedding",f["decoder_states"],"parameter [448,1280] + broadcast to [B,T,1280] at cache_position","op"),("memory","Encoder memory",f["memory"],"← root.audio_encoder; K/V source for every cross-attention","external"),("blocks","Decoder blocks × 32",f["decoder_states"],"sequential causal decoder layers","module"),("norm","Final LayerNorm",f["decoder_states"],"LayerNorm(eps)","op"),("projection","Tied vocabulary projection",f["logits"],"decoder_hidden @ embed_tokens.weightᵀ; proj_out.weight is a state_dict alias, not a second stored tensor","op"),("output","Logits",f["logits"],"→ generation / sampling outside model","output")]
        top_params = {"embed": self.p("model.decoder.embed_tokens"), "position": self.p("model.decoder.embed_positions"), "norm": self.p("model.decoder.layer_norm")}
        for n,o,s,form,k in nodes:
            self.node(g,n,o,s,form,k,"decoder_block_0" if n=="blocks" else None,
                      self.refs("$.vocab_size","$.decoder_layers","$.max_target_positions",header=n in ("embed","projection")),
                      top_params.get(n, ()))
        for a,b,kind,label in (("tokens","embed","activation",""),("embed","position","activation",""),("position","blocks","activation",""),("memory","blocks","external","audio memory"),("blocks","norm","activation",""),("norm","projection","activation",""),("projection","output","activation","")): self.edge(g,a,b,kind,label)

    def encoder_attention(self,i):
        f=self.f; g=self.graph(f"encoder_attention_{i}","L3",f"Encoder {i} · Bidirectional Self-Attention", "Q/K/V all come from the normalized encoder hidden state. The attention is unmasked and has no KV cache.",f"encoder_block_{i}")
        names=[("input","Attention input",f["memory"],"← encoder_block.ln1"),("q_proj","Q projection",f["memory"],"Linear(1280→1280, bias=True)"),("k_proj","K projection",f["memory"],"Linear(1280→1280, bias=False)"),("v_proj","V projection",f["memory"],"Linear(1280→1280, bias=True)"),("scores","Attention scores",f"[B,{f['encoder_heads']},1500,1500]","Q @ Kᵀ × 1/√64"),("softmax","Softmax","same","softmax(scores) over all source positions"),("context","Weighted values",f["memory"],"softmax(scores) @ V"),("merge","Merge heads",f["memory"],"transpose + reshape"),("out_proj","Output projection",f["memory"],"Linear(1280→1280, bias=True)")]
        self._attention_nodes(g,names,"encoder",i,False)

    def decoder_attention(self,i,cross=False):
        f=self.f; kind="decoder_cross_attention" if cross else "decoder_self_attention"; title="Cross-Attention" if cross else "Causal Self-Attention"; g=self.graph(f"{kind}_{i}","L3",f"Decoder {i} · {title}",("Q comes from decoder state; K/V come from encoder memory and are reused after first step." if cross else "Q/K/V come from decoder state; causal mask blocks future positions and self K/V grow with decoding."),f"decoder_block_{i}")
        source=f["memory"] if cross else f["decoder_states"]
        out=f"[B,{f['decoder_heads']},{f['source_positions'] if cross else 'P+T'},{f['decoder_head_dim']}]"
        score=f"[B,{f['decoder_heads']},T,{f['source_positions'] if cross else 'P+T'}]"
        names=[("input","Query input",f["decoder_states"],"← decoder normalized state"),
               ("memory","Audio memory",source,"K/V source from encoder memory for cross-attention" if cross else "self state","external" if cross else "op"),
               ("q_proj","Q projection",f["decoder_states"],"Linear(1280→1280, bias=True)"),
               ("k_proj","K projection",source,"Linear(1280→1280, bias=False)"),
               ("v_proj","V projection",source,"Linear(1280→1280, bias=True)"),
               ("cross_kv" if cross else "self_kv", "Cross KV cache" if cross else "Self KV cache", out,
                "reuse audio K/V after first step" if cross else "append self K/V at cache_position", "cache"),
               ("scores","Attention scores",score,"Q @ Kᵀ × 1/√64"),
               ("mask","Causal mask",score,"upper triangle = -∞","op") if not cross else None,
               ("softmax","Softmax",score,"softmax(scores + causal mask)" if not cross else "softmax(scores)","op"),
               ("context","Weighted values",f["decoder_states"],"softmax(scores) @ V"),
               ("merge","Merge heads",f["decoder_states"],"transpose + reshape"),
               ("out_proj","Output projection",f["decoder_states"],"Linear(1280→1280, bias=True)")]
        self._attention_nodes(g,[x for x in names if x is not None and (cross or x[0] != "memory")],"decoder",i,cross)

    def _attention_nodes(self,g,names,family,i,cross):
        nodes = {}
        for item in names:
            n,o,s,form,*rest=item; k=rest[0] if rest else "op"; refs=self.refs("$.d_model","$.encoder_attention_heads" if family=="encoder" else "$.decoder_attention_heads",header=n in ("q_proj","k_proj","v_proj","out_proj"))
            params=()
            if n in ("q_proj","k_proj","v_proj","out_proj"):
                prefix = ("model.encoder.layers.%d.self_attn" % i if family == "encoder" else
                          "model.decoder.layers.%d.%s" % (i, "encoder_attn" if cross else "self_attn"))
                params=self.p(prefix + "." + n, bias=(n != "k_proj"))
            self.node(g,n,o,s,form,k,None,refs,params)
            nodes[n]=n
        if family == "encoder":
            edges=[("input","q_proj","activation",""),("input","k_proj","activation",""),("input","v_proj","activation",""),
                   ("q_proj","scores","activation","Q"),("k_proj","scores","activation","K"),("v_proj","context","activation","V"),
                   ("scores","softmax","activation",""),("softmax","context","activation",""),
                   ("context","merge","activation",""),("merge","out_proj","activation","")]
        elif cross:
            edges=[("input","q_proj","activation","Q from decoder"),("memory","k_proj","external","K from encoder memory"),
                   ("memory","v_proj","external","V from encoder memory"),("q_proj","scores","activation","Q"),
                   ("k_proj","cross_kv","kv_cache","cache write"),("v_proj","cross_kv","kv_cache","cache write"),
                   ("cross_kv","scores","kv_cache","read cached K"),("cross_kv","context","kv_cache","read cached V"),("scores","softmax","activation",""),
                   ("softmax","context","activation",""),("context","merge","activation",""),("merge","out_proj","activation","")]
        else:
            edges=[("input","q_proj","activation","Q"),("input","k_proj","activation","K"),("input","v_proj","activation","V"),
                   ("q_proj","scores","activation","Q"),("k_proj","self_kv","kv_cache","cache write"),("v_proj","self_kv","kv_cache","cache write"),
                   ("self_kv","scores","kv_cache","read historical and current K"),("self_kv","context","kv_cache","read historical and current V"),("input","mask","external","causal mask"),
                   ("mask","scores","external","mask future positions"),("scores","softmax","activation",""),
                   ("softmax","context","activation",""),("context","merge","activation",""),("merge","out_proj","activation","")]
        for src,dst,kind,label in edges: self.edge(g,src,dst,kind,label)

    def ffn(self,i,decoder=False):
        f=self.f; prefix="decoder" if decoder else "encoder"; gid=f"{prefix}_ffn_{i}"; h=f["decoder_states"] if decoder else f["memory"]; inter=f["decoder_ffn_dim"] if decoder else f["encoder_ffn_dim"]; g=self.graph(gid,"L3",f"{prefix.title()} {i} · GELU FFN",f"Linear({f['d_model']}→{inter}) → GELU → Linear({inter}→{f['d_model']})",f"{prefix}_block_{i}")
        module_prefix = f"model.{prefix}.layers.{i}"
        parameter_nodes = {
            "fc1": self.p(module_prefix + ".fc1"),
            "fc2": self.p(module_prefix + ".fc2"),
        }
        for n,o,s,form in (("input","FFN input",h,"← normalized residual"),("fc1","Linear 1",f"[B,{('T' if decoder else str(f['source_positions']))},{inter}]",f"Linear({f['d_model']}→{inter}, bias=True)"),("gelu","GELU",f"[B,{('T' if decoder else str(f['source_positions']))},{inter}]","GELU(fc1)"),("fc2","Linear 2",h,f"Linear({inter}→{f['d_model']}, bias=True)"),("output","FFN output",h,"→ residual add")):
            self.node(g,n,o,s,form,"output" if n=="output" else "op",None,self.refs("$.encoder_ffn_dim" if not decoder else "$.decoder_ffn_dim","$.activation_function",header=n in ("fc1","fc2")),parameter_nodes.get(n, ()))
        for a,b in (("input","fc1"),("fc1","gelu"),("gelu","fc2"),("fc2","output")): self.edge(g,a,b)

    def block(self,i,decoder=False):
        f=self.f; prefix="decoder" if decoder else "encoder"; gid=f"{prefix}_block_{i}"; h=f["decoder_states"] if decoder else f["memory"]; g=self.graph(gid,"L2",f"{prefix.title()} block {i}","Pre-LayerNorm residual block with operator-level attention and FFN drill-down.","decoder_module" if decoder else "encoder")
        if decoder: names=[("input","Layer input",h,"previous decoder state","op"),("ln1","Self-attention LayerNorm",h,"LayerNorm(x)","op"),("self_attn","Causal self-attention",h,"SelfAttention(LN₁(x))","module"),("residual1","Residual add 1",h,"x + self_attn","op"),("ln_cross","Cross-attention LayerNorm",h,"LayerNorm(residual1)","op"),("memory","Encoder memory",f["memory"],"← encoder output","external"),("cross_attn","Encoder-decoder cross-attention",h,"CrossAttention(LN₂(x), memory)","module"),("residual2","Residual add 2",h,"residual1 + cross_attn","op"),("ln_ffn","FFN LayerNorm",h,"LayerNorm(residual2)","op"),("ffn","GELU FFN",h,"FFN(LN₃(x))","module"),("output","Block output",h,"→ next decoder block","output")]; drills={"self_attn":f"decoder_self_attention_{i}","cross_attn":f"decoder_cross_attention_{i}","ffn":f"decoder_ffn_{i}"}
        else: names=[("input","Layer input",h,"previous encoder state","op"),("ln1","Self-attention LayerNorm",h,"LayerNorm(x)","op"),("self_attn","Bidirectional self-attention",h,"SelfAttention(LN₁(x))","module"),("residual1","Residual add 1",h,"x + self_attn","op"),("ln_ffn","FFN LayerNorm",h,"LayerNorm(residual1)","op"),("ffn","GELU FFN",h,"FFN(LN₂(x))","module"),("output","Block output",h,"→ next encoder block","output")]; drills={"self_attn":f"encoder_attention_{i}","ffn":f"encoder_ffn_{i}"}
        prev=None
        for n,o,s,form,k in names:
            params=()
            if n in ("ln1","ln_ffn","ln_cross"):
                if not decoder:
                    prefix = f"model.encoder.layers.{i}." + ("self_attn_layer_norm" if n=="ln1" else "final_layer_norm")
                else:
                    prefix = f"model.decoder.layers.{i}." + {"ln1":"self_attn_layer_norm","ln_cross":"encoder_attn_layer_norm","ln_ffn":"final_layer_norm"}[n]
                params=self.p(prefix)
            self.node(g,n,o,s,form,k,drills.get(n),self.refs("$.d_model", "$.encoder_layers" if not decoder else "$.decoder_layers"),params)
            if prev: self.edge(g,prev,n,"residual" if n.startswith("residual") or n=="output" else "activation")
            prev=n
        if decoder:
            # Residual branches are explicit. The encoder memory enters only the
            # cross-attention operator, while the decoder residual stream bypasses
            # each sub-layer and is added at its corresponding residual node.
            g.edges.clear()
            for src,dst,kind,label in (
                ("input","ln1","activation",""),("ln1","self_attn","activation",""),
                ("input","residual1","residual","skip around self-attention"),
                ("self_attn","residual1","activation",""),("residual1","ln_cross","activation",""),
                ("ln_cross","cross_attn","activation",""),("memory","cross_attn","external","audio memory"),
                ("residual1","residual2","residual","skip around cross-attention"),
                ("cross_attn","residual2","activation",""),("residual2","ln_ffn","activation",""),
                ("ln_ffn","ffn","activation",""),("residual2","output","residual","skip around FFN"),
                ("ffn","output","activation","")):
                self.edge(g,src,dst,kind,label)
        else:
            g.edges.clear()
            for src,dst,kind,label in (
                ("input","ln1","activation",""),("ln1","self_attn","activation",""),
                ("input","residual1","residual","skip around self-attention"),("self_attn","residual1","activation",""),
                ("residual1","ln_ffn","activation",""),("ln_ffn","ffn","activation",""),
                ("residual1","output","residual","skip around FFN"),("ffn","output","activation","")):
                self.edge(g,src,dst,kind,label)

    def build(self):
        self.root(); self.preprocessing(); self.encoder(); self.decoder()
        for i in range(self.f["encoder_layers"]): self.block(i); self.encoder_attention(i); self.ffn(i)
        for i in range(self.f["decoder_layers"]): self.block(i,True); self.decoder_attention(i); self.decoder_attention(i,True); self.ffn(i,True)
        return Topology(self.model, f"{self.model.repo_id}：Whisper Encoder-Decoder，{self.f['encoder_layers']} 层音频 Encoder + {self.f['decoder_layers']} 层因果文本 Decoder，隐藏宽度 {self.f['d_model']}。", self.graphs, "high", ["STFT/Mel 和 token sampling 属于模型边界外。权重头核对唯一存储张量，proj_out.weight 与 decoder.embed_tokens.weight 语义共享。"], ["语言、任务、时间戳控制 token 由 generation_config 控制，不作为学习层。", "数值识别质量未在静态拓扑中评估。"])


def build_whisper(model: ModelSpec) -> Topology:
    return _Builder(model).build()

build_whisper_topology = build_whisper


def validate_whisper(topo: Topology) -> list[str]:
    errors=[]; c=topo.model.config
    try: f=whisper_shapes(c)
    except Exception as exc: return [f"Whisper shape invalid: {exc}"]
    ids={g.id for g in topo.graphs}
    for required in ("root","preprocessing","encoder","decoder_module","encoder_block_0","decoder_block_0","encoder_attention_0","decoder_self_attention_0","decoder_cross_attention_0","encoder_ffn_0","decoder_ffn_0"):
        if required not in ids: errors.append(f"缺少 Whisper 图 {required}")
    for kind,count in (("encoder_block_",f["encoder_layers"]),("encoder_attention_",f["encoder_layers"]),("encoder_ffn_",f["encoder_layers"]),("decoder_block_",f["decoder_layers"]),("decoder_self_attention_",f["decoder_layers"]),("decoder_cross_attention_",f["decoder_layers"]),("decoder_ffn_",f["decoder_layers"])):
        got=sorted(int(g.id.removeprefix(kind)) for g in topo.graphs if g.id.startswith(kind) and g.id.removeprefix(kind).isdigit())
        if got != list(range(count)): errors.append(f"{kind} 层索引不完整")
    root=next((g for g in topo.graphs if g.id=="root"),None)
    if root and not {n.id for n in root.nodes}.issuperset({"audio_input","audio_encoder","decoder_input","decoder","logits"}): errors.append("root 缺少音频/解码路径")
    for g in topo.graphs:
        if g.id.startswith("decoder_cross_attention_"):
            if not any(e.kind=="kv_cache" for e in g.edges): errors.append(f"{g.id} 未表示 cross KV cache")
        if g.id.startswith("decoder_self_attention_") and not any(n.id=="mask" for n in g.nodes): errors.append(f"{g.id} 未表示 causal mask")
    if topo.model.weight_index:
        w=topo.model.weight_index
        if w.get("tensor_count") != 1259: errors.append("Whisper 权重张量数量与 large-v3 头部不符")
        if w.get("total_parameters") != 1543490560: errors.append("Whisper 参数总数与 large-v3 头部不符")
        tensors=w.get("tensors",{})
        if "model.decoder.embed_tokens.weight" not in tensors: errors.append("缺少 decoder embedding 权重")
        if "model.decoder.embed_positions.weight" not in tensors: errors.append("缺少 decoder learned position 权重")
        # Each stored safetensors tensor is assigned to exactly one visible
        # operator node. The tied output projection is intentionally omitted
        # because Transformers exposes it as a state_dict alias of the decoder
        # embedding and safetensors stores only the embedding tensor.
        owners = {}
        for graph in topo.graphs:
            for node in graph.nodes:
                for name in node.parameters:
                    if name not in tensors:
                        errors.append(f"{graph.id}.{node.id}: 参数 {name} 不在 safetensors header")
                    elif name in owners:
                        errors.append(f"参数 {name} 被多个节点归属")
                    else:
                        owners[name] = (graph.id, node.id)
        missing = sorted(set(tensors) - set(owners))
        if missing:
            errors.append(f"{len(missing)} 个 safetensors 张量没有唯一节点归属，例如 {missing[0]}")

    def check_shapes(graph_id, expected):
        graph = next((g for g in topo.graphs if g.id == graph_id), None)
        if graph is None:
            return
        nodes = {node.id: node for node in graph.nodes}
        for node_id, shape in expected.items():
            if node_id in nodes and nodes[node_id].shape != shape:
                errors.append(f"{graph_id}.{node_id}: shape={nodes[node_id].shape!r}，应为 {shape!r}")

    for i in range(f["encoder_layers"]):
        encoder_hidden = f"[B,{f['source_positions']},{f['d_model']}]"
        check_shapes(f"encoder_block_{i}", {
            "input": encoder_hidden,
            "residual1": encoder_hidden,
            "output": encoder_hidden,
        })
        check_shapes(f"encoder_attention_{i}", {
            "input": encoder_hidden,
            "q_proj": encoder_hidden,
            "k_proj": encoder_hidden,
            "v_proj": encoder_hidden,
            "scores": f"[B,{f['encoder_heads']},{f['source_positions']},{f['source_positions']}]",
            "context": encoder_hidden,
            "out_proj": encoder_hidden,
        })
        check_shapes(f"encoder_ffn_{i}", {
            "input": encoder_hidden,
            "fc1": f"[B,{f['source_positions']},{f['encoder_ffn_dim']}]",
            "gelu": f"[B,{f['source_positions']},{f['encoder_ffn_dim']}]",
            "fc2": f"[B,{f['source_positions']},{f['d_model']}]",
            "output": f"[B,{f['source_positions']},{f['d_model']}]",
        })
    for i in range(f["decoder_layers"]):
        decoder_hidden = f"[B,T,{f['d_model']}]"
        for graph_id in (f"decoder_block_{i}",):
            check_shapes(graph_id, {
                "input": decoder_hidden,
                "residual1": decoder_hidden,
                "residual2": decoder_hidden,
                "output": decoder_hidden,
            })
        check_shapes(f"decoder_ffn_{i}", {
            "input": decoder_hidden,
            "fc1": f"[B,T,{f['decoder_ffn_dim']}]",
            "gelu": f"[B,T,{f['decoder_ffn_dim']}]",
            "fc2": f"[B,T,{f['d_model']}]",
            "output": f"[B,T,{f['d_model']}]",
        })
        check_shapes(f"decoder_self_attention_{i}", {"self_kv": f["self_kv"]})
        check_shapes(f"decoder_cross_attention_{i}", {"cross_kv": f["cross_kv"]})
        for graph_id in (f"decoder_self_attention_{i}", f"decoder_cross_attention_{i}"):
            is_cross_attention = "cross_attention" in graph_id
            key_length = f["source_positions"] if is_cross_attention else "T"
            score_length = f["source_positions"] if is_cross_attention else "P+T"
            check_shapes(graph_id, {
                "input": decoder_hidden,
                "q_proj": decoder_hidden,
                "k_proj": f"[B,{key_length},{f['d_model']}]",
                "v_proj": f"[B,{key_length},{f['d_model']}]",
                "scores": f"[B,{f['decoder_heads']},T,{score_length}]",
                "context": decoder_hidden,
                "out_proj": decoder_hidden,
            })
    return errors
