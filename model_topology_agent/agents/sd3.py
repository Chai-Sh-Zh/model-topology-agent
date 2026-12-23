"""Static, evidence-backed SD3.5 Large inference topology."""
from __future__ import annotations

from copy import deepcopy

from ..models import Edge, Evidence, Graph, ModelSpec, Node, Topology

_DIFFUSERS = "https://github.com/huggingface/diffusers/blob/b71269675ec1b85193107a691dd35c308e46f0a5/src/diffusers/"


def _facts(model):
    c = model.config
    required = ("model_index", "transformer_config", "vae_config", "clip_l_config", "clip_g_config", "t5_config", "scheduler_config")
    if any(not isinstance(c.get(k), dict) or not c[k] for k in required):
        raise ValueError("SD3 缺少必要组件配置，无法可靠生成拓扑")
    components = dict(transformer=["diffusers", "SD3Transformer2DModel"],
                      vae=["diffusers", "AutoencoderKL"],
                      scheduler=["diffusers", "FlowMatchEulerDiscreteScheduler"],
                      text_encoder=["transformers", "CLIPTextModelWithProjection"],
                      text_encoder_2=["transformers", "CLIPTextModelWithProjection"],
                      text_encoder_3=["transformers", "T5EncoderModel"],
                      tokenizer=["transformers", "CLIPTokenizer"],
                      tokenizer_2=["transformers", "CLIPTokenizer"],
                      tokenizer_3=["transformers", "T5TokenizerFast"])
    if any(c["model_index"].get(k) != value for k, value in components.items()):
        raise ValueError("SD3 流水线组件类型与已验证架构不符")
    t, v = c["transformer_config"], c["vae_config"]
    expected = dict(_class_name="SD3Transformer2DModel", num_layers=38, num_attention_heads=38,
                    attention_head_dim=64, in_channels=16, out_channels=16, patch_size=2,
                    joint_attention_dim=4096, caption_projection_dim=2432, pooled_projection_dim=2048,
                    qk_norm="rms_norm", sample_size=128, pos_embed_max_size=192)
    if any(t.get(k) != value for k, value in expected.items()) or t.get("dual_attention_layers", []):
        raise ValueError("SD3 配置与已验证的 SD3.5 Large MMDiT 架构不符")
    vae_expected = dict(_class_name="AutoencoderKL", latent_channels=16, out_channels=3,
                        scaling_factor=1.5305, shift_factor=0.0609,
                        block_out_channels=[128, 256, 512, 512],
                        up_block_types=["UpDecoderBlock2D"] * 4, layers_per_block=2,
                        norm_num_groups=32, act_fn="silu", mid_block_add_attention=True,
                        use_post_quant_conv=False, latents_mean=None, latents_std=None)
    if any(v.get(k) != value for k, value in vae_expected.items()):
        raise ValueError("SD3 VAE 配置与已验证架构不符")
    text_expected = {
        "clip_l_config": dict(architectures=["CLIPTextModelWithProjection"], hidden_size=768,
                              num_hidden_layers=12, projection_dim=768, max_position_embeddings=77),
        "clip_g_config": dict(architectures=["CLIPTextModelWithProjection"], hidden_size=1280,
                              num_hidden_layers=32, projection_dim=1280, max_position_embeddings=77),
        "t5_config": dict(architectures=["T5EncoderModel"], d_model=4096, num_layers=24,
                          d_ff=10240, vocab_size=32128, feed_forward_proj="gated-gelu",
                          is_gated_act=True, dense_act_fn="gelu_new"),
    }
    for name, values in text_expected.items():
        if any(c[name].get(k) != value for k, value in values.items()):
            raise ValueError("SD3 文本编码器配置与已验证架构不符")
    scheduler = c["scheduler_config"]
    if any(scheduler.get(k) != value for k, value in dict(
            _class_name="FlowMatchEulerDiscreteScheduler", shift=3.0, num_train_timesteps=1000).items()):
        raise ValueError("SD3 scheduler 配置与已验证架构不符")
    scheduler_defaults = dict(use_dynamic_shifting=False, invert_sigmas=False, shift_terminal=None,
                              use_karras_sigmas=False, use_exponential_sigmas=False,
                              use_beta_sigmas=False, stochastic_sampling=False)
    if any(scheduler.get(k, value) != value for k, value in scheduler_defaults.items()):
        raise ValueError("SD3 scheduler 可选采样配置超出已验证场景")
    wi = model.weight_index
    if wi and wi.get("index_file") == "transformer/diffusion_pytorch_model.safetensors.index.json":
        if (wi.get("transformer_block_ids") != list(range(38))
                or wi.get("dual_attention_layers") != []
                or wi.get("context_output_projection_layers") != list(range(37))
                or wi.get("context_mlp_layers") != list(range(37))
                or wi.get("qk_norm_layers") != list(range(38))):
            raise ValueError("SD3 Transformer 权重索引与已验证架构不符")
    return t, v


def build_sd3(model: ModelSpec, shape_facts=None) -> Topology:
    t, v = _facts(model)
    from .shape_analyzer import ShapeAnalyzer
    s = (shape_facts or ShapeAnalyzer().run(model.config))["sd3"]
    image_shape, ctx_shape = s["image_stream"], s["context_stream"]
    n, hidden, seq = s["image_tokens"], s["hidden_size"], s["context_tokens"]
    joint = n + seq
    references = [
        ("R001", "models/transformers/transformer_sd3.py", "SD3Transformer2DModel.__init__ and forward", "38 blocks, context_pre_only in final block, patch embedding, adaptive output normalization and unpatchify"),
        ("R002", "models/attention.py", "JointTransformerBlock.forward", "Adaptive normalization, gated image/context attention residuals, LayerNorm and gated GELU MLP residuals"),
        ("R003", "models/attention_processor.py", "JointAttnProcessor2_0.__call__", "Separate image/context QKV projections, RMSNorm of Q/K, concatenated noncausal SDPA, split and output projections"),
        ("R004", "pipelines/stable_diffusion_3/pipeline_stable_diffusion_3.py", "encode_prompt and __call__", "CLIP channel concatenation, padding and T5 sequence concatenation. When CFG is enabled, concatenate negative/positive text batches and duplicate latents, run one shared transformer batch of 2B, split predictions into unconditional/text branches, combine CFG, then take one Euler step for B latents."),
        ("R005", "models/embeddings.py", "PatchEmbed and CombinedTimestepTextProjEmbeddings", "Conv2d patch projection plus cropped 2D sincos positions, sinusoidal timestep MLP plus pooled text MLP"),
        ("R006", "models/normalization.py", "AdaLayerNormZero and AdaLayerNormContinuous", "Timestep/text-conditioned shift, scale and gates"),
        ("R007", "schedulers/scheduling_flow_match_euler_discrete.py", "FlowMatchEulerDiscreteScheduler.step", "Euler flow update sample + (sigma_next - sigma) * model_output"),
        ("R008", "models/autoencoders/vae.py", "Decoder.__init__ and forward", "Input conv, mid residual/attention block, four up blocks, GroupNorm, SiLU and output conv"),
    ]
    existing = {e.id for e in model.evidence}
    model.evidence.extend(Evidence(_DIFFUSERS + path, loc, excerpt, "framework_reference", ident)
                          for ident, path, loc, excerpt in references if ident not in existing)
    evidence = {e.source: e.id for e in model.evidence if e.kind in ("config", "component_config")}
    def ev(name):
        return [evidence[name]] if name in evidence else []
    transformer_ev = ev("transformer/config.json") + ["R001"] + [
        e.id for e in model.evidence if e.kind == "weight_index"
        and e.source == "transformer/diffusion_pytorch_model.safetensors.index.json"]
    vae_ev = ev("vae/config.json") + ["R004", "R008"]
    graphs = []
    def node(ident, title, shape="", formula="", drill=None, refs=(), kind="op"):
        return Node(ident, title, shape, formula, "module" if drill else kind, drill, list(refs))
    def graph(ident, title, description, ns, es, parent="root", level="L2"):
        graphs.append(Graph(ident, level, title, description, ns,
                            [Edge(*e) for e in es], parent))
    def chain(ns):
        return [(a.id, b.id) for a, b in zip(ns, ns[1:])]

    root = [
        node("prompt", "Prompt / Tokenizers", "text → token IDs", "prompt, prompt_2, prompt_3", refs=["R004"], kind="input"),
        node("clip_l", "CLIP-L", "[B,77,768] + [B,768]", "12 layers · sequence hidden_states[-2] + pooled projection", "clip_l", ev("text_encoder/config.json")),
        node("clip_g", "CLIP-G", "[B,77,1280] + [B,1280]", "32 layers · sequence hidden_states[-2] + pooled projection", "clip_g", ev("text_encoder_2/config.json")),
        node("t5", "T5-XXL Encoder", "[B,256,4096]", "24 layers · default max_sequence_length=256", "t5", ev("text_encoder_3/config.json") + ["R004"]),
        node("condition", "Text Conditioning", s["context_input"] + " + " + s["pooled"], "CLIP channel concat → pad → concat with T5 tokens", "condition", ["R004"]),
        node("noise", "Current Latent z_t", s["latent"], "Gaussian initialization or previous Euler update", refs=["R004"], kind="input"),
        node("timestep", "Timestep t", "scalar → [B]", "scheduler.timesteps[i]", refs=ev("scheduler/scheduler_config.json"), kind="input"),
        node("transformer", "MMDiT × 38", image_shape + " + " + ctx_shape, "38 heads × 64 = 2432 · RMSNorm Q/K", "transformer", transformer_ev),
        node("scheduler", "FlowMatch Euler Step", s["latent"], "z_next = z_t + (sigma_next − sigma_t) * velocity", "scheduler", ev("scheduler/scheduler_config.json") + ["R007"]),
        node("sample", "Updated Latent", s["latent"], "Repeat MMDiT/Euler for all inference timesteps. Decode only after the last step", refs=["R004", "R007"]),
        node("vae", "VAE Decode", s["image"], "z / 1.5305 + 0.0609 → VAE decoder", "vae", vae_ev),
        node("image", "RGB Image", s["image"], "postprocess decoded sample into output image", refs=["R004"], kind="output"),
    ]
    graph("root", "Stable Diffusion 3.5 Large", "文生图流水线。图中展开一次去噪迭代，迭代状态由文字说明表达。", root,
          [("prompt", "clip_l"), ("prompt", "clip_g"), ("prompt", "t5"), ("clip_l", "condition"),
           ("clip_g", "condition"), ("t5", "condition"), ("condition", "transformer"),
           ("noise", "transformer"), ("timestep", "transformer"), ("transformer", "scheduler"),
           ("noise", "scheduler", "residual", "current latent"), ("scheduler", "sample"),
           ("sample", "vae"), ("vae", "image")], parent=None, level="L1")
    for gid, title, key, width, layers in [("clip_l", "CLIP-L", "clip_l_config", 768, 12), ("clip_g", "CLIP-G", "clip_g_config", 1280, 32)]:
        cfg = model.config[key]
        refs = ev("text_encoder/config.json" if gid == "clip_l" else "text_encoder_2/config.json") + ["R004"]
        ns = [node("ids", "Token IDs", "[B,77]", "CLIP tokenizer, max_length=77", refs=refs, kind="input"),
              node("embedding", "Token + Position Embed", f"[B,77,{width}]", f"vocab={cfg['vocab_size']} + learned positions", refs=refs),
              node("encoder", f"Causal Encoder × {layers}", f"[B,77,{width}]", f"pre-LayerNorm self-attention + residual MLP · heads={cfg['num_attention_heads']} · MLP={cfg['intermediate_size']} · {cfg['hidden_act']}", refs=refs),
              node("sequence", "Penultimate Hidden State", f"[B,77,{width}]", "hidden_states[-2] by default, before final LayerNorm", refs=refs, kind="output"),
              node("pool", "EOS Pool + Projection", f"[B,{width}]", "final_layer_norm(last_hidden_state) → EOS pool → text_projection", refs=refs, kind="output")]
        graph(gid, title + " Text Encoder", "文本编码器以模块和主要操作摘要展示。序列特征与池化特征具有独立输出路径。", ns,
              [("ids", "embedding"), ("embedding", "encoder"), ("encoder", "sequence"), ("encoder", "pool")])
    refs = ev("text_encoder_3/config.json") + ["R004"]
    ns = [node("ids", "Token IDs", "[B,256]", "T5 tokenizer · default max_sequence_length=256", refs=refs, kind="input"),
          node("embed", "Shared Token Embedding", "[B,256,4096]", "vocab=32128 · no absolute position embedding", refs=refs),
          node("encoder", "T5 Encoder × 24", "[B,256,4096]", "pre-RMSNorm bidirectional self-attention with relative position bias → residual → gated-GELU FFN 4096→10240→4096 → residual", refs=refs),
          node("norm", "Final RMSNorm", "[B,256,4096]", "T5 encoder final normalization", refs=refs),
          node("output", "T5 Context", "[B,256,4096]", "last_hidden_state", refs=refs, kind="output")]
    graph("t5", "T5-XXL Text Encoder", "Encoder-only 条件特征。256 是本页面示例的运行参数。", ns, chain(ns))
    ns = [node("clip_l", "CLIP-L Sequence", "[B,77,768]", "penultimate hidden state", refs=["R004"], kind="input"),
          node("clip_g", "CLIP-G Sequence", "[B,77,1280]", "penultimate hidden state", refs=["R004"], kind="input"),
          node("concat_clip", "Concat CLIP Channels", "[B,77,2048]", "cat([CLIP-L,CLIP-G], dim=-1)", refs=["R004"]),
          node("pad", "Zero Pad Channels", "[B,77,4096]", "pad channels 2048→4096", refs=["R004"]),
          node("t5", "T5 Context", "[B,256,4096]", "last_hidden_state", refs=["R004"], kind="input"),
          node("context", "Concat Sequence", "[B,333,4096]", "cat([padded_CLIP,T5], dim=-2) · 77+256=333", refs=["R004"], kind="output"),
          node("pooled_l", "Pooled CLIP-L", "[B,768]", "projected EOS pool", refs=["R004"], kind="input"),
          node("pooled_g", "Pooled CLIP-G", "[B,1280]", "projected EOS pool", refs=["R004"], kind="input"),
          node("pooled", "Concat Pooled CLIP", "[B,2048]", "cat([pooled_L,pooled_G], dim=-1)", refs=["R004"], kind="output")]
    graph("condition", "CLIP / T5 条件拼接", "上下文包含 77 个 CLIP token 和示例中的 256 个 T5 token。", ns,
          [("clip_l", "concat_clip"), ("clip_g", "concat_clip"), ("concat_clip", "pad"), ("pad", "context"), ("t5", "context"), ("pooled_l", "pooled"), ("pooled_g", "pooled")])
    ns = [node("latent", "Latent Input", s["latent"], "z_t · CFG enabled: cat([z_t,z_t], dim=0) → [2B,16,128,128]", refs=transformer_ev + ["R004"], kind="input"),
          node("patch", "Patch Projection + Position", image_shape, "Conv2d kernel=stride=2, flatten + transpose + cropped 2D sincos positions", refs=["R005"]),
          node("context_in", "Text Context", s["context_input"], "CFG enabled: cat([negative, positive], dim=0) → [2B,333,4096]", refs=["R004"], kind="input"),
          node("context", "Context Linear", ctx_shape, "Linear(4096→2432)", refs=transformer_ev),
          node("time", "Timestep + Pooled Text", "[B,2432]", "sinusoidal timestep → MLP + pooled CLIP → MLP", refs=["R005"], kind="input"),
          node("blocks", "Joint Blocks 0–36 × 37", image_shape + " + " + ctx_shape, "both image and context streams updated", "block", ["R001", "R002"]),
          node("last", "Joint Block 37", image_shape, "context_pre_only=True, returned context=None", "block_final", ["R001", "R002"]),
          node("norm", "AdaLayerNormContinuous", image_shape, "LayerNorm(x) * (1 + scale(temb)) + shift(temb)", refs=["R006"]),
          node("proj", "Output Linear", f"[B,{n},64]", "Linear(2432→2×2×16)", refs=transformer_ev),
          node("unpatch", "Unpatchify", s["latent"], "reshape + einsum + reshape", refs=["R001"]),
          node("output", "Velocity Prediction", s["latent"], "one shared Transformer call → [2B,16,128,128], chunk(2) → unconditional/text predictions. CFG off → [B,16,128,128]", refs=["R001", "R004"], kind="output")]
    graph("transformer", "MMDiT Transformer", "38 个块具有显式的最终层边界。下方层选择器可检查各层模板。", ns,
          [("latent", "patch"), ("context_in", "context"), ("patch", "blocks"), ("context", "blocks"), ("time", "blocks"), ("time", "last"), ("time", "norm"), ("blocks", "last"), ("last", "norm"), ("norm", "proj"), ("proj", "unpatch"), ("unpatch", "output")])
    for final in (False, True):
        ns = [node("image", "Image Stream", image_shape, "x", refs=["R002"], kind="input"),
              node("context", "Context Stream", ctx_shape, "c", refs=["R002"], kind="input"),
              node("temb", "Timestep/Text Condition", "[B,2432]", "temb", refs=["R002"], kind="input"),
              node("ada_img", "Image AdaLN-Zero", image_shape, "SiLU(temb) → Linear gives shift/scale/gates for attention and MLP", refs=["R002", "R006"]),
              node("ada_ctx", "Context AdaLNContinuous" if final else "Context AdaLN-Zero", ctx_shape, "context_pre_only=True uses continuous AdaLN" if final else "independent context shift/scale/gates", refs=["R002", "R006"]),
              node("joint", "Joint Attention", image_shape if final else image_shape + " + " + ctx_shape, "separate image/context QKV → RMSNorm Q/K → concatenate → noncausal SDPA → split → projection", "attention_final" if final else "attention", ["R003"]),
              node("image_res", "Image Attention Residual", image_shape, "x1 = x + gate_msa * attention_image", refs=["R002"]),
              node("image_norm", "Image LayerNorm + Modulation", image_shape, "u = LN(x1) * (1 + scale_mlp) + shift_mlp", refs=["R002"]),
              node("image_mlp", "Image GELU MLP", image_shape, "Linear(2432→9728) → GELU(tanh approximation) → Linear(9728→2432)", refs=["R002"]),
              node("image_out", "Image Block Output", image_shape, "x_out = x1 + gate_mlp * MLP(u)", refs=["R002"], kind="output")]
        es = [("image", "ada_img"), ("context", "ada_ctx"), ("temb", "ada_img"), ("temb", "ada_ctx"),
              ("ada_img", "joint"), ("ada_ctx", "joint"), ("joint", "image_res"), ("image", "image_res", "residual"),
              ("image_res", "image_norm"), ("image_norm", "image_mlp"), ("image_res", "image_out", "residual"), ("image_mlp", "image_out")]
        if not final:
            ns += [node("context_res", "Context Attention Residual", ctx_shape, "c1 = c + c_gate_msa * attention_context", refs=["R002"]),
                   node("context_norm", "Context LayerNorm + Modulation", ctx_shape, "v = LN(c1) * (1 + c_scale_mlp) + c_shift_mlp", refs=["R002"]),
                   node("context_mlp", "Context GELU MLP", ctx_shape, "Linear(2432→9728) → GELU(tanh approximation) → Linear(9728→2432)", refs=["R002"]),
                   node("context_out", "Context Block Output", ctx_shape, "c_out = c1 + c_gate_mlp * MLP(v)", refs=["R002"], kind="output")]
            es += [("joint", "context_res"), ("context", "context_res", "residual"), ("context_res", "context_norm"), ("context_norm", "context_mlp"), ("context_mlp", "context_out"), ("context_res", "context_out", "residual")]
        graph("block_final" if final else "block", "Joint Block 37" if final else "Joint Blocks 0–36",
              "context_pre_only=True，context 仍参与联合 Q/K/V，丢弃 context 输出且省略 context MLP。" if final else "图像与文本上下文双流共同注意力，各自更新残差和 MLP。", ns, es, parent="transformer", level="L3")
    ns = [node("image", "Normalized Image Tokens", image_shape, "image AdaLN output", refs=["R003"], kind="input"),
          node("context", "Normalized Context Tokens", ctx_shape, "context AdaLN output", refs=["R003"], kind="input"),
          node("image_qkv", "Image Q/K/V Projections", f"3 × [B,38,{n},64]", "to_q / to_k / to_v → reshape → transpose", refs=["R003"]),
          node("context_qkv", "Context Q/K/V Projections", f"3 × [B,38,{seq},64]", "add_q_proj / add_k_proj / add_v_proj → reshape → transpose", refs=["R003"]),
          node("image_norm", "Image Q/K RMSNorm", f"Q,K [B,38,{n},64]", "RMSNorm over head_dim=64. V passes unchanged", refs=["R003"]),
          node("context_norm", "Context Q/K RMSNorm", f"Q,K [B,38,{seq},64]", "independent RMSNorm of context Q/K. V passes unchanged", refs=["R003"]),
          node("concat", "Concatenate Image + Context", f"Q,K,V [B,38,{joint},64]", "cat(image,context, dim=2)", refs=["R003"]),
          node("sdpa", "Joint Bidirectional SDPA", f"[B,38,{joint},64]", "scaled_dot_product_attention(Q,K,V, dropout_p=0, is_causal=False)", refs=["R003"]),
          node("merge", "Transpose + Merge Heads", f"[B,{joint},2432]", "transpose(1,2) → reshape", refs=["R003"]),
          node("split", "Split Image / Context", image_shape + " + " + ctx_shape, "split along sequence at image token count", refs=["R003"]),
          node("image_out", "Image Output Projection", image_shape, "to_out Linear(2432→2432) + Dropout(p=0)", refs=["R003"], kind="output"),
          node("context_out", "Context Output Projection", ctx_shape, "to_add_out Linear(2432→2432) in blocks 0–36", refs=["R003"], kind="output")]
    graph("attention", "MMDiT Joint Attention", "Q/K RMSNorm 在拼接之前分别作用于图像和文本。所有 query 可关注全部图像与文本 token。", ns,
          [("image", "image_qkv"), ("context", "context_qkv"), ("image_qkv", "image_norm"), ("context_qkv", "context_norm"), ("image_norm", "concat"), ("context_norm", "concat"), ("concat", "sdpa"), ("sdpa", "merge"), ("merge", "split"), ("split", "image_out"), ("split", "context_out")], parent="block", level="L4")
    attention = graphs[-1]
    final_nodes = deepcopy([n for n in attention.nodes if n.id != "context_out"])
    next(n for n in final_nodes if n.id == "split").formula += ". Discard context result, omit to_add_out"
    graph("attention_final", "Joint Attention · Final Block 37",
          "最终块保留 context Q/K/V 与联合注意力，省略文本输出投影，随后丢弃文本注意力结果。",
          final_nodes, [(e.source, e.target, e.kind, e.label) for e in attention.edges if e.target != "context_out"],
          parent="block_final", level="L4")
    ns = [node("velocity", "Velocity Model Output", s["latent"], "v_t = transformer(z_t,t,conditioning)", refs=["R007"], kind="input"),
          node("latent", "Current Latent z_t", s["latent"], "current sample", refs=["R007"], kind="input"),
          node("cfg", "Optional CFG", s["latent"], "chunked Transformer output: v_uncond + guidance_scale * (v_text − v_uncond) → one velocity [B,16,128,128]. CFG off uses the direct [B,...] prediction", refs=["R004"]),
          node("schedule", "Shifted Sigma Schedule", "num_inference_steps + 1", "FlowMatchEulerDiscreteScheduler · shift=3.0 · num_train_timesteps=1000", refs=ev("scheduler/scheduler_config.json") + ["R007"], kind="input"),
          node("euler", "Euler Update", s["latent"], "z_next = z_t + (sigma_next − sigma_t) * v", refs=["R007"]),
          node("next", "Next / Final Latent", s["latent"], "repeat next timestep or decode final latent", refs=["R004", "R007"], kind="output")]
    graph("scheduler", "FlowMatch Euler Sampling", "示意标准确定性 Euler 步。采样步数与 CFG guidance_scale 是运行参数。", ns,
          [("velocity", "cfg"), ("cfg", "euler"), ("latent", "euler"), ("schedule", "euler"), ("euler", "next")])
    ns = [node("latent", "Final Latent", s["latent"], "sampling output", refs=vae_ev, kind="input"),
          node("scale", "Undo Latent Scale / Shift", s["latent"], "z_decoder = z / 1.5305 + 0.0609", refs=vae_ev),
          node("conv", "Input Conv 3×3", f"[B,512,{s['latent_size']},{s['latent_size']}]", "16→512 channels", refs=vae_ev),
          node("mid", "Mid Residual / Attention", f"[B,512,{s['latent_size']},{s['latent_size']}]", "ResNet → spatial self-attention → ResNet", refs=vae_ev)]
    channels = [512, 512, 256, 128]
    size = s["latent_size"]
    for i, ch in enumerate(channels):
        if i < 3:
            size *= 2
        ns.append(node(f"up{i}", f"Up Decoder Block {i}", f"[B,{ch},{size},{size}]", "3 ResNet blocks" + (" + 2× nearest upsample + conv" if i < 3 else " · final block"), refs=vae_ev))
    ns += [node("out", "GroupNorm + SiLU + Conv", s["image"], "32 groups → SiLU → Conv3×3(128→3)", refs=vae_ev),
           node("rgb", "Decoded RGB Sample", s["image"], "image postprocessing follows decoder", refs=vae_ev, kind="output")]
    graph("vae", "AutoencoderKL VAE Decoder", "16 通道 latent 经四个上采样阶段解码，前三个阶段各提升 2 倍分辨率。", ns, chain(ns))
    assumptions = ["形状示例为 1024×1024 输出，T5 max_sequence_length=256，B 表示 CFG 复制之前的批量大小。",
                   "38 层 MMDiT 使用两类共享结构模板，层选择器记录层索引。逐层权重独立。",
                   ("配置明确声明 dual_attention_layers 为空集合。" if "dual_attention_layers" in t else
                    "配置未声明 dual_attention_layers，遵循 Diffusers 默认空集合。"),
                   "只读取元数据与参考源码，不下载权重张量，不执行 Hugging Face 模型仓库代码。"]
    if model.weight_index.get("index_file") == "transformer/diffusion_pytorch_model.safetensors.index.json":
        assumptions.append("已读取 Transformer 权重索引，38 层均无 attn2 分支，只有第 0–36 层含文本输出投影和文本 MLP。索引只提供名称与分片映射，不包含张量形状。")
    else:
        assumptions.append("未读取 Transformer 权重索引，未执行参数名称与分片映射交叉验证。")
    unresolved = ["本图为配置与参考实现推导的静态拓扑。实际输出分辨率、T5 长度、步数和 CFG 可由运行参数改变。",
                  "CLIP/T5 编码器及 VAE ResNet 内部以主要操作摘要展示，未逐个展开其全部算子。",
                  "可选 LoRA、IP-Adapter、ControlNet、skip-layer guidance 和训练反向传播不在本页范围内。"]
    return Topology(model, "Stable Diffusion 3.5 Large · CLIP-L / CLIP-G / T5-XXL · MMDiT 38 层 · VAE", graphs, "medium", assumptions, unresolved)
