from __future__ import annotations
from ..hf_source import is_vit_classifier, is_sd3_pipeline, is_whisper_model
from .vit_shapes import vit_shapes

class ShapeAnalyzer:
    """Config + source-cue symbolic shape derivation. No concrete runtime values guessed."""
    def run(self, config: dict, source_signals: dict | None = None) -> dict:
        c = config; source_signals = source_signals or {}
        if is_whisper_model(c):
            from .whisper import whisper_shapes
            facts = whisper_shapes(c)
            events = source_signals.get("shape_events", [])
            return {
                "whisper": facts, "hidden_size": c["d_model"],
                "symbols": {"B": "batch", "T": "current decoder tokens", "P": "past decoder tokens"},
                "encoder_layers": c["encoder_layers"], "decoder_layers": c["decoder_layers"],
                "source_shape_ops": events, "source_shape_op_count": len(events),
                "unknowns": [] if c.get("preprocessor_config") else ["preprocessor_config"],
            }
        if is_sd3_pipeline(c):
            transformer = c.get("transformer_config", {})
            vae = c.get("vae_config", {})
            clip_l = c.get("clip_l_config", c.get("text_encoder_configs", {}))
            clip_g = c.get("clip_g_config", c.get("text_encoder_2_config", {}))
            t5 = c.get("t5_config", c.get("text_encoder_3_config", {}))
            heads = transformer.get("num_attention_heads", "n_heads")
            head_dim = transformer.get("attention_head_dim", "D_head")
            hidden = heads * head_dim if isinstance(heads, int) and isinstance(head_dim, int) else "D_model"
            latent_channels = transformer.get("in_channels", "C_latent")
            latent_size = transformer.get("sample_size", "H_latent")
            patch_size = transformer.get("patch_size", "P")
            grid = latent_size // patch_size if isinstance(latent_size, int) and isinstance(patch_size, int) and patch_size else "H_patch"
            image_tokens = grid * grid if isinstance(grid, int) else "N_image"
            clip_tokens = clip_l.get("max_position_embeddings", "S_clip")
            # The standard pipeline's inference default is 256. It is a runtime
            # argument, so record it explicitly as the illustrated scenario.
            t5_tokens = 256
            context_tokens = clip_tokens + t5_tokens if isinstance(clip_tokens, int) else "S_context"
            context_dim = transformer.get("joint_attention_dim", t5.get("d_model", "D_context"))
            pooled_l = clip_l.get("projection_dim", "D_clip_l")
            pooled_g = clip_g.get("projection_dim", "D_clip_g")
            pooled_dim = pooled_l + pooled_g if isinstance(pooled_l, int) and isinstance(pooled_g, int) else "D_pooled"
            vae_stages = vae.get("block_out_channels")
            vae_scale = 2 ** (len(vae_stages) - 1) if isinstance(vae_stages, list) and vae_stages else None
            image_size = latent_size * vae_scale if isinstance(latent_size, int) and vae_scale else "H_image"
            events = source_signals.get("shape_events", [])
            unknowns = [f"transformer_config.{key}" for key in ("num_attention_heads", "attention_head_dim", "sample_size", "patch_size", "in_channels", "joint_attention_dim") if key not in transformer]
            return {
                "sd3": {
                    "scenario": "square configuration sample_size illustration; batch excludes CFG duplication",
                    "latent_channels": latent_channels, "latent_size": latent_size,
                    "patch_size": patch_size, "image_tokens": image_tokens,
                    "heads": heads, "head_dim": head_dim, "hidden_size": hidden,
                    "layers": transformer.get("num_layers", "L"),
                    "clip_tokens": clip_tokens, "t5_tokens": t5_tokens,
                    "t5_tokens_source": "StableDiffusion3Pipeline.__call__ max_sequence_length default",
                    "context_tokens": context_tokens, "context_dim": context_dim,
                    "pooled_dim": pooled_dim,
                    "latent": f"[B,{latent_channels},{latent_size},{latent_size}]",
                    "image_stream": f"[B,{image_tokens},{hidden}]",
                    "context_input": f"[B,{context_tokens},{context_dim}]",
                    "context_stream": f"[B,{context_tokens},{transformer.get('caption_projection_dim', hidden)}]",
                    "pooled": f"[B,{pooled_dim}]",
                    "vae_scale_factor": vae_scale,
                    "image": f"[B,{vae.get('out_channels', 'C_image')},{image_size},{image_size}]",
                },
                "symbols": {"B": "batch before optional CFG duplication"},
                "hidden_size": hidden, "query_heads": heads, "head_dim": head_dim,
                "layers": transformer.get("num_layers", "L"),
                "source_shape_ops": events, "source_shape_op_count": len(events),
                "unknowns": unknowns,
            }
        if is_vit_classifier(c):
            facts = vit_shapes(c)
            events = source_signals.get("shape_events", [])
            return {
                "vit": facts, "symbols": {"B": "batch"}, "source_shape_ops": events,
                "source_shape_op_count": len(events), "unknowns": [],
                "hidden_size": facts["hidden_size"], "query_heads": facts["heads"],
                "head_dim": facts["head_dim"], "layers": facts["layers"],
                "intermediate_size": facts["intermediate_size"],
            }
        hidden = c.get("hidden_size", "H")
        qh = c.get("num_attention_heads", c.get("num_heads", "n_q"))
        kvh = c.get("num_key_value_heads", c.get("num_kv_heads", qh))
        if "head_dim" in c: hd = c["head_dim"]
        elif isinstance(hidden, int) and isinstance(qh, int) and qh and hidden % qh == 0: hd = hidden // qh
        else: hd = "D"
        attn_inner = qh * hd if isinstance(qh, int) and isinstance(hd, int) else f"{qh}×{hd}"
        vocab = c.get("vocab_size", "V")
        inter = c.get("intermediate_size", c.get("ffn_hidden_size", "I"))
        moe_inter = c.get("moe_intermediate_size")
        shared_inter = c.get("shared_expert_intermediate_size", moe_inter)
        layers = c.get("num_hidden_layers", c.get("num_layers", "L"))
        experts = c.get("num_local_experts", c.get("n_routed_experts", c.get("num_experts", None)))
        topk = c.get("num_experts_per_tok", c.get("num_experts_per_token", c.get("moe_top_k", None)))
        shared_experts = c.get("n_shared_experts")
        first_k_dense = c.get("first_k_dense_replace", 0)
        routed_scale = c.get("routed_scaling_factor")
        use_gated_attn = bool(c.get("use_gated_attention"))
        qk_nope = c.get("qk_nope_head_dim"); qk_rope = c.get("qk_rope_head_dim"); vdim = c.get("v_head_dim", hd)
        mla_rank = c.get("kv_lora_rank")
        is_encdec = c.get("is_encoder_decoder") is True
        layer_types = c.get("layer_types") or c.get("layers_block_type") or []
        vc = c.get("vision_config") if isinstance(c.get("vision_config"), dict) else {}
        tc = c.get("text_config") if isinstance(c.get("text_config"), dict) else {}
        dual_enc = None
        if vc and tc and ("projection_dim" in c or "logit_scale_init_value" in c or (c.get("model_type") or "").lower() in ("clip", "siglip", "align", "chinese_clip", "altclip")):
            img_sz = vc.get("image_size", "H_img"); patch = vc.get("patch_size", "P")
            v_h = vc.get("hidden_size", "H_v"); v_l = vc.get("num_hidden_layers", "L_v"); v_heads = vc.get("num_attention_heads", "n_v")
            v_hd = v_h // v_heads if isinstance(v_h, int) and isinstance(v_heads, int) and v_heads else "D_v"
            n_patches = (img_sz // patch) ** 2 if isinstance(img_sz, int) and isinstance(patch, int) and patch else "N_p"
            v_seq = n_patches + 1 if isinstance(n_patches, int) else "N_p+1"
            t_h = tc.get("hidden_size", "H_t"); t_l = tc.get("num_hidden_layers", "L_t"); t_heads = tc.get("num_attention_heads", "n_t")
            t_hd = t_h // t_heads if isinstance(t_h, int) and isinstance(t_heads, int) and t_heads else "D_t"
            proj = c.get("projection_dim", vc.get("projection_dim", tc.get("projection_dim", "D_proj")))
            dual_enc = {
                "enabled": True,
                "projection_dim": proj,
                "logit_scale_init_value": c.get("logit_scale_init_value"),
                "vision": {"input": f"[B_img,3,{img_sz},{img_sz}]", "patch_size": patch, "seq_len": v_seq, "hidden_size": v_h, "layers": v_l, "heads": v_heads, "head_dim": v_hd, "intermediate_size": vc.get("intermediate_size", "I_v"), "tokens": f"[B_img,{v_seq},{v_h}]", "projected": f"[B_img,{proj}]"},
                "text": {"input": f"[B_txt,S_txt]", "max_position_embeddings": tc.get("max_position_embeddings", "S_max"), "vocab_size": tc.get("vocab_size", "V"), "hidden_size": t_h, "layers": t_l, "heads": t_heads, "head_dim": t_hd, "intermediate_size": tc.get("intermediate_size", "I_t"), "tokens": f"[B_txt,S_txt,{t_h}]", "projected": f"[B_txt,{proj}]"},
                "similarity_logits": "[B_img,B_txt]",
            }
        shape_events = source_signals.get("shape_events", [])
        return {
            "symbols": {"B":"batch", "S":"prompt_length", "S_q":"query_length", "S_k":"key_length", "S_ctx":"cached_context_length", "S_src":"source_length", "S_tgt":"target_length", "H":hidden, "V":vocab},
            "hidden_size":hidden,"vocab_size":vocab,"layers":layers,"query_heads":qh,"kv_heads":kvh,"head_dim":hd,"attn_inner_dim":attn_inner,"intermediate_size":inter,"moe_intermediate_size":moe_inter,
            "prefill":{"input":"[B,S]","embedding":f"[B,S,{hidden}]","q":f"[B,{qh},S,{hd}]","k":f"[B,{kvh},S,{hd}]","v":f"[B,{kvh},S,{hd}]","scores":f"[B,{qh},S,S]","context":f"[B,S,{qh}×{hd}]","ffn":f"[B,S,{inter}]"},
            "decode":{"input":"[B,1]","embedding":f"[B,1,{hidden}]","q":f"[B,{qh},1,{hd}]","k_cache":f"[B,{kvh},S_ctx+1,{hd}]","v_cache":f"[B,{kvh},S_ctx+1,{hd}]","scores":f"[B,{qh},1,S_ctx+1]","context":f"[B,1,{qh}×{hd}]","ffn":f"[B,1,{inter}]"},
            "equations":[
                {"name":"Q/K/V projection","equation":f"[B,S,{hidden}] × [{attn_inner},{hidden}] → [B,{qh},S,{hd}] (Q); KV uses Hkv={kvh}" + (" ; use_gated_attention=true adds Gate branch" if use_gated_attn else "")},
                {"name":"Attention scores","equation":f"[B,Hq,Sq,D] × [B,Hkv,D,Sk] → [B,Hq,Sq,Sk]; GQA requires KV head broadcast/group mapping when Hq ≠ Hkv"},
                {"name":"Attention context","equation":f"[B,Hq,Sq,Sk] × [B,Hkv,Sk,Dv] → [B,Hq,Sq,Dv]; O-proj [{attn_inner} → {hidden}]"},
                {"name":"Gated FFN","equation":f"Dense [B,S,{hidden}] → Gate/Up [B,S,{inter}] → Down [B,S,{hidden}]" + (f" ; MoE Expert [B,S,{moe_inter}]" if moe_inter is not None else "")},
            ],
            "gated_attention":{"enabled":use_gated_attn,"attn_inner_dim":attn_inner,"gate_shape":f"[B,S_q,{attn_inner}]" if use_gated_attn else None},
            "mla":{"kv_lora_rank":mla_rank,"q_lora_rank":c.get("q_lora_rank"),"qk_nope_head_dim":qk_nope,"qk_rope_head_dim":qk_rope,"v_head_dim":vdim,
                   "compressed_kv":f"[B,S,{mla_rank}]" if mla_rank is not None else None,
                   "qk_head":f"[{qk_nope}+{qk_rope}]" if qk_nope is not None and qk_rope is not None else None},
            "hybrid":{"layer_types":layer_types,"layer_type_counts":{str(x):list(map(str,layer_types)).count(str(x)) for x in dict.fromkeys(map(str,layer_types))},"sliding_window":c.get("sliding_window")},
            "encoder_decoder":{"enabled":is_encdec,"encoder_layers":c.get("num_layers",c.get("num_hidden_layers","L_enc")),"decoder_layers":c.get("num_decoder_layers",c.get("num_layers","L_dec")),"encoder_input":"[B,S_src]","encoder_hidden":f"[B,S_src,{hidden}]","decoder_input":"[B,S_tgt]","cross_attention":f"Q=[B,{qh},S_tgt,{hd}]; K/V=[B,{kvh},S_src,{hd}]"},
            "moe":{"experts":experts,"top_k":topk,"shared_experts":shared_experts,"dense_intermediate_size":inter,"moe_intermediate_size":moe_inter,"shared_expert_intermediate_size":shared_inter,"first_k_dense_replace":first_k_dense,"routed_scaling_factor":routed_scale,"expert_ffn":f"[B,S,{moe_inter}]" if moe_inter is not None else None},
            "dual_encoder":dual_enc,
            "source_shape_ops":shape_events,
            "source_shape_op_count":len(shape_events),
            "unknowns":[k for k in ("hidden_size","num_attention_heads","vocab_size") if k not in c],
        }
