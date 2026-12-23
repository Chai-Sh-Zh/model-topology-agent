import hashlib
import json
import re
from collections import Counter
from ..models import ModelSpec, Evidence
from ..hf_source import HFRepository, is_vit_classifier, is_sd3_pipeline, is_whisper_model

CONFIG_EVIDENCE_KEYS = (
    "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
    "num_kv_heads", "num_heads", "head_dim", "intermediate_size",
    "moe_intermediate_size", "shared_expert_intermediate_size", "vocab_size",
    "max_position_embeddings", "num_local_experts", "n_routed_experts", "num_experts",
    "num_experts_per_tok", "num_experts_per_token", "n_shared_experts",
    "first_k_dense_replace", "moe_layer_freq", "routed_scaling_factor",
    "use_gated_attention", "rope_theta", "hidden_act", "rms_norm_eps",
    "tie_word_embeddings", "is_encoder_decoder", "num_layers", "num_decoder_layers",
    "kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
    "v_head_dim", "sliding_window", "layer_types", "layers_block_type",
    "vision_config", "visual_config", "audio_config", "video_config", "text_config",
    "projection_dim", "logit_scale_init_value",
    "image_size", "patch_size", "num_channels", "qkv_bias", "layer_norm_eps",
    "hidden_dropout_prob", "attention_probs_dropout_prob", "num_labels", "transformers_version",
)

WHISPER_EVIDENCE_KEYS = (
    "d_model", "num_mel_bins", "encoder_layers", "decoder_layers", "encoder_attention_heads",
    "decoder_attention_heads", "encoder_ffn_dim", "decoder_ffn_dim", "activation_function",
    "max_source_positions", "max_target_positions", "scale_embedding", "use_cache",
    "decoder_start_token_id", "eos_token_id", "dropout", "attention_dropout", "activation_dropout",
)


def _summarize_weight_index(name: str, raw: str) -> dict:
    try:
        data = json.loads(raw)
    except Exception:
        return {}
    wm = data.get("weight_map")
    if not isinstance(wm, dict) or not wm:
        return {}
    layers_dense = set()
    layers_moe = set()
    all_layers = set()
    expert_ids = set()
    attn_projs = set()
    dense_mlp_projs = set()
    shared_mlp_projs = set()
    routed_mlp_projs = set()
    has_embed = False
    has_lm_head = False
    has_shared = False
    has_router_bias = False
    for tensor_name in wm:
        low = tensor_name.lower()
        if "embed_tokens" in low or low.endswith("wte.weight"):
            has_embed = True
        if low == "lm_head.weight" or low.endswith(".lm_head.weight"):
            has_lm_head = True
        m_layer = re.search(r"(?:^|\.)layers\.(\d+)\.(.+)$", tensor_name)
        if not m_layer:
            continue
        layer_idx = int(m_layer.group(1))
        tail = m_layer.group(2)
        all_layers.add(layer_idx)
        if tail.startswith("self_attn."):
            parts = tail.split(".")
            if len(parts) >= 2:
                attn_projs.add(parts[1])
        m_exp = re.search(r"experts\.(\d+)\.([^.]+)\.", tail)
        if m_exp:
            layers_moe.add(layer_idx)
            expert_ids.add(int(m_exp.group(1)))
            routed_mlp_projs.add(m_exp.group(2))
        elif "shared_expert" in tail:
            has_shared = True
            layers_moe.add(layer_idx)
            m_sh = re.search(r"shared_experts?\.([^.]+)\.", tail)
            if m_sh:
                shared_mlp_projs.add(m_sh.group(1))
        elif tail.startswith("mlp.gate."):
            layers_moe.add(layer_idx)
            if "bias" in tail:
                has_router_bias = True
        elif tail.startswith("mlp."):
            parts = tail.split(".")
            if len(parts) >= 2 and parts[1] in ("gate_proj", "up_proj", "down_proj", "gate_up_proj"):
                layers_dense.add(layer_idx)
                dense_mlp_projs.add(parts[1])
    layers_dense -= layers_moe
    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    return {
        "index_file": name,
        "tensor_count": len(wm),
        "total_size": meta.get("total_size"),
        "has_embed_tokens": has_embed,
        "has_lm_head": has_lm_head,
        "layer_count": len(all_layers),
        "dense_mlp_layers": sorted(layers_dense),
        "moe_layers": sorted(layers_moe),
        "routed_expert_count": len(expert_ids),
        "has_shared_experts": has_shared,
        "has_router_bias": has_router_bias,
        "attention_projections": sorted(attn_projs),
        "dense_mlp_projections": sorted(dense_mlp_projs),
        "shared_mlp_projections": sorted(shared_mlp_projs),
        "routed_mlp_projections": sorted(routed_mlp_projs),
    }


def _summarize_sd3_weight_index(name: str, raw: str) -> dict:
    """Summarize names from the transformer index without loading tensors."""
    try:
        data = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError("SD3 Transformer 权重索引不是有效 JSON") from exc
    weights = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weights, dict) or not weights or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in weights.items()):
        raise ValueError("SD3 Transformer 权重索引 weight_map 无效")
    summary = _summarize_weight_index(name, raw)
    layers, dual, context_out, context_mlp = set(), set(), set(), set()
    qk_norms = {}
    required_norms = {"attn.norm_q.weight", "attn.norm_k.weight",
                      "attn.norm_added_q.weight", "attn.norm_added_k.weight"}
    for key in weights:
        match = re.fullmatch(r"transformer_blocks\.(\d+)\.(.+)", key)
        if not match:
            continue
        layer, tail = int(match.group(1)), match.group(2)
        layers.add(layer)
        if tail.startswith("attn2."):
            dual.add(layer)
        if tail.startswith("attn.to_add_out."):
            context_out.add(layer)
        if tail.startswith("ff_context."):
            context_mlp.add(layer)
        if tail in required_norms:
            qk_norms.setdefault(layer, set()).add(tail)
    summary.update(layer_count=len(layers), transformer_block_ids=sorted(layers),
                   dual_attention_layers=sorted(dual), context_output_projection_layers=sorted(context_out),
                   context_mlp_layers=sorted(context_mlp),
                   qk_norm_layers=sorted(k for k, v in qk_norms.items() if v == required_norms))
    return summary


class EvidenceCollector:
    def run(self, repo: HFRepository) -> ModelSpec:
        config_name = "config.json" if "config.json" in repo.contents else "model_index.json"
        cfg = json.loads(repo.contents[config_name])
        if is_sd3_pipeline(cfg):
            component_names = {
                "model_index": "model_index.json", "scheduler_config": "scheduler/scheduler_config.json",
                "transformer_config": "transformer/config.json", "vae_config": "vae/config.json",
                "text_encoder_configs": "text_encoder/config.json", "text_encoder_2_config": "text_encoder_2/config.json",
                "text_encoder_3_config": "text_encoder_3/config.json",
            }
            cfg = {**cfg}
            for key, name in component_names.items():
                if name in repo.contents:
                    cfg[key] = json.loads(repo.contents[name])
            cfg["model_type"] = "stable_diffusion_3"
            cfg["architectures"] = ["StableDiffusion3Pipeline"]
            cfg["clip_l_config"] = cfg.get("text_encoder_configs", {})
            cfg["clip_g_config"] = cfg.get("text_encoder_2_config", {})
            cfg["t5_config"] = cfg.get("text_encoder_3_config", {})
        arch = cfg.get("architectures") or ([cfg.get("_class_name")] if cfg.get("_class_name") else [])
        model_type = cfg.get("model_type", "")
        if is_whisper_model(cfg):
            cfg = dict(cfg)
            for key in ("generation_config", "preprocessor_config"):
                cfg.pop(key, None)
                name = key + ".json"
                if name in repo.contents:
                    cfg[key] = json.loads(repo.contents[name])
                    if not isinstance(cfg[key], dict):
                        raise ValueError(f"{name} 需要 JSON 对象")
        ev = ([Evidence(config_name, "$._class_name", cfg["_class_name"], "config", "E001")]
              if is_sd3_pipeline(cfg) else
              [Evidence(config_name, "$.architectures", json.dumps(arch), "config", "E001"),
               Evidence(config_name, "$.model_type", model_type, "config", "E002")])
        # SD3 is a Diffusers pipeline.  Keep component configuration provenance
        # explicit so renderer nodes can point to the exact JSON file that backs
        # each encoder, scheduler, transformer, and VAE fact.
        if is_sd3_pipeline(cfg):
            component_evidence = (
                ("text_encoder/config.json", "clip_l_config"),
                ("text_encoder_2/config.json", "clip_g_config"),
                ("text_encoder_3/config.json", "t5_config"),
                ("scheduler/scheduler_config.json", "scheduler_config"),
                ("vae/config.json", "vae_config"),
                ("transformer/config.json", "transformer_config"),
            )
            for name, key in component_evidence:
                if key in cfg:
                    ev.append(Evidence(name, "$", json.dumps(cfg[key], ensure_ascii=False), "component_config", f"E{len(ev)+1:03d}"))
        keys = CONFIG_EVIDENCE_KEYS
        if is_whisper_model(cfg):
            keys += WHISPER_EVIDENCE_KEYS
            for key in ("preprocessor_config", "generation_config"):
                if key in cfg:
                    ev.append(Evidence(key + ".json", "$", json.dumps(cfg[key], ensure_ascii=False),
                                       "component_config", f"E{len(ev)+1:03d}"))
        for key in dict.fromkeys(keys):
            if key in cfg:
                ev.append(Evidence("config.json", f"$.{key}", str(cfg[key]), "config", f"E{len(ev)+1:03d}"))
        labels = cfg.get("id2label")
        if isinstance(labels, dict):
            # Distinct class IDs may share a label. The reverse map loses this information.
            contiguous = all(str(i) in labels for i in range(len(labels)))
            values = labels.values()
            if all(isinstance(value, str) for value in values):
                counts = Counter(values)
                duplicate_groups = sum(count > 1 for count in counts.values())
                label_summary = f", distinct_labels={len(counts)}, duplicate_label_groups={duplicate_groups}"
            else:
                label_summary = ""
            summary = f"entries={len(labels)}, contiguous_from_zero={contiguous}{label_summary}"
            ev.append(Evidence("config.json", "$.id2label", summary, "config", f"E{len(ev)+1:03d}"))
        if "README.md" in repo.contents:
            ev.append(Evidence("README.md", "front matter / model card", repo.contents["README.md"][:3000], "model_card", f"E{len(ev)+1:03d}"))
        for name in repo.contents:
            if name.endswith(".py"):
                ev.append(Evidence(name, "file", "自定义模型源码已读取；未执行", "source", f"E{len(ev)+1:03d}"))

        weight_index = {}
        sd3_index = "transformer/diffusion_pytorch_model.safetensors.index.json"
        if is_sd3_pipeline(cfg) and sd3_index in repo.contents:
            weight_index = _summarize_sd3_weight_index(sd3_index, repo.contents[sd3_index])
        for idx_name in (() if weight_index else ("model.safetensors.index.json", "pytorch_model.bin.index.json")):
            if idx_name in repo.contents:
                weight_index = _summarize_weight_index(idx_name, repo.contents[idx_name])
                if weight_index:
                    break
        if repo.weight_header:
            if repo.weight_header.get("commit", repo.commit) != repo.commit:
                raise ValueError("model.safetensors 头与模型配置来自不同提交")
            weight_index = {**repo.weight_header, "commit": repo.commit}
            ev.append(Evidence(
                "model.safetensors", f"bytes 8–{7 + weight_index['header_size']}",
                f"tensors={weight_index['tensor_count']}, parameters={weight_index['total_parameters']}, "
                f"header_sha256={weight_index['header_sha256']}",
                "safetensors_header", "W001",
            ))
            # This alternate precision index can corroborate names only. Use the
            # primary checkpoint header for all shapes, dtypes and byte counts.
            index_name = "model.safetensors.index.fp32.json"
            if is_whisper_model(cfg) and index_name in repo.contents:
                raw = repo.contents[index_name]
                index = json.loads(raw)
                names = index.get("weight_map") if isinstance(index, dict) else None
                if not isinstance(names, dict) or names.keys() != weight_index["tensors"].keys():
                    raise ValueError("Whisper FP32 索引与 model.safetensors 头的张量名称不一致")
                digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
                ev.append(Evidence(index_name, "$.weight_map", f"{len(names)} 个张量名与 W001 完全一致，"
                                   f"index_sha256={digest}", "weight_index", "W002"))
        elif weight_index:
            w_idx = 0
            def add_w(locator: str, excerpt: str):
                nonlocal w_idx
                w_idx += 1
                ev.append(Evidence(weight_index["index_file"], locator, excerpt, "weight_index", f"W{w_idx:03d}"))
            summary_locator = "$.weight_map" if is_sd3_pipeline(cfg) else "$.weight_map::summary"
            add_w(summary_locator, f"tensors={weight_index['tensor_count']}, layers={weight_index['layer_count']}, embed={weight_index['has_embed_tokens']}, lm_head={weight_index['has_lm_head']}")
            if is_sd3_pipeline(cfg) and weight_index.get("index_file") == sd3_index:
                add_w("$.weight_map", json.dumps({k: weight_index[k] for k in (
                    "transformer_block_ids", "dual_attention_layers", "context_output_projection_layers",
                    "context_mlp_layers", "qk_norm_layers")}, ensure_ascii=False))
            if weight_index["attention_projections"]:
                add_w("$.weight_map::self_attn", ", ".join(weight_index["attention_projections"]))
            if weight_index["dense_mlp_layers"]:
                add_w("$.weight_map::dense_mlp", f"layers={weight_index['dense_mlp_layers']}, projs={weight_index['dense_mlp_projections']}")
            if weight_index["moe_layers"]:
                add_w("$.weight_map::moe", f"layers={len(weight_index['moe_layers'])}, routed_experts={weight_index['routed_expert_count']}, routed_projs={weight_index['routed_mlp_projections']}, shared={weight_index['has_shared_experts']}, router_bias={weight_index['has_router_bias']}")

        warnings = list(repo.warnings)
        if not arch:
            warnings.append("config.json 未提供 architectures；需要从源码或模型卡进一步确认")
        if is_vit_classifier(cfg) or is_whisper_model(cfg):
            if not repo.weight_header and not repo.warnings:
                warnings.append("缺少可核验的 model.safetensors 头，无法核对参数名称、形状与存储类型。")
        elif not is_sd3_pipeline(cfg) and not any(x.endswith(".py") for x in repo.contents):
            if weight_index:
                warnings.append("未读取到自定义 modeling*.py（可能由上游 transformers 实现）；已结合权重索引核验模块分布，Forward 执行细节仍需源码确认")
            else:
                warnings.append("未读取到自定义 modeling*.py；若模型依赖 remote code，拓扑将受限")
        return ModelSpec(repo.repo_id, repo.revision, repo.commit, arch, model_type, cfg,
                         repo.files, {k: v for k, v in repo.contents.items() if k.endswith('.py')}, ev, warnings, weight_index,
                         provenance=repo.provenance)
