import json
import re
from collections import Counter
from ..models import ModelSpec, Evidence
from ..hf_source import HFRepository, is_vit_classifier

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


class EvidenceCollector:
    def run(self, repo: HFRepository) -> ModelSpec:
        cfg = json.loads(repo.contents["config.json"])
        arch = cfg.get("architectures") or []
        model_type = cfg.get("model_type", "")
        ev = [Evidence("config.json", "$.architectures", json.dumps(arch), "config", "E001"),
              Evidence("config.json", "$.model_type", model_type, "config", "E002")]
        for key in dict.fromkeys(CONFIG_EVIDENCE_KEYS):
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
        for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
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
        elif weight_index:
            w_idx = 0
            def add_w(locator: str, excerpt: str):
                nonlocal w_idx
                w_idx += 1
                ev.append(Evidence(weight_index["index_file"], locator, excerpt, "weight_index", f"W{w_idx:03d}"))
            add_w("$.weight_map::summary", f"tensors={weight_index['tensor_count']}, layers={weight_index['layer_count']}, embed={weight_index['has_embed_tokens']}, lm_head={weight_index['has_lm_head']}")
            if weight_index["attention_projections"]:
                add_w("$.weight_map::self_attn", ", ".join(weight_index["attention_projections"]))
            if weight_index["dense_mlp_layers"]:
                add_w("$.weight_map::dense_mlp", f"layers={weight_index['dense_mlp_layers']}, projs={weight_index['dense_mlp_projections']}")
            if weight_index["moe_layers"]:
                add_w("$.weight_map::moe", f"layers={len(weight_index['moe_layers'])}, routed_experts={weight_index['routed_expert_count']}, routed_projs={weight_index['routed_mlp_projections']}, shared={weight_index['has_shared_experts']}, router_bias={weight_index['has_router_bias']}")

        warnings = list(repo.warnings)
        if not arch:
            warnings.append("config.json 未提供 architectures；需要从源码或模型卡进一步确认")
        if is_vit_classifier(cfg):
            if not repo.weight_header and not repo.warnings:
                warnings.append("缺少可核验的 model.safetensors 头，无法核对参数名称、形状与存储类型。")
        elif not any(x.endswith(".py") for x in repo.contents):
            if weight_index:
                warnings.append("未读取到自定义 modeling*.py（可能由上游 transformers 实现）；已结合权重索引核验模块分布，Forward 执行细节仍需源码确认")
            else:
                warnings.append("未读取到自定义 modeling*.py；若模型依赖 remote code，拓扑将受限")
        return ModelSpec(repo.repo_id, repo.revision, repo.commit, arch, model_type, cfg,
                         repo.files, {k: v for k, v in repo.contents.items() if k.endswith('.py')}, ev, warnings, weight_index)
