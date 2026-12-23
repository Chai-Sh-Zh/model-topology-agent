"""Symbolic shapes and layer ports for the standard ViT classification forward."""
import math


def _positive(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"ViT {field} 必须是正整数")
    return value


def class_count(config: dict) -> int:
    """Two classes can have the same label, so label2id loses information."""
    labels = config.get("id2label")
    declared = config.get("num_labels")
    if declared is not None:
        _positive(declared, "num_labels")
    if labels is None:
        if declared is None:
            raise ValueError("ViT 分类缺少 num_labels 或连续编号的 id2label")
        return declared
    if not isinstance(labels, dict) or not labels or any(str(i) not in labels for i in range(len(labels))):
        raise ValueError("ViT id2label 需要从 0 开始连续编号")
    if declared is not None and declared != len(labels):
        raise ValueError(f"ViT num_labels={declared} 与 id2label 的 {len(labels)} 个编号冲突")
    return len(labels)


def _pair(config, key):
    value = config.get(key)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return tuple(_positive(v, key) for v in value)
    return (_positive(value, key), value)


def _ports(layers: int) -> dict:
    ports = {"embeddings": {"module": "vit.embeddings", "input": "root.pixels", "output": "block_0.input"}}
    for i in range(layers):
        prefix = f"vit.encoder.layer.{i}"
        ports[f"block_{i}"] = {
            "module": prefix,
            "input": f"block_{i-1}.output" if i else "embeddings.output",
            "output": f"block_{i+1}.input" if i+1 < layers else "root.norm",
        }
        ports[f"attention_{i}"] = {
            "module": prefix + ".attention", "input": f"block_{i}.ln1", "output": f"block_{i}.residual_1",
        }
        # ViTOutput.forward performs the second residual add. The block view
        # owns that add, so the MLP detail ends immediately after dropout.
        ports[f"mlp_{i}"] = {
            "modules": [prefix + ".intermediate", prefix + ".output"],
            "input": f"block_{i}.ln2", "output": f"block_{i}.residual_2",
        }
    return ports


def vit_shapes(config: dict) -> dict:
    height, width = _pair(config, "image_size")
    ph, pw = _pair(config, "patch_size")
    if height % ph or width % pw:
        raise ValueError("当前 ViT 适配器要求 image_size 能被 patch_size 整除")
    rows, cols = height // ph, width // pw
    patches = rows * cols
    length = patches + 1
    channels = _positive(config.get("num_channels"), "num_channels")
    hidden = _positive(config.get("hidden_size"), "hidden_size")
    layers = _positive(config.get("num_hidden_layers"), "num_hidden_layers")
    # A remote config is untrusted. Bound eager expansion to 1,538 subgraphs.
    if layers > 512:
        raise ValueError("ViT num_hidden_layers 超过 512 层的静态展开上限")
    heads = _positive(config.get("num_attention_heads"), "num_attention_heads")
    if hidden % heads:
        raise ValueError("ViT hidden_size 必须能被 num_attention_heads 整除")
    dim = hidden // heads
    inter = _positive(config.get("intermediate_size"), "intermediate_size")
    labels = class_count(config)
    if config.get("hidden_act", "gelu") != "gelu":
        raise ValueError("当前 ViT 分类适配器只支持 hidden_act=gelu")
    if config.get("pruned_heads") or config.get("auto_map"):
        raise ValueError("无法用标准 ViT 前向确认裁剪头或自定义模型的连接")
    defaults = {"layer_norm_eps": 1e-12, "hidden_dropout_prob": 0.0,
                "attention_probs_dropout_prob": 0.0, "qkv_bias": True, "hidden_act": "gelu"}
    options = {key: config.get(key, default) for key, default in defaults.items()}
    if type(options["qkv_bias"]) is not bool:
        raise ValueError("ViT qkv_bias 必须是布尔值")
    for key in ("layer_norm_eps", "hidden_dropout_prob", "attention_probs_dropout_prob"):
        value = options[key]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or (value <= 0 if key == "layer_norm_eps" else not 0 <= value <= 1)):
            raise ValueError(f"ViT {key} 无效")
    return {
        "image_size": [height, width], "patch_size": [ph, pw], "num_channels": channels,
        "grid": [rows, cols], "num_patches": patches, "seq_len": length, "layers": layers,
        "hidden_size": hidden, "heads": heads, "head_dim": dim, "intermediate_size": inter,
        "num_labels": labels, "ports": _ports(layers), **options,
        "defaulted_fields": sorted(defaults.keys() - config.keys()),
        "input": f"[B,{channels},{height},{width}]", "tokens": f"[B,{length},{hidden}]",
        "qkv": f"[B,{heads},{length},{dim}]", "scores": f"[B,{heads},{length},{length}]",
        "logits": f"[B,{labels}]",
    }
