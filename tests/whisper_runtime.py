"""Compare Whisper large-v3 audit metadata to two offline Transformers meta forwards."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHA = "06f233fe06e710322aca913c1bc4249a0d71fce1"
HEADER_SHA = "dd741168ac1d904425122f228a334f37ac990c7e19994b8e8b2156cf92e731b7"


def check(config, header):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    import transformers
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    cfg = WhisperConfig.from_dict({key: value for key, value in config.items()
                                   if key not in {"generation_config", "preprocessor_config"}})
    with torch.device("meta"):
        model = WhisperForConditionalGeneration(cfg).eval()

    # state_dict contains an extra key for the tied projection. Safetensors
    # stores its shared weight under the decoder embedding's name only.
    expected = header["tensors"]
    alias = "proj_out.weight"
    assert header["header_sha256"] == HEADER_SHA
    assert set(model.state_dict()) == set(expected) | {alias} and alias not in expected
    assert model.proj_out.weight is model.model.decoder.embed_tokens.weight
    assert model.proj_out.bias is None
    assert not model.model.encoder.embed_positions.weight.requires_grad
    assert model.model.decoder.embed_positions.weight.requires_grad
    for name, tensor in model.named_parameters():
        assert list(tensor.shape) == expected[name]["shape"], name
    unique_parameters = sum(p.numel() for p in model.parameters())
    assert unique_parameters == header["total_parameters"] == 1_543_490_560
    assert len(expected) == header["tensor_count"] == 1259

    observations = {}

    def record(name):
        def hook(_module, _inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            observations.setdefault(name, []).append(list(value.shape))
        return hook

    # Observe all layers. K/V projections should run only once per layer for
    # cross-attention, and twice per layer for causal self-attention.
    for name in ("encoder.conv1", "encoder.conv2", "encoder.layer_norm", "decoder.layer_norm"):
        model.model.get_submodule(name).register_forward_hook(record(name))
    for i in range(32):
        for name in (f"encoder.layers.{i}", f"decoder.layers.{i}"):
            model.model.get_submodule(name).register_forward_hook(record(name))
            model.model.get_submodule(name + ".fc1").register_forward_hook(record(name + ".fc1"))
        for attn in ("self_attn", "encoder_attn"):
            for proj in ("q_proj", "k_proj", "v_proj"):
                name = f"decoder.layers.{i}.{attn}.{proj}"
                model.model.get_submodule(name).register_forward_hook(record(name))

    def check_cache(cache, length):
        for branch, size in ((cache.self_attention_cache, length), (cache.cross_attention_cache, 1500)):
            assert len(branch.layers) == 32
            for layer in branch.layers:
                assert list(layer.keys.shape) == list(layer.values.shape) == [1, 20, size, 64]
        return {"self_kv": list(cache.self_attention_cache.layers[0].keys.shape),
                "cross_kv": list(cache.cross_attention_cache.layers[0].keys.shape)}

    features = torch.empty((1, 128, 3000), device="meta")
    ids = torch.ones((1, 3), dtype=torch.long, device="meta")
    with torch.no_grad():
        prefill = model(input_features=features, decoder_input_ids=ids, use_cache=True)
    assert list(prefill.encoder_last_hidden_state.shape) == [1, 1500, 1280]
    assert list(prefill.logits.shape) == [1, 3, 51866]
    cache = prefill.past_key_values
    prefill_shapes = check_cache(cache, 3)
    audio_kv = [(layer.keys, layer.values) for layer in cache.cross_attention_cache.layers]
    with torch.no_grad():
        decode = model(decoder_input_ids=ids[:, -1:], encoder_outputs=(prefill.encoder_last_hidden_state,),
                       past_key_values=cache, use_cache=True)
    assert list(decode.logits.shape) == [1, 1, 51866]
    decode_shapes = check_cache(decode.past_key_values, 4)
    for (k, v), layer in zip(audio_kv, decode.past_key_values.cross_attention_cache.layers):
        assert k is layer.keys and v is layer.values

    encoder_states = [[1, 1500, 1280]]
    decoder_states = [[1, 3, 1280], [1, 1, 1280]]
    assert observations["encoder.conv1"] == [[1, 1280, 3000]]
    assert observations["encoder.conv2"] == [[1, 1280, 1500]]
    assert observations["encoder.layer_norm"] == encoder_states
    assert observations["decoder.layer_norm"] == decoder_states
    for i in range(32):
        assert observations[f"encoder.layers.{i}"] == encoder_states
        assert observations[f"encoder.layers.{i}.fc1"] == [[1, 1500, 5120]]
        assert observations[f"decoder.layers.{i}"] == decoder_states
        assert observations[f"decoder.layers.{i}.fc1"] == [[1, 3, 5120], [1, 1, 5120]]
        for proj in ("q_proj", "k_proj", "v_proj"):
            assert observations[f"decoder.layers.{i}.self_attn.{proj}"] == decoder_states
            assert observations[f"decoder.layers.{i}.encoder_attn.{proj}"] == (
                decoder_states if proj == "q_proj" else encoder_states)

    return {
        "passed": True,
        "mode": "offline meta tensors",
        "header_sha256": header["header_sha256"],
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "unique_parameters": unique_parameters,
        "safetensors_tensor_count": len(expected),
        "all_tensor_names_and_shapes_match": True,
        "shared_weight": ["proj_out.weight", "model.decoder.embed_tokens.weight"],
        "encoder": {"layers": 32, "input_features": list(features.shape),
                    "last_hidden_state": list(prefill.encoder_last_hidden_state.shape),
                    "conv1": observations["encoder.conv1"][0], "conv2": observations["encoder.conv2"][0]},
        "decoder_prefill": {"layers": 32, "input_ids": list(ids.shape),
                            "logits": list(prefill.logits.shape), **prefill_shapes},
        "decoder_one_token_step": {"layers": 32, "encoder_recomputed": False,
                                   "cross_kv_reused_in_all_layers": True,
                                   "logits": list(decode.logits.shape), **decode_shapes},
        "limitations": ["Checks module structure, tensor shapes and cache reuse. "
                        "No pretrained values were loaded and recognition quality was not evaluated."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ROOT / "out/whisper-large-v3.audit.json")
    parser.add_argument("--output", type=Path, default=ROOT / "out/whisper-runtime.json")
    args = parser.parse_args()
    audit_bytes = args.audit.read_bytes()
    audit = json.loads(audit_bytes)
    model = audit["topology"]["model"]
    assert audit["validation_errors"] == []
    assert model["repo_id"] == "openai/whisper-large-v3"
    assert model["commit"] == model["weight_index"]["commit"] == SHA
    result = check(model["config"], model["weight_index"])
    result.update(repo_id=model["repo_id"], commit=model["commit"],
                  audit_sha256=hashlib.sha256(audit_bytes).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
