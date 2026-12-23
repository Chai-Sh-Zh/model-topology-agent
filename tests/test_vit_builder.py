"""ViT graph behavior when only the configuration and framework are available."""
import json

import pytest

from model_topology_agent.agents.collector import EvidenceCollector
from model_topology_agent.agents.shape_analyzer import ShapeAnalyzer
from model_topology_agent.agents.topology_builder import RuleTopologyBuilder, UnsupportedArchitecture
from model_topology_agent.agents.validator import TopologyValidator
from model_topology_agent.hf_source import HFRepository


def _model(**updates):
    # Rectangular, grayscale and bias-free QKV to expose hard-coded base-model dimensions.
    config = dict(model_type="vit", architectures=["ViTForImageClassification"],
                  image_size=[32, 48], patch_size=[8, 16], num_channels=1, hidden_size=24,
                  num_hidden_layers=2, num_attention_heads=4, intermediate_size=40,
                  num_labels=3, qkv_bias=False)
    config.update(updates)
    repo = HFRepository("test/tiny-vit", "main", "a" * 40, ["config.json"],
                        {"config.json": json.dumps(config)})
    return EvidenceCollector().run(repo)


def test_config_only_graph_distinguishes_inference_from_verified_weights():
    model = _model()
    facts = ShapeAnalyzer().run(model.config)
    topo = RuleTopologyBuilder().run(model, {}, facts)
    assert TopologyValidator().run(topo) == []
    assert topo.confidence == "low" and any("safetensors" in s for s in topo.unresolved)
    assert model.warnings and not model.weight_index
    assert all(e.kind != "safetensors_header" for e in model.evidence)
    assert "prefill" not in facts and "decode" not in facts
    assert facts["vit"]["grid"] == [4, 3] and len(topo.graphs) == 8
    nodes = {g.id: {n.id: n for n in g.nodes} for g in topo.graphs}
    assert nodes["embeddings"]["conv"].shape == "[B,24,4,3]"
    assert nodes["root"]["encoder"].shape == "[B,13,24]"
    assert nodes["attention_1"]["k_t"].shape == "[B,4,6,13]"
    assert nodes["attention_1"]["score"].shape == "[B,4,13,13]"
    assert nodes["attention_1"]["q_proj"].parameters == ["vit.encoder.layer.1.attention.attention.query.weight"]
    assert nodes["mlp_0"]["fc1"].shape == "[B,13,40]"
    assert nodes["root"]["logits"].shape == "[B,3]"
    assert "V012" in nodes["mlp_0"]["gelu"].evidence  # ViTConfig default
    assert "V012" not in nodes["attention_1"]["q_proj"].evidence  # explicit qkv_bias
    # 3,432 embedding + 2 × 4,408 encoder + 48 final norm + 75 classifier
    assert "12,371" in topo.summary


@pytest.mark.parametrize("changes", [
    {"model_type": "other"}, {"architectures": ["ViTModel"]},
    {"architectures": ["ViTForImageClassification", "ViTModel"]},
])
def test_classifier_requires_unambiguous_architecture(changes):
    with pytest.raises(UnsupportedArchitecture):
        RuleTopologyBuilder().run(_model(**changes), {})


@pytest.mark.parametrize("changes", [
    {"image_size": [32, 47]}, {"patch_size": [0, 16]}, {"num_attention_heads": 5},
    {"num_hidden_layers": 513}, {"num_labels": None}, {"hidden_act": "relu"},
    {"auto_map": {"AutoModel": "custom.Model"}}, {"pruned_heads": {"0": [1]}},
    {"qkv_bias": "false"}, {"layer_norm_eps": 0.0}, {"attention_probs_dropout_prob": 1.1},
])
def test_unsupported_config_cannot_be_promoted_to_standard_vit(changes):
    with pytest.raises(ValueError, match="ViT"):
        RuleTopologyBuilder().run(_model(**changes), {})


def test_stale_layer_ports_rejected_even_when_shapes_match():
    model = _model()
    facts = ShapeAnalyzer().run(model.config)
    facts["vit"]["ports"]["attention_1"]["output"] = "block_0.residual_1"
    with pytest.raises(ValueError, match="shape_facts"):
        RuleTopologyBuilder().run(model, {}, facts)


def test_validator_detects_wrong_attention_scaling_even_when_graph_is_unchanged():
    topo = RuleTopologyBuilder().run(_model(), {})
    graph = next(g for g in topo.graphs if g.id == "attention_1")
    scale = next(n for n in graph.nodes if n.id == "scale")
    assert "√6" in scale.formula
    scale.formula = "S / 8"
    assert any("attention_1.scale" in error for error in TopologyValidator().run(topo))
