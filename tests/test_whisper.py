"""Offline architecture contracts for the pinned Whisper large-v3 topology."""
import json
import sys
from copy import deepcopy
from math import prod
from pathlib import Path
from xml.etree import ElementTree

import pytest

from model_topology_agent.agents.collector import EvidenceCollector
from model_topology_agent.agents.renderer import ReferenceHTMLRenderer
from model_topology_agent.agents.shape_analyzer import ShapeAnalyzer
from model_topology_agent.agents.source_analyzer import SourceAnalyzer
from model_topology_agent.agents.topology_builder import RuleTopologyBuilder
from model_topology_agent.agents.validator import TopologyValidator
from model_topology_agent.hf_source import HFRepository

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
MODEL = "openai/whisper-large-v3"
COMMIT = "06f233fe06e710322aca913c1bc4249a0d71fce1"
HEADER_SHA = "dd741168ac1d904425122f228a334f37ac990c7e19994b8e8b2156cf92e731b7"
FIXTURE = json.loads((ROOT / "tests/fixtures/whisper.json").read_text())
HEADER = json.loads((ROOT / "tests/fixtures/whisper-header.json").read_text())


def _repo(config=None, with_header=True):
    config = deepcopy(config or FIXTURE["config.json"])
    contents = {name: json.dumps(value) for name, value in FIXTURE.items()}
    contents["config.json"] = json.dumps(config)
    return HFRepository(MODEL, COMMIT, COMMIT,
                        ["config.json", "preprocessor_config.json", "generation_config.json", "model.safetensors"],
                        contents, weight_header={**deepcopy(HEADER), "commit": COMMIT} if with_header else {})


def build(config=None, with_header=True):
    model = EvidenceCollector().run(_repo(config, with_header))
    shapes = ShapeAnalyzer().run(model.config, SourceAnalyzer().run(model))
    topology = RuleTopologyBuilder().run(model, {}, shapes)
    return model, shapes, topology


def graph_map(topology):
    return {graph.id: graph for graph in topology.graphs}


def node_map(graph):
    return {node.id: node for node in graph.nodes}


def test_whisper_html_inlines_exported_svg_on_first_render_and_rerender(tmp_path):
    _, _, topology = build()
    renderer = ReferenceHTMLRenderer()
    path = tmp_path / "nested" / "custom-name.html"
    renderer.render(topology, path)
    svg = path.with_suffix(".svg").read_text(encoding="utf-8")
    root = ElementTree.fromstring(svg)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert root.find("{http://www.w3.org/2000/svg}title").text == "Whisper large-v3 模型拓扑"
    assert MODEL in svg and COMMIT[:12] in svg
    assert {"[B,128,3000]", "[B,1500,1280]", "[B,T,51866]"} <= set(root.itertext())
    page = path.read_text(encoding="utf-8")
    assert page.count(svg) == 1
    assert page.index('id="staticOverview"') < page.index(svg) < page.index('id="rootCanvas"')
    assert 'id="graphCanvas"' in page
    path.with_suffix(".svg").write_text("<svg><text>stale</text></svg>", encoding="utf-8")
    renderer.render(topology, path)
    assert path.read_text(encoding="utf-8") == page
    assert path.with_suffix(".svg").read_text(encoding="utf-8") == svg


def test_whisper_overview_rerender_refreshes_revision_and_header_evidence(tmp_path):
    model, _, topology = build()
    renderer = ReferenceHTMLRenderer()
    path = tmp_path / "refresh.html"
    renderer.render(topology, path)
    assert "已核对" in path.with_suffix(".svg").read_text(encoding="utf-8")
    model.commit = "b" * 40
    renderer.render(topology, path)
    svg = path.with_suffix(".svg").read_text(encoding="utf-8")
    assert model.commit[:12] in svg and COMMIT[:12] not in svg
    assert "1,543,490,560" not in svg and "已核对" not in svg
    assert path.read_text(encoding="utf-8").count(svg) == 1


def test_whisper_overview_uses_current_evidence_without_a_weight_header(tmp_path):
    model, _, topology = build(with_header=False)
    model.commit = "a" * 40
    model.repo_id = "demo/whisper-large-v3"
    path = tmp_path / "config-only.html"
    ReferenceHTMLRenderer().render(topology, path)
    svg = path.read_text(encoding="utf-8").split('<svg ', 1)[1].split('</svg>', 1)[0]
    assert model.repo_id in svg and model.commit[:12] in svg
    assert COMMIT[:12] not in svg
    assert "1,543,490,560" not in svg and "已核对" not in svg


def test_whisper_overview_supports_missing_optional_metadata(tmp_path):
    model, _, topology = build(with_header=False)
    model.commit = ""
    model.config.pop("preprocessor_config")
    path = tmp_path / "config-only.html"
    ReferenceHTMLRenderer().render(topology, path)
    svg = path.with_suffix(".svg").read_text(encoding="utf-8")
    assert path.read_text(encoding="utf-8").count(svg) == 1
    assert MODEL in svg and "[B,128,3000]" in svg
    assert "HF " not in svg and "已核对" not in svg


def test_whisper_inline_overview_escapes_untrusted_model_names(tmp_path):
    model, _, topology = build(with_header=False)
    model.repo_id = 'demo/<script>alert("model")</script>'
    path = tmp_path / "escaped.html"
    ReferenceHTMLRenderer().render(topology, path)
    svg = path.with_suffix(".svg").read_text(encoding="utf-8")
    assert "<script>" not in svg and "&lt;script&gt;" in svg
    assert model.repo_id in "".join(ElementTree.fromstring(svg).itertext())


def test_fixture_matches_the_fixed_whisper_large_v3_revision():
    config = FIXTURE["config.json"]
    assert config["_name_or_path"] == MODEL
    assert config["architectures"] == ["WhisperForConditionalGeneration"]
    assert config["model_type"] == "whisper"
    assert HEADER["index_file"] == "model.safetensors"
    assert HEADER["header_sha256"] == HEADER_SHA
    assert (HEADER["tensor_count"], HEADER["total_parameters"], HEADER["file_size"]) == (
        1259, 1_543_490_560, 3_087_130_976)
    assert len(HEADER["tensors"]) == 1259
    assert sum(prod(item["shape"]) for item in HEADER["tensors"].values()) == HEADER["total_parameters"]


def test_full_header_tensor_owners_and_evidence_are_accounted_for():
    model, _, topology = build()
    assert model.commit == model.weight_index["commit"] == COMMIT
    assert model.weight_index["header_sha256"] == HEADER_SHA
    assert TopologyValidator().run(topology) == []
    graphs = graph_map(topology)
    assert len(graphs) == 4 + 32 * 3 + 32 * 4
    assert {"root", "preprocessing", "encoder", "decoder_module", "encoder_block_31", "decoder_block_31",
            "decoder_cross_attention_31"} <= graphs.keys()
    refs = {e.id: e for e in model.evidence}
    assert any(e.kind == "safetensors_header" and e.id == "W001" for e in refs.values())
    all_parameter_owners = {}
    for graph in topology.graphs:
        for item in graph.nodes + graph.edges:
            assert item.evidence and set(item.evidence) <= refs.keys(), (graph.id, item)
        for node in graph.nodes:
            for name in node.parameters:
                assert name not in all_parameter_owners, f"duplicate parameter owner {name}"
                all_parameter_owners[name] = node
    assert set(all_parameter_owners) == set(HEADER["tensors"])
    for name, node in all_parameter_owners.items():
        assert node.shape or node.formula, name


def test_audio_path_shapes_encoder_memory_and_decoder_logits():
    _, facts, topology = build()
    assert facts["whisper"]["input_features"] == "[B,128,3000]"
    assert facts["whisper"]["memory"] == "[B,1500,1280]"
    graphs = graph_map(topology)
    root = node_map(graphs["root"])
    assert root["audio_input"].shape == "[B,480000]"
    assert root["preprocessing"].shape == "[B,128,3000]"
    assert root["audio_encoder"].shape == "[B,1500,1280]"
    assert root["decoder"].shape == "[B,T,1280]"
    assert root["logits"].shape == "[B,T,51866]"
    enc = node_map(graphs["encoder"])
    assert enc["input"].shape == "[B,128,3000]"
    assert enc["conv1"].shape == "[B,1280,3000]"
    assert enc["conv2"].shape == "[B,1280,1500]"
    assert enc["position"].shape == "[1500,1280] parameter → [B,1500,1280]"
    assert enc["output"].shape == "[B,1500,1280]"
    dec = node_map(graphs["decoder_module"])
    assert dec["tokens"].shape == "[B,T]"
    assert dec["position"].shape == "[B,T,1280]"
    assert dec["memory"].shape == "[B,1500,1280]"
    assert dec["output"].shape == "[B,T,51866]"
    assert dec["output"].shape == "[B,T,51866]"


def test_encoder_decoder_blocks_attention_and_ffn_semantics():
    _, facts, topology = build()
    graphs = graph_map(topology)
    enc = node_map(graphs["encoder"])
    dec = node_map(graphs["decoder_module"])
    assert facts["whisper"]["encoder_head_dim"] == facts["whisper"]["decoder_head_dim"] == 64
    for i in (0, 1, 16, 31):
        enc_block = node_map(graphs[f"encoder_block_{i}"])
        assert {"input", "ln1", "self_attn", "residual1", "ln_ffn", "ffn", "output"} <= enc_block.keys()
        enc_attn = node_map(graphs[f"encoder_attention_{i}"])
        assert {"input", "q_proj", "k_proj", "v_proj", "scores", "softmax", "context", "merge", "out_proj"} <= enc_attn.keys()
        assert all("causal" not in n.formula.lower() for n in enc_attn.values())
        enc_ffn = node_map(graphs[f"encoder_ffn_{i}"])
        assert enc_ffn["fc1"].shape == "[B,1500,5120]"
        assert enc_ffn["gelu"].shape == "[B,1500,5120]"
        dec_block = node_map(graphs[f"decoder_block_{i}"])
        assert {"input", "ln1", "self_attn", "residual1", "ln_cross", "memory", "cross_attn",
                "residual2", "ln_ffn", "ffn", "output"} <= dec_block.keys()
        self_attn = node_map(graphs[f"decoder_self_attention_{i}"])
        assert {"input", "q_proj", "k_proj", "v_proj", "scores", "mask", "softmax", "context",
                "merge", "out_proj", "self_kv"} <= self_attn.keys()
        assert "causal" in (self_attn["mask"].op + self_attn["mask"].formula + self_attn["scores"].formula).lower()
        cross = node_map(graphs[f"decoder_cross_attention_{i}"])
        assert {"input", "memory", "q_proj", "k_proj", "v_proj", "scores", "softmax", "context",
                "merge", "out_proj", "cross_kv"} <= cross.keys()
        assert cross["memory"].shape == "[B,1500,1280]"
        assert "encoder" in (cross["k_proj"].formula + cross["v_proj"].formula + cross["memory"].formula).lower()
        assert "causal" not in (cross["scores"].formula + cross["softmax"].formula).lower()
        ffn = node_map(graphs[f"decoder_ffn_{i}"])
        assert ffn["fc1"].shape == "[B,T,5120]"
        assert ffn["gelu"].shape == "[B,T,5120]"
    assert "fixed sinusoidal" in (enc["position"].formula + enc["position"].op).lower()
    assert "learned" in (dec["position"].formula + dec["position"].op).lower()
    k = node_map(graphs["encoder_attention_0"])["k_proj"]
    assert not any(name.endswith("k_proj.bias") for name in k.parameters)
    assert any(name.endswith("k_proj.weight") for name in k.parameters)


def test_cache_paths_have_different_lengths_and_audio_memory_source():
    _, facts, topology = build()
    assert facts["whisper"]["self_kv"] == "[B,20,P+T,64]"
    assert facts["whisper"]["cross_kv"] == "[B,20,1500,64]"
    graphs = graph_map(topology)
    self_graph = node_map(graphs["decoder_self_attention_0"])
    cross_graph = node_map(graphs["decoder_cross_attention_0"])
    assert self_graph["self_kv"].kind == "cache"
    assert cross_graph["cross_kv"].kind == "cache"
    assert any(edge.kind == "kv_cache" for edge in graphs["decoder_self_attention_0"].edges)
    assert any(edge.kind == "kv_cache" for edge in graphs["decoder_cross_attention_0"].edges)
    assert {("self_kv", "scores"), ("self_kv", "context")} <= {
        (edge.source, edge.target) for edge in graphs["decoder_self_attention_0"].edges
    }
    assert {("cross_kv", "scores"), ("cross_kv", "context")} <= {
        (edge.source, edge.target) for edge in graphs["decoder_cross_attention_0"].edges
    }
    assert "memory" not in self_graph
    assert "audio" in (cross_graph["cross_kv"].formula + cross_graph["cross_kv"].op).lower()


def test_output_embedding_is_tied_and_positions_are_not_the_same_kind():
    model, _, topology = build()
    assert model.config["generation_config"]["decoder_start_token_id"] == 50258
    assert model.config["preprocessor_config"]["sampling_rate"] == 16000
    graphs = graph_map(topology)
    nodes = node_map(graphs["decoder_module"])
    assert any("model.decoder.embed_tokens.weight" in n.parameters for n in nodes.values())
    assert "proj_out.weight" in nodes["projection"].formula
    assert "alias" in nodes["projection"].formula.lower() or "共享" in nodes["projection"].formula


@pytest.mark.parametrize("field,value", [
    ("d_model", 1281), ("encoder_layers", 31), ("decoder_layers", 31),
    ("encoder_attention_heads", 16), ("decoder_attention_heads", 16),
    ("encoder_ffn_dim", 4096), ("decoder_ffn_dim", 4096), ("num_mel_bins", 80),
    ("max_source_positions", 1024), ("max_target_positions", 512),
    ("activation_function", "relu"), ("scale_embedding", True),
    ("is_encoder_decoder", False), ("use_cache", False),
])
def test_non_large_v3_or_unsupported_config_is_rejected(field, value):
    config = deepcopy(FIXTURE["config.json"])
    config[field] = value
    with pytest.raises(ValueError, match="Whisper"):
        build(config)


def test_tied_embedding_mismatch_and_wrong_layer_shape_evidence_are_rejected():
    _, _, topology = build()
    graphs = graph_map(topology)
    graphs["decoder_ffn_31"].nodes[0].shape = "[B,T,4096]"
    assert any("decoder_ffn_31" in error for error in TopologyValidator().run(topology))


def test_runtime_meta_check_matches_all_safetensors_names_shapes_and_cache_flow():
    pytest.importorskip("torch")
    from whisper_runtime import check
    config = deepcopy(FIXTURE["config.json"])
    result = check(config, deepcopy(HEADER))
    assert result["passed"] and result["all_tensor_names_and_shapes_match"]
    assert result["unique_parameters"] == 1_543_490_560
    assert result["encoder"]["last_hidden_state"] == [1, 1500, 1280]
    assert result["decoder_prefill"]["self_kv"] == [1, 20, 3, 64]
    assert result["decoder_prefill"]["cross_kv"] == [1, 20, 1500, 64]
    assert result["decoder_one_token_step"]["self_kv"] == [1, 20, 4, 64]
    assert result["decoder_one_token_step"]["cross_kv"] == [1, 20, 1500, 64]
    assert result["decoder_one_token_step"]["cross_kv_reused_in_all_layers"]
