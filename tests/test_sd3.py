"""Offline contracts for the SD3.5 Large Diffusers pipeline topology."""
from copy import deepcopy
import io
import json
from pathlib import Path
import re

import pytest

from model_topology_agent.agents.collector import EvidenceCollector
from model_topology_agent.agents.pipeline import TopologyAgent
from model_topology_agent.agents.renderer import ReferenceHTMLRenderer
from model_topology_agent.agents.shape_analyzer import ShapeAnalyzer
from model_topology_agent.agents.source_analyzer import SourceAnalyzer
from model_topology_agent.agents.topology_builder import RuleTopologyBuilder
from model_topology_agent.agents.validator import TopologyValidator
from model_topology_agent.hf_source import HFRepository, HuggingFaceSource


MODEL = "stabilityai/stable-diffusion-3.5-large"
COMMIT = "371acb7e6e7999a3f8b9e17e4582105f3633a0ef"
CONFIGS = json.loads((Path(__file__).parent / "fixtures/sd35/configs.json").read_text())


def fixture_repo(configs=None):
    contents = {name: json.dumps(config) for name, config in (configs or CONFIGS).items()}
    return HFRepository(MODEL, COMMIT, COMMIT, list(contents), contents)


def build(configs=None):
    model = EvidenceCollector().run(fixture_repo(configs))
    topology = RuleTopologyBuilder().run(model, SourceAnalyzer().run(model))
    return model, topology


def nodes(graph):
    return {node.id: node for node in graph.nodes}


def test_sd35_test_fixtures_match_the_versioned_metadata_snapshot():
    snapshot = Path(__file__).resolve().parents[1] / "examples/sd35-large.metadata.json"
    manifest = json.loads(snapshot.read_text())
    assert manifest["repo_id"] == MODEL and manifest["commit"] == COMMIT
    assert {name: json.loads(manifest["files"][name]["content"]) for name in CONFIGS} == CONFIGS


def test_sd35_uses_component_configs_and_the_pipeline_adapter():
    model, topology = build()
    assert model.repo_id == MODEL and model.commit == COMMIT
    assert model.model_type == "stable_diffusion_3"
    assert model.architectures == ["StableDiffusion3Pipeline"]
    assert model.config["transformer_config"]["num_layers"] == 38
    assert model.config["text_encoder_3_config"]["d_model"] == 4096
    assert TopologyValidator().run(topology) == []
    graphs = {graph.id: graph for graph in topology.graphs}
    assert {"root", "clip_l", "clip_g", "t5", "condition", "transformer",
            "block", "block_final", "attention", "attention_final", "scheduler", "vae"} <= graphs.keys()
    for graph in topology.graphs:
        for node in graph.nodes:
            if node.drill:
                assert node.drill in graphs
            assert all(any(e.id == ref for e in model.evidence) for ref in node.evidence)
    refs = {evidence.id: evidence for evidence in model.evidence}
    for node_id, source in {
        "clip_l": "text_encoder/config.json", "clip_g": "text_encoder_2/config.json",
        "t5": "text_encoder_3/config.json", "vae": "vae/config.json",
        "scheduler": "scheduler/scheduler_config.json",
    }.items():
        assert source in {refs[ref].source for ref in nodes(graphs["root"])[node_id].evidence}


def test_sd35_conditioning_has_77_clip_and_256_t5_tokens():
    _, topology = build()
    graphs = {graph.id: graph for graph in topology.graphs}
    conditioning = nodes(graphs["condition"])
    assert any(n.shape == "[B,77,2048]" for n in conditioning.values())
    assert any(n.shape == "[B,77,4096]" for n in conditioning.values())
    assert any("[B,333,4096]" in n.shape for n in conditioning.values())
    assert any("[B,2048]" in n.shape for n in conditioning.values())
    assert "333" in nodes(graphs["root"])["condition"].shape
    assert "333" in nodes(graphs["root"])["transformer"].shape
    assert any(n.shape == "[B,333,2432]" for n in graphs["transformer"].nodes)


def test_sd35_joint_attention_uses_38_heads_and_rms_normalized_qk():
    _, topology = build()
    graph = next(graph for graph in topology.graphs if graph.id == "attention")
    text = " \n".join(node.op + " " + node.formula + " " + node.shape for node in graph.nodes)
    assert "RMSNorm" in text
    assert "38" in text and "64" in text
    assert "4429" in text or "4096+333" in text
    assert "scaled_dot_product_attention" in text or "softmax" in text.lower()
    assert not any("attn2" in node.id or "dual" in node.op.lower() for node in graph.nodes)


def test_sd35_final_block_emits_image_stream_only():
    _, topology = build()
    graphs = {graph.id: graph for graph in topology.graphs}
    standard = graphs["block"]
    final = graphs["block_final"]
    assert len(standard.nodes) > len(final.nodes)
    assert any("333" in node.shape and node.kind == "output" for node in standard.nodes)
    assert not any("333" in node.shape and node.kind == "output" for node in final.nodes)
    assert not any("context" in node.op.lower() and "mlp" in node.op.lower() for node in final.nodes)
    text = final.title + final.description + " ".join(node.formula for node in final.nodes)
    assert "context_pre_only" in text
    assert nodes(final)["joint"].drill == "attention_final"
    final_attention = graphs["attention_final"]
    assert final_attention.parent == "block_final"
    assert "context_out" not in nodes(final_attention)
    assert not any(edge.target == "context_out" for edge in final_attention.edges)
    assert {"context_qkv", "context_norm", "sdpa", "image_out"} <= nodes(final_attention).keys()
    assert not any(node.kind == "output" and "333" in node.shape for node in final_attention.nodes)
    assert "context_out" in nodes(graphs["attention"])


def test_sd35_decoder_receives_updated_latent_after_scheduler():
    _, topology = build()
    root = next(graph for graph in topology.graphs if graph.id == "root")
    edges = {(edge.source, edge.target) for edge in root.edges}
    assert ("transformer", "scheduler") in edges
    assert ("transformer", "vae") not in edges
    assert ("scheduler", "transformer") not in edges
    assert any(target == "vae" for _, target in edges)
    vae = next(graph for graph in topology.graphs if graph.id == "vae")
    text = " ".join(node.op + " " + node.formula + " " + node.shape for node in vae.nodes)
    assert "1.5305" in text and "0.0609" in text
    assert "16" in text and "1024" in text


def test_sd35_cfg_duplicates_batch_for_one_transformer_call_then_splits_predictions():
    _, topology = build()
    graphs = {graph.id: graph for graph in topology.graphs}
    transformer = nodes(graphs["transformer"])
    scheduler = nodes(graphs["scheduler"])
    latent = transformer["latent"].formula
    context = transformer["context_in"].formula
    output = transformer["output"].formula
    cfg = scheduler["cfg"].formula
    assert "cat([z_t,z_t], dim=0)" in latent and "[2B,16,128,128]" in latent
    assert "cat([negative, positive], dim=0)" in context and "[2B,333,4096]" in context
    assert "one shared Transformer call" in output and "chunk(2)" in output
    assert "v_uncond" in cfg and "v_text" in cfg and "one velocity [B,16,128,128]" in cfg
    assert "two model" not in " ".join(n.op + " " + n.formula for n in transformer.values()).lower()


@pytest.mark.parametrize("field,value", [
    ("num_layers", 24), ("num_attention_heads", 24), ("attention_head_dim", 128),
    ("in_channels", 4), ("out_channels", 4), ("patch_size", 1),
    ("qk_norm", None), ("joint_attention_dim", 2048), ("caption_projection_dim", 4096),
    ("dual_attention_layers", [0, 1, 2]),
])
def test_sd35_rejects_incompatible_transformer_configuration(field, value):
    configs = deepcopy(CONFIGS)
    configs["transformer/config.json"][field] = value
    with pytest.raises(ValueError, match="SD3"):
        build(configs)


@pytest.mark.parametrize("name,field,value", [
    ("model_index.json", "text_encoder", ["transformers", "CLIPTextModel"]),
    ("model_index.json", "tokenizer_3", ["custom", "CustomTokenizer"]),
    ("transformer/config.json", "sample_size", 64),
    ("transformer/config.json", "pos_embed_max_size", 96),
    ("text_encoder/config.json", "max_position_embeddings", 128),
    ("text_encoder/config.json", "projection_dim", 512),
    ("text_encoder_2/config.json", "max_position_embeddings", 128),
    ("text_encoder_2/config.json", "projection_dim", 1024),
    ("text_encoder_3/config.json", "d_ff", 8192),
    ("text_encoder_3/config.json", "vocab_size", 32000),
    ("text_encoder_3/config.json", "feed_forward_proj", "relu"),
    ("text_encoder_3/config.json", "is_gated_act", False),
    ("text_encoder_3/config.json", "dense_act_fn", "relu"),
    ("vae/config.json", "block_out_channels", [128, 256, 512]),
    ("vae/config.json", "up_block_types", ["AttnUpDecoderBlock2D"] * 4),
    ("vae/config.json", "layers_per_block", 3),
    ("vae/config.json", "norm_num_groups", 16),
    ("vae/config.json", "act_fn", "gelu"),
    ("vae/config.json", "mid_block_add_attention", False),
    ("vae/config.json", "use_post_quant_conv", True),
    ("vae/config.json", "latents_mean", [0] * 16),
    ("scheduler/scheduler_config.json", "shift", 1.0),
    ("scheduler/scheduler_config.json", "num_train_timesteps", 500),
    ("scheduler/scheduler_config.json", "stochastic_sampling", True),
    ("scheduler/scheduler_config.json", "use_dynamic_shifting", True),
    ("scheduler/scheduler_config.json", "use_karras_sigmas", True),
])
def test_sd35_rejects_configuration_that_would_make_fixed_diagram_labels_inaccurate(name, field, value):
    configs = deepcopy(CONFIGS)
    configs[name][field] = value
    with pytest.raises(ValueError, match="SD3"):
        build(configs)


def snapshot_repo():
    snapshot = Path(__file__).resolve().parents[1] / "examples/sd35-large.metadata.json"
    return HuggingFaceSource.load_snapshot(snapshot, MODEL, COMMIT)


def test_sd35_weight_index_checks_all_transformer_blocks_and_final_context_boundary():
    model = EvidenceCollector().run(snapshot_repo())
    wi = model.weight_index
    assert wi["tensor_count"] == 1227
    assert wi["transformer_block_ids"] == list(range(38))
    assert wi["dual_attention_layers"] == []
    assert wi["context_output_projection_layers"] == list(range(37))
    assert wi["context_mlp_layers"] == list(range(37))
    assert wi["qk_norm_layers"] == list(range(38))
    topology = RuleTopologyBuilder().run(model, {})
    assert any("已读取 Transformer 权重索引" in assumption for assumption in topology.assumptions)
    assert TopologyValidator().run(topology) == []
    evidence = [e for e in model.evidence if e.kind == "weight_index"]
    assert evidence and all(e.source == wi["index_file"] and e.locator == "$.weight_map" for e in evidence)
    root = next(graph for graph in topology.graphs if graph.id == "root")
    assert {e.id for e in evidence} <= set(nodes(root)["transformer"].evidence)


@pytest.mark.parametrize("mutation", ["dual_attention", "missing_block", "final_context_projection",
                                      "final_context_mlp", "missing_qk_norm", "malformed_index"])
def test_sd35_rejects_weight_index_conflicting_with_supported_architecture(mutation):
    repo = snapshot_repo()
    name = "transformer/diffusion_pytorch_model.safetensors.index.json"
    data = json.loads(repo.contents[name])
    weights = data["weight_map"]
    shard = next(iter(weights.values()))
    if mutation == "dual_attention":
        weights["transformer_blocks.0.attn2.to_q.weight"] = shard
    elif mutation == "missing_block":
        data["weight_map"] = {k: v for k, v in weights.items() if not k.startswith("transformer_blocks.20.")}
    elif mutation == "final_context_projection":
        weights["transformer_blocks.37.attn.to_add_out.weight"] = shard
    elif mutation == "final_context_mlp":
        weights["transformer_blocks.37.ff_context.net.2.weight"] = shard
    elif mutation == "missing_qk_norm":
        del weights["transformer_blocks.0.attn.norm_q.weight"]
    else:
        data["weight_map"] = {}
    repo.contents[name] = json.dumps(data)
    with pytest.raises(ValueError, match="SD3"):
        model = EvidenceCollector().run(repo)
        RuleTopologyBuilder().run(model, {})


def test_sd35_configuration_only_does_not_claim_to_have_read_a_weight_index():
    model, topology = build()
    assert model.weight_index == {}
    assert not any(e.kind == "weight_index" for e in model.evidence)
    assert any("未读取 Transformer 权重索引" in assumption for assumption in topology.assumptions)
    assert not any("Large 权重索引未含" in assumption for assumption in topology.assumptions)


@pytest.mark.parametrize("name", [
    "transformer/config.json", "vae/config.json", "text_encoder/config.json",
    "text_encoder_2/config.json", "text_encoder_3/config.json", "scheduler/scheduler_config.json",
])
def test_sd35_requires_every_pipeline_component_configuration(name):
    configs = deepcopy(CONFIGS)
    del configs[name]
    with pytest.raises(ValueError, match="SD3"):
        build(configs)


def test_sd35_component_config_evidence_has_real_json_locators():
    model, _ = build()
    config_evidence = [e for e in model.evidence if e.kind in ("config", "component_config") and e.source in CONFIGS]
    assert {e.source for e in config_evidence} >= set(CONFIGS)
    for evidence in config_evidence:
        document = CONFIGS[evidence.source]
        if evidence.locator == "$":
            continue
        assert evidence.locator.startswith("$.")
        key = evidence.locator[2:].split(".")[0]
        assert key in document, (evidence.source, evidence.locator)
    assert len({e.id for e in model.evidence}) == len(model.evidence)


def test_sd35_shape_audit_uses_diffusion_shapes_without_autoregressive_fields():
    model = EvidenceCollector().run(fixture_repo())
    shapes = ShapeAnalyzer().run(model.config)
    assert "prefill" not in shapes and "decode" not in shapes
    assert "sd3" in shapes
    text = json.dumps(shapes["sd3"])
    assert "333" in text and "2432" in text
    assert "38" in text and "4096" in text and "16" in text
    assert shapes["sd3"]["latent"] == "[B,16,128,128]"
    assert shapes["sd3"]["image_stream"] == "[B,4096,2432]"
    assert shapes["sd3"]["context_input"] == "[B,333,4096]"
    assert shapes["sd3"]["context_stream"] == "[B,333,2432]"
    assert shapes["sd3"]["pooled"] == "[B,2048]"
    assert shapes["sd3"]["image"] == "[B,3,1024,1024]"
    assert shapes["unknowns"] == []


def test_sd35_shape_scenario_is_derived_from_configuration_and_marks_runtime_t5_length():
    model = EvidenceCollector().run(fixture_repo())
    model.config["transformer_config"]["sample_size"] = 64
    shapes = ShapeAnalyzer().run(model.config, {"shape_events": [{"op": "reshape"}]})
    assert shapes["sd3"]["image_tokens"] == 1024
    assert shapes["sd3"]["latent"] == "[B,16,64,64]"
    assert shapes["sd3"]["image"] == "[B,3,512,512]"
    assert "max_sequence_length" in shapes["sd3"]["t5_tokens_source"]
    assert shapes["source_shape_op_count"] == 1


class Response(io.BytesIO):
    def read(self, size=-1):
        assert size > 0, "metadata reads must be bounded"
        return super().read(size)


@pytest.mark.parametrize("revision", ["main", COMMIT])
def test_sd35_hub_load_pins_all_components_without_reading_weights(monkeypatch, revision):
    source = HuggingFaceSource(token="test-token")
    files = [{"type": "file", "path": name} for name in CONFIGS]
    files += [{"type": "file", "path": "transformer/diffusion_pytorch_model-00001-of-00003.safetensors"}]
    requests = []

    def open_request(request, *, timeout):
        url = request.full_url
        requests.append(request)
        assert request.get_header("Authorization") == "Bearer test-token"
        if "/revision/" in url:
            body = {"sha": COMMIT}
        elif "/tree/" in url:
            assert f"/tree/{COMMIT}?" in url
            body = files
        else:
            prefix = f"https://huggingface.co/{MODEL}/resolve/{COMMIT}/"
            assert url.startswith(prefix)
            name = url[len(prefix):]
            assert name in CONFIGS, "No tensor payload or repository code should be requested"
            body = CONFIGS[name]
        return Response(json.dumps(body).encode())

    monkeypatch.setattr(source._opener, "open", open_request)
    repo = source.load(MODEL, revision)
    assert repo.commit == COMMIT and set(repo.contents) == set(CONFIGS)
    assert all(not req.get_header("Range") for req in requests)
    assert TopologyValidator().run(RuleTopologyBuilder().run(EvidenceCollector().run(repo), {})) == []


def test_sd35_rendered_html_is_self_contained_and_json_safe(tmp_path):
    model, topology = build()
    hostile = "</script><script>globalThis.injected=true</script>"
    model.evidence[0].excerpt = hostile
    output = tmp_path / "sd35.html"
    ReferenceHTMLRenderer().render(topology, output)
    page = output.read_text()
    assert "Stable Diffusion 3.5 Large" in page
    assert not re.search(r"<(?:script|link)[^>]+(?:src|href)=", page, re.I)
    embedded = re.search(r'<script id="model-data" type="application/json">(.*?)</script>', page, re.S)
    assert embedded is not None
    assert "<" not in embedded.group(1)
    data = json.loads(embedded.group(1))
    assert data["repo_id"] == MODEL and data["commit"] == COMMIT
    assert data["evidence"][0]["excerpt"] == hostile
    assert {g["id"] for g in data["graphs"]} == {graph.id for graph in topology.graphs}
    assert 'id="graphCanvas"' in page and 'id="formulaEvidence"' in page


def test_sd35_renderer_escapes_source_metadata_in_static_html(tmp_path):
    model, topology = build()
    hostile = '</h1><img src="https://example.invalid/pixel" onerror="globalThis.injected=true">'
    model.repo_id = hostile
    output = tmp_path / "escaped.html"
    ReferenceHTMLRenderer().render(topology, output)
    page = output.read_text()
    assert '<img src="https://example.invalid/pixel"' not in page
    assert not re.search(r"<(?:script|link|img)[^>]+(?:src|href)=", page, re.I)


def test_sd35_pipeline_writes_audit_matching_the_generated_html(tmp_path):
    class Source:
        parse_url = staticmethod(HuggingFaceSource.parse_url)

        def load(self, repo_id, revision):
            assert repo_id == MODEL and revision == COMMIT
            return fixture_repo()

    output = tmp_path / "sd35.html"
    result = TopologyAgent(source=Source()).run(MODEL, output, COMMIT)
    audit = json.loads(output.with_suffix(".audit.json").read_text())
    assert audit["validation_errors"] == []
    assert audit["topology"]["model"]["commit"] == COMMIT
    assert result["graphs"] == len(audit["topology"]["graphs"])
    assert result["html"] == str(output) and output.exists()


def test_sd35_metadata_snapshot_pipeline_never_calls_the_online_source(tmp_path):
    class OfflineSource:
        parse_url = staticmethod(HuggingFaceSource.parse_url)

        def load(self, *args):
            raise AssertionError("Metadata-snapshot generation must remain offline")

    output = tmp_path / "snapshot.html"
    snapshot = Path(__file__).resolve().parents[1] / "examples/sd35-large.metadata.json"
    result = TopologyAgent(source=OfflineSource()).run(MODEL, output, COMMIT, metadata_snapshot=snapshot)
    audit = json.loads(output.with_suffix(".audit.json").read_text())
    assert audit["validation_errors"] == []
    assert audit["topology"]["model"]["provenance"]["kind"] == "metadata_snapshot"
    assert audit["topology"]["model"]["warnings"]
    assert result["commit"] == COMMIT and output.exists()
    assert "prefill" not in audit["shape_facts"] and "decode" not in audit["shape_facts"]


@pytest.mark.parametrize("mutation,expected", [
    ("missing_graph", "缺少必要子图"),
    ("scheduler_bypass", "scheduler"),
    ("scheduler_disconnected", "VAE"),
    ("text_disconnected", "文本条件"),
    ("wrong_context", "333"),
    ("missing_qk_norm", "RMSNorm"),
    ("final_context_output", "图像流"),
    ("autoregressive_cache", "KV cache"),
])
def test_sd35_semantic_validator_catches_architecture_regressions(mutation, expected):
    from model_topology_agent.models import Edge, Node

    _, topology = build()
    assert TopologyValidator().run(topology) == []
    graphs = {graph.id: graph for graph in topology.graphs}
    root = graphs["root"]
    if mutation == "missing_graph":
        topology.graphs.remove(graphs["scheduler"])
    elif mutation == "scheduler_bypass":
        root.edges.append(Edge("transformer", "vae"))
    elif mutation == "scheduler_disconnected":
        root.edges = [edge for edge in root.edges if edge.target != "vae"]
    elif mutation == "text_disconnected":
        root.edges = [edge for edge in root.edges if edge.source != "t5"]
    elif mutation == "wrong_context":
        nodes(root)["condition"].shape = "[B,256,4096] + [B,2048]"
    elif mutation == "missing_qk_norm":
        for node in graphs["attention"].nodes:
            node.op = node.op.replace("RMSNorm", "Identity")
            node.formula = node.formula.replace("RMSNorm", "Identity")
    elif mutation == "final_context_output":
        graphs["block_final"].nodes.append(Node("bad_context", "Context Output", "[B,333,2432]", kind="output"))
    else:
        graphs["attention"].nodes[0].kind = "cache"
    errors = TopologyValidator().run(topology)
    assert errors and any(expected in error for error in errors), errors
