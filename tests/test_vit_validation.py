"""Independent checks for the pinned google/vit-base-patch16-224 forward pass.

The fixture reconstructs the exact safetensors header from expected parameter
owners and shapes. It does not require the 346 MB payload or a network connection.
"""
import hashlib
import json
from itertools import pairwise
from math import prod

import pytest

from model_topology_agent.agents.collector import EvidenceCollector
from model_topology_agent.agents.shape_analyzer import ShapeAnalyzer
from model_topology_agent.agents.source_analyzer import SourceAnalyzer
from model_topology_agent.agents.topology_builder import RuleTopologyBuilder
from model_topology_agent.agents.validator import TopologyValidator
from model_topology_agent.hf_source import HFRepository


MODEL = "google/vit-base-patch16-224"
COMMIT = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"
HEADER_SHA256 = "ceb3a372a50355107f113fc64d6e6761f3db5e0713a233ac09dcd62c4e34af29"
FRAMEWORK = "4fdf58afb72b0754da30037fc800b6044e7d9c99"


def _config():
    # Replace unrelated label text, preserving the real collision and reverse map.
    labels = {str(i): f"label{i}" for i in range(1000)}
    labels["134"] = labels["517"] = "crane"
    return dict(
        model_type="vit", architectures=["ViTForImageClassification"],
        image_size=224, patch_size=16, num_channels=3, hidden_size=768,
        num_attention_heads=12, num_hidden_layers=12, intermediate_size=3072,
        hidden_act="gelu", layer_norm_eps=1e-12, qkv_bias=True,
        attention_probs_dropout_prob=0.0, hidden_dropout_prob=0.0,
        id2label=labels, label2id={name: int(i) for i, name in labels.items()},
        transformers_version="4.13.0.dev0",
    )


def _parameters():
    """Map (graph, operator) to the checkpoint tensors it owns."""
    def affine(prefix, *shape):
        return {prefix + ".weight": list(shape), prefix + ".bias": [shape[0]]}

    owners = {
        ("embeddings", "cls_token"): {"vit.embeddings.cls_token": [1, 1, 768]},
        ("embeddings", "position_embedding"): {"vit.embeddings.position_embeddings": [1, 197, 768]},
        ("embeddings", "conv"): affine("vit.embeddings.patch_embeddings.projection", 768, 3, 16, 16),
        ("root", "norm"): affine("vit.layernorm", 768),
        ("root", "classifier"): affine("classifier", 1000, 768),
    }
    for i in range(12):
        layer = f"vit.encoder.layer.{i}."
        owners[f"block_{i}", "ln1"] = affine(layer + "layernorm_before", 768)
        owners[f"block_{i}", "ln2"] = affine(layer + "layernorm_after", 768)
        for name in ("query", "key", "value"):
            owners[f"attention_{i}", name[0] + "_proj"] = affine(layer + "attention.attention." + name, 768, 768)
        owners[f"attention_{i}", "dense"] = affine(layer + "attention.output.dense", 768, 768)
        owners[f"mlp_{i}", "fc1"] = affine(layer + "intermediate.dense", 3072, 768)
        owners[f"mlp_{i}", "fc2"] = affine(layer + "output.dense", 768, 3072)
    return owners


def _header(shapes):
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, shape in sorted(shapes.items()):
        end = offset + 4 * prod(shape)
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, end]}
        offset = end
    raw = json.dumps(header, separators=(",", ":")).encode("ascii")
    # This checkpoint pads to F32 alignment, including two trailing spaces.
    raw += b" " * (-len(raw) % 4)
    return raw, 8 + len(raw) + offset


@pytest.fixture
def shapes():
    return {name: shape for tensors in _parameters().values() for name, shape in tensors.items()}


def test_fixture_matches_hub_header_byte_for_byte(shapes):
    raw, file_size = _header(shapes)
    assert (len(raw), file_size) == (23_220, 346_293_852)
    assert hashlib.sha256(raw).hexdigest() == HEADER_SHA256
    assert len(shapes) == 200
    assert sum(map(prod, shapes.values())) == 86_567_656


def _build(config, shapes):
    from model_topology_agent.safetensors_header import parse_header

    header = parse_header(*_header(shapes))
    repo = HFRepository(
        MODEL, COMMIT, COMMIT, ["config.json", "model.safetensors"],
        {"config.json": json.dumps(config)}, weight_header={**header, "commit": COMMIT},
    )
    model = EvidenceCollector().run(repo)
    source = SourceAnalyzer().run(model)
    facts = ShapeAnalyzer().run(model.config, source)
    return RuleTopologyBuilder().run(model, source, facts), facts


@pytest.fixture
def topology(shapes):
    topo, _ = _build(_config(), shapes)
    assert TopologyValidator().run(topo) == []
    return topo


def test_each_tensor_has_one_correct_owner_and_traceable_evidence(topology, shapes):
    header = topology.model.weight_index
    assert header["commit"] == topology.model.commit == COMMIT
    assert header["header_sha256"] == HEADER_SHA256
    assert (header["tensor_count"], header["total_parameters"]) == (200, 86_567_656)
    assert {k: t["shape"] for k, t in header["tensors"].items()} == shapes
    refs = {e.id: e for e in topology.model.evidence}
    assert len(refs) == len(topology.model.evidence)
    assert any(e.kind == "framework_reference" and FRAMEWORK in e.source for e in refs.values())
    expected = _parameters()
    for graph in topology.graphs:
        for item in graph.nodes + graph.edges:
            assert item.evidence and set(item.evidence) <= refs.keys(), (graph.id, item)
        for node in graph.nodes:
            names = expected.pop((graph.id, node.id), {})
            assert sorted(node.parameters) == sorted(names), (graph.id, node.id)
    assert not expected


def _paths(graph, *paths):
    pairs = [edge for path in paths for edge in pairwise(path.split())]
    assert sorted((e.source, e.target) for e in graph.edges) == sorted(pairs), graph.id
    nodes = {n.id: n for n in graph.nodes}
    assert nodes.keys() == {node for pair in pairs for node in pair}
    return nodes


def _check_shapes(nodes, **expected):
    for name, shape in expected.items():
        assert nodes[name].shape.replace(" ", "") == shape, name


def test_forward_from_pixels_to_raw_logits(shapes):
    cfg = _config()
    assert "num_labels" not in cfg and len(cfg["label2id"]) == 999
    topo, facts = _build(cfg, shapes)
    graphs = {g.id: g for g in topo.graphs}
    assert graphs.keys() == {"root", "embeddings"} | {
        f"{part}_{i}" for i in range(12) for part in ("block", "attention", "mlp")
    }
    vit = facts["vit"]
    assert (vit["num_patches"], vit["seq_len"], vit["num_labels"]) == (196, 197, 1000)
    root = _paths(graphs["root"], "pixels embeddings encoder norm cls classifier logits")
    seq = "[B,197,768]"
    _check_shapes(root, pixels="[B,3,224,224]", embeddings=seq, encoder=seq, norm=seq,
                  cls="[B,768]", classifier="[B,1000]", logits="[B,1000]")
    assert root["embeddings"].drill == "embeddings" and root["encoder"].drill == "block_0"
    assert all(op not in node.op.lower() for node in root.values() for op in ("softmax", "tanh", "pooler"))
    embed = _paths(graphs["embeddings"], "input conv flatten transpose concat position_add dropout output",
                   "cls_token concat", "position_embedding position_add")
    _check_shapes(embed, input="[B,3,224,224]", conv="[B,768,14,14]", flatten="[B,768,196]",
                  transpose="[B,196,768]", concat=seq, position_add=seq, output=seq)
    for i in range(12):
        ports = vit["ports"][f"block_{i}"]
        assert ports["module"] == f"vit.encoder.layer.{i}"
        assert ports["input"] == (f"block_{i-1}.output" if i else "embeddings.output")
        assert ports["output"] == (f"block_{i+1}.input" if i < 11 else "root.norm")
        graph = graphs[f"block_{i}"]
        block = _paths(graph, "input ln1 attention residual_1 ln2 mlp residual_2 output",
                       "input residual_1", "residual_1 residual_2")
        assert {(e.source, e.target) for e in graph.edges if e.kind == "residual"} == {
            ("input", "residual_1"), ("residual_1", "residual_2"),
        }
        assert all(n.shape.replace(" ", "") == seq for n in graph.nodes)
        for part in ("attention", "mlp"):
            assert block[part].drill == f"{part}_{i}"
            assert graphs[f"{part}_{i}"].parent == graph.id
        attention = _paths(
            graphs[f"attention_{i}"], "input q_proj q_reshape q_transpose score",
            "input k_proj k_reshape k_transpose k_t score", "input v_proj v_reshape v_transpose context",
            "score scale softmax attn_dropout context transpose merge dense dropout output",
        )
        heads, scores = "[B,12,197,64]", "[B,12,197,197]"
        _check_shapes(attention, input=seq, q_transpose=heads, k_transpose=heads, v_transpose=heads,
                      k_t="[B,12,64,197]", score=scores, scale=scores, softmax=scores, context=heads,
                      transpose="[B,197,12,64]", merge=seq, dense=seq, output=seq)
        mlp = _paths(graphs[f"mlp_{i}"], "input fc1 gelu fc2 dropout output")
        _check_shapes(mlp, input=seq, fc1="[B,197,3072]", gelu="[B,197,3072]", fc2=seq, output=seq)
        assert "gelu" in mlp["gelu"].op.lower()


@pytest.mark.parametrize("conflict", ["gap", "num_labels"])
def test_conflicting_class_declarations_fail_before_rendering(shapes, conflict):
    config = _config()
    if conflict == "gap":
        config["id2label"]["1000"] = config["id2label"].pop("999")
    else:
        config["num_labels"] = 999
    with pytest.raises(ValueError, match="id2label|num_labels"):
        _build(config, shapes)


@pytest.mark.parametrize(("name", "wrong_shape"), [
    ("classifier.weight", [999, 768]),
    ("classifier.bias", [999]),
    ("vit.embeddings.position_embeddings", [1, 196, 768]),
    ("vit.encoder.layer.11.attention.attention.query.bias", None),
    ("vit.encoder.layer.6.output.dense.weight", [3072, 768]),  # same number of elements
])
def test_parameter_conflicts_identify_offending_tensor(shapes, name, wrong_shape):
    if wrong_shape is None:
        del shapes[name]
    else:
        shapes[name] = wrong_shape
    with pytest.raises(ValueError) as error:
        _build(_config(), shapes)
    assert name in str(error.value)


@pytest.mark.parametrize(("graph_id", "source", "target", "replacement"), [
    ("block_0", "input", "residual_1", None),
    ("block_11", "residual_1", "residual_2", None),
    ("block_6", "residual_1", "residual_2", "input"),
    ("attention_5", "q_transpose", "score", "v_transpose"),
    ("attention_4", "k_t", "score", "k_transpose"),
    ("attention_3", "v_transpose", "context", "q_transpose"),
    ("attention_8", "attn_dropout", "context", "scale"),
    ("mlp_1", "gelu", "fc2", "fc1"),
    ("embeddings", "cls_token", "concat", None),
    ("root", "norm", "cls", "encoder"),
])
def test_semantically_wrong_acyclic_data_flow_is_rejected(topology, graph_id, source, target, replacement):
    graph = next(g for g in topology.graphs if g.id == graph_id)
    edge = next(e for e in graph.edges if (e.source, e.target) == (source, target))
    if replacement is None:
        graph.edges.remove(edge)
    else:
        edge.source = replacement
    assert TopologyValidator().run(topology)


@pytest.mark.parametrize(("graph_id", "node_id", "field", "value"), [
    ("block_1", "ln1", "parameters", ["vit.encoder.layer.0.layernorm_before.weight",
                                     "vit.encoder.layer.0.layernorm_before.bias"]),
    ("block_10", "attention", "drill", "attention_11"),
    ("attention_9", "score", "shape", "[B,12,196,196]"),
    ("attention_2", "input", "shape", "[B,196,768]"),
    ("mlp_3", "fc1", "shape", "[B,197,768]"),
    ("root", "logits", "shape", "[B,999]"),
    ("root", "classifier", "evidence", []),
    ("embeddings", "concat", "evidence", ["missing"]),
])
def test_wrong_owner_shape_or_evidence_is_rejected(topology, graph_id, node_id, field, value):
    graph = next(g for g in topology.graphs if g.id == graph_id)
    node = next(n for n in graph.nodes if n.id == node_id)
    setattr(node, field, value)
    assert TopologyValidator().run(topology)


def test_matching_shape_in_wrong_parent_block_is_rejected(topology):
    graph = next(g for g in topology.graphs if g.id == "mlp_8")
    graph.parent = "block_7"
    assert TopologyValidator().run(topology)


@pytest.mark.parametrize("evidence", [[], ["missing"]])
def test_residual_requires_resolvable_evidence(topology, evidence):
    graph = next(g for g in topology.graphs if g.id == "block_11")
    edge = next(e for e in graph.edges if e.kind == "residual")
    edge.evidence = evidence
    assert TopologyValidator().run(topology)
