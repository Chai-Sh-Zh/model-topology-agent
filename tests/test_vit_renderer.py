"""Keep embedded topology JSON inert inside the HTML script element."""
import json
import re

from model_topology_agent.agents.vit_renderer import render_vit
from model_topology_agent.models import Evidence, ModelSpec, Topology


def test_rendered_model_json_escapes_less_than_for_script_context(tmp_path):
    hostile = "</script><script>alert('injected')</script>"
    config = {
        "model_type": "vit", "architectures": ["ViTForImageClassification"],
        "image_size": 32, "patch_size": 8, "num_channels": 3,
        "hidden_size": 16, "num_attention_heads": 4, "num_hidden_layers": 1,
        "intermediate_size": 32, "num_labels": 2,
    }
    model = ModelSpec(
        repo_id="test/tiny-vit", revision="main", commit="a" * 40,
        architectures=config["architectures"], model_type="vit", config=config,
        evidence=[Evidence("test", "$.excerpt", hostile, "test", "E001")],
    )
    output = tmp_path / "topology.html"
    render_vit(Topology(model, "tiny ViT", []), output, "")

    page = output.read_text(encoding="utf-8")
    match = re.search(r'<script id="model-data" type="application/json">(.*?)</script>', page, re.S)
    assert match is not None
    embedded_json = match.group(1)
    assert r"\u003c/script>" in embedded_json
    assert "<" not in embedded_json
    assert r"\\u003c" not in embedded_json
    assert json.loads(embedded_json)["evidence"][0]["excerpt"] == hostile
