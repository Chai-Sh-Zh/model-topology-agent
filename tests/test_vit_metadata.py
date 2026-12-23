"""Offline tests of Hub pinning, bounded reads and ViT configuration evidence."""

import hashlib
import io
import json

import pytest

from model_topology_agent.agents.collector import EvidenceCollector
from model_topology_agent.hf_source import HuggingFaceSource, _HubRedirect
from model_topology_agent.safetensors_header import MAX_HEADER_SIZE, parse_header


COMMIT = "3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3"
MODEL = "google/vit-base-patch16-224"
CONFIG = {
    "model_type": "vit", "architectures": ["ViTForImageClassification"],
    "image_size": 224, "patch_size": 16, "num_channels": 3, "qkv_bias": True,
    "layer_norm_eps": 1e-12, "attention_probs_dropout_prob": 0, "hidden_dropout_prob": 0,
    "id2label": {"0": "crane", "1": "crane"}, "label2id": {"crane": 1},
}
TENSORS = {
    "classifier.weight": {"dtype": "F32", "shape": [2, 4], "data_offsets": [0, 32]},
    "classifier.bias": {"dtype": "F32", "shape": [2], "data_offsets": [32, 40]},
}
HEADER = json.dumps({"__metadata__": {"format": "pt"}, **TENSORS}).encode()
SIZE = 8 + len(HEADER) + 40


class Response(io.BytesIO):
    def __init__(self, data, status=200, **headers):
        super().__init__(data)
        self.headers = headers
        self.status = status
        self.read_sizes = []

    def read(self, size=-1):
        self.read_sizes.append(size)
        assert size > 0, "all reads must be bounded"
        return super().read(size)


def partial(start, data, total=SIZE):
    return Response(data, 206, **{
        "Content-Range": f"bytes {start}-{start + len(data) - 1}/{total}",
        "Content-Length": str(len(data)),
    })


def hub(monkeypatch, config=CONFIG, commit=COMMIT, *, weights=True, ranges=None):
    files = [{"type": "file", "path": "config.json"}]
    if weights:
        files.append({"type": "file", "path": "model.safetensors", "size": SIZE})
    responses = [Response(json.dumps(v).encode()) for v in ({"sha": commit}, files, config)]
    if ranges is None:
        ranges = [partial(0, len(HEADER).to_bytes(8, "little")), partial(8, HEADER)]
    responses.extend(ranges)
    source = HuggingFaceSource(token="dummy")
    requests = []

    def open_request(req, *, timeout):
        requests.append(req)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(source._opener, "open", open_request)
    return source, requests


@pytest.mark.parametrize("revision", ["main", COMMIT])
def test_vit_header_and_label_evidence_at_one_commit(monkeypatch, revision):
    source, requests = hub(monkeypatch)
    model = EvidenceCollector().run(source.load(MODEL, revision))
    assert model.revision == revision and model.commit == COMMIT
    assert requests[0].full_url.endswith(f"/revision/{revision}")
    assert f"/tree/{COMMIT}?" in requests[1].full_url
    assert all(f"/resolve/{COMMIT}/" in req.full_url for req in requests[2:])
    assert [req.get_header("Range") for req in requests[3:]] == ["bytes=0-7", f"bytes=8-{len(HEADER)+7}"]
    assert all(req.full_url.endswith("/model.safetensors") for req in requests[3:])
    assert not model.warnings
    assert model.weight_index == {
        "file_size": SIZE, "header_size": len(HEADER), "commit": COMMIT,
        "header_sha256": hashlib.sha256(HEADER).hexdigest(), "index_file": "model.safetensors",
        "tensors": TENSORS, "total_parameters": 10, "tensor_count": 2,
    }
    locators = {e.locator: e.excerpt for e in model.evidence}
    assert locators["$.id2label"] == (
        "entries=2, contiguous_from_zero=True, distinct_labels=1, duplicate_label_groups=1"
    )
    assert "$.label2id" not in locators
    assert {f"$.{key}" for key in CONFIG if key != "label2id"} <= set(locators)
    assert [e.kind for e in model.evidence if e.id == "W001"] == ["safetensors_header"]


def test_authorization_is_not_forwarded_to_cdn(monkeypatch):
    source, requests = hub(monkeypatch)
    source.load(MODEL)
    request = requests[-1]
    redirect = _HubRedirect()
    same_origin = redirect.redirect_request(request, None, 302, "", {}, "https://huggingface.co/cache")
    assert same_origin.get_header("Authorization") == "Bearer dummy"
    cdn = redirect.redirect_request(same_origin, None, 302, "", {}, "https://cdn.hf.co/model")
    assert cdn.get_header("Authorization") is None
    assert cdn.get_header("Range") == request.get_header("Range")


def test_collector_refuses_mixed_commit_evidence(monkeypatch):
    source, _ = hub(monkeypatch)
    repo = source.load(MODEL)
    repo.weight_header["commit"] = "a" * 40
    with pytest.raises(ValueError, match="不同提交"):
        EvidenceCollector().run(repo)


@pytest.mark.parametrize("commit", ["", None, "wrong", "a" * 40])
def test_fails_before_tree_when_revision_cannot_be_pinned(monkeypatch, commit):
    source, requests = hub(monkeypatch, commit=commit)
    with pytest.raises(RuntimeError, match="提交"):
        source.load(MODEL, COMMIT)
    assert len(requests) == 1


@pytest.mark.parametrize("response", [
    Response(b"ignored range"),
    Response(b"", 206),
    partial(1, bytes(8)),
    partial(0, bytes(8), SIZE + 1),
    Response(b"", 206, **{"Content-Range": f"bytes 0-7/{SIZE}", "Content-Length": "9"}),
    Response(b"", 206, **{"Content-Range": f"bytes 0-7/{SIZE}", "Content-Encoding": "gzip"}),
])
def test_invalid_http_metadata_closes_without_reading(monkeypatch, response):
    source, requests = hub(monkeypatch, ranges=[response])
    model = EvidenceCollector().run(source.load(MODEL))
    assert response.closed and not response.read_sizes
    assert not model.weight_index and len(requests) == 4
    assert any("无法核验" in warning for warning in model.warnings)
    assert not any(e.id == "W001" for e in model.evidence)


@pytest.mark.parametrize("length", [0, SIZE - 7, MAX_HEADER_SIZE + 1, 2**64 - 1])
def test_invalid_header_length_makes_no_second_request(monkeypatch, length):
    source, requests = hub(monkeypatch, ranges=[partial(0, length.to_bytes(8, "little"))])
    repo = source.load(MODEL)
    assert len(requests) == 4 and not repo.weight_header
    assert "头长度" in repo.warnings[0]


@pytest.mark.parametrize("response", [
    TimeoutError("timeout"),
    partial(8, HEADER, SIZE + 1),
    partial(8, b"?" * len(HEADER)),
    Response(HEADER[:-1], 206, **{"Content-Range": f"bytes 8-{len(HEADER)+7}/{SIZE}"}),
    Response(HEADER + b"x", 206, **{"Content-Range": f"bytes 8-{len(HEADER)+7}/{SIZE}"}),
])
def test_unavailable_or_inconsistent_second_range_gives_no_false_evidence(monkeypatch, response):
    prefix = partial(0, len(HEADER).to_bytes(8, "little"))
    source, requests = hub(monkeypatch, ranges=[prefix, response])
    model = EvidenceCollector().run(source.load(MODEL))
    assert len(requests) == 5 and not model.weight_index
    assert "无法核验" in model.warnings[0]


def test_missing_single_file_and_other_architectures_do_not_request_ranges(monkeypatch):
    source, requests = hub(monkeypatch, weights=False)
    model = EvidenceCollector().run(source.load(MODEL))
    assert len(requests) == 3 and "缺少" in model.warnings[0]
    source, requests = hub(monkeypatch, config={**CONFIG, "architectures": ["ViTModel"]})
    assert not source.load(MODEL).weight_header and len(requests) == 3


@pytest.mark.parametrize("change", [
    {"dtype": "F16"}, {"dtype": "INVALID"}, {"shape": [-2]}, {"shape": [True, 2]},
    {"shape": [3]}, {"data_offsets": [31, 39]}, {"data_offsets": [33, 41]},
    {"data_offsets": [32, 39]}, {"data_offsets": [32, 40.0]}, {"data_offsets": None},
])
def test_bad_tensor_records_are_rejected(change):
    entries = {**TENSORS, "classifier.bias": {**TENSORS["classifier.bias"], **change}}
    raw = json.dumps(entries).encode()
    with pytest.raises(ValueError):
        parse_header(raw, 8 + len(raw) + 40)


def test_duplicate_keys_or_uncovered_payload_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        parse_header(b'{"a": {}, "a": {}}', SIZE)
    with pytest.raises(ValueError, match="file size"):
        parse_header(HEADER, SIZE + 4)
