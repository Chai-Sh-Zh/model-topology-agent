"""Local metadata snapshots retain provenance and fail on inconsistent content."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from model_topology_agent.hf_source import HuggingFaceSource


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "examples/sd35-large.metadata.json"
MODEL = "stabilityai/stable-diffusion-3.5-large"
COMMIT = "371acb7e6e7999a3f8b9e17e4582105f3633a0ef"


def read_snapshot():
    return json.loads(SNAPSHOT.read_text())


def write_snapshot(tmp_path, data):
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(data))
    return path


def test_metadata_snapshot_reads_offline_and_preserves_acquisition_provenance(monkeypatch):
    def unexpected_network(*args, **kwargs):
        raise AssertionError("Local snapshot must never invoke network access")

    monkeypatch.setattr("urllib.request.OpenerDirector.open", unexpected_network)
    repo = HuggingFaceSource.load_snapshot(SNAPSHOT, MODEL, COMMIT)
    assert repo.repo_id == MODEL and repo.revision == COMMIT and repo.commit == COMMIT
    assert set(repo.contents) == set(read_snapshot()["files"])
    assert repo.provenance["kind"] == "metadata_snapshot"
    assert repo.provenance["snapshot_sha256"] == hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()
    assert repo.provenance["source_repo_id"] == read_snapshot()["source_repo_id"]
    assert repo.provenance["source_commit"] == read_snapshot()["source_commit"]
    assert all("content" not in record for record in repo.provenance["files"].values())
    assert repo.warnings and not repo.weight_header


@pytest.mark.parametrize("revision", [None, "main", COMMIT, COMMIT.upper()])
def test_metadata_snapshot_revision_can_only_resolve_its_fixed_commit(revision):
    assert HuggingFaceSource.load_snapshot(SNAPSHOT, MODEL, revision).commit == COMMIT


@pytest.mark.parametrize("repo_id,revision", [("other/model", None), (MODEL, "dev"), (MODEL, "a" * 40)])
def test_metadata_snapshot_rejects_different_identity(repo_id, revision):
    with pytest.raises(ValueError):
        HuggingFaceSource.load_snapshot(SNAPSHOT, repo_id, revision)


@pytest.mark.parametrize("mutation", ["content", "sha256", "git_blob_oid", "not_json", "array"])
def test_metadata_snapshot_rejects_invalid_file_integrity_or_format(tmp_path, mutation):
    data = read_snapshot()
    record = data["files"]["model_index.json"]
    if mutation in ("sha256", "git_blob_oid"):
        record[mutation] = "0" * len(record[mutation])
    elif mutation == "content":
        record["content"] += " "
    else:
        record["content"] = "not JSON" if mutation == "not_json" else "[]"
        body = record["content"].encode()
        record["sha256"] = hashlib.sha256(body).hexdigest()
        record["git_blob_oid"] = hashlib.sha1(f"blob {len(body)}".encode() + b"\0" + body).hexdigest()
    with pytest.raises(ValueError):
        HuggingFaceSource.load_snapshot(write_snapshot(tmp_path, data), MODEL)


@pytest.mark.parametrize("name", ["../config.json", "/config.json", "sub/../../config.json", "code.py", "sub\\config.json"])
def test_metadata_snapshot_rejects_unsafe_or_nonmetadata_names(tmp_path, name):
    data = read_snapshot()
    data["files"][name] = deepcopy(data["files"]["model_index.json"])
    with pytest.raises(ValueError):
        HuggingFaceSource.load_snapshot(write_snapshot(tmp_path, data), MODEL)


@pytest.mark.parametrize("mutation", ["schema", "missing_files", "empty_files", "commit", "missing_entry"])
def test_metadata_snapshot_rejects_incomplete_manifest(tmp_path, mutation):
    data = read_snapshot()
    if mutation == "schema":
        data["schema_version"] = 100
    elif mutation == "missing_files":
        del data["files"]
    elif mutation == "empty_files":
        data["files"] = {}
    elif mutation == "commit":
        data["commit"] = "not-a-commit"
    else:
        del data["files"]["model_index.json"]
    with pytest.raises(ValueError):
        HuggingFaceSource.load_snapshot(write_snapshot(tmp_path, data), MODEL)


def test_metadata_snapshot_bounded_read_rejects_large_input(tmp_path):
    path = tmp_path / "too-large.json"
    path.write_bytes(b" " * 5_000_001)
    with pytest.raises(ValueError, match="大小限制"):
        HuggingFaceSource.load_snapshot(path, MODEL)
