"""Pinned Hub reads, evidence boundaries and the single-file Whisper page."""
import hashlib
import json

import pytest

from model_topology_agent.agents.collector import EvidenceCollector
from model_topology_agent.agents.adapters.registry import identify_adapter
from model_topology_agent.hf_source import HFRepository, HuggingFaceSource, is_whisper_model

REPO = 'openai/whisper-large-v3'
SHA = '06f233fe06e710322aca913c1bc4249a0d71fce1'
INDEX = 'model.safetensors.index.fp32.json'
CFG = {'model_type': 'whisper', 'architectures': ['WhisperForConditionalGeneration'], 'd_model': 1280,
       'encoder_layers': 32, 'decoder_layers': 32, 'num_mel_bins': 128}


def test_specialist_requires_whisper_seq2seq():
    assert identify_adapter(CFG, CFG['model_type'], CFG['architectures']) == ('whisper', 'audio_encoder_decoder')
    assert not is_whisper_model(dict(CFG, architectures=['WhisperForAudioClassification']))
    assert not is_whisper_model(dict(CFG, architectures='WhisperForConditionalGeneration'))
    assert not is_whisper_model(dict(CFG, model_type='unknown'))


def test_whisper_pins_all_sources_and_cross_checks_index(monkeypatch):
    data = {'config.json': CFG, 'preprocessor_config.json': {'feature_size': 128},
            'generation_config.json': {'decoder_start_token_id': 50258},
            INDEX: {'weight_map': {'x': 'some-shard.safetensors'}}}
    hub = HuggingFaceSource()
    base = 'https://huggingface.co'
    seen = []

    def get(url, max_bytes=16_000_000):
        seen.append(url)
        if url == f'{base}/api/models/{REPO}/revision/main':
            return json.dumps({'sha': SHA}).encode()
        if url.startswith(f'{base}/api/models/{REPO}/tree/{SHA}?'):
            return json.dumps([{'type': 'file', 'path': name, 'size': 2048}
                               for name in [*data, 'model.safetensors', 'some-shard.safetensors']]).encode()
        assert url.startswith(f'{base}/{REPO}/resolve/{SHA}/')
        return json.dumps(data[url.rsplit('/', 1)[1]]).encode()

    def header(url, size):
        assert url == f'{base}/{REPO}/resolve/{SHA}/model.safetensors' and size == 2048
        return {'tensors': {'x': {}}, 'tensor_count': 1, 'total_parameters': 1, 'header_size': 1, 'header_sha256': 'a'*64}

    monkeypatch.setattr(hub, '_get', get)
    monkeypatch.setattr(hub, '_weight_header', header)
    repo = hub.load(REPO)
    assert len(seen) == 2 + len(data)
    model = EvidenceCollector().run(repo)
    assert model.weight_index['commit'] == model.commit == SHA
    assert model.config['preprocessor_config']['feature_size'] == 128
    assert model.config['generation_config']['decoder_start_token_id'] == 50258
    assert 'whisper_index' not in model.config
    assert {e.source for e in model.evidence} >= set(data) | {'model.safetensors'}
    assert hashlib.sha256(repo.contents[INDEX].encode()).hexdigest() in next(e.excerpt for e in model.evidence if e.id == 'W002')
    repo.contents[INDEX] = json.dumps({'weight_map': {'y': 'some-shard.safetensors'}})
    with pytest.raises(ValueError, match='FP32'):
        EvidenceCollector().run(repo)


def test_missing_artifacts_are_not_credited_as_separate_files():
    cfg = dict(CFG, generation_config={'x': 3}, preprocessor_config={'feature_size': 80})
    repo = HFRepository(REPO, SHA, SHA, ['config.json'], {'config.json': json.dumps(cfg)})
    model = EvidenceCollector().run(repo)
    assert model.warnings and not model.weight_index
    assert all(e.source == 'config.json' for e in model.evidence)
    assert 'preprocessor_config' not in model.config and 'generation_config' not in model.config
    repo.contents['preprocessor_config.json'] = '[]'
    with pytest.raises(ValueError, match='preprocessor_config'):
        EvidenceCollector().run(repo)
