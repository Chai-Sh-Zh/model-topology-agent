"""Reproduce the HTML, SVG and PNG offline from the audited large-v3 release."""
import json
import os
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

from model_topology_agent.agents.renderer import ReferenceHTMLRenderer
from model_topology_agent.agents.validator import TopologyValidator
from model_topology_agent.agents.whisper import build_whisper
from model_topology_agent.models import Evidence, ModelSpec

OUT = Path(__file__).resolve().parents[1] / 'out'
SHA = '06f233fe06e710322aca913c1bc4249a0d71fce1'
HTML = OUT / 'whisper-large-v3.html'


def main():
    audit = json.loads(HTML.with_suffix('.audit.json').read_text(encoding='utf-8'))
    recorded = audit['topology']
    model = recorded['model']
    assert model['repo_id'] == 'openai/whisper-large-v3' and model['commit'] == SHA
    assert audit['validation_errors'] == []
    cfg, tensors = model['config'], model['weight_index']
    assert [cfg[k] for k in ['d_model', 'num_mel_bins', 'encoder_layers', 'decoder_layers', 'encoder_ffn_dim',
                             'decoder_ffn_dim', 'encoder_attention_heads', 'decoder_attention_heads',
                             'max_source_positions', 'max_target_positions', 'vocab_size']] == [
                                 1280, 128, 32, 32, 5120, 5120, 20, 20, 1500, 448, 51866]
    p = cfg['preprocessor_config']
    assert [p[k] for k in ['sampling_rate', 'n_fft', 'hop_length', 'chunk_length', 'nb_max_frames']] == [16000, 400, 160, 30, 3000]
    assert tensors['total_parameters'] == 1543490560 and tensors['tensor_count'] == 1259
    assert 'proj_out.weight' not in tensors['tensors'] and cfg.get('tie_word_embeddings', True)

    evidence = [Evidence(**item) for item in model['evidence']]
    topology = build_whisper(ModelSpec(**{**model, 'evidence': evidence}))
    topology.diagram_reference = recorded['diagram_reference']
    assert TopologyValidator().run(topology) == []
    assert topology.to_dict() == recorded
    ReferenceHTMLRenderer().render(topology, HTML)
    path = HTML.with_suffix('.svg')
    assert HTML.read_bytes().count(path.read_bytes()) == 1
    with sync_playwright() as pw:
        exe = os.getenv('CHROMIUM_EXECUTABLE') or shutil.which('google-chrome') or shutil.which('chromium')
        browser = pw.chromium.launch(executable_path=exe)
        page = browser.new_page(offline=True, viewport={'width': 1800, 'height': 1120}, device_scale_factor=1.5)
        page.goto(path.as_uri())
        page.evaluate('document.fonts.ready')
        page.locator('svg').screenshot(path=path.with_suffix('.png'))
        browser.close()


if __name__ == '__main__':
    main()
