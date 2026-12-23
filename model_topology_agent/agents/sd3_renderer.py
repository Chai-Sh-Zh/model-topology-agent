"""Render the SD3 operator graphs and their evidence in one offline document."""
from dataclasses import asdict
import html
import json
from pathlib import Path
from string import Template

from ..models import Topology


def render_sd3(topo: Topology, output: Path, reference: str) -> Path:
    model = topo.model
    payload = {
        'repo_id': model.repo_id, 'commit': model.commit, 'revision': model.revision,
        'graphs': [asdict(g) for g in topo.graphs], 'weight_index': model.weight_index,
        'evidence': [asdict(e) for e in model.evidence], 'confidence': topo.confidence,
        'assumptions': topo.assumptions, 'unresolved': topo.unresolved,
        'warnings': model.warnings, 'provenance': model.provenance,
    }
    folder = Path(__file__).resolve().parents[1] / 'templates'
    page = Template((folder / 'sd3.html').read_text(encoding='utf-8')).substitute(
        title=html.escape(model.repo_id), reference=reference,
        style=(folder / 'vit.css').read_text(encoding='utf-8'),
        script=(folder / 'sd3.js').read_text(encoding='utf-8'),
        data=json.dumps(payload, ensure_ascii=False).replace('<', r'\u003c'),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding='utf-8')
    return output
