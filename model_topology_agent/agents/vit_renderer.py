"""Bundle the classification viewer with the same graph and evidence as the audit."""
from dataclasses import asdict
import html
import json
from pathlib import Path
from string import Template

from ..models import Topology
from .vit_shapes import vit_shapes


def render_vit(topo: Topology, output: Path, reference: str) -> Path:
    model = topo.model
    payload = {
        'repo_id': model.repo_id, 'commit': model.commit, 'revision': model.revision,
        'flow': {'mode': 'vision_classification'}, 'vit': vit_shapes(model.config),
        'graphs': [asdict(g) for g in topo.graphs], 'weight_index': model.weight_index,
        'evidence': [asdict(e) for e in model.evidence], 'confidence': topo.confidence,
        'assumptions': topo.assumptions, 'unresolved': topo.unresolved + model.warnings,
    }
    folder = Path(__file__).resolve().parents[1] / 'templates'
    page = Template((folder / 'vit.html').read_text(encoding='utf-8')).substitute(
        title=html.escape(model.repo_id), reference=reference,
        style=(folder / 'vit.css').read_text(encoding='utf-8'),
        script=(folder / 'vit.js').read_text(encoding='utf-8'),
        data=json.dumps(payload, ensure_ascii=False).replace('<', r'\u003c'),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding='utf-8')
    return output
