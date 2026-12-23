"""Offline interactive renderer for Whisper encoder-decoder topologies.

The renderer deliberately keeps the full graph and evidence payload in the page.  The
browser only draws that payload and never imports model code or contacts the Hub.
"""
from __future__ import annotations

import html
import json
from dataclasses import asdict
from pathlib import Path
from string import Template

from ..models import Topology
from .whisper_overview import render_whisper_overview


def render_whisper(topo: Topology, output: Path, reference: str = "") -> Path:
    output = Path(output)
    model = topo.model
    cfg = model.config
    payload = {
        "repo_id": model.repo_id,
        "revision": model.revision,
        "commit": model.commit,
        "architectures": model.architectures,
        "model_type": model.model_type,
        "config": cfg,
        "graphs": [asdict(g) for g in topo.graphs],
        "weight_index": model.weight_index,
        "evidence": [asdict(e) for e in model.evidence],
        "confidence": topo.confidence,
        "assumptions": topo.assumptions,
        "unresolved": topo.unresolved,
        "warnings": model.warnings,
        "reference": reference,
        "provenance": model.provenance,
    }
    # JSON is placed in a script element.  Escaping the less-than character prevents
    # any evidence excerpt from terminating that element.  JSON.parse reverses it.
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(chr(60), chr(92) + "u003c")
    folder = Path(__file__).resolve().parents[1] / "templates"
    source = (folder / "whisper.html").read_text(encoding="utf-8")
    # Share one render. A sibling SVG may be absent, stale or unrelated to this model.
    overview = render_whisper_overview(model)
    page = Template(source).substitute(
        title=html.escape(model.repo_id),
        style=(folder / "whisper.css").read_text(encoding="utf-8"),
        script=(folder / "whisper.js").read_text(encoding="utf-8"),
        data=data,
        reference=reference or "",
        static_overview=overview,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".svg").write_text(overview, encoding="utf-8")
    output.write_text(page, encoding="utf-8")
    return output
