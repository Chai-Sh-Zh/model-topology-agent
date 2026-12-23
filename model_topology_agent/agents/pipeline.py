from pathlib import Path
from ..hf_source import HuggingFaceSource
from ..models import Topology
from .collector import EvidenceCollector
from .diagram_reference import lookup_diagram
from .source_analyzer import SourceAnalyzer
from .topology_builder import RuleTopologyBuilder
from .validator import TopologyValidator
from .renderer import ReferenceHTMLRenderer
from .shape_analyzer import ShapeAnalyzer
from .llm_adapter import LLMTopologyAdapter
from ..models import Graph, Node, Edge
from .topology_builder import UnsupportedArchitecture

class TopologyAgent:
    """Orchestrates specialized agents; each stage emits inspectable artifacts."""
    def __init__(self, source=None):
        self.source=source or HuggingFaceSource()
        self.collector=EvidenceCollector(); self.source_analyzer=SourceAnalyzer()
        self.builder=RuleTopologyBuilder(); self.validator=TopologyValidator(); self.shape_analyzer=ShapeAnalyzer()
        self.renderer=ReferenceHTMLRenderer(); self.llm=LLMTopologyAdapter()

    def run(self, url: str, output: str|Path, revision: str|None=None, *, diagram_resolver: Path|None=None, metadata_snapshot: Path|None=None) -> dict:
        repo_id, parsed_revision=self.source.parse_url(url)
        repo=(HuggingFaceSource.load_snapshot(metadata_snapshot, repo_id, revision or parsed_revision)
              if metadata_snapshot else self.source.load(repo_id, revision or parsed_revision))
        model=self.collector.run(repo)
        signals=self.source_analyzer.run(model)
        shape_facts=self.shape_analyzer.run(model.config,signals)
        try:
            topo=self.builder.run(model,signals,shape_facts)
        except UnsupportedArchitecture:
            if model.model_type == 'vit' or not self.llm.enabled():
                raise
            evidence={"model": {"repo_id":model.repo_id,"revision":model.revision,"architectures":model.architectures,"model_type":model.model_type,"config":model.config},
                      "source_signals":signals,"shape_facts":shape_facts,
                      "artifacts": {k:(v[:18000] if isinstance(v,str) else v) for k,v in repo.contents.items()},
                      "evidence_ids": {f"E{i+1:03d}":e.__dict__ for i,e in enumerate(model.evidence)}}
            result=self.llm.analyze(evidence)
            graphs=[Graph(g["id"],g.get("level",""),g.get("title",""),g.get("description",""),
                          [Node(n["id"],n["op"],n.get("shape",""),n.get("formula",""),n.get("kind","op"),n.get("drill"),n.get("evidence",[])) for n in g.get("nodes",[])],
                          [Edge(e["source"],e["target"],e.get("kind","activation"),e.get("label","")) for e in g.get("edges",[])],g.get("parent")) for g in result.get("graphs",[])]
            from ..models import Topology
            topo=Topology(model,result.get("summary",""),graphs,result.get("confidence","low"),result.get("assumptions",[]),result.get("unresolved",[]))
        errors=self.validator.run(topo)
        if errors: raise ValueError("拓扑校验失败："+"；".join(errors))
        topo.diagram_reference = lookup_diagram(repo_id, diagram_resolver)
        out=Path(output); self.renderer.render(topo,out)
        report=out.with_suffix('.audit.json')
        import json
        report.write_text(json.dumps({"topology":topo.to_dict(),"source_signals":signals,"shape_facts":shape_facts,"validation_errors":errors},ensure_ascii=False,indent=2),encoding='utf-8')
        return {"repo_id":repo_id,"revision":repo.revision,"commit":repo.commit,"html":str(out),"audit":str(report),"graphs":len(topo.graphs),"confidence":topo.confidence}
