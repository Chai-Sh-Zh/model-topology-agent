from ..models import Topology

class TopologyValidator:
    def run(self, topo: Topology) -> list[str]:
        errors=[]
        ids={}
        graph_ids={g.id for g in topo.graphs}
        evidence_ids={e.id for e in topo.model.evidence if e.id}
        for g in topo.graphs:
            node_ids={n.id for n in g.nodes}
            if len(node_ids)!=len(g.nodes): errors.append(f"{g.id}: node id 重复")
            if not g.nodes: errors.append(f"{g.id}: graph 没有节点")
            for n in g.nodes:
                for ref in n.evidence:
                    if ref not in evidence_ids: errors.append(f"{g.id}.{n.id}: evidence={ref} 不存在")
            for e in g.edges:
                if e.source not in node_ids or e.target not in node_ids:
                    errors.append(f"{g.id}: edge {e.source}->{e.target} 引用了不存在的节点")
            if g.parent and g.parent not in graph_ids: errors.append(f"{g.id}: parent={g.parent} 不存在")
            ids[g.id]=node_ids
        if "root" not in graph_ids: errors.append("缺少 root 全模型图")
        for g in topo.graphs:
            for n in g.nodes:
                if n.drill and n.drill not in graph_ids: errors.append(f"{g.id}.{n.id}: drill={n.drill} 不存在")
        return errors
