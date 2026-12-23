from ..hf_source import is_vit_classifier, is_sd3_pipeline, is_whisper_model
from ..models import Topology

class TopologyValidator:
    def run(self, topo: Topology) -> list[str]:
        errors=[]
        ids={}
        graph_ids={g.id for g in topo.graphs}
        if len(graph_ids) != len(topo.graphs): errors.append("graph id 重复")
        evidence_ids={e.id for e in topo.model.evidence if e.id}
        for g in topo.graphs:
            node_ids={n.id for n in g.nodes}
            if len(node_ids)!=len(g.nodes): errors.append(f"{g.id}: node id 重复")
            if not g.nodes: errors.append(f"{g.id}: graph 没有节点")
            for n in g.nodes:
                for ref in n.evidence:
                    if ref not in evidence_ids: errors.append(f"{g.id}.{n.id}: evidence={ref} 不存在")
            adjacency={node_id:[] for node_id in node_ids}
            seen_edges=set()
            for e in g.edges:
                for ref in e.evidence:
                    if ref not in evidence_ids:
                        errors.append(f"{g.id}: {e.source}->{e.target} evidence={ref} 不存在")
                edge_key=(e.source,e.target,e.kind,e.label)
                if edge_key in seen_edges: errors.append(f"{g.id}: 重复 edge {e.source}->{e.target}")
                seen_edges.add(edge_key)
                if e.source not in node_ids or e.target not in node_ids:
                    errors.append(f"{g.id}: edge {e.source}->{e.target} 引用了不存在的节点")
                elif e.target not in adjacency[e.source]: adjacency[e.source].append(e.target)
            # Every rendered graph is a DAG. Recursive call/dataflow edges must be
            # surfaced as unresolved rather than silently creating cyclic layouts.
            indegree={node_id:0 for node_id in node_ids}
            for src,targets in adjacency.items():
                for dst in targets: indegree[dst]+=1
            queue=[node_id for node_id,degree in indegree.items() if degree==0]; visited=0
            while queue:
                node_id=queue.pop(); visited+=1
                for dst in adjacency[node_id]:
                    indegree[dst]-=1
                    if indegree[dst]==0: queue.append(dst)
            if visited != len(node_ids): errors.append(f"{g.id}: graph 存在环，不是 DAG")
            if g.parent and g.parent not in graph_ids: errors.append(f"{g.id}: parent={g.parent} 不存在")
            ids[g.id]=node_ids
        if "root" not in graph_ids: errors.append("缺少 root 全模型图")
        for g in topo.graphs:
            for n in g.nodes:
                if n.drill and n.drill not in graph_ids: errors.append(f"{g.id}.{n.id}: drill={n.drill} 不存在")
        if is_vit_classifier(topo.model.config):
            from .vit import validate_vit
            errors.extend(validate_vit(topo))
        if is_sd3_pipeline(topo.model.config):
            from .sd3_validation import validate_sd3
            errors.extend(validate_sd3(topo))
        if is_whisper_model(topo.model.config):
            from .whisper import validate_whisper
            errors.extend(validate_whisper(topo))
        return errors
