"""Semantic checks for the explicitly supported SD3.5 Large visualization."""
from ..models import Topology


def validate_sd3(topo: Topology) -> list[str]:
    errors = []
    graphs = {g.id: g for g in topo.graphs}
    required = {'root','clip_l','clip_g','t5','condition','transformer','block','block_final','attention','scheduler','vae'}
    missing = required - graphs.keys()
    if missing:
        return ['SD3 缺少必要子图 ' + ', '.join(sorted(missing))]
    for graph in topo.graphs:
        if any(node.kind == 'cache' for node in graph.nodes):
            errors.append(f'SD3 {graph.id} 不应包含自回归 KV cache')
    root = graphs['root']
    edges = {(e.source,e.target) for e in root.edges}
    if ('transformer','scheduler') not in edges or ('scheduler','transformer') in edges or ('transformer','vae') in edges:
        errors.append('SD3 采样步骤必须从预测经过 scheduler 更新 latent，循环边界须显式分离')
    def reachable(graph, start, end):
        pending=[start];seen=set()
        while pending:
            current=pending.pop()
            if current==end:
                return True
            if current not in seen:
                seen.add(current)
                pending.extend(e.target for e in graph.edges if e.source==current)
        return False
    if not reachable(root,'scheduler','vae') or not reachable(root,'vae','image'):
        errors.append('SD3 更新后的 latent 必须连至 VAE 和图像输出')
    root_nodes={n.id:n for n in root.nodes}
    if any(name not in root_nodes for name in ('clip_l','clip_g','t5','condition','transformer','scheduler','vae','image')):
        errors.append('SD3 流水线缺少必要组件')
    for name in ('clip_l','clip_g','t5'):
        if not reachable(root,name,'condition'):
            errors.append(f'SD3 {name} 必须连接到文本条件拼接')
    if not reachable(root,'condition','transformer'):
        errors.append('SD3 文本条件必须送入 Transformer')
    for name in ('condition','transformer'):
        if name in root_nodes and '333' not in root_nodes[name].shape:
            errors.append(f'SD3 {name} 场景必须包含 333 个文本条件 token')
    cond_shapes = {n.shape for n in graphs['condition'].nodes}
    if not {'[B,77,2048]','[B,77,4096]'} <= cond_shapes or not any('[B,333,4096]' in s for s in cond_shapes):
        errors.append('SD3 CLIP/T5 条件拼接形状不完整')
    for name in ('attention', 'attention_final'):
        if name not in graphs:
            continue
        attention_text=' '.join(n.op+' '+n.formula+' '+n.shape for n in graphs[name].nodes)
        if 'RMSNorm' not in attention_text or '38' not in attention_text or '64' not in attention_text:
            errors.append('SD3 联合注意力必须保留 Q/K RMSNorm、38 头和每头 64 维')
        if name == 'attention_final' and any(n.kind == 'output' and '333' in n.shape for n in graphs[name].nodes):
            errors.append('SD3 最后一个注意力块只能输出图像流')
    if not any(n.kind=='output' and '333' in n.shape for n in graphs['block'].nodes):
        errors.append('SD3 常规块必须输出更新后的文本流')
    if any(n.kind=='output' and '333' in n.shape for n in graphs['block_final'].nodes):
        errors.append('SD3 最后一个块只能输出图像流')
    if len(graphs['block_final'].nodes) >= len(graphs['block'].nodes):
        errors.append('SD3 最后一个块不应包含文本输出投影和文本 MLP')
    return errors
