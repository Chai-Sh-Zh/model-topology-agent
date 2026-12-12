from __future__ import annotations
import ast
from collections import defaultdict
from ..models import ModelSpec, Evidence


class SourceAnalyzer:
    """Static Python AST index: class/method ownership, call graph and operator cues.

    It intentionally does not import or execute remote model code. Dynamic dispatch,
    decorators, generated modules and framework kernels are recorded as unresolved.
    """
    OP_TERMS = {
        "linear": ("linear", "nn.functional.linear", "matmul", "mm", "bmm", "einsum"),
        "normalization": ("layer_norm", "rms_norm", "rmsnorm"),
        "attention": ("scaled_dot_product_attention", "flash_attn", "softmax", "apply_rotary", "rotary_emb"),
        "cache": ("past_key_value", "kv_cache", "cache_position", "update"),
        "projection": ("q_proj", "k_proj", "v_proj", "o_proj", "q_a_proj", "q_b_proj", "kv_a_proj", "kv_b_proj", "gate_proj", "up_proj", "down_proj", "lm_head", "embed_tokens"),
        "routing": ("topk", "router", "moe", "scatter", "index_add"),
        "vision": ("patch_embed", "vision_tower", "visual", "pixel_values"),
        "audio": ("audio_tower", "input_features", "mel", "audio_features"),
    }

    def run(self, model: ModelSpec) -> dict:
        found = {"classes": [], "methods": [], "attention_terms": [], "ffn_terms": [], "cache_terms": [],
                 "source_signals": [], "functions": [], "call_edges": [], "operator_events": [],
                 "tensor_dependencies": [], "shape_events": [], "forward_roots": [], "forward_chains": [], "unresolved": []}
        evidence_keys = set()
        for path, source in model.source_files.items():
            try:
                tree = ast.parse(source, filename=path)
            except SyntaxError as exc:
                found["source_signals"].append(f"{path}: AST 解析失败: {exc.msg}")
                continue
            parents = {}
            for parent in ast.walk(tree):
                for child in ast.iter_child_nodes(parent): parents[child] = parent
            class_names = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    found["classes"].append(node.name)
                    for child in node.body:
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            class_names[child] = node.name
            fn_by_name = {}
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    owner = class_names.get(node, "")
                    qname = f"{owner}.{node.name}" if owner else node.name
                    fn_by_name.setdefault(node.name, []).append(qname)
                    found["methods"].append(node.name)
                    calls = []
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call):
                            name = self._call_name(sub.func)
                            if name: calls.append(name)
                    loc = {"file": path, "line": node.lineno, "end_line": getattr(node, "end_lineno", node.lineno), "symbol": qname}
                    deps=[]; last_def={}
                    for stmt in ast.walk(node):
                        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                            value = getattr(stmt, "value", None)
                            reads = {x.id for x in ast.walk(value) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)} if value else set()
                            targets = []
                            raw_targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                            for target in raw_targets:
                                targets.extend(x.id for x in ast.walk(target) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store))
                            for target in targets:
                                for read in reads:
                                    if read in last_def:
                                        deps.append({"source": read, "target": target, "file": path, "line": stmt.lineno, "function": qname})
                                last_def[target] = stmt.lineno
                    found["tensor_dependencies"].extend(deps)
                    for dep in deps:
                        dep_key=(path,dep["line"],"dep:"+dep["source"]+"->"+dep["target"])
                        if dep_key not in evidence_keys:
                            line_text=source.splitlines()[dep["line"]-1] if source.splitlines() else ""
                            model.evidence.append(Evidence(path,f"L{dep['line']}::tensor-dependency:{dep['source']}->{dep['target']}",line_text[:240],"source_dataflow",f"S{len(evidence_keys)+1:04d}"))
                            evidence_keys.add(dep_key)
                    found["functions"].append({**loc, "calls": sorted(set(calls))})
                    key = (path, node.lineno, qname)
                    if key not in evidence_keys:
                        model.evidence.append(Evidence(path, f"L{node.lineno}-{getattr(node, 'end_lineno', node.lineno)}::{qname}",
                            source.splitlines()[node.lineno-1][:240] if source.splitlines() else "", "source_symbol", f"S{len(evidence_keys)+1:04d}"))
                        evidence_keys.add(key)
            for fn in found["functions"]:
                if fn["file"] != path: continue
                for call in fn["calls"]:
                    short = call.rsplit(".", 1)[-1]
                    if short in fn_by_name:
                        for target in fn_by_name[short]:
                            found["call_edges"].append({"source": fn["symbol"], "target": target, "file": path, "line": fn["line"]})
            lower = source.lower()
            for term in ("q_proj", "k_proj", "v_proj", "qkv_proj", "q_gate_proj", "o_proj", "rotary_emb", "apply_rotary", "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj"):
                if term in lower: found["attention_terms"].append(term)
            for term in ("gate_proj", "up_proj", "down_proj", "gate_up_proj", "experts", "router", "topk"):
                if term in lower: found["ffn_terms"].append(term)
            for term in ("past_key_value", "kv_cache", "cache_position", "update("):
                if term in lower: found["cache_terms"].append(term)
            for category, terms in self.OP_TERMS.items():
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        name = self._call_name(node.func).lower()
                        if any(term in name for term in terms):
                            found["operator_events"].append({"category": category, "op": name, "file": path, "line": node.lineno})
                            line = source.splitlines()[node.lineno-1] if source.splitlines() else ""
                            evidence_id = f"S{len(evidence_keys)+1:04d}"
                            ev_key = (path, node.lineno, "op:"+name)
                            if ev_key not in evidence_keys:
                                model.evidence.append(Evidence(path, f"L{node.lineno}::op:{name}", line[:240], "source_op", evidence_id))
                                evidence_keys.add(ev_key)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    name = self._call_name(node.func).lower().rsplit(".",1)[-1]
                    if name in ("view","reshape","transpose","permute","flatten","split","chunk","cat","matmul","bmm","mm"):
                        args=[]
                        for arg in node.args[1:]:
                            try: args.append(ast.unparse(arg)[:100])
                            except Exception: args.append(type(arg).__name__)
                        found["shape_events"].append({"op":name,"file":path,"line":node.lineno,"args":args})
        for k in ("classes", "methods", "attention_terms", "ffn_terms", "cache_terms"):
            found[k] = sorted(set(found[k]))
        found["call_edges"] = sorted({(x['source'], x['target'], x['file'], x['line']) for x in found['call_edges']})
        found["call_edges"] = [dict(source=a, target=b, file=c, line=d) for a,b,c,d in found["call_edges"]]
        dep_keys=sorted({(x['source'],x['target'],x['file'],x['line'],x['function']) for x in found['tensor_dependencies']})
        found["tensor_dependencies"]=[dict(source=a,target=b,file=c,line=d,function=e) for a,b,c,d,e in dep_keys]
        found["operator_events"] = sorted(found["operator_events"], key=lambda x: (x['file'], x['line'], x['op']))
        by_symbol = {f["symbol"]: f for f in found["functions"]}
        roots = [f["symbol"] for f in found["functions"] if f["symbol"].split(".")[-1] in ("forward", "__call__")]
        found["forward_roots"] = roots
        adjacency = defaultdict(list)
        for edge in found["call_edges"]: adjacency[edge["source"]].append(edge["target"])
        for root in roots:
            chain=[]; seen=set(); stack=[(root,0)]
            while stack and len(chain)<200:
                symbol, depth=stack.pop()
                if symbol in seen or depth>12: continue
                seen.add(symbol); chain.append({"symbol":symbol,"depth":depth,"source":by_symbol.get(symbol,{})})
                for target in reversed(adjacency.get(symbol,[])): stack.append((target,depth+1))
            found["forward_chains"].append({"root":root,"nodes":chain})
        if not found["functions"]:
            found["unresolved"].append("未获取可解析的 Python Forward/模块源码；无法建立源码调用链")
        if not found["call_edges"]:
            found["unresolved"].append("未解析到仓库内可静态匹配的函数调用边；动态 dispatch/继承/外部框架调用可能不可见")
        if not found["tensor_dependencies"]:
            found["unresolved"].append("未提取到局部张量变量定义-使用依赖；跨函数别名、容器、闭包及框架图捕获不可静态完整恢复")
        return found

    @staticmethod
    def _call_name(node):
        parts=[]
        while isinstance(node, ast.Attribute):
            parts.append(node.attr); node=node.value
        if isinstance(node, ast.Name): parts.append(node.id)
        elif isinstance(node, ast.Call): parts.append("<call-result>")
        return ".".join(reversed(parts))
