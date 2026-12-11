import ast, re
from ..models import ModelSpec

class SourceAnalyzer:
    """Extracts structural signals from source without executing remote code."""
    def run(self, model: ModelSpec) -> dict:
        found = {"classes": [], "methods": [], "attention_terms": [], "ffn_terms": [], "cache_terms": [], "source_signals": []}
        for path, source in model.source_files.items():
            try:
                tree = ast.parse(source)
                for n in ast.walk(tree):
                    if isinstance(n, ast.ClassDef): found["classes"].append(n.name)
                    elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        found["methods"].append(n.name)
            except SyntaxError:
                found["source_signals"].append(f"{path}: AST 解析失败")
            low = source.lower()
            for term in ("q_proj", "k_proj", "v_proj", "qkv_proj", "q_gate_proj", "o_proj", "rotary_emb", "apply_rotary"):
                if term in low: found["attention_terms"].append(term)
            for term in ("gate_proj", "up_proj", "down_proj", "gate_up_proj", "experts", "router", "topk"):
                if term in low: found["ffn_terms"].append(term)
            for term in ("past_key_value", "kv_cache", "cache_position", "update("):
                if term in low: found["cache_terms"].append(term)
        for k in ("classes", "methods", "attention_terms", "ffn_terms", "cache_terms"):
            found[k] = sorted(set(found[k]))
        return found
