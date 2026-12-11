"""Optional OpenAI-compatible architecture specialist. Disabled unless configured."""
import json, os, re, urllib.request

class LLMTopologyAdapter:
    def __init__(self):
        self.key=os.getenv("OPENAI_API_KEY")
        self.base=os.getenv("OPENAI_BASE_URL","https://api.openai.com/v1").rstrip("/")
        self.model=os.getenv("MODEL_TOPOLOGY_LLM_MODEL","gpt-4.1")
    def enabled(self): return bool(self.key)
    def analyze(self, evidence: dict) -> dict:
        if not self.enabled(): raise RuntimeError("未配置 OPENAI_API_KEY")
        system=("You are a source-grounded neural-network architecture reverse engineer. "
                "Return ONLY JSON. Never infer unsupported operators. Every nontrivial claim must cite evidence IDs. "
                "Separate confirmed facts, source-backed inference, and unknowns. Produce graph nodes and directed edges.")
        user={"task":"Infer the model's logical operator topology from these Hugging Face artifacts.",
              "constraints":["Do not execute remote code.","Do not treat generation sampling as model forward operators.",
                "Do not invent tensor dimensions; use symbolic dimensions if unknown.","Mark KV cache only if causal decoder semantics/source support it.",
                "Do not claim exact kernel decomposition from fused source ops."],"evidence":evidence,
              "output_schema":{"summary":"string","confidence":"high|medium|low","graphs":[{"id":"root|block|attention|ffn","level":"string","title":"string","description":"string","parent":"string|null","nodes":[{"id":"string","op":"string","shape":"string","formula":"string","kind":"input|op|cache|external|module","drill":"string|null","evidence":["evidence-id"]}],"edges":[{"source":"node-id","target":"node-id","kind":"activation|residual|kv_cache|routing|external","label":"string"}]}],"assumptions":["string"],"unresolved":["string"]}}
        body=json.dumps({"model":self.model,"temperature":0,"response_format":{"type":"json_object"},"messages":[{"role":"system","content":system},{"role":"user","content":json.dumps(user,ensure_ascii=False)}]}).encode()
        req=urllib.request.Request(self.base+"/chat/completions",data=body,headers={"Authorization":"Bearer "+self.key,"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=120) as r: data=json.loads(r.read())
        content=data["choices"][0]["message"]["content"]
        return json.loads(content)
