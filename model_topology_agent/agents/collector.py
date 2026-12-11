import json
from ..models import ModelSpec, Evidence
from ..hf_source import HFRepository

class EvidenceCollector:
    def run(self, repo: HFRepository) -> ModelSpec:
        cfg = json.loads(repo.contents["config.json"])
        arch = cfg.get("architectures") or []
        model_type = cfg.get("model_type", "")
        ev = [Evidence("config.json", "$.architectures", json.dumps(arch), "config", "E001"),
              Evidence("config.json", "$.model_type", model_type, "config", "E002")]
        for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                    "intermediate_size", "vocab_size", "max_position_embeddings", "num_local_experts",
                    "num_experts_per_tok", "tie_word_embeddings"):
            if key in cfg:
                ev.append(Evidence("config.json", f"$.{key}", str(cfg[key]), "config", f"E{len(ev)+1:03d}"))
        if "README.md" in repo.contents:
            ev.append(Evidence("README.md", "front matter / model card", repo.contents["README.md"][:3000], "model_card", f"E{len(ev)+1:03d}"))
        for name in repo.contents:
            if name.endswith(".py"):
                ev.append(Evidence(name, "file", "自定义模型源码已读取；未执行", "source", f"E{len(ev)+1:03d}"))
        warnings = []
        if not arch: warnings.append("config.json 未提供 architectures；需要从源码或模型卡进一步确认")
        if not any(x.endswith(".py") for x in repo.contents):
            warnings.append("未读取到自定义 modeling*.py；若模型依赖 remote code，拓扑将受限")
        return ModelSpec(repo.repo_id, repo.revision, repo.commit, arch, model_type, cfg,
                         repo.files, {k:v for k,v in repo.contents.items() if k.endswith('.py')}, ev, warnings)
