from __future__ import annotations
import json, os, re, urllib.request, urllib.error
from dataclasses import dataclass
from typing import Any

@dataclass
class HFRepository:
    repo_id: str
    revision: str
    commit: str
    files: list[str]
    contents: dict[str, str]

class HuggingFaceSource:
    """Read-only Hub client. Never imports or executes repository Python code."""
    def __init__(self, token: str | None = None, timeout: int = 30):
        self.token = token or os.getenv("HF_TOKEN")
        self.timeout = timeout

    @staticmethod
    def parse_url(value: str) -> tuple[str, str]:
        value = value.strip()
        m = re.search(r"huggingface\.co/([^/?#]+/[^/?#]+)(?:/(?:tree|blob)/([^/?#]+))?", value)
        if m:
            return m.group(1).strip("/"), m.group(2) or "main"
        if re.fullmatch(r"[\w.-]+/[\w.-]+", value):
            return value, "main"
        raise ValueError("请输入 Hugging Face 模型 URL 或 namespace/model 格式")

    def _get(self, url: str) -> bytes:
        headers = {"User-Agent": "model-topology-agent/0.2.0"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 401: raise RuntimeError("模型仓库需要认证：请设置 HF_TOKEN") from e
            if e.code == 404: raise RuntimeError("模型仓库、revision 或文件不存在/不可访问") from e
            raise RuntimeError(f"Hugging Face 请求失败 HTTP {e.code}: {url}") from e

    def load(self, repo_id: str, revision: str = "main") -> HFRepository:
        base = "https://huggingface.co"
        tree_url = f"{base}/api/models/{repo_id}/tree/{revision}?recursive=true&expand=false"
        tree = json.loads(self._get(tree_url))
        files = [x.get("path", "") for x in tree if x.get("type") == "file"]
        commit = ""
        try:
            info = json.loads(self._get(f"{base}/api/models/{repo_id}/revision/{revision}"))
            commit = info.get("sha", "")
        except Exception:
            pass
        wanted = ["config.json", "README.md", "generation_config.json", "tokenizer_config.json",
                  "model.safetensors.index.json", "pytorch_model.bin.index.json"]
        # Include custom modeling/configuration code; bounded by count and bytes.
        code = [f for f in files if f.endswith(".py") and ("model" in f.lower() or "configuration" in f.lower())]
        wanted += code[:12]
        contents: dict[str, str] = {}
        for name in dict.fromkeys(wanted):
            if name not in files: continue
            try:
                raw = self._get(f"{base}/{repo_id}/resolve/{revision}/{name}")
                max_bytes = 4_000_000 if name.endswith(".index.json") else 1_500_000
                if len(raw) > max_bytes:
                    continue
                contents[name] = raw.decode("utf-8", errors="replace")
            except Exception:
                continue
        if "config.json" not in contents:
            raise RuntimeError("仓库中没有可读取的 config.json，无法建立可靠的模型拓扑")
        return HFRepository(repo_id, revision, commit, files, contents)
