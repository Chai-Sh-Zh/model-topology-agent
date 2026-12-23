from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.client import HTTPException
from urllib.parse import quote, unquote, urlsplit

from .safetensors_header import MAX_HEADER_SIZE, parse_header


def is_vit_classifier(config: dict) -> bool:
    return (str(config.get("model_type")).lower() == "vit"
            and config.get("architectures") == ["ViTForImageClassification"])


@dataclass
class HFRepository:
    repo_id: str
    revision: str
    commit: str
    files: list[str]
    contents: dict[str, str]
    weight_header: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class _HubRedirect(urllib.request.HTTPRedirectHandler):
    """Preserve auth on Hub redirects only. CDN URLs carry their own authorization."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != "https":
            raise ValueError("要求使用 HTTPS 重定向")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        token = req.get_header("Authorization")
        if token and target.netloc == "huggingface.co":
            new.add_unredirected_header("Authorization", token)
        return new


class HuggingFaceSource:
    """Read-only Hub client. Never imports or executes repository Python code."""
    def __init__(self, token: str | None = None, timeout: int = 30):
        self.token = token or os.getenv("HF_TOKEN")
        self.timeout = timeout
        self._opener = urllib.request.build_opener(_HubRedirect())

    @staticmethod
    def parse_url(value: str) -> tuple[str, str]:
        value = value.strip()
        m = re.match(r"(?:https?://)?huggingface\.co/([\w.-]+/[\w.-]+)(?:/(?:tree|blob|resolve)/([^/?#]+))?(?=[/?#]|$)", value)
        if m:
            return m.group(1), unquote(m.group(2) or "main")
        if re.fullmatch(r"[\w.-]+/[\w.-]+", value):
            return value, "main"
        raise ValueError("请输入 Hugging Face 模型 URL 或 namespace/model 格式")

    def _open(self, url: str, **headers):
        req = urllib.request.Request(url, headers={
            "User-Agent": "model-topology-agent/0.2.0", "Accept-Encoding": "identity", **headers,
        })
        if self.token and urlsplit(url).netloc == "huggingface.co":
            req.add_unredirected_header("Authorization", f"Bearer {self.token}")
        try:
            return self._opener.open(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            e.close()
            if e.code == 401: raise RuntimeError("模型仓库需要认证：请设置 HF_TOKEN") from e
            if e.code == 404: raise RuntimeError("模型仓库、revision 或文件不存在/不可访问") from e
            raise RuntimeError(f"Hugging Face 请求失败 HTTP {e.code}") from e

    def _get(self, url: str, max_bytes: int = 16_000_000) -> bytes:
        with self._open(url) as response:
            result = response.read(max_bytes + 1)
        if len(result) > max_bytes:
            raise ValueError("Hugging Face 元数据超出大小限制")
        return result

    def _range(self, url: str, start: int, end: int, expected_size: int | None) -> tuple[bytes, int]:
        length = end - start + 1
        with self._open(url, Range=f"bytes={start}-{end}") as response:
            # Never read a body if the server ignored Range or selected another interval.
            if response.status != 206:
                raise ValueError("Range 请求未返回 HTTP 206")
            interval = response.headers.get("Content-Range", "")
            match = re.fullmatch(rf"bytes {start}-{end}/([0-9]+)", interval)
            if not match:
                raise ValueError("Content-Range 与请求不符")
            total = int(match.group(1))
            if total <= end or (expected_size is not None and total != expected_size):
                raise ValueError("Content-Range 文件大小不一致")
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise ValueError("Range 响应不是原始字节")
            declared = response.headers.get("Content-Length")
            if declared is not None and declared != str(length):
                raise ValueError("Content-Length 与请求不符")
            body = response.read(length + 1)
            if len(body) != length:
                raise ValueError("Range 响应实际长度与请求不符")
        return body, total

    def _weight_header(self, url: str, expected_size: int | None) -> dict:
        prefix, size = self._range(url, 0, 7, expected_size)
        length = int.from_bytes(prefix, "little")
        if not (0 < length <= MAX_HEADER_SIZE and 8 + length < size):
            raise ValueError("safetensors 头长度无效或超限")
        raw, _ = self._range(url, 8, 7 + length, size)
        return parse_header(raw, size)

    def load(self, repo_id: str, revision: str = "main") -> HFRepository:
        base = "https://huggingface.co"
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo_id) or any(p in {".", ".."} for p in repo_id.split("/")):
            raise ValueError("无效的 Hugging Face 仓库名称")
        info = json.loads(self._get(f"{base}/api/models/{repo_id}/revision/{quote(revision, safe='')}"))
        commit = info.get("sha")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise RuntimeError("无法将 Hugging Face revision 解析为固定提交")
        if re.fullmatch(r"[a-fA-F0-9]{40}", revision) and revision.lower() != commit:
            raise RuntimeError("Hugging Face 返回的提交与指定版本不符")
        tree_url = f"{base}/api/models/{repo_id}/tree/{commit}?recursive=true&expand=false"
        tree = json.loads(self._get(tree_url))
        sizes = {x["path"]: x.get("size") for x in tree if x.get("type") == "file"}
        files = list(sizes)
        root = f"{base}/{repo_id}/resolve/{commit}"
        wanted = ["config.json", "README.md", "generation_config.json", "tokenizer_config.json",
                  "model.safetensors.index.json", "pytorch_model.bin.index.json"]
        # Include custom modeling/configuration code; bounded by count and bytes.
        code = [f for f in files if f.endswith(".py") and ("model" in f.lower() or "configuration" in f.lower())]
        wanted += code[:12]
        contents: dict[str, str] = {}
        for name in dict.fromkeys(wanted):
            if name not in files: continue
            try:
                max_bytes = 4_000_000 if name.endswith(".index.json") else 1_500_000
                raw = self._get(f"{root}/{quote(name)}", max_bytes)
                contents[name] = raw.decode("utf-8", errors="replace")
            except (OSError, HTTPException, ValueError, RuntimeError):
                if name == "config.json":
                    raise
                continue
        if "config.json" not in contents:
            raise RuntimeError("仓库中没有可读取的 config.json，无法建立可靠的模型拓扑")
        repo = HFRepository(repo_id, revision, commit, files, contents)
        if is_vit_classifier(json.loads(contents["config.json"])) and "model.safetensors" in files:
            try:
                repo.weight_header = self._weight_header(f"{root}/model.safetensors", sizes["model.safetensors"])
                repo.weight_header["commit"] = commit
            except (OSError, HTTPException, RuntimeError, ValueError) as error:
                reason = str(error) if isinstance(error, ValueError) else type(error).__name__
                repo.warnings.append(f"无法核验 model.safetensors 头（{reason}），仅按配置和参考实现推导。")
        return repo
