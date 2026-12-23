"""Optional, explicitly selected local BBuf resolver. Its output is never graph evidence."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit


def _diagram(item: dict) -> dict:
    fields = ('title', 'url', 'source', 'path')
    if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item[k].strip() for k in fields):
        raise ValueError('Incomplete reference')
    url = urlsplit(item['url'])
    if url.scheme != 'https' or not url.hostname or url.username or url.password:
        raise ValueError('Invalid reference URL')
    return {key: item[key] for key in fields}


def lookup_diagram(repo_id: str, resolver: Path | None) -> dict:
    if resolver is None:
        return {'kind': 'disabled'}
    query = f'https://huggingface.co/{repo_id}'
    record = {'provider': 'BBuf/model-architecture-diagram', 'query': query}
    try:
        script = Path(resolver).expanduser().resolve(strict=True)
        record['script_sha256'] = hashlib.sha256(script.read_bytes()).hexdigest()
        index = script.parent.parent / 'references' / 'diagram-index.json'
        if index.is_file():
            record['index_sha256'] = hashlib.sha256(index.read_bytes()).hexdigest()
        result = subprocess.run(
            [sys.executable, '-I', str(script), query, '--format', 'json'],
            stdin=subprocess.DEVNULL, capture_output=True, timeout=5, check=True,
        )
        response = json.loads(result.stdout)
        if not isinstance(response, dict) or response.get('query') != query:
            raise ValueError('Query mismatch')
        if response.get('kind') == 'no_match':
            return {**record, 'kind': 'no_match'}
        items = response.get('diagrams')
        if response.get('kind') == 'existing' and isinstance(items, list) and items:
            return {**record, 'kind': 'existing', 'diagrams': [_diagram(d) for d in items]}
    except subprocess.TimeoutExpired:
        return {**record, 'kind': 'timeout'}
    except OSError:
        return {**record, 'kind': 'unavailable'}
    except (ValueError, subprocess.CalledProcessError, RecursionError, RuntimeError):
        pass
    return {**record, 'kind': 'error'}
