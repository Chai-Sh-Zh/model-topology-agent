"""Recheck the SD3.5 snapshot against the pinned official tree and source URLs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model_topology_agent.hf_source import HuggingFaceSource


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,default=Path('examples/sd35-large.metadata.json'))
    parser.add_argument('--output',type=Path,default=Path('out/sd35-provenance.json'))
    args=parser.parse_args()
    repo=HuggingFaceSource.load_snapshot(args.snapshot,'stabilityai/stable-diffusion-3.5-large')
    source=HuggingFaceSource()
    tree_url=f'https://huggingface.co/api/models/{repo.repo_id}/tree/{repo.commit}?recursive=true&expand=false'
    tree=json.loads(source._get(tree_url))
    oids={entry['path']:entry['oid'] for entry in tree if entry.get('type')=='file'}
    def verify(item):
        name,record=item
        url=record['source_url']
        assert urlsplit(url).scheme=='https' and urlsplit(url).netloc=='huggingface.co'
        expected_prefix=f"https://huggingface.co/{repo.provenance['source_repo_id']}/resolve/{repo.provenance['source_commit']}/"
        assert url==expected_prefix+name
        body=source._get(url,4_000_000)
        sha=hashlib.sha256(body).hexdigest()
        blob=hashlib.sha1(f'blob {len(body)}'.encode()+bytes([0])+body).hexdigest()
        assert body.decode()==repo.contents[name] and sha==record['sha256']
        assert blob==record['git_blob_oid']==oids[name]
        return dict(path=name,source_url=url,bytes=len(body),sha256=sha,git_blob_oid=blob,official_tree_matches=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        files=list(executor.map(verify,repo.provenance['files'].items()))
    report=dict(passed=True,repo_id=repo.repo_id,commit=repo.commit,official_tree_url=tree_url,
                snapshot_sha256=repo.provenance['snapshot_sha256'],files=files,
                limitations=['The official file endpoints require authentication in this session. Public-copy bytes match the official tree blob identifiers.',
                             'No weights were downloaded. These metadata checks do not evaluate generated-image quality.'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+chr(10))
    print(f"{len(files)} files match the pinned official tree")


if __name__=='__main__':
    main()
