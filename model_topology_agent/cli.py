import argparse, json, sys
from pathlib import Path
from .agents.pipeline import TopologyAgent

def main():
    p=argparse.ArgumentParser(prog='model-topology',description='Generate reference-layout model topology HTML from a Hugging Face model URL')
    p.add_argument('model',help='Hugging Face URL or namespace/model')
    p.add_argument('-o','--output',default='model-topology.html')
    p.add_argument('-r','--revision',default=None)
    p.add_argument('--metadata-snapshot', type=Path, metavar='JSON',
                   help='Explicit local metadata snapshot with content hashes and provenance, read without network access')
    p.add_argument('--diagram-resolver', type=Path, metavar='SCRIPT',
                   help='Optional trusted local BBuf model_architecture_diagram.py script')
    a=p.parse_args()
    try:
        result=TopologyAgent().run(a.model,a.output,a.revision,diagram_resolver=a.diagram_resolver,metadata_snapshot=a.metadata_snapshot)
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except Exception as e:
        print(f'ERROR: {e}',file=sys.stderr); return 2
    return 0
if __name__=='__main__': raise SystemExit(main())
