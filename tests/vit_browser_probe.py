"""Check the generated google/vit-base-patch16-224 page offline in Chromium.

Run from the repository root with the project's test dependencies installed:
    python tests/vit_browser_probe.py [out/vit-base-patch16-224.html]
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil

from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'out'
ARTIFACTS = ROOT / 'tests' / 'artifacts'
COMMIT = '3f49326eb077187dfe1c2a2bb15fbd74e6ab91e3'

# Use unscaled SVG coordinates for both rectangles and paths. An arrow can
# approach any side of its target, including from below on a residual path.
CHECK_SVG = r"""(svg, graph) => {
    const errors = [], overlap = [], textOverflow = [], edgeHits = [], arrowIssues = [];
    const nodes = [...svg.querySelectorAll('g.agent-node')];
    const edges = [...svg.querySelectorAll('path.agent-edge')];
    const rects = new Map(nodes.map(n => [n.dataset.nodeId, n.querySelector('rect').getBBox()]));
    const bounds = svg.viewBox.baseVal;
    const inside = (a,b) => a.x >= b.x && a.y >= b.y &&
        a.x+a.width <= b.x+b.width && a.y+a.height <= b.y+b.height;
    if (svg.dataset.graphId !== graph.id || !svg.clientWidth || !svg.clientHeight)
        errors.push('wrong or empty view: ' + svg.dataset.graphId);
    if (nodes.length !== graph.nodes.length || rects.size !== nodes.length || edges.length !== graph.edges.length)
        errors.push('missing or duplicate elements');
    for (const [i, node] of nodes.entries()) {
        const id = node.dataset.nodeId, a = rects.get(id);
        const expected = graph.nodes.find(n => n.id === id);
        if (!expected || node.querySelector('.label').textContent !== expected.op + (expected.drill ? ' ↗' : '') ||
            node.querySelector('.tensor').textContent !== expected.shape || !inside(a, bounds) ||
            !node.getBoundingClientRect().width) errors.push('node: ' + id);
        for (const text of node.querySelectorAll('text')) {
            if (!inside(text.getBBox(), a)) textOverflow.push(id);
        }
        for (const other of nodes.slice(i+1)) {
            const b = rects.get(other.dataset.nodeId);
            if (a.x < b.x+b.width && b.x < a.x+a.width && a.y < b.y+b.height && b.y < a.y+a.height)
                overlap.push([id, other.dataset.nodeId]);
        }
    }
    const remaining = graph.edges.slice();
    const gap = (p,r) => Math.hypot(Math.max(0, r.x-p.x, p.x-r.x-r.width),
                                    Math.max(0, r.y-p.y, p.y-r.y-r.height));
    for (const edge of edges) {
        const {source, target} = edge.dataset;
        const i = remaining.findIndex(e => e.source === source && e.target === target && edge.classList.contains(e.kind));
        if (i < 0 || !rects.has(source) || !rects.has(target)) {
            errors.push('unexpected edge: ' + source + ' → ' + target);
            continue;
        }
        const [expected] = remaining.splice(i,1);
        if (edge.querySelector('title').textContent !== source+' → '+target+' · '+expected.evidence.join(', '))
            errors.push('edge evidence: ' + source + ' → ' + target);
        const length = edge.getTotalLength(), end = edge.getPointAtLength(length);
        const prev = edge.getPointAtLength(length-1), dest = rects.get(target);
        const marker = edge.getAttribute('marker-end')?.match(/^url\(#([\w-]+)\)$/);
        if (!marker || !svg.querySelector('marker#'+marker[1]+' path') || length < 1 ||
            Math.abs(gap(end,dest) - 4) > 0.1 || gap(prev,dest) <= gap(end,dest) ||
            gap(edge.getPointAtLength(0),rects.get(source)) > 0.1) arrowIssues.push([source,target]);
        const hits = new Set();
        for (let d=0; d<=length; d+=2) {
            const p = edge.getPointAtLength(d);
            for (const [id,r] of rects) {
                if (id !== source && id !== target && p.x > r.x && p.x < r.x+r.width &&
                    p.y > r.y && p.y < r.y+r.height) hits.add(id);
            }
        }
        for (const id of hits) edgeHits.push([source,target,id]);
    }
    return {nodes:nodes.length, edges:edges.length, errors, overlap, textOverflow, edgeHits, arrowIssues};
}"""


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def check_page(page, audit, report):
    topology = audit['topology']
    model = topology['model']
    require(model['repo_id'] == 'google/vit-base-patch16-224' and model['commit'] == COMMIT,
            'Expected the fixed ViT-B/16 checkpoint')
    require(audit['validation_errors'] == [], 'Audit contains validation errors')
    data = json.loads(page.locator('#model-data').text_content())
    expected = {key: model[key] for key in ('repo_id', 'revision', 'commit', 'weight_index', 'evidence')}
    expected.update(graphs=topology['graphs'], vit=audit['shape_facts']['vit'])
    for key, value in expected.items():
        require(data[key] == value, f'Embedded {key} differs from audit')
    report['commit'] = model['commit']
    graphs = {g['id']: g for g in topology['graphs']}
    canvas = page.locator('#graphCanvas svg')

    def check_graph(graph_id):
        report['graphs'][graph_id] = canvas.evaluate(CHECK_SVG, graphs[graph_id])
        view, _, layer = graph_id.partition('_')
        if layer in ('', '11'):
            page.screenshot(path=ARTIFACTS / f'vit-{view}.png', full_page=True)

    def select_layer(i):
        page.locator(f'#layers button[data-layer="{i}"]').click()

    def node(name):
        return canvas.locator(f'[data-node-id="{name}"]')

    def check_selection(action, graph_id, node_id):
        require(canvas.get_attribute('data-graph-id') == graph_id, f'{action}: wrong graph')
        selected = canvas.locator('.agent-node.selected').get_attribute('data-node-id')
        require(selected == node_id, f'{action}: selected {selected}, expected {node_id}')
        spec = next(n for n in graphs[graph_id]['nodes'] if n['id'] == node_id)
        for field, key in [('Title', 'op'), ('Text', 'formula'), ('Shape', 'shape')]:
            require(page.locator('#formula' + field).text_content() == spec[key], f'{action}: wrong {key}')
        require(page.locator('#parameters code').all_text_contents() == spec['parameters'],
                f'{action}: parameter ownership mismatch')
        refs = set(spec['evidence'])
        for edge in graphs[graph_id]['edges']:
            if node_id in (edge['source'], edge['target']):
                refs.update(edge['evidence'])
        shown = page.locator('#formulaEvidence summary').all_text_contents()
        require({s.split()[0] for s in shown} == refs and refs, f'{action}: evidence mismatch')
        report['interaction'][action] = f'{graph_id}/{node_id}'

    check_selection('initial', 'block_0', 'attention')
    report['overview'] = page.locator('#overview svg').evaluate(CHECK_SVG, graphs['root'])
    for view in ('root', 'embeddings'):
        page.locator(f'button[data-view="{view}"]').click()
        check_graph(view)
    for i in range(12):
        select_layer(i)
        for view in ('block', 'attention', 'mlp'):
            page.locator(f'button[data-view="{view}"]').click()
            check_graph(f'{view}_{i}')
    require(len(topology['graphs']) == 38 and report['graphs'].keys() == graphs.keys(), 'Incomplete graph coverage')
    for name, result in [('overview', report['overview']), *report['graphs'].items()]:
        if any(result[k] for k in ('errors', 'overlap', 'textOverflow', 'edgeHits', 'arrowIssues')):
            report['errors'].append(f'{name}: see geometry or audit differences')

    page.locator('#overview [data-node-id="encoder"]').click()
    check_selection('overview_drill', 'block_11', 'attention')
    node('attention').click()
    node('q_proj').click()
    check_selection('query', 'attention_11', 'q_proj')
    page.locator('#formulaEvidence summary').first.click()
    require(page.locator('#formulaEvidence p').first.is_visible(), 'Evidence did not expand')
    select_layer(0)
    check_selection('switch_layer', 'attention_0', 'q_proj')
    node('score').press('Enter')
    check_selection('enter', 'attention_0', 'score')
    page.keyboard.press('Escape')
    check_selection('escape', 'block_0', 'attention')
    node('mlp').press('Enter')
    check_selection('keyboard_drill', 'mlp_0', 'fc1')
    page.locator('#back').click()
    check_selection('back', 'block_0', 'mlp')
    page.set_viewport_size({'width': 390, 'height': 844})
    page.locator('#layer').select_option('11')
    check_selection('narrow_screen', 'block_11', 'mlp')
    require(page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'Page overflows narrow screen')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('html', nargs='?', type=Path, default=OUT / 'vit-base-patch16-224.html')
    parser.add_argument('-o', '--output', type=Path, default=OUT / 'vit-browser-probe.json')
    args = parser.parse_args()
    html = args.html.resolve()
    audit_path = html.with_suffix('.audit.json')
    if args.output.resolve() in (html, audit_path):
        parser.error('Choose a report path distinct from the HTML and audit')
    try:
        report_url = html.relative_to(ROOT).as_posix()
    except ValueError:
        report_url = html.as_uri()
    report = {'url': report_url, 'requests': [], 'errors': [], 'graphs': {}, 'interaction': {}}
    executable = os.getenv('CHROMIUM_EXECUTABLE') or shutil.which('google-chrome') or shutil.which('chromium')
    try:
        audit = audit_path.read_bytes()
        report['html_sha256'] = sha256(html.read_bytes()).hexdigest()
        report['audit_sha256'] = sha256(audit).hexdigest()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=executable)
            report['browser'] = browser.version
            page = browser.new_page(offline=True, viewport={'width': 1600, 'height': 1000})
            page.set_default_timeout(5000)
            page.on('request', lambda req: report['requests'].append(
                'local HTML file' if req.url == html.as_uri() else req.url))
            page.on('pageerror', lambda exc: report['errors'].append(str(exc)))
            page.on('console', lambda msg: report['errors'].append(msg.text) if msg.type == 'error' else None)
            page.goto(html.as_uri())
            check_page(page, json.loads(audit), report)
            browser.close()
            require(report['requests'] == ['local HTML file'], 'Expected only the local HTML request')
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
    report['pass'] = not report['errors']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"{len(report['graphs'])} graphs, pass={report['pass']} — {args.output}")
    if report['errors']:
        raise SystemExit('\n'.join(report['errors']))


if __name__ == '__main__':
    main()
