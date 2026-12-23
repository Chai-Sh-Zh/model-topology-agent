"""Check the SD3.5 standalone page, inspect graph geometry and save an overview PNG."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'out'
ARTIFACTS = ROOT / 'tests' / 'artifacts'
CHECK = r"""(svg,graph) => {
    const nodes=[...svg.querySelectorAll('g[data-node]')], errors=[], overlap=[], textOverflow=[], edgeHits=[], arrowIssues=[];
    const rects=new Map(nodes.map(n=>[n.dataset.node,n.querySelector('rect').getBoundingClientRect()]));
    const edges=[...svg.querySelectorAll('path[marker-end]')];
    if (!svg.clientWidth || !svg.clientHeight || graph.nodes.length!==nodes.length || rects.size!==nodes.length) errors.push('node count');
    if (edges.length!==graph.edges.length) errors.push('edge count '+edges.length+' vs '+graph.edges.length);
    for (let [i,n] of nodes.entries()) {
        const a=rects.get(n.dataset.node), expected=graph.nodes.find(x=>x.id===n.dataset.node);
        if (!expected || !a.width || !a.height) errors.push('missing '+n.dataset.node);
        for (let t of n.querySelectorAll('text')) {
            const b=t.getBoundingClientRect();
            if (b.left<a.left-2 || b.top<a.top-2 || b.right>a.right+2 || b.bottom>a.bottom+2) textOverflow.push(n.dataset.node);
        }
        for (let m of nodes.slice(i+1)) {
            const b=rects.get(m.dataset.node);
            if (a.left<b.right && b.left<a.right && a.top<b.bottom && b.top<a.bottom) overlap.push([n.dataset.node,m.dataset.node]);
        }
    }
    function dist(p,r){return Math.hypot(Math.max(0,r.left-p.x,p.x-r.right),Math.max(0,r.top-p.y,p.y-r.bottom))}
    function closest(p){return [...rects].sort((a,b)=>dist(p,a[1])-dist(p,b[1]))[0]}
    for (const [i,path] of edges.entries()) {
        const len=path.getTotalLength(), matrix=path.getScreenCTM();
        const point=d=>path.getPointAtLength(d).matrixTransform(matrix);
        const first=point(0), last=point(len), src=closest(first), dst=closest(last);
        if (!len || !path.getAttribute('marker-end') || dist(last,dst[1])>18) arrowIssues.push([i,src[0],dst[0]]);
        if (!graph.edges.some(e=>e.source===src[0] && e.target===dst[0])) errors.push('unexpected edge '+src[0]+' -> '+dst[0]);
        const hits=new Set();
        for (let d=0;d<=len;d+=2) {
            let p=point(d);
            for (let [id,r] of rects) if (id!==src[0] && id!==dst[0] && p.x>r.left+1 && p.x<r.right-1 && p.y>r.top+1 && p.y<r.bottom-1) hits.add(id);
        }
        for (let id of hits) edgeHits.push([src[0],dst[0],id]);
    }
    return {nodes:nodes.length,edges:edges.length,errors,overlap,textOverflow,edgeHits,arrowIssues};
}"""


def check(page, audit, report):
    data = json.loads(page.locator('#model-data').text_content())
    topo = audit['topology']
    assert audit['validation_errors'] == []
    assert data['graphs'] == topo['graphs']
    assert data['evidence'] == topo['model']['evidence']
    assert data['commit'] == topo['model']['commit'] == '371acb7e6e7999a3f8b9e17e4582105f3633a0ef'
    assert data['provenance'] == topo['model']['provenance']
    graphs = {g['id']:g for g in data['graphs']}
    def tab(name):
        page.locator(f'#graphTabs button[data-view="{name}"]').click()
    def node(name):
        return page.locator(f'#graphCanvas g[data-node="{name}"]')
    page.locator('#step2').screenshot(path=ARTIFACTS / 'sd35-page-overview.png')
    for name,graph in graphs.items():
        tab(name)
        result = page.locator('#graphCanvas svg').evaluate(CHECK,graph)
        report['graphs'][name] = result
        if any(result[key] for key in ['errors','overlap','textOverflow','edgeHits','arrowIssues']):
            report['errors'].append(f'{name} geometry or graph mismatch')
        page.locator('#step3').screenshot(path=ARTIFACTS / f'sd35-{name}.png')
    # Exercise the operator-level drill path and every selectable transformer layer.
    tab('root')
    node('transformer').click()
    assert page.locator('#graphCanvas svg').get_attribute('data-graph-id') == 'transformer'
    node('blocks').press('Enter')
    assert page.locator('#graphCanvas svg').get_attribute('data-graph-id') == 'block'
    assert page.locator('#layer option').count() == 38
    for index in range(38):
        page.locator('#layer').select_option(str(index))
        expected = 'block_final' if index == 37 else 'block'
        assert page.locator('#graphCanvas svg').get_attribute('data-graph-id') == expected
        assert f'层索引 {index}' in page.locator('#graphTitle').text_content()
        assert page.locator('#layer').input_value() == str(index)
    assert node('context_out').count() == 0
    page.locator('#layer').select_option('0')
    node('joint').press('Enter')
    assert page.locator('#graphCanvas svg').get_attribute('data-graph-id') == 'attention'
    for index in range(38):
        page.locator('#layer').select_option(str(index))
        expected = 'attention_final' if index == 37 else 'attention'
        assert page.locator('#graphCanvas svg').get_attribute('data-graph-id') == expected
        assert f'层索引 {index}' in page.locator('#graphTitle').text_content()
    assert node('context_out').count() == 0
    page.locator('#back').click()
    assert page.locator('#graphCanvas svg').get_attribute('data-graph-id') == 'block_final'
    page.keyboard.press('Escape')
    assert page.locator('#graphCanvas svg').get_attribute('data-graph-id') == 'transformer'
    page.keyboard.press('Escape')
    assert page.locator('#graphCanvas svg').get_attribute('data-graph-id') == 'root'
    assert page.locator('#back').is_disabled()
    report['drill_back_and_38_layers'] = True
    tab('attention')
    item = next(n for n in graphs['attention']['nodes'] if n['evidence'] and not n.get('drill'))
    node(item['id']).press('Enter')
    assert item['op'] in page.locator('#formulaTitle').text_content()
    assert item['shape'] in page.locator('#formulaShape').text_content()
    assert item['formula'] in page.locator('#formulaText').text_content()
    assert page.locator('#formulaEvidence').text_content().strip()
    report['keyboard_and_evidence'] = True
    page.set_viewport_size({'width':390,'height':844})
    tab('root')
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.screenshot(path=ARTIFACTS / 'sd35-narrow.png',full_page=True)
    report['narrow_screen'] = True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('html',nargs='?',type=Path,default=OUT/'stable-diffusion-3.5-large.html')
    parser.add_argument('-o','--output',type=Path,default=OUT/'sd35-browser-probe.json')
    args=parser.parse_args()
    html=args.html.resolve()
    report={'requests':[],'errors':[],'graphs':{}}
    ARTIFACTS.mkdir(parents=True,exist_ok=True)
    try:
        audit=html.with_suffix('.audit.json').read_bytes()
        report.update(html_sha256=hashlib.sha256(html.read_bytes()).hexdigest(),audit_sha256=hashlib.sha256(audit).hexdigest())
        with sync_playwright() as pw:
            exe=os.getenv('CHROMIUM_EXECUTABLE') or shutil.which('google-chrome') or shutil.which('chromium')
            browser=pw.chromium.launch(executable_path=exe)
            page=browser.new_page(offline=True,viewport={'width':1600,'height':1100})
            page.set_default_timeout(5000)
            page.on('request',lambda r:report['requests'].append('local HTML' if r.url==html.as_uri() else r.url))
            page.on('pageerror',lambda e:report['errors'].append(str(e)))
            page.on('console',lambda m:report['errors'].append(m.text) if m.type=='error' else None)
            report['browser']=browser.version
            page.goto(html.as_uri())
            check(page,json.loads(audit),report)
            assert report['requests']==['local HTML']
            browser.close()
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__} {exc}')
    report['pass']=not report['errors']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+chr(10))
    print(f"{len(report['graphs'])} graphs, pass={report['pass']}")
    if not report['pass']:
        raise SystemExit(str(report['errors']))


if __name__=='__main__':
    main()
