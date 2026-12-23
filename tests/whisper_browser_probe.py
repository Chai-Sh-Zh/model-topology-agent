import hashlib
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "out/whisper-large-v3.html"
SVG = HTML.with_suffix(".svg")
AUDIT = ROOT / "out/whisper-large-v3.audit.json"
OUT = ROOT / "out/whisper-browser-probe.json"

CHECK_GEOMETRY = r"""(svg, graph) => {
 const nodes=[...svg.querySelectorAll('g[data-node]')], errors=[], overlap=[], textOverflow=[], edgeHits=[], arrowIssues=[];
 const rects=new Map(nodes.map(n=>[n.dataset.node,n.querySelector('rect').getBoundingClientRect()]));
 const edges=[...svg.querySelectorAll('path[data-source]')];
 if(nodes.length!==graph.nodes.length || edges.length!==graph.edges.length) errors.push('graph/node/edge count mismatch');
 for(let i=0;i<nodes.length;i++) {
  const a=rects.get(nodes[i].dataset.node);
  for(const t of nodes[i].querySelectorAll('text')) {const b=t.getBoundingClientRect(); if(b.left<a.left-2||b.right>a.right+2||b.top<a.top-2||b.bottom>a.bottom+2) textOverflow.push(nodes[i].dataset.node)}
  for(let j=i+1;j<nodes.length;j++){const b=rects.get(nodes[j].dataset.node);if(a.left<b.right&&b.left<a.right&&a.top<b.bottom&&b.top<a.bottom)overlap.push([nodes[i].dataset.node,nodes[j].dataset.node])}
 }
 const dist=(p,r)=>Math.hypot(Math.max(0,r.left-p.x,p.x-r.right),Math.max(0,r.top-p.y,p.y-r.bottom));
 const closest=p=>[...rects].sort((a,b)=>dist(p,a[1])-dist(p,b[1]))[0];
 for(const path of edges){const length=path.getTotalLength(),matrix=path.getScreenCTM(),point=d=>path.getPointAtLength(d).matrixTransform(matrix),first=point(0),last=point(length),src=closest(first),dst=closest(last);if(!path.getAttribute('marker-end')||dist(last,dst[1])>18)arrowIssues.push([src[0],dst[0]]);if(!graph.edges.some(e=>e.source===src[0]&&e.target===dst[0]))errors.push('unexpected edge '+src[0]+' -> '+dst[0]);for(let d=0;d<length;d+=2){const p=point(d);for(const [id,r] of rects)if(id!==src[0]&&id!==dst[0]&&p.x>r.left+1&&p.x<r.right-1&&p.y>r.top+1&&p.y<r.bottom-1){edgeHits.push([src[0],dst[0],id]);break}}}
 return {nodes:nodes.length,edges:edges.length,errors,overlap,textOverflow,edgeHits,arrowIssues};
}""";


def check_overview(page):
    svg = page.locator("#staticOverview > svg")
    assert svg.count() == 1 and svg.is_visible()
    assert "Whisper large-v3" in svg.locator("title").text_content()
    labels = svg.locator("text").all_text_contents()
    assert {"[B,128,3000]", "[B,1500,1280]", "[B,T,51866]"} <= set(labels)
    assert svg.get_by_text("Whisper large-v3", exact=True).is_visible()


def check_narrow_overview(page):
    page.set_viewport_size({"width": 390, "height": 844})
    check_overview(page)
    overview = page.locator("#staticOverview")
    assert overview.evaluate(
        "el => el.scrollWidth > el.clientWidth && ['auto', 'scroll'].includes(getComputedStyle(el).overflowX)"
    )
    overview.evaluate("el => el.scrollLeft = el.scrollWidth")
    assert overview.evaluate("el => el.scrollLeft > 0")
    assert overview.locator("svg").get_by_text("[B,T,51866]", exact=True).evaluate(
        "node => { const r = node.getBoundingClientRect(); const p = node.closest('#staticOverview').getBoundingClientRect(); return r.right > p.left && r.left < p.right && r.bottom > p.top && r.top < p.bottom; }"
    )
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def main():
    assert HTML.read_bytes().count(SVG.read_bytes().strip()) == 1
    report = {"errors": [], "requests": [], "graphs": {}}
    with sync_playwright() as pw:
        executable = os.getenv("CHROMIUM_EXECUTABLE") or shutil.which("google-chrome") or shutil.which("chromium")
        browser = pw.chromium.launch(executable_path=executable)
        with TemporaryDirectory() as folder:
            standalone = Path(folder) / HTML.name
            shutil.copyfile(HTML, standalone)
            static = browser.new_page(offline=True, java_script_enabled=False,
                                      viewport={"width": 1600, "height": 1000})
            requests = []
            static.on("request", lambda req: requests.append(req.url))
            static.goto(standalone.as_uri())
            check_overview(static)
            assert not static.locator("#detail-panel").is_visible()
            check_narrow_overview(static)
            assert requests == [standalone.as_uri()]
            static.close()

        page = browser.new_page(offline=True, viewport={"width": 1600, "height": 1000})
        page.on("request", lambda req: report["requests"].append(req.url))
        page.on("pageerror", lambda error: report["errors"].append(str(error)))
        page.on("console", lambda message: report["errors"].append(message.text) if message.type == "error" else None)
        page.goto(HTML.as_uri())
        page.wait_for_timeout(250)
        check_overview(page)
        assert page.locator("#staticOverview").evaluate("el => el.scrollWidth === el.clientWidth")
        page.locator(".overview-link").click()
        assert page.locator("#graphCanvas").evaluate(
            "node => { const r = node.getBoundingClientRect(); return r.bottom > 0 && r.top < innerHeight; }"
        )
        assert page.locator('#rootCanvas svg[data-graph-id="root"]').is_visible()
        assert page.locator("#graphCount").text_content().startswith("228")
        assert page.locator("#tabs button").count() == 4
        graphs = {item["id"]: item for item in json.loads(page.locator("#model-data").text_content())["graphs"]}

        def check(graph_id):
            graph = graphs[graph_id]
            page.evaluate("id => open(id)", graph_id)
            page.wait_for_timeout(10)
            svg = page.locator("#graphCanvas svg")
            assert svg.get_attribute("data-graph-id") == graph_id
            assert svg.locator("g[data-node]").count() == len(graph["nodes"]), graph_id
            assert svg.locator("path[data-source]").count() == len(graph["edges"]), graph_id
            geometry=svg.evaluate(CHECK_GEOMETRY,graph)
            assert not any(geometry[key] for key in ("errors","overlap","textOverflow","edgeHits","arrowIssues")), (graph_id,geometry)
            report["graphs"][graph_id] = geometry

        for graph_id in (
            "root", "preprocessing", "encoder", "decoder_module", "encoder_block_0",
            "encoder_attention_0", "encoder_ffn_0", "decoder_block_0",
            "decoder_self_attention_0", "decoder_cross_attention_0", "decoder_ffn_0",
            "encoder_block_31", "decoder_cross_attention_31",
        ):
            check(graph_id)
        for graph_id in graphs:
            check(graph_id)
        page.locator('#tabs button[data-view="decoder_module"]').click()
        page.locator('g[data-node="blocks"]').click()
        assert page.locator("#graphCanvas svg").get_attribute("data-graph-id") == "decoder_block_0"
        page.locator("#layerSelect").select_option("31")
        assert page.locator("#graphCanvas svg").get_attribute("data-graph-id") == "decoder_block_31"
        page.locator('g[data-node="cross_attn"]').press("Enter")
        assert page.locator("#graphCanvas svg").get_attribute("data-graph-id") == "decoder_cross_attention_31"
        page.locator('g[data-node="cross_kv"]').click()
        assert "Cross KV cache" in page.locator("#nodeTitle").text_content()
        assert page.locator("#nodeEvidence").text_content().strip()
        page.keyboard.press("Escape")
        assert page.locator("#graphCanvas svg").get_attribute("data-graph-id") == "decoder_block_31"
        page.locator('#tabs button[data-view="root"]').click()
        check_narrow_overview(page)
        browser.close()
    report["pass"] = not report["errors"] and report["requests"] == [HTML.as_uri()]
    report.update(
        inline_overview={"svg_sha256": hashlib.sha256(SVG.read_bytes()).hexdigest(),
                         "standalone_without_js": True, "visible_with_js": True,
                         "scrollable_at_390px": True, "scrollable_without_js": True,
                         "fits_desktop": True, "detail_link_works": True,
                         "standalone_request_count": len(requests)},
        html_sha256=hashlib.sha256(HTML.read_bytes()).hexdigest(),
        audit_sha256=hashlib.sha256(AUDIT.read_bytes()).hexdigest(),
    )
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    assert report["pass"]


if __name__ == "__main__":
    main()
