"""Real-browser screenshot + geometry + interaction regression.

Run: python tests/visual_regression.py --update-golden
CI:  python tests/visual_regression.py
Set CHROMIUM_EXECUTABLE to override the browser path.
"""
from __future__ import annotations
import argparse, json, os, shutil, sys
from pathlib import Path
from PIL import Image, ImageChops, ImageStat
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
FIXTURES=ROOT/'tests'/'fixtures'; GOLDEN=ROOT/'tests'/'golden'; ARTIFACTS=ROOT/'tests'/'artifacts'
sys.path.insert(0,str(ROOT))
from model_topology_agent.hf_source import HFRepository
from model_topology_agent.agents.collector import EvidenceCollector
from model_topology_agent.agents.source_analyzer import SourceAnalyzer
from model_topology_agent.agents.shape_analyzer import ShapeAnalyzer
from model_topology_agent.agents.topology_builder import RuleTopologyBuilder
from model_topology_agent.agents.renderer import ReferenceHTMLRenderer


def make_fixture(path: Path):
    cfg={"model_type":"mixtral","architectures":["MixtralForCausalLM"],"hidden_size":4096,
         "num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,
         "intermediate_size":14336,"vocab_size":32000,"num_local_experts":8,"num_experts_per_tok":2}
    source='''class MixtralAttention:\n def forward(self, x):\n  q = self.q_proj(x); k = self.k_proj(x); v = self.v_proj(x)\n  return self._attention(q, k, v)\n def _attention(self, q, k, v):\n  scores = torch.matmul(q, k.transpose(-1, -2))\n  p = torch.softmax(scores, dim=-1)\n  return self.o_proj(torch.matmul(p, v))\nclass MixtralBlockSparseTop2MLP:\n def forward(self, x):\n  return self._route(x)\n def _route(self, x):\n  scores = self.router(x); ids = torch.topk(scores, 2)\n  return self.experts(x, ids)\n'''
    repo=HFRepository('fixture/mixtral-visual','main','fixture-commit',['config.json','modeling_mixtral.py'],
                      {'config.json':json.dumps(cfg),'modeling_mixtral.py':source})
    model=EvidenceCollector().run(repo); signals=SourceAnalyzer().run(model)
    shapes=ShapeAnalyzer().run(model.config,signals)
    topo=RuleTopologyBuilder().run(model,signals,shapes)
    ReferenceHTMLRenderer().render(topo,path)



def make_adapter_fixture(path: Path, config: dict, source: str='', index_data: dict | None = None):
    files=['config.json']+(['modeling_fixture.py'] if source else [])+(['model.safetensors.index.json'] if index_data else [])
    contents={'config.json':json.dumps(config), **({'modeling_fixture.py':source} if source else {}), **({'model.safetensors.index.json':json.dumps(index_data)} if index_data else {})}
    repo=HFRepository('fixture/'+config['model_type']+'-visual','main','fixture-commit',files,contents)
    model=EvidenceCollector().run(repo); signals=SourceAnalyzer().run(model)
    shapes=ShapeAnalyzer().run(model.config,signals)
    topo=RuleTopologyBuilder().run(model,signals,shapes)
    ReferenceHTMLRenderer().render(topo,path)


def geometry_audit(page):
    return page.evaluate('''() => {
      const svg=document.querySelector('#graphCanvas svg'); if(!svg) return {error:'missing graph svg'};
      const nodes=[...svg.querySelectorAll('g.agent-node')];
      const rects=nodes.map(g=>({id:g.dataset.nodeId, r:g.querySelector('rect').getBBox(), texts:[...g.querySelectorAll('text')].filter(t=>t.textContent.trim()).map(t=>t.getBBox())}));
      const overlap=[]; for(let i=0;i<rects.length;i++) for(let j=i+1;j<rects.length;j++) {
        const a=rects[i].r,b=rects[j].r;
        if(a.x < b.x+b.width-1 && a.x+a.width > b.x+1 && a.y < b.y+b.height-1 && a.y+a.height > b.y+1) overlap.push([rects[i].id,rects[j].id]);
      }
      const textOverflow=[]; for(const n of rects) for(const t of n.texts) {
        if(t.x < n.r.x+7 || t.x+t.width > n.r.x+n.r.width-5 || t.y < n.r.y || t.y+t.height > n.r.y+n.r.height) textOverflow.push(n.id);
      }
      const byId=Object.fromEntries(rects.map(n=>[n.id,n.r])); const edgeHits=[],arrowIssues=[];
      for(const p of svg.querySelectorAll('path.agent-edge')) {
        const len=p.getTotalLength(), steps=Math.max(8,Math.ceil(len/5)), src=p.dataset.source, dst=p.dataset.target; const end=p.getPointAtLength(len), tr=byId[dst]; if(tr && (tr.x-end.x<0 || tr.x-end.x>25)) arrowIssues.push([src,dst,Math.round(tr.x-end.x)]);
        for(let i=1;i<steps;i++) { const pt=p.getPointAtLength(len*i/steps);
          for(const n of rects) { if(n.id===src||n.id===dst) continue; const r=n.r;
            if(pt.x>r.x+2&&pt.x<r.x+r.width-2&&pt.y>r.y+2&&pt.y<r.y+r.height-2) { edgeHits.push([src,dst,n.id]); break; }
          }
        }
      }
      return {nodeCount:nodes.length,edgeCount:svg.querySelectorAll('path.agent-edge').length,overlap,textOverflow,edgeHits,arrowIssues};
    }''')


def compare_images(actual: Path, expected: Path, threshold=0.015):
    a=Image.open(actual).convert('RGBA'); b=Image.open(expected).convert('RGBA')
    if a.size != b.size: return {"pass":False,"reason":f"size mismatch {a.size} != {b.size}"}
    diff=ImageChops.difference(a,b); stat=ImageStat.Stat(diff)
    mean=sum(stat.mean[:3])/3/255
    return {"pass":mean<=threshold,"mean_abs_diff":round(mean,6),"threshold":threshold}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--update-golden',action='store_true'); args=ap.parse_args()
    GOLDEN.mkdir(parents=True,exist_ok=True); ARTIFACTS.mkdir(parents=True,exist_ok=True)
    generated=ARTIFACTS/'mixtral-visual.html'; make_fixture(generated)
    executable=os.getenv('CHROMIUM_EXECUTABLE') or shutil.which('chromium') or shutil.which('chromium-browser') or shutil.which('google-chrome') or shutil.which('google-chrome-stable')
    report={"browser":executable or 'Playwright bundled Chromium',"screenshots":{},"geometry":{},"interaction":{},"console_errors":[]}
    with sync_playwright() as p:
        launch_args={'headless':True,'args':['--no-sandbox','--disable-dev-shm-usage']}
        if executable: launch_args['executable_path']=executable
        else: report['browser']=p.chromium.executable_path
        browser=p.chromium.launch(**launch_args)
        page=browser.new_page(viewport={"width":1600,"height":1000},device_scale_factor=1)
        page.on('pageerror',lambda exc: report['console_errors'].append(str(exc)))
        page.set_content((FIXTURES/'reference_original.html').read_text(encoding='utf-8'),wait_until='networkidle',timeout=30000)
        for section in ('step2','step3'):
            page.locator('#'+section).screenshot(path=str(ARTIFACTS/f'reference-{section}.png'))
            name=f'reference-{section}.png'; target=GOLDEN/name
            if args.update_golden: shutil.copy2(ARTIFACTS/name,target)
            elif target.exists(): report['screenshots'][name]=compare_images(ARTIFACTS/name,target)
            else: report['screenshots'][name]={"pass":False,"reason":"golden missing; run --update-golden"}
        page.close()
        # A fresh document gets a fresh JavaScript global lexical scope.
        page=browser.new_page(viewport={"width":1600,"height":1000},device_scale_factor=1)
        page.on('pageerror',lambda exc: report['console_errors'].append(str(exc)))
        page.set_content(generated.read_text(encoding='utf-8'),wait_until='networkidle',timeout=30000)
        page.locator('#step2').screenshot(path=str(ARTIFACTS/'generated-step2.png'))
        page.locator('#step3').screenshot(path=str(ARTIFACTS/'generated-step3.png'))
        for name in ('generated-step2.png','generated-step3.png'):
            target=GOLDEN/name
            if args.update_golden: shutil.copy2(ARTIFACTS/name,target)
            elif target.exists(): report['screenshots'][name]=compare_images(ARTIFACTS/name,target)
            else: report['screenshots'][name]={"pass":False,"reason":"golden missing; run --update-golden"}
        minicpm5_index={'metadata':{'total_size':30005121920},'weight_map':{
          'model.embed_tokens.weight':'s0','lm_head.weight':'s0','model.norm.weight':'s0',
          'model.layers.0.self_attn.q_proj.weight':'s0','model.layers.0.self_attn.k_proj.weight':'s0','model.layers.0.self_attn.v_proj.weight':'s0','model.layers.0.self_attn.o_proj.weight':'s0',
          'model.layers.0.mlp.gate_proj.weight':'s0','model.layers.0.mlp.up_proj.weight':'s0','model.layers.0.mlp.down_proj.weight':'s0',
          'model.layers.1.mlp.gate.weight':'s0','model.layers.1.mlp.gate.e_score_correction_bias':'s0',
          'model.layers.1.mlp.shared_experts.gate_proj.weight':'s0','model.layers.1.mlp.shared_experts.up_proj.weight':'s0','model.layers.1.mlp.shared_experts.down_proj.weight':'s0',
          'model.layers.1.mlp.experts.0.gate_proj.weight':'s0','model.layers.1.mlp.experts.0.up_proj.weight':'s0','model.layers.1.mlp.experts.0.down_proj.weight':'s0',
        }}
        adapter_fixtures={
          'deepseek-mla':({"model_type":"deepseek_v2","architectures":["DeepseekV2ForCausalLM"],"hidden_size":4096,"num_hidden_layers":4,"num_attention_heads":32,"kv_lora_rank":512,"q_lora_rank":1536,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,"vocab_size":32000},'class DeepseekAttention:\n def forward(self,x):\n  q_a_proj=1; q_b_proj=1; kv_a_proj_with_mqa=1; kv_b_proj=1\n  return q_b_proj',None),
          'hybrid-attention':({"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"hidden_size":2048,"num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":4,"layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],"sliding_window":4096,"vocab_size":32000},'class Qwen2Attention:\n def forward(self,x):\n  q_proj=1; k_proj=1; v_proj=1; return q_proj',None),
          'multimodal':({"model_type":"llava","architectures":["LlavaForConditionalGeneration"],"hidden_size":4096,"num_hidden_layers":4,"num_attention_heads":32,"vision_config":{"hidden_size":1024},"text_config":{"hidden_size":4096},"vocab_size":32000},'',None),
          'encoder-decoder':({"model_type":"t5","architectures":["T5ForConditionalGeneration"],"is_encoder_decoder":True,"hidden_size":768,"num_layers":6,"num_decoder_layers":6,"num_attention_heads":12,"vocab_size":32128},'class T5Stack:\n def forward(self,x):\n  h=self.block(x); return self.norm(h)\n def block(self,x):\n  return self.attention(x)',None),
          'whisper-audio-seq2seq':({"model_type":"whisper","architectures":["WhisperForConditionalGeneration"],"hidden_size":1280,"num_hidden_layers":4,"num_attention_heads":20,"vocab_size":51865},'',None),
          'minicpm5-moe':({"model_type":"minicpm5_moe","architectures":["MiniCPM5MoEForCausalLM"],"hidden_size":2048,"num_hidden_layers":28,"num_attention_heads":32,"num_key_value_heads":2,"head_dim":128,"intermediate_size":8192,"moe_intermediate_size":512,"vocab_size":130560,"n_routed_experts":160,"n_shared_experts":1,"num_experts_per_tok":16,"first_k_dense_replace":1,"routed_scaling_factor":3.66,"use_gated_attention":True,"rope_theta":5000000,"hidden_act":"silu","rms_norm_eps":1e-6,"tie_word_embeddings":False},'',minicpm5_index),
          'clip-dual-encoder':({"model_type":"clip","architectures":["CLIPModel"],"projection_dim":768,"logit_scale_init_value":2.6592,"vision_config":{"hidden_size":1024,"intermediate_size":4096,"num_attention_heads":16,"num_hidden_layers":24,"image_size":224,"patch_size":14,"hidden_act":"quick_gelu","layer_norm_eps":1e-5},"text_config":{"hidden_size":768,"intermediate_size":3072,"num_attention_heads":12,"num_hidden_layers":12,"vocab_size":49408,"max_position_embeddings":77,"hidden_act":"quick_gelu","layer_norm_eps":1e-5}},'',None),
        }
        report['adapter_geometry']={}
        for adapter_name,(config,source,index_data) in adapter_fixtures.items():
            fixture_path=ARTIFACTS/f'{adapter_name}.html'; make_adapter_fixture(fixture_path,config,source,index_data)
            adapter_page=browser.new_page(viewport={"width":1600,"height":1000},device_scale_factor=1)
            adapter_page.on('pageerror',lambda exc: report['console_errors'].append(str(exc)))
            adapter_page.set_content(fixture_path.read_text(encoding='utf-8'),wait_until='networkidle')
            shot=f'{adapter_name}-step3.png'; adapter_page.locator('#step3').screenshot(path=str(ARTIFACTS/shot))
            target=GOLDEN/shot
            if args.update_golden: shutil.copy2(ARTIFACTS/shot,target)
            elif target.exists(): report['screenshots'][shot]=compare_images(ARTIFACTS/shot,target)
            else: report['screenshots'][shot]={"pass":False,"reason":"golden missing; run --update-golden"}
            per_graph={}
            for tab in adapter_page.locator('#graphTabs button').all():
                label=tab.inner_text(); tab.click(); per_graph[label]=geometry_audit(adapter_page)
            report['adapter_geometry'][adapter_name]=per_graph
            adapter_page.close()
        # Flow controls must update the visible phase and step.
        page.locator('#phaseTabs button[data-phase="decode"]').click()
        assert 'Decode' in page.locator('#phaseRead').inner_text()
        page.locator('#next').click(); assert 'Decode' in page.locator('#phaseRead').inner_text()
        page.locator('#graphTabs button').filter(has_text='Attention').first.click()
        page.locator('[data-node-id="q"]').click()
        assert 'Q Projection' in page.locator('#formulaTitle').inner_text()
        page.locator('#graphTabs button').filter(has_text='FFN').first.click()
        assert page.locator('#graphCanvas svg').count()==1
        assert 'FFN Input' in page.locator('#formulaTitle').inner_text()
        page.locator('[data-node-id="ffn_in"]').focus(); page.keyboard.press('Enter')
        assert page.locator('#formulaTitle').inner_text()
        report['interaction']={"phase_switch":"pass","next_step":"pass","graph_tab":"pass","node_inspector":"pass","keyboard_activation":"pass"}
        audits={}
        for tab in page.locator('#graphTabs button').all():
            label=tab.inner_text(); tab.click(); audits[label]=geometry_audit(page)
        report['geometry']=audits
        browser.close()
    report['pass']= (not report['console_errors'] and all(x.get('pass',False) for x in report['screenshots'].values())
                     and all(not g.get('error') and not g.get('overlap') and not g.get('textOverflow') and not g.get('edgeHits') and not g.get('arrowIssues') for g in report['geometry'].values())
                     and all(not g.get('error') and not g.get('overlap') and not g.get('textOverflow') and not g.get('edgeHits') and not g.get('arrowIssues') for graphs in report['adapter_geometry'].values() for g in graphs.values()))
    out=ARTIFACTS/'visual-regression-report.json'; out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if not report['pass']: raise SystemExit(1)

if __name__=='__main__': main()
