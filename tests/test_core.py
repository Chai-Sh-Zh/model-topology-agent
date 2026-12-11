import json
from pathlib import Path
from model_topology_agent.hf_source import HuggingFaceSource, HFRepository
from model_topology_agent.agents.collector import EvidenceCollector
from model_topology_agent.agents.source_analyzer import SourceAnalyzer
from model_topology_agent.agents.topology_builder import RuleTopologyBuilder
from model_topology_agent.agents.validator import TopologyValidator
from model_topology_agent.agents.renderer import ReferenceHTMLRenderer

def fixture_repo():
    cfg={"model_type":"llama","architectures":["LlamaForCausalLM"],"hidden_size":4096,"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"intermediate_size":11008,"vocab_size":32000}
    source='class LlamaAttention:\n def forward(self):\n  q_proj=1; k_proj=1; v_proj=1; rotary_emb=1; past_key_value=1\nclass LlamaMLP:\n gate_proj=1; up_proj=1; down_proj=1'
    return HFRepository('org/test-model','main','deadbeef',['config.json','modeling_llama.py'],{'config.json':json.dumps(cfg),'modeling_llama.py':source})

def test_parse_url():
    assert HuggingFaceSource.parse_url('https://huggingface.co/org/model/tree/dev')==('org/model','dev')
    assert HuggingFaceSource.parse_url('org/model')==('org/model','main')

def test_pipeline_core_and_render(tmp_path):
    m=EvidenceCollector().run(fixture_repo()); sig=SourceAnalyzer().run(m)
    topo=RuleTopologyBuilder().run(m,sig)
    assert TopologyValidator().run(topo)==[]
    out=tmp_path/'out.html'; ReferenceHTMLRenderer().render(topo,out)
    s=out.read_text()
    assert 'id="step2"' in s and 'id="step3"' in s
    assert 'agent-graph-tabs' in s and 'KV Cache' in s
    assert 'org/test-model' in s

def test_unsupported_architecture_fails_closed():
    repo=fixture_repo(); cfg=json.loads(repo.contents['config.json']); cfg['model_type']='unknown_arch'; cfg['architectures']=['NovelNet']; repo.contents['config.json']=json.dumps(cfg)
    m=EvidenceCollector().run(repo); sig=SourceAnalyzer().run(m)
    try: RuleTopologyBuilder().run(m,sig)
    except Exception as e: assert '暂不支持' in str(e)
    else: raise AssertionError('unknown model must not silently receive a guessed topology')

def test_mixtral_does_not_invent_shared_expert_and_shapes_are_symbolic():
    from model_topology_agent.agents.shape_analyzer import ShapeAnalyzer
    repo=fixture_repo(); cfg=json.loads(repo.contents['config.json']); cfg.update({'model_type':'mixtral','architectures':['MixtralForCausalLM'],'num_local_experts':8,'num_experts_per_tok':2}); repo.contents['config.json']=json.dumps(cfg)
    m=EvidenceCollector().run(repo); sig=SourceAnalyzer().run(m); shapes=ShapeAnalyzer().run(m.config)
    topo=RuleTopologyBuilder().run(m,sig,shapes)
    ffn=next(g for g in topo.graphs if g.id=='ffn')
    assert 'shared' not in {n.id for n in ffn.nodes}
    assert shapes['prefill']['q']=='[32, S, 128]'
    assert shapes['decode']['q']=='[32, 1, 128]'
    assert TopologyValidator().run(topo)==[]
