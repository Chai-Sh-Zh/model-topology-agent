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
    assert shapes['prefill']['q']=='[B,32,S,128]'
    assert shapes['decode']['q']=='[B,32,1,128]'
    assert TopologyValidator().run(topo)==[]

def build_topology(config, source=''):
    repo=fixture_repo()
    repo.contents['config.json']=json.dumps(config)
    if source: repo.contents['modeling_custom.py']=source
    m=EvidenceCollector().run(repo); sig=SourceAnalyzer().run(m)
    from model_topology_agent.agents.shape_analyzer import ShapeAnalyzer
    shapes=ShapeAnalyzer().run(m.config)
    return m,sig,shapes,RuleTopologyBuilder().run(m,sig,shapes)

def test_deepseek_mla_adapter_uses_latent_attention_graph():
    cfg={"model_type":"deepseek_v2","architectures":["DeepseekV2ForCausalLM"],"hidden_size":4096,
         "num_hidden_layers":60,"num_attention_heads":32,"kv_lora_rank":512,"q_lora_rank":1536,
         "qk_nope_head_dim":128,"qk_rope_head_dim":64,"v_head_dim":128,"vocab_size":102400}
    m,sig,shapes,topo=build_topology(cfg,'class DeepseekV2Attention:\n def forward(self, x):\n  q_a_proj=1; kv_a_proj_with_mqa=1; kv_b_proj=1; q_b_proj=1')
    attn=next(g for g in topo.graphs if g.id=='attention')
    ids={n.id for n in attn.nodes}
    assert {'q_a','q_b','kv_a','cache_latent','cache_k_rope','kv_b','q_rope','score'} <= ids
    assert shapes['mla']['compressed_kv']=='[B,S,512]'
    assert TopologyValidator().run(topo)==[]

def test_hybrid_attention_adapter_preserves_per_layer_schedule():
    cfg={"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"hidden_size":2048,
         "num_hidden_layers":4,"num_attention_heads":16,"num_key_value_heads":4,
         "layer_types":["sliding_attention","full_attention","sliding_attention","full_attention"],"sliding_window":4096}
    _,_,_,topo=build_topology(cfg)
    attn=next(g for g in topo.graphs if g.id=='attention')
    assert {n.id for n in attn.nodes} >= {'local_attn','global_attn','layer_select'}
    assert 'sliding_attention: 2' in next(n.formula for n in attn.nodes if n.id=='layer_select')

def test_multimodal_adapter_adds_only_declared_modality_branches():
    cfg={"model_type":"llava","architectures":["LlavaForConditionalGeneration"],"hidden_size":4096,
         "num_hidden_layers":32,"num_attention_heads":32,"vision_config":{"hidden_size":1024},"vocab_size":32000}
    _,_,_,topo=build_topology(cfg)
    root=next(g for g in topo.graphs if g.id=='root')
    ids={n.id for n in root.nodes}
    assert {'text_embedding','vision_encoder','fusion','decoder'} <= ids
    assert 'audio_encoder' not in ids
    assert 'text_embedding' in ids
    assert not {'attention','ffn'} <= {g.id for g in topo.graphs}
    assert 'decoder_module' in {g.id for g in topo.graphs}

def test_encoder_decoder_adapter_splits_source_and_target_paths():
    cfg={"model_type":"t5","architectures":["T5ForConditionalGeneration"],"is_encoder_decoder":True,
         "hidden_size":768,"num_layers":12,"num_decoder_layers":12,"num_attention_heads":12,"vocab_size":32128}
    _,_,shapes,topo=build_topology(cfg)
    root=next(g for g in topo.graphs if g.id=='root')
    assert {'src','encoder','tgt','decoder'} <= {n.id for n in root.nodes}
    assert shapes['encoder_decoder']['enabled'] is True


def test_source_analyzer_emits_forward_call_chain_and_tensor_dependencies():
    repo=fixture_repo()
    repo.contents['modeling_custom.py']='''class Net:\n def forward(self, x):\n  h = self.embed(x)\n  y = self.block(h)\n  return self.head(y)\n def embed(self, x):\n  return self.proj(x)\n def block(self, x):\n  q = self.q_proj(x).view(-1, 8, 64)\n  return self.out_proj(q)\n def head(self, x):\n  return self.lm_head(x)\n'''
    m=EvidenceCollector().run(repo); sig=SourceAnalyzer().run(m)
    assert 'Net.forward' in sig['forward_roots']
    assert any(e['source']=='Net.forward' and e['target']=='Net.embed' for e in sig['call_edges'])
    assert sig['forward_chains']
    assert any(d['source']=='h' and d['target']=='y' for d in sig['tensor_dependencies'])
    assert 'view' in {e['op'] for e in sig['shape_events']}
    from model_topology_agent.agents.shape_analyzer import ShapeAnalyzer
    topo=RuleTopologyBuilder().run(m,sig,ShapeAnalyzer().run(m.config,sig))
    assert {'source_callgraph','source_dataflow'} <= {g.id for g in topo.graphs}
    assert TopologyValidator().run(topo)==[]
    assert all(e.id.startswith(('E','S')) for e in m.evidence)


def test_vision_only_model_is_not_misclassified_as_multimodal_language_model():
    cfg={"model_type":"vit","architectures":["ViTModel"],"hidden_size":768,"num_hidden_layers":12,"num_attention_heads":12,"vision_config":{"hidden_size":768}}
    repo=fixture_repo(); repo.contents['config.json']=json.dumps(cfg)
    m=EvidenceCollector().run(repo); sig=SourceAnalyzer().run(m)
    try: RuleTopologyBuilder().run(m,sig)
    except Exception as exc: assert '暂不支持' in str(exc)
    else: raise AssertionError('vision-only model must not be given a guessed VLM text decoder graph')

def test_whisper_audio_seq2seq_does_not_invent_text_encoder():
    cfg={"model_type":"whisper","architectures":["WhisperForConditionalGeneration"],"hidden_size":1280,
         "num_hidden_layers":32,"num_attention_heads":20,"vocab_size":51865}
    _,_,_,topo=build_topology(cfg)
    root=next(g for g in topo.graphs if g.id=='root')
    ids={n.id for n in root.nodes}
    assert {'audio_input','audio_encoder','decoder_input','decoder'} <= ids
    assert 'text_embedding' not in ids and 'text_encoder' not in ids
    assert 'decoder_module' in {g.id for g in topo.graphs}

def test_encoder_decoder_has_explicit_cross_attention_graph():
    cfg={"model_type":"t5","architectures":["T5ForConditionalGeneration"],"is_encoder_decoder":True,
         "hidden_size":768,"num_layers":12,"num_decoder_layers":12,"num_attention_heads":12,"vocab_size":32128}
    _,_,_,topo=build_topology(cfg)
    cross=next(g for g in topo.graphs if g.id=='cross_attention')
    assert {'decoder_state','memory','q_proj','k_proj','v_proj','scores','context'} <= {n.id for n in cross.nodes}
    assert TopologyValidator().run(topo)==[]

def test_pipeline_audit_contains_source_chain_and_symbolic_shape(tmp_path):
    from model_topology_agent.agents.pipeline import TopologyAgent
    class FakeSource:
        @staticmethod
        def parse_url(url): return ('org/test-model','main')
        def load(self,repo_id,revision):
            repo=fixture_repo()
            repo.contents['modeling_extra.py']='''class Extra:\n def forward(self,x):\n  h=x.view(-1,8,64)\n  return self.proj(h)\n'''
            return repo
    out=tmp_path/'model.html'
    result=TopologyAgent(source=FakeSource()).run('org/test-model',out)
    audit=json.loads(out.with_suffix('.audit.json').read_text())
    assert result['graphs'] >= 4
    assert 'Extra.forward' in audit['source_signals']['forward_roots']
    assert audit['shape_facts']['source_shape_op_count'] >= 1
    assert out.exists() and out.with_suffix('.audit.json').exists()

def test_validator_rejects_cyclic_graph_edges():
    repo=fixture_repo(); model=EvidenceCollector().run(repo); sig=SourceAnalyzer().run(model)
    topo=RuleTopologyBuilder().run(model,sig)
    root=next(g for g in topo.graphs if g.id=='root')
    root.edges.append(type(root.edges[0])('head','input'))
    assert any('不是 DAG' in err for err in TopologyValidator().run(topo))


def test_collector_emits_no_duplicate_config_locators():
    repo=fixture_repo()
    model=EvidenceCollector().run(repo)
    cfg_locs=[e.locator for e in model.evidence if e.kind=='config']
    assert len(cfg_locs)==len(set(cfg_locs))


def test_minicpm5_moe_dense_split_gated_attention_and_weight_index(tmp_path):
    from model_topology_agent.agents.shape_analyzer import ShapeAnalyzer
    cfg={
        "model_type":"minicpm5_moe",
        "architectures":["MiniCPM5MoEForCausalLM"],
        "hidden_size":2048,"num_hidden_layers":28,"num_attention_heads":32,"num_key_value_heads":2,
        "head_dim":128,"intermediate_size":8192,"moe_intermediate_size":512,"vocab_size":130560,
        "n_routed_experts":160,"n_shared_experts":1,"num_experts_per_tok":16,
        "first_k_dense_replace":1,"routed_scaling_factor":3.66,"use_gated_attention":True,
        "rope_theta":5000000,"hidden_act":"silu","rms_norm_eps":1e-6,"tie_word_embeddings":False,
    }
    wm={
        "model.embed_tokens.weight":"s0","lm_head.weight":"s0","model.norm.weight":"s0",
        "model.layers.0.self_attn.q_proj.weight":"s0","model.layers.0.self_attn.k_proj.weight":"s0",
        "model.layers.0.self_attn.v_proj.weight":"s0","model.layers.0.self_attn.o_proj.weight":"s0",
        "model.layers.0.mlp.gate_proj.weight":"s0","model.layers.0.mlp.up_proj.weight":"s0","model.layers.0.mlp.down_proj.weight":"s0",
        "model.layers.1.mlp.gate.weight":"s0","model.layers.1.mlp.gate.e_score_correction_bias":"s0",
        "model.layers.1.mlp.shared_experts.gate_proj.weight":"s0","model.layers.1.mlp.shared_experts.up_proj.weight":"s0","model.layers.1.mlp.shared_experts.down_proj.weight":"s0",
        "model.layers.1.mlp.experts.0.gate_proj.weight":"s0","model.layers.1.mlp.experts.0.up_proj.weight":"s0","model.layers.1.mlp.experts.0.down_proj.weight":"s0",
    }
    repo=HFRepository(
        'openbmb/MiniCPM5-15B-A2.5B','main','7fb38b9e63b5',
        ['config.json','model.safetensors.index.json'],
        {'config.json':json.dumps(cfg),'model.safetensors.index.json':json.dumps({'metadata':{'total_size':30005121920},'weight_map':wm})},
    )
    model=EvidenceCollector().run(repo)
    sig=SourceAnalyzer().run(model)
    shapes=ShapeAnalyzer().run(model.config,sig)
    topo=RuleTopologyBuilder().run(model,sig,shapes)
    assert TopologyValidator().run(topo)==[]
    assert model.weight_index['dense_mlp_layers']==[0]
    assert model.weight_index['moe_layers']==[1]
    assert model.weight_index['has_router_bias'] is True
    assert any(e.id=='W001' and e.kind=='weight_index' for e in model.evidence)
    gmap={g.id:g for g in topo.graphs}
    assert {'root','block_dense','block','attention','dense_ffn','ffn'} <= set(gmap)
    assert {'stack_dense','stack_moe'} <= {n.id for n in gmap['root'].nodes}
    assert {'attn_gate','gate_mul'} <= {n.id for n in gmap['attention'].nodes}
    assert {'gate','up','act','down'} <= {n.id for n in gmap['dense_ffn'].nodes}
    assert {'router','topk','route_scale','experts','shared','combine'} <= {n.id for n in gmap['ffn'].nodes}
    assert '512' in next(n.shape for n in gmap['ffn'].nodes if n.id=='experts')
    assert '3.66' in next(n.formula for n in gmap['ffn'].nodes if n.id=='route_scale')
    assert 'tie_word_embeddings=False' in next(n.formula for n in gmap['root'].nodes if n.id=='head')
    assert any('use_gated_attention' in u for u in topo.unresolved)
    assert shapes['moe']['moe_intermediate_size']==512
    assert shapes['gated_attention']['enabled'] is True
    out=tmp_path/'minicpm5.html'
    ReferenceHTMLRenderer().render(topo,out)
    html_text=out.read_text(encoding='utf-8')
    assert 'Dense × 1' in html_text or 'has_dense_moe_split' in html_text
    assert 'routed_scaling_factor=3.66' in html_text


def test_renderer_payload_safe_when_evidence_mentions_summary(tmp_path):
    repo=fixture_repo()
    repo.contents['README.md']='Example text containing "summary": "should not corrupt JSON"'
    model=EvidenceCollector().run(repo); sig=SourceAnalyzer().run(model)
    topo=RuleTopologyBuilder().run(model,sig)
    out=tmp_path/'safe.html'; ReferenceHTMLRenderer().render(topo,out)
    text=out.read_text(encoding='utf-8')
    marker='const DATA='
    start=text.index(marker)+len(marker)
    end=text.index(';\nconst $=',start)
    parsed=json.loads(text[start:end].replace('<\\/','</'))
    assert parsed['architectures']=='LlamaForCausalLM'
    assert parsed['facts']


def test_clip_dual_encoder_not_misclassified_as_vlm_decoder(tmp_path):
    from model_topology_agent.agents.shape_analyzer import ShapeAnalyzer
    cfg={
        "model_type":"clip","architectures":["CLIPModel"],
        "projection_dim":768,"logit_scale_init_value":2.6592,
        "vision_config":{"hidden_size":1024,"intermediate_size":4096,"num_attention_heads":16,"num_hidden_layers":24,"image_size":224,"patch_size":14,"hidden_act":"quick_gelu","layer_norm_eps":1e-5},
        "text_config":{"hidden_size":768,"intermediate_size":3072,"num_attention_heads":12,"num_hidden_layers":12,"vocab_size":49408,"max_position_embeddings":77,"hidden_act":"quick_gelu","layer_norm_eps":1e-5},
    }
    repo=HFRepository('openai/clip-vit-large-patch14','main','32bd64288804',['config.json'],{'config.json':json.dumps(cfg)})
    model=EvidenceCollector().run(repo); sig=SourceAnalyzer().run(model)
    shapes=ShapeAnalyzer().run(model.config,sig)
    topo=RuleTopologyBuilder().run(model,sig,shapes)
    assert TopologyValidator().run(topo)==[]
    gids={g.id for g in topo.graphs}
    assert gids=={'root','vision_block','text_block','vision_attn','vision_mlp','text_attn','text_mlp'}
    assert 'decoder_module' not in gids
    root_ids={n.id for n in topo.graphs[0].nodes}
    assert {'pixel_values','vision_encoder','visual_proj','input_ids','text_encoder','text_proj','sim_head'} <= root_ids
    assert 'fusion' not in root_ids and 'decoder' not in root_ids
    assert shapes['dual_encoder']['vision']['seq_len']==257
    out=tmp_path/'clip.html'
    ReferenceHTMLRenderer().render(topo,out)
    html_text=out.read_text(encoding='utf-8')
    assert '"mode": "dual_encoder"' in html_text or '"mode":"dual_encoder"' in html_text
    assert 'Joint Contrastive' in html_text


