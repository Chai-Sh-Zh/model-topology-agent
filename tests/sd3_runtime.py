"""Optional offline SD3.5 Large structure and shape check using meta tensors."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, default=Path('examples/sd35-large.metadata.json'))
    parser.add_argument('--audit', type=Path, default=Path('out/stable-diffusion-3.5-large.audit.json'))
    parser.add_argument('--output', type=Path, default=Path('out/sd35-runtime.json'))
    args = parser.parse_args()
    import torch
    import diffusers
    from diffusers import AutoencoderKL, SD3Transformer2DModel
    import transformers
    from transformers import CLIPTextConfig, CLIPTextModelWithProjection, T5Config, T5EncoderModel
    from model_topology_agent.hf_source import HuggingFaceSource

    repo = HuggingFaceSource.load_snapshot(args.snapshot, 'stabilityai/stable-diffusion-3.5-large')
    config = json.loads(repo.contents['transformer/config.json'])
    index = json.loads(repo.contents['transformer/diffusion_pytorch_model.safetensors.index.json'])
    audit = json.loads(args.audit.read_text())
    assert audit['topology']['model']['commit'] == repo.commit
    assert audit['validation_errors'] == []
    assert audit['topology']['model']['provenance']['snapshot_sha256'] == repo.provenance['snapshot_sha256']
    records = []
    def shape(value):
        if isinstance(value, torch.Tensor):
            return list(value.shape)
        if isinstance(value, (tuple, list)):
            return [shape(v) for v in value]
        return None
    def hook(name):
        def observe(module, inputs, output):
            records.append(dict(module=name, output=shape(output)))
        return observe
    with torch.device('meta'):
        model = SD3Transformer2DModel.from_config(config).eval()
        vae = AutoencoderKL.from_config(json.loads(repo.contents['vae/config.json'])).eval()
    assert set(model.state_dict()) == set(index['weight_map'])
    assert len(model.transformer_blocks) == 38
    assert [i for i, b in enumerate(model.transformer_blocks) if b.context_pre_only] == [37]
    assert not any(b.use_dual_attention for b in model.transformer_blocks)
    assert all(type(b.attn.norm_q).__name__ == 'RMSNorm' and type(b.attn.norm_k).__name__ == 'RMSNorm'
               for b in model.transformer_blocks)
    for name in ['pos_embed', 'context_embedder', 'time_text_embed', 'norm_out', 'proj_out']:
        model.get_submodule(name).register_forward_hook(hook(name))
    for i, block in enumerate(model.transformer_blocks):
        block.register_forward_hook(hook(f'transformer_blocks.{i}'))
    with torch.no_grad(), torch.device('meta'):
        result = model(hidden_states=torch.empty(1,16,128,128),
                       encoder_hidden_states=torch.empty(1,333,4096),
                       pooled_projections=torch.empty(1,2048), timestep=torch.tensor([1])).sample
        decoded = vae.decode(torch.empty(1,16,128,128)).sample
    assert list(result.shape) == [1,16,128,128]
    assert list(decoded.shape) == [1,3,1024,1024]
    by_name = {r['module']:r['output'] for r in records}
    assert by_name['pos_embed'] == [1,4096,2432]
    assert by_name['context_embedder'] == [1,333,2432]
    assert by_name['time_text_embed'] == [1,2432]
    assert by_name['proj_out'] == [1,4096,64]
    for i in range(37):
        assert by_name[f'transformer_blocks.{i}'] == [[1,333,2432],[1,4096,2432]]
    assert by_name['transformer_blocks.37'] == [None,[1,4096,2432]]
    text_records = {}
    clip_sequences = []
    pooled = []
    for name in ['text_encoder', 'text_encoder_2']:
        with torch.device('meta'):
            encoder = CLIPTextModelWithProjection(CLIPTextConfig.from_dict(json.loads(repo.contents[name+'/config.json']))).eval()
        with torch.no_grad():
            features = encoder(torch.ones((1,77),dtype=torch.long), output_hidden_states=True)
        clip_sequences.append(features.hidden_states[-2])
        pooled.append(features.text_embeds)
        text_records[name] = dict(sequence=list(features.hidden_states[-2].shape),pooled=list(features.text_embeds.shape))
    with torch.no_grad(), torch.device('meta'):
        encoder = T5EncoderModel(T5Config.from_dict(json.loads(repo.contents['text_encoder_3/config.json']))).eval()
        features = encoder(input_ids=torch.ones((1,256),dtype=torch.long),attention_mask=torch.ones((1,256),dtype=torch.long))
        clip = torch.cat(clip_sequences,dim=-1)
        padded = torch.nn.functional.pad(clip,(0,4096-clip.shape[-1]))
        context = torch.cat([padded,features.last_hidden_state],dim=-2)
        pooled_features = torch.cat(pooled,dim=-1)
    assert list(context.shape) == [1,333,4096]
    assert list(pooled_features.shape) == [1,2048]
    text_records['text_encoder_3'] = dict(sequence=list(features.last_hidden_state.shape))
    report = dict(passed=True, mode='offline meta tensors', torch=torch.__version__, diffusers=diffusers.__version__, transformers=transformers.__version__,
                  repo_id=repo.repo_id, commit=repo.commit, audit_sha256=hashlib.sha256(args.audit.read_bytes()).hexdigest(),
                  snapshot_sha256=repo.provenance['snapshot_sha256'], transformer_parameters=sum(p.numel() for p in model.parameters()),
                  transformer_tensors=len(model.state_dict()), index_keys_match=True, dual_attention_layers=[],
                  context_pre_only_layers=[37], qk_norm='RMSNorm', transformer_output=list(result.shape),
                  vae_output=list(decoded.shape), text_encoders=text_records, conditioning=list(context.shape),pooled_conditioning=list(pooled_features.shape), observations=records,
                  limitations=['Meta execution checks structure and shapes without numeric tensor values.',
                               'Pretrained image generation, numerical residual correctness and tokenization are outside this check.'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+chr(10))
    print(json.dumps({k:v for k,v in report.items() if k != 'observations'},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
