"""Feature-driven specialist adapters. They describe architecture facts; the
TopologyBuilder turns these typed facts into the shared graph IR.
"""
from dataclasses import dataclass, field
from ...hf_source import is_vit_classifier, is_whisper_model

@dataclass
class AdapterFacts:
    name: str
    family: str
    features: dict = field(default_factory=dict)
    unresolved: list[str] = field(default_factory=list)

class SpecialistAdapter:
    name = "base"
    def supports(self, config: dict, model_type: str, architectures: list[str]) -> bool:
        return False
    def analyze(self, config: dict, model_type: str, architectures: list[str]) -> AdapterFacts:
        raise NotImplementedError

class DeepSeekMLAAdapter(SpecialistAdapter):
    name = "deepseek_mla"
    def supports(self,c,m,a):
        mt=(m or "").lower(); arch=" ".join(a or []).lower()
        return mt.startswith(("deepseek_v2","deepseek_v3")) or any(k in c for k in ("kv_lora_rank","qk_rope_head_dim","qk_nope_head_dim")) or "deepseekv2" in arch or "deepseekv3" in arch
    def analyze(self,c,m,a):
        return AdapterFacts(self.name,"mla",{"q_lora_rank":c.get("q_lora_rank"),"kv_lora_rank":c.get("kv_lora_rank"),"qk_nope_head_dim":c.get("qk_nope_head_dim"),"qk_rope_head_dim":c.get("qk_rope_head_dim"),"v_head_dim":c.get("v_head_dim")},["确认 KV Cache 缓存 latent 还是展开 K/V；确认 absorbed MLA kernel 的实现边界"])

class HybridAttentionAdapter(SpecialistAdapter):
    name = "hybrid_attention"
    def supports(self,c,m,a):
        x=c.get("layer_types") or c.get("layers_block_type")
        return isinstance(x,list) and len(set(map(str,x)))>1
    def analyze(self,c,m,a):
        x=c.get("layer_types") or c.get("layers_block_type") or []
        return AdapterFacts(self.name,"hybrid",{"layer_types":x,"sliding_window":c.get("sliding_window")},["确认逐层类型枚举和窗口语义；未由 config 声明的注意力类型不自动生成"])

class DualEncoderContrastiveAdapter(SpecialistAdapter):
    name = "dual_encoder"
    def supports(self,c,m,a):
        mt=(m or "").lower(); arch=" ".join(a or []).lower(); identity=mt+" "+arch
        known=("clip","siglip","chinese_clip","altclip","align","open_clip","clap")
        is_known = mt in known or any(x in arch for x in ("clipmodel","siglipmodel","alignmodel","altclipmodel","chineseclipmodel","clapmodel"))
        is_dual = "vision_config" in c and "text_config" in c and ("projection_dim" in c or "logit_scale_init_value" in c)
        return is_known or is_dual
    def analyze(self,c,m,a):
        vc=c.get("vision_config") or {}; tc=c.get("text_config") or {}
        return AdapterFacts(self.name,"dual_encoder",{
            "projection_dim":c.get("projection_dim"),
            "logit_scale_init_value":c.get("logit_scale_init_value"),
            "vision_config":vc,
            "text_config":tc,
        },["确认 Vision/Text 池化方式（[CLS]/mean/[EOS]）、Projection 是否含 Bias 及是否使用 SigLIP Sigmoid / CLIP InfoNCE 对比损失"])

class MultimodalAdapter(SpecialistAdapter):
    name = "multimodal"
    def supports(self,c,m,a):
        mt=(m or "").lower(); arch=" ".join(a or []).lower(); identity=mt+" "+arch
        known=("llava","qwen2_vl","qwen2_5_vl","idefics","paligemma","minicpmv","mllama","whisper","florence","internvl","pixtral","smolvlm","phi4mm","multimodal","visionencoderdecoder")
        has_modality=any(k in c for k in ("vision_config","visual_config","audio_config","video_config"))
        has_text="text_config" in c or any(x in identity for x in ("llava","qwen2_vl","qwen2_5_vl","idefics","paligemma","minicpmv","mllama","whisper","florence","internvl","pixtral","smolvlm","phi4mm"))
        return any(x in identity for x in known) or (has_modality and has_text)
    def analyze(self,c,m,a):
        mods=[k for k in ("vision_config","visual_config","audio_config","video_config") if k in c]
        return AdapterFacts(self.name,"multimodal",{"declared_modalities":mods,"vision_config":c.get("vision_config"),"audio_config":c.get("audio_config")},["图像切块/视频帧/音频分块、模态投影、Resampler 和融合顺序需源码证据"])

class EncoderDecoderAdapter(SpecialistAdapter):
    name = "encoder_decoder"
    def supports(self,c,m,a):
        arch=" ".join(a or []).lower()
        return c.get("is_encoder_decoder") is True or any(x in arch for x in ("forconditionalgeneration","seq2seq"))
    def analyze(self,c,m,a):
        return AdapterFacts(self.name,"encoder_decoder",{"is_encoder_decoder":True,"num_layers":c.get("num_layers"),"num_decoder_layers":c.get("num_decoder_layers")},["确认 Encoder/Decoder 层数、Cross-Attention 分布、Mask 和共享 Embedding"])

class ViTImageClassificationAdapter(SpecialistAdapter):
    name = "vit"

    def supports(self, c, m, a):
        # Bare ViTModel and other vision tasks have different heads.
        return is_vit_classifier({"model_type": m, "architectures": a})

    def analyze(self, c, m, a):
        return AdapterFacts(self.name, "vision_classification")


class StableDiffusion3Adapter(SpecialistAdapter):
    name = "stable_diffusion_3"

    def supports(self, c, m, a):
        identity = ((m or "") + " " + " ".join(a or [])).lower()
        return ("stable_diffusion_3" in identity or "stablediffusion3" in identity
                or c.get("_class_name") == "StableDiffusion3Pipeline")

    def analyze(self, c, m, a):
        return AdapterFacts(self.name, "diffusion", {"pipeline": "StableDiffusion3Pipeline"})


class WhisperAdapter(SpecialistAdapter):
    name = "whisper"

    def supports(self, c, m, a):
        return is_whisper_model({**c, "model_type": m, "architectures": a})

    def analyze(self, c, m, a):
        return AdapterFacts(self.name, "audio_encoder_decoder",
                            {"encoder_layers": c.get("encoder_layers"), "decoder_layers": c.get("decoder_layers")})


SPECIALISTS = [StableDiffusion3Adapter(), ViTImageClassificationAdapter(), WhisperAdapter(), DeepSeekMLAAdapter(), HybridAttentionAdapter(), DualEncoderContrastiveAdapter(), MultimodalAdapter(), EncoderDecoderAdapter()]

def resolve_specialist(config: dict, model_type: str, architectures: list[str]):
    for adapter in SPECIALISTS:
        if adapter.supports(config, model_type, architectures):
            return adapter.analyze(config, model_type, architectures)
    return None
