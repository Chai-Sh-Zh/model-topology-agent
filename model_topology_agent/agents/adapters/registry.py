"""Architecture routing with explicit feature detection before family priors."""
from .specialized import resolve_specialist

FAMILY_REGISTRY = {
    "llama": "decoder", "mistral": "decoder", "qwen2": "decoder",
    "qwen2_5": "decoder", "qwen2_moe": "moe", "qwen3": "decoder", "qwen3_moe": "moe",
    "mixtral": "moe", "phi3": "decoder", "gemma": "decoder", "gemma2": "decoder",
    "cohere": "decoder", "deepseek": "decoder", "deepseek_moe": "moe",
    "minicpm": "decoder", "minicpm3": "decoder", "minicpm5": "decoder", "minicpm5_moe": "moe",
}


def identify_adapter(config: dict, model_type: str, architectures: list[str]) -> tuple[str | None, str | None]:
    specialist = resolve_specialist(config, model_type, architectures)
    if specialist:
        return specialist.name, specialist.family
    mt = (model_type or "").lower()
    arch = " ".join(architectures or []).lower()
    if mt in FAMILY_REGISTRY:
        return mt, FAMILY_REGISTRY[mt]
    for key, family in sorted(FAMILY_REGISTRY.items(), key=lambda kv: -len(kv[0])):
        norm = key.replace("_", "")
        if key in arch or norm in arch:
            return key, family
    return None, None


def identify_family(model_type: str, architectures: list[str]) -> tuple[str | None, str | None]:
    return identify_adapter({}, model_type, architectures)
