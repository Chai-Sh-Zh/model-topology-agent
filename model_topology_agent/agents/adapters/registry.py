"""Conservative architecture-family registry; add dedicated adapters as coverage grows."""
FAMILY_REGISTRY = {
    "llama": "llama", "mistral": "llama", "qwen2": "llama", "qwen2_moe": "moe",
    "mixtral": "moe",
    "phi3": "llama", "gemma": "llama", "gemma2": "llama", "cohere": "llama",
}

def identify_family(model_type: str, architectures: list[str]) -> tuple[str | None, str | None]:
    mt=(model_type or "").lower()
    if mt in FAMILY_REGISTRY: return mt, FAMILY_REGISTRY[mt]
    archs=" ".join(architectures or []).lower()
    for key, family in FAMILY_REGISTRY.items():
        if key in archs: return key, family
    return None, None
