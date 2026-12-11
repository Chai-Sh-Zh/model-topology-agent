from abc import ABC, abstractmethod
from ...models import ModelSpec, Topology

class ArchitectureAdapter(ABC):
    """Family adapter contract. Implementations must cite evidence and preserve unknowns."""
    family: str
    @abstractmethod
    def supports(self, model: ModelSpec) -> bool: ...
    @abstractmethod
    def build(self, model: ModelSpec, source_signals: dict, shape_facts: dict) -> Topology: ...
