from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any

@dataclass
class Evidence:
    source: str
    locator: str
    excerpt: str = ""
    kind: str = "config"
    id: str = ""

@dataclass
class Node:
    id: str
    op: str
    shape: str = ""
    formula: str = ""
    kind: str = "op"  # input, op, cache, external, module
    drill: str | None = None
    evidence: list[str] = field(default_factory=list)
    parameters: list[str] = field(default_factory=list)

@dataclass
class Edge:
    source: str
    target: str
    kind: str = "activation"  # activation, residual, kv_cache, routing, external
    label: str = ""
    evidence: list[str] = field(default_factory=list)

@dataclass
class Graph:
    id: str
    level: str
    title: str
    description: str
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    parent: str | None = None

@dataclass
class ModelSpec:
    repo_id: str
    revision: str
    commit: str = ""
    architectures: list[str] = field(default_factory=list)
    model_type: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    files: list[str] = field(default_factory=list)
    source_files: dict[str, str] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    weight_index: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

@dataclass
class Topology:
    model: ModelSpec
    summary: str
    graphs: list[Graph]
    confidence: str = "medium"
    assumptions: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    diagram_reference: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
