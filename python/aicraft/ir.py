from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

@dataclass
class Node:
    op: str
    inputs: List[str] = field(default_factory=list)
    attrs: Dict[str, Any] = field(default_factory=dict)
    name: Optional[str] = None

    def __post_init__(self):
        if self.name is None:
            self.name = self.op.lower()

@dataclass
class Graph:
    nodes: List[Node] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)

    def add(self, node: Node) -> Node:
        self.nodes.append(node)
        return node

    def find(self, name: str) -> Node:
        for node in self.nodes:
            if node.name == name:
                return node
        raise KeyError(name)

    def to_dict(self) -> Dict[str, Any]:
        return {"nodes": [vars(n) for n in self.nodes], "outputs": self.outputs}
