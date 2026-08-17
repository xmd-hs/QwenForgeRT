import sys
sys.path.insert(0, "python")
from aicraft.registry import ModelRegistry

def test_registry_lifecycle():
    r = ModelRegistry(); r.register("m", object(), metadata={"owned_by": "test"})
    assert r.get("m")["metadata"]["owned_by"] == "test"
    assert r.models()[0]["id"] == "m"
    r.remove("m")
    assert r.models() == []
