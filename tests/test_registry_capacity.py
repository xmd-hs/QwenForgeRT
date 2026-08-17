import sys
sys.path.insert(0, "python")
import pytest
from aicraft.registry import ModelRegistry

def test_registry_capacity():
    r = ModelRegistry(max_models=1); r.register("a", object())
    with pytest.raises(RuntimeError): r.register("b", object())
