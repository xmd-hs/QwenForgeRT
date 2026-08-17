import sys
sys.path.insert(0, "python")
from aicraft.server import Handler

def test_model_metadata():
    assert Handler.model_name == "aicraft-demo"
