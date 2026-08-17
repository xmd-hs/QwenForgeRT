import sys
sys.path.insert(0, "python")
from aicraft.server import Handler

def test_request_limit_is_bounded():
    assert Handler.max_body_bytes == 2 * 1024 * 1024
