import sys
sys.path.insert(0, "python")
from aicraft.guard import RequestGuard

def test_guard_auth():
    g = RequestGuard("secret", rate=100, burst=1)
    assert g.check({"Authorization": "Bearer secret"})[0]
    assert g.check({"Authorization": "Bearer wrong"})[1] == 401

def test_client_request_id_validation():
    assert RequestGuard.request_id({"X-Request-ID": "client_123.test"}) == "client_123.test"
    import pytest
    with pytest.raises(ValueError): RequestGuard.request_id({"X-Request-ID": "bad id"})

def test_tenant_policies_and_independent_rate_limits():
    guard = RequestGuard(api_keys={
        "tenant-a-key": {"tenant": "tenant-a", "models": ["model-a"]},
        "tenant-b-key": {"tenant": "tenant-b", "models": ["model-b"]},
    }, rate=100, burst=1)
    headers_a = {"Authorization": "Bearer tenant-a-key"}
    headers_b = {"Authorization": "Bearer tenant-b-key"}
    principal_a = guard.principal(headers_a)
    assert principal_a["tenant"] == "tenant-a"
    assert guard.model_allowed(principal_a, "model-a")
    assert not guard.model_allowed(principal_a, "model-b")
    assert guard.check(headers_a)[0]
    assert guard.check(headers_a)[1] == 429
    assert guard.check(headers_b)[0]

def test_invalid_key_policies_are_rejected():
    import pytest
    with pytest.raises(ValueError): RequestGuard(api_keys={"": {}})
    with pytest.raises(ValueError): RequestGuard(api_keys={"key": {"tenant": "bad tenant"}})
    with pytest.raises(ValueError): RequestGuard(api_keys={"key": {"models": [""]}})
