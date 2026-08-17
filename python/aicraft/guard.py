import hmac
import re
import threading
import time
import uuid


class TokenBucket:
    def __init__(self, rate=20.0, burst=40):
        self.rate, self.burst = float(rate), int(burst)
        self.tokens, self.last, self.lock = float(burst), time.monotonic(), threading.Lock()

    def take(self):
        with self.lock:
            now = time.monotonic()
            self.tokens = min(self.burst, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens < 1:
                return False
            self.tokens -= 1
            return True


class RequestGuard:
    """Authenticates bearer credentials and rate-limits each tenant separately."""

    def __init__(self, api_key=None, api_keys=None, rate=20.0, burst=40):
        if api_key is not None and api_keys is not None:
            raise ValueError("api_key and api_keys cannot both be configured")
        self.rate, self.burst = float(rate), int(burst)
        self._lock, self._buckets = threading.Lock(), {}
        self._keys = self._normalize_keys(api_keys if api_keys is not None else ({api_key: {}} if api_key else {}))

    @staticmethod
    def _normalize_keys(api_keys):
        if not isinstance(api_keys, dict):
            raise ValueError("API key configuration must be an object")
        normalized = {}
        for key, policy in api_keys.items():
            if not isinstance(key, str) or not key:
                raise ValueError("API key configuration contains an empty key")
            if policy is None:
                policy = {}
            if not isinstance(policy, dict):
                raise ValueError("API key policy must be an object")
            tenant = policy.get("tenant", "default")
            models = policy.get("models")
            if not isinstance(tenant, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", tenant):
                raise ValueError("tenant must contain 1-128 letters, digits, '.', '_' or '-'")
            if models is not None and (not isinstance(models, list) or any(not isinstance(model, str) or not model for model in models)):
                raise ValueError("models must be an array of non-empty model names")
            normalized[key] = {"tenant": tenant, "models": frozenset(models) if models is not None else None}
        return normalized

    def principal(self, headers):
        if not self._keys:
            return {"tenant": "anonymous", "models": None}
        prefix = "Bearer "
        value = headers.get("Authorization", "")
        if not value.startswith(prefix):
            return None
        credential = value[len(prefix):]
        match = None
        for key, policy in self._keys.items():
            if hmac.compare_digest(credential, key):
                match = policy
        return match

    def check(self, headers):
        principal = self.principal(headers)
        if principal is None:
            return False, 401, "invalid api key"
        with self._lock:
            bucket = self._buckets.setdefault(principal["tenant"], TokenBucket(self.rate, self.burst))
        if not bucket.take():
            return False, 429, "rate limit exceeded"
        return True, 200, "ok"

    @staticmethod
    def model_allowed(principal, model_name):
        return principal is not None and (principal["models"] is None or model_name in principal["models"])

    @staticmethod
    def request_id(headers=None):
        requested = headers.get("X-Request-ID") if headers is not None else None
        if requested is None:
            return uuid.uuid4().hex
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", requested):
            raise ValueError("X-Request-ID must contain 1-128 letters, digits, '.', '_' or '-'")
        return requested
