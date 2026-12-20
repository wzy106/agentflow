"""
多用户令牌认证 + 限流回归测试

覆盖：
  - token:username 解析 / 兼容旧 API_AUTH_KEY
  - /me 返回当前用户；无效 token 401
  - 不同用户同 session_id 会话隔离（历史互不可见）
  - SlidingWindowLimiter 窗口语义；超限 429 + Retry-After；用户间配额独立
"""

import pytest


@pytest.fixture(autouse=True)
def _reset_limiter():
    import server as server_mod

    server_mod._rate_limiter.reset()
    yield
    server_mod._rate_limiter.reset()


def _make_client():
    from fastapi.testclient import TestClient

    from server import app

    return TestClient(app)


class TestTokenParsing:
    def test_load_tokens_from_api_tokens(self, monkeypatch):
        from auth import load_tokens
        from server import config

        monkeypatch.setattr(config, "api_auth_key", "")
        monkeypatch.setattr(config, "api_tokens", "tokA:alice, tokB:bob")
        assert load_tokens() == [("tokA", "alice"), ("tokB", "bob")]

    def test_token_without_username_defaults_user(self, monkeypatch):
        from auth import load_tokens
        from server import config

        monkeypatch.setattr(config, "api_auth_key", "")
        monkeypatch.setattr(config, "api_tokens", "solo-token")
        assert load_tokens() == [("solo-token", "user")]

    def test_legacy_api_auth_key_as_admin(self, monkeypatch):
        from auth import load_tokens
        from server import config

        monkeypatch.setattr(config, "api_auth_key", "legacy-key")
        monkeypatch.setattr(config, "api_tokens", "")
        assert load_tokens() == [("legacy-key", "admin")]

    def test_authenticate_returns_user(self, monkeypatch):
        from auth import authenticate
        from server import config

        monkeypatch.setattr(config, "api_auth_key", "")
        monkeypatch.setattr(config, "api_tokens", "tokA:alice,tokB:bob")
        assert authenticate("Bearer tokA") == "alice"
        assert authenticate("Bearer tokB") == "bob"
        assert authenticate("Bearer wrong") is None
        assert authenticate("") is None
        assert authenticate("Basic tokA") is None


class TestMultiUserAuthHTTP:
    def _enable_tokens(self, monkeypatch):
        from server import config

        monkeypatch.setattr(config, "api_auth_key", "")
        monkeypatch.setattr(config, "api_tokens", "tok-alice:alice,tok-bob:bob")

    def test_me_returns_logged_in_user(self, monkeypatch):
        self._enable_tokens(monkeypatch)
        client = _make_client()
        r_alice = client.get("/me", headers={"Authorization": "Bearer tok-alice"})
        assert r_alice.status_code == 200
        assert r_alice.json()["user"] == "alice"
        assert r_alice.json()["auth_enabled"] is True
        r_bob = client.get("/me", headers={"Authorization": "Bearer tok-bob"})
        assert r_bob.json()["user"] == "bob"

    def test_invalid_token_401(self, monkeypatch):
        self._enable_tokens(monkeypatch)
        client = _make_client()
        assert client.get("/me", headers={"Authorization": "Bearer nope"}).status_code == 401
        assert client.get("/me").status_code == 401

    def test_legacy_key_still_works(self, monkeypatch):
        from server import config

        monkeypatch.setattr(config, "api_auth_key", "legacy-key")
        monkeypatch.setattr(config, "api_tokens", "")
        client = _make_client()
        r = client.get("/me", headers={"Authorization": "Bearer legacy-key"})
        assert r.status_code == 200
        assert r.json()["user"] == "admin"

    def test_sessions_are_isolated_between_users(self, monkeypatch):
        self._enable_tokens(monkeypatch)
        from auth import current_user_var
        from server import get_session_memory

        token = current_user_var.set("alice")
        try:
            get_session_memory("shared").add_user_message("alice 的秘密")
        finally:
            current_user_var.reset(token)

        client = _make_client()
        r_alice = client.get(
            "/chat/history?session_id=shared",
            headers={"Authorization": "Bearer tok-alice"},
        )
        r_bob = client.get(
            "/chat/history?session_id=shared",
            headers={"Authorization": "Bearer tok-bob"},
        )
        assert any("alice 的秘密" in m["content"] for m in r_alice.json()["messages"])
        assert r_bob.json()["messages"] == []


class TestRateLimit:
    def test_sliding_window_limiter_unit(self):
        from auth import SlidingWindowLimiter

        limiter = SlidingWindowLimiter(limit=2, window=1.0)
        assert limiter.allow("k", now=0.0) is True
        assert limiter.allow("k", now=0.1) is True
        assert limiter.allow("k", now=0.2) is False  # 窗口内已满
        assert limiter.allow("k", now=1.05) is True  # 0.0 的旧记录已滑出窗口
        assert limiter.allow("other", now=0.2) is True  # key 之间互不影响

    def test_limit_disabled_when_zero(self):
        from auth import SlidingWindowLimiter

        limiter = SlidingWindowLimiter(limit=0)
        assert all(limiter.allow("k", now=float(i)) for i in range(10))

    def test_reset_clears_redis_counters(self, monkeypatch):
        """Redis 限流器的 reset 必须同时清共享计数，否则 reset 后仍会 429"""
        import auth

        class FakeRedis:
            def __init__(self):
                self.patterns = []
                self.deleted = set()

            def scan_iter(self, match=None, count=None):
                self.patterns.append(match)
                yield "ratelimit:alice"
                yield "ratelimit:bob"

            def delete(self, *keys):
                self.deleted.update(keys)
                return len(keys)

        fake = FakeRedis()
        monkeypatch.setattr(auth, "_redis_client", lambda: fake)
        limiter = auth.RedisRateLimiter(limit=1, window=60)
        limiter.reset()
        assert fake.patterns == ["ratelimit:*"]
        assert fake.deleted == {"ratelimit:alice", "ratelimit:bob"}

    def test_reset_tolerates_redis_errors(self, monkeypatch):
        import auth

        class BrokenRedis:
            def scan_iter(self, match=None, count=None):
                raise RuntimeError("redis down")

        monkeypatch.setattr(auth, "_redis_client", lambda: BrokenRedis())
        auth.RedisRateLimiter(limit=1, window=60).reset()  # 不抛异常

    def test_third_request_returns_429(self, monkeypatch):
        from server import _rate_limiter, config

        monkeypatch.setattr(config, "rate_limit_per_minute", 2)
        monkeypatch.setattr(config, "api_auth_key", "test-key")
        monkeypatch.setattr(config, "api_tokens", "")
        _rate_limiter.reset()
        client = _make_client()
        headers = {"Authorization": "Bearer test-key"}
        assert client.get("/me", headers=headers).status_code == 200
        assert client.get("/me", headers=headers).status_code == 200
        r = client.get("/me", headers=headers)
        assert r.status_code == 429
        assert r.json()["ok"] is False
        assert r.headers.get("Retry-After") == "60"

    def test_users_have_independent_quotas(self, monkeypatch):
        from server import config

        monkeypatch.setattr(config, "rate_limit_per_minute", 1)
        monkeypatch.setattr(config, "api_auth_key", "")
        monkeypatch.setattr(config, "api_tokens", "tok-alice:alice,tok-bob:bob")
        client = _make_client()
        assert client.get("/me", headers={"Authorization": "Bearer tok-alice"}).status_code == 200
        assert client.get("/me", headers={"Authorization": "Bearer tok-alice"}).status_code == 429
        assert client.get("/me", headers={"Authorization": "Bearer tok-bob"}).status_code == 200

    def test_whitelist_paths_not_rate_limited(self, monkeypatch):
        from server import config

        monkeypatch.setattr(config, "rate_limit_per_minute", 1)
        client = _make_client()
        for _ in range(3):
            assert client.get("/health").status_code == 200


class TestClientIpAndProxy:
    def test_resolve_client_ip_ignores_xff_when_not_trusted(self):
        from auth import resolve_client_ip

        assert resolve_client_ip("1.2.3.4", "10.0.0.1", trust_proxy=False) == "10.0.0.1"

    def test_trusted_proxy_uses_rightmost_valid_ip(self):
        from auth import resolve_client_ip

        # 最左段可能是客户端伪造的，取反代追加的最右段
        assert resolve_client_ip("6.6.6.6, 1.2.3.4", "10.0.0.1", trust_proxy=True) == "1.2.3.4"
        assert resolve_client_ip("not-an-ip", "10.0.0.1", trust_proxy=True) == "10.0.0.1"
        assert resolve_client_ip(None, "10.0.0.1", trust_proxy=True) == "10.0.0.1"

    def test_trusted_proxy_xff_gives_separate_anon_quota(self, monkeypatch):
        import server as server_mod
        from server import config

        monkeypatch.setattr(config, "api_auth_key", "")
        monkeypatch.setattr(config, "api_tokens", "")
        monkeypatch.setattr(config, "trust_proxy_headers", True)
        monkeypatch.setattr(config, "rate_limit_per_minute", 1)
        server_mod._rate_limiter.reset()
        client = _make_client()

        h1 = {"X-Forwarded-For": "1.1.1.1"}
        h2 = {"X-Forwarded-For": "2.2.2.2"}
        assert client.get("/me", headers=h1).status_code == 200
        assert client.get("/me", headers=h1).status_code == 429
        assert client.get("/me", headers=h2).status_code == 200

    def test_untrusted_xff_cannot_evade_anon_quota(self, monkeypatch):
        import server as server_mod
        from server import config

        monkeypatch.setattr(config, "api_auth_key", "")
        monkeypatch.setattr(config, "api_tokens", "")
        monkeypatch.setattr(config, "trust_proxy_headers", False)
        monkeypatch.setattr(config, "rate_limit_per_minute", 1)
        server_mod._rate_limiter.reset()
        client = _make_client()

        assert client.get("/me", headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
        # 换一个伪造 IP 仍然是同一桶 → 429
        assert client.get("/me", headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 429


class TestMemoryLimiterBounds:
    def test_evicts_oldest_key_when_over_max(self):
        from auth import SlidingWindowLimiter

        limiter = SlidingWindowLimiter(limit=5, window=60.0, max_keys=3)
        assert limiter.allow("a", now=1.0)
        assert limiter.allow("b", now=2.0)
        assert limiter.allow("c", now=3.0)
        assert limiter.allow("d", now=4.0)  # 新 key 触发淘汰最旧 key "a"
        assert len(limiter._events) <= 3
        assert "a" not in limiter._events
        assert "d" in limiter._events

    def test_expired_keys_cleaned_before_eviction(self):
        from auth import SlidingWindowLimiter

        limiter = SlidingWindowLimiter(limit=5, window=10.0, max_keys=2)
        assert limiter.allow("old1", now=0.0)
        assert limiter.allow("old2", now=0.5)
        assert limiter.allow("fresh", now=100.0)  # 旧 key 全部过期 → 先清过期
        assert set(limiter._events) == {"fresh"}


class TestRagUploadAdminOnly:
    """启用认证时 /rag/upload 仅管理员可写；普通用户可以检索但不能污染全局知识库"""

    def test_non_admin_forbidden_admin_allowed(self, monkeypatch, clean_rag):
        from server import config

        monkeypatch.setattr(config, "api_auth_key", "")
        monkeypatch.setattr(config, "api_tokens", "tok-alice:alice,tok-ops:ops")
        monkeypatch.setattr(config, "admin_users", "ops")
        client = _make_client()
        payload = {
            "text": "这是一段足够长的知识库测试文档内容，用于验证上传权限控制是否生效。",
            "source": "权限测试",
        }
        r_alice = client.post(
            "/rag/upload",
            json=payload,
            headers={"Authorization": "Bearer tok-alice"},
        )
        assert r_alice.status_code == 403
        assert r_alice.json()["ok"] is False

        r_ops = client.post(
            "/rag/upload",
            json=payload,
            headers={"Authorization": "Bearer tok-ops"},
        )
        assert r_ops.status_code == 200
        assert r_ops.json()["ok"] is True

    def test_auth_disabled_local_mode_allows_upload(self, monkeypatch, clean_rag):
        from server import config

        monkeypatch.setattr(config, "api_auth_key", "")
        monkeypatch.setattr(config, "api_tokens", "")
        client = _make_client()
        r = client.post(
            "/rag/upload",
            json={
                "text": "本机无认证模式下上传文档应该继续放行，避免破坏本地开发体验。",
                "source": "本地测试",
            },
        )
        assert r.status_code == 200
        assert r.json()["ok"] is True
