"""
Redis 会话缓存 + 分布式会话锁 回归测试

覆盖：
  - session_store：快照保存在缓存、去 system、长度上限、无 Redis 返回 None
  - ConversationMemory.replace_messages：保留 system + 裁剪
  - server 多 worker 场景：worker A 回写快照 → worker B 刷新/历史恢复
  - RedisLock：NX+PX 获取、token 校验释放、续期、忙重试、超时失败、Redis 异常降级
  - /chat 集成：获取→执行→回写快照→释放；拿不到锁返回"会话正忙"
"""

import pytest


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    from server import app, config

    headers = {}
    if config.api_auth_key:
        headers["Authorization"] = f"Bearer {config.api_auth_key}"

    class AuthTestClient(TestClient):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.auth_headers = headers

    return AuthTestClient(app)


class TestSessionStore:
    def test_save_and_load_roundtrip(self, monkeypatch):
        import session_store

        store = {}
        monkeypatch.setattr(session_store, "cache_get", lambda k: store.get(k))
        monkeypatch.setattr(
            session_store, "cache_set", lambda k, v, ttl=None: store.__setitem__(k, v)
        )

        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！"},
        ]
        session_store.save_session("alice:s1", msgs)
        assert "session:alice:s1" in store
        loaded = session_store.load_session("alice:s1")
        assert loaded == [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！"},
        ]

    def test_snapshot_capped(self, monkeypatch):
        import session_store

        captured = {}
        monkeypatch.setattr(session_store, "cache_get", lambda k: None)
        monkeypatch.setattr(session_store, "cache_set", lambda k, v, ttl=None: captured.update(v=v))
        msgs = [{"role": "user", "content": str(i)} for i in range(100)]
        session_store.save_session("u:s", msgs)
        assert len(captured["v"]) == session_store._MAX_SNAPSHOT_MESSAGES
        assert captured["v"][-1]["content"] == "99"

    def test_load_returns_none_when_cache_down(self, monkeypatch):
        import session_store

        monkeypatch.setattr(session_store, "cache_get", lambda k: None)
        assert session_store.load_session("u:s") is None


class TestMemoryReplace:
    def test_replace_keeps_system_and_trims(self):
        from memory import ConversationMemory

        mem = ConversationMemory(system_prompt="SYS", max_messages=4)
        mem.add_user_message("旧消息")
        msgs = [{"role": "system", "content": "snapshot-sys"}] + [
            {"role": "user", "content": f"m{i}"} for i in range(10)
        ]
        mem.replace_messages(msgs)
        assert mem.messages[0] == {"role": "system", "content": "SYS"}
        assert len(mem.messages) <= mem.max_messages * 2


class TestServerSessionSharing:
    def test_persist_and_refresh_between_workers(self, monkeypatch):
        """模拟 worker A 写完快照 → worker B 本地空记忆刷新后能续聊"""
        import server as server_mod
        from memory import ConversationMemory

        shared = {}
        monkeypatch.setattr(
            server_mod, "save_session", lambda sid, msgs: shared.__setitem__(sid, list(msgs))
        )
        monkeypatch.setattr(server_mod, "load_session", lambda sid: shared.get(sid))

        token = server_mod.current_user_var.set("alice")
        try:
            mem_a = ConversationMemory(system_prompt="S")
            mem_a.add_user_message("我叫小明")
            mem_a.add_assistant_message("你好小明")
            server_mod._persist_snapshot(mem_a, "s1")
            assert "alice:s1" in shared
            assert all(m["role"] != "system" for m in shared["alice:s1"])

            mem_b = ConversationMemory(system_prompt="S")
            assert server_mod._refresh_memory_from_cache(mem_b, "s1") is True
            assert any(m.get("content") == "我叫小明" for m in mem_b.messages)

            fresh = ConversationMemory(system_prompt="S")
            assert server_mod._refresh_memory_from_cache(fresh, "no-such") is False
        finally:
            server_mod.current_user_var.reset(token)

    def test_history_reads_shared_cache(self, client, monkeypatch):
        import server as server_mod

        monkeypatch.setattr(
            server_mod,
            "load_session",
            lambda sid: [
                {"role": "user", "content": "来自 worker A"},
                {"role": "assistant", "content": "收到"},
            ],
        )
        resp = client.get("/chat/history?session_id=shared-history", headers=client.auth_headers)
        assert resp.status_code == 200
        assert [m["content"] for m in resp.json()["messages"]] == ["来自 worker A", "收到"]

    def test_chat_acquires_lock_and_persists_snapshot(self, client, monkeypatch):
        import server as server_mod

        events = []

        class FakeLock:
            def __init__(self, key, ttl_ms=0, wait_timeout=0):
                self.key = key
                events.append(("init", key))

            async def acquire(self):
                events.append("acquire")
                return True

            async def release(self):
                events.append("release")

        async def fake_react_stream(mem, user_input, **kwargs):
            mem.add_user_message(user_input)
            mem.add_assistant_message("收到")
            yield {"type": "final", "content": "收到"}

        saved = {}
        monkeypatch.setattr(server_mod, "RedisLock", FakeLock)
        monkeypatch.setattr(server_mod, "react_stream", fake_react_stream)
        monkeypatch.setattr(
            server_mod, "save_session", lambda sid, msgs: saved.__setitem__(sid, list(msgs))
        )
        monkeypatch.setattr(server_mod, "load_session", lambda sid: None)

        resp = client.post(
            "/chat",
            json={"message": "hi", "session_id": "lock-snapshot-test"},
            headers=client.auth_headers,
        )
        assert resp.status_code == 200
        assert "acquire" in events and "release" in events
        assert events.index("acquire") < events.index("release")
        init_keys = [e[1] for e in events if e[0] == "init"]
        assert init_keys and init_keys[0].startswith("sessionlock:")
        assert init_keys[0].endswith(":lock-snapshot-test")
        assert any(m.get("content") == "hi" for msgs in saved.values() for m in msgs)

    def test_chat_returns_busy_when_lock_times_out(self, client, monkeypatch):
        import server as server_mod

        called = []

        class BusyLock:
            def __init__(self, *args, **kwargs):
                pass

            async def acquire(self):
                return False

            async def release(self):
                pass

        async def fake_react_stream(*args, **kwargs):
            called.append(True)
            yield {"type": "final", "content": "不应执行"}

        monkeypatch.setattr(server_mod, "RedisLock", BusyLock)
        monkeypatch.setattr(server_mod, "react_stream", fake_react_stream)
        monkeypatch.setattr(server_mod, "load_session", lambda sid: None)

        resp = client.post(
            "/chat",
            json={"message": "hi", "session_id": "busy-lock-test"},
            headers=client.auth_headers,
        )
        assert resp.status_code == 200
        assert called == []
        assert "正在处理" in resp.text


class _FakeRedis:
    def __init__(self, set_results=None):
        self.set_results = list(set_results or [True])
        self.set_calls = []
        self.eval_calls = []
        self.store = {}

    def set(self, key, value, nx=False, px=None):
        self.set_calls.append((key, value, nx, px))
        ok = self.set_results.pop(0) if self.set_results else True
        if ok:
            self.store[key] = value
        return ok

    def eval(self, script, numkeys, key, *args):
        self.eval_calls.append((script, numkeys, key, args))
        if len(args) == 1:  # release：token 校验后删除
            if self.store.get(key) == args[0]:
                del self.store[key]
                return 1
            return 0
        token, _ttl = args  # renew
        return 1 if self.store.get(key) == token else 0


class TestRedisLock:
    @pytest.mark.asyncio
    async def test_acquire_and_release_roundtrip(self, monkeypatch):
        import distributed_lock

        fake = _FakeRedis([True])
        monkeypatch.setattr(distributed_lock, "_redis_client", lambda: fake)
        lock = distributed_lock.RedisLock("sessionlock:u:s", ttl_ms=60000)
        assert await lock.acquire() is True
        assert fake.store["sessionlock:u:s"] == lock.token
        assert fake.set_calls[0][2] is True and fake.set_calls[0][3] == 60000
        await lock.release()
        assert "sessionlock:u:s" not in fake.store

    @pytest.mark.asyncio
    async def test_busy_then_acquire_after_retry(self, monkeypatch):
        import distributed_lock

        fake = _FakeRedis([False, False, True])
        monkeypatch.setattr(distributed_lock, "_redis_client", lambda: fake)
        lock = distributed_lock.RedisLock("k", wait_timeout=1.0, poll_interval=0.01)
        assert await lock.acquire() is True
        assert len(fake.set_calls) == 3
        await lock.release()

    @pytest.mark.asyncio
    async def test_timeout_returns_false(self, monkeypatch):
        import distributed_lock

        class NeverRedis(_FakeRedis):
            def set(self, *args, **kwargs):
                self.set_calls.append(None)
                return False

        never = NeverRedis()
        monkeypatch.setattr(distributed_lock, "_redis_client", lambda: never)
        lock = distributed_lock.RedisLock("k", wait_timeout=0.05, poll_interval=0.01)
        assert await lock.acquire() is False

    @pytest.mark.asyncio
    async def test_renew_and_release_check_token(self, monkeypatch):
        import distributed_lock

        fake = _FakeRedis([True])
        monkeypatch.setattr(distributed_lock, "_redis_client", lambda: fake)
        lock = distributed_lock.RedisLock("k", ttl_ms=60000)
        assert await lock.acquire() is True
        await lock._renew_once()
        assert any(len(c[3]) == 2 for c in fake.eval_calls)
        # 模拟锁过期后被别人拿到：token 不同 → 释放不能删掉别人的锁
        fake.store["k"] = "someone-else"
        await lock.release()
        assert fake.store.get("k") == "someone-else"

    @pytest.mark.asyncio
    async def test_redis_unavailable_degrades_allow(self, monkeypatch):
        import distributed_lock

        monkeypatch.setattr(distributed_lock, "_redis_client", lambda: None)
        lock = distributed_lock.RedisLock("k")
        assert await lock.acquire() is True
        await lock.release()

    @pytest.mark.asyncio
    async def test_redis_error_degrades_allow(self, monkeypatch):
        import distributed_lock

        class Broken:
            def set(self, *args, **kwargs):
                raise RuntimeError("redis down")

        monkeypatch.setattr(distributed_lock, "_redis_client", lambda: Broken())
        lock = distributed_lock.RedisLock("k")
        assert await lock.acquire() is True
        await lock.release()
