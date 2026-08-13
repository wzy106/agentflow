"""
db.py 单元测试 —— MySQL 对话持久化（Day 56）

MySQL 集成测试标 @slow：需要本地 MySQL 在跑（docker compose up -d mysql）。
MySQL 没起来时自动跳过——不影响无数据库环境的默认测试套件。
"""

import socket

import pytest


def socket_available(port: int) -> bool:
    """探测本机端口是否可达（只读检查，不建立业务连接）"""
    s = socket.socket()
    s.settimeout(1)
    try:
        s.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


needs_mysql = pytest.mark.skipif(
    not socket_available(3306), reason="MySQL 未运行（docker compose up -d mysql）"
)


class TestDBStorage:
    """MySQL 读写往返"""

    @needs_mysql
    def test_save_and_load_roundtrip(self):
        import uuid

        from db import init_db, load_messages, save_message

        init_db()
        # 每次用唯一 session_id：固定 id 会让重复运行的数据累积，导致断言失效
        sid = f"test-rt-{uuid.uuid4().hex}"
        save_message(sid, {"role": "user", "content": "你好"})
        save_message(
            sid,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "calc", "arguments": "{}"},
                    }
                ],
            },
        )
        msgs = load_messages(sid)
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[0]["content"] == "你好"
        # tool_calls 结构必须原样还原（JSON 列）
        assert msgs[1]["tool_calls"][0]["function"]["name"] == "calc"

    @needs_mysql
    def test_load_empty_session(self):
        from db import load_messages

        assert load_messages("nonexistent-session-xyz") == []

    @needs_mysql
    def test_sessions_isolated(self):
        """不同会话的消息互不串号"""
        import uuid

        from db import load_messages, save_message

        base = uuid.uuid4().hex
        save_message(f"sa-{base}", {"role": "user", "content": "A的机密"})
        save_message(f"sb-{base}", {"role": "user", "content": "B的机密"})
        msgs_a = load_messages(f"sa-{base}")
        assert all(m["content"] == "A的机密" for m in msgs_a)
        assert all("B的机密" not in m["content"] for m in msgs_a)


class TestMemoryPersistCallback:
    """memory.persist 回调：不依赖 MySQL 的纯逻辑测试"""

    def test_persist_called_on_add(self):
        """add 后 persist 回调被调用，收到 (session_id, msg)"""
        from memory import ConversationMemory

        calls = []
        mem = ConversationMemory(
            system_prompt="s", persist=lambda sid, msg: calls.append((sid, msg)), session_id="s1"
        )
        mem.add_user_message("你好")
        mem.add_tool_result("t1", "结果")
        assert len(calls) == 2
        assert calls[0] == ("s1", {"role": "user", "content": "你好"})
        assert calls[1][1]["role"] == "tool"

    def test_persist_error_does_not_break_conversation(self):
        """persist 抛异常不影响对话（落库失败不拖垮主流程）"""
        from memory import ConversationMemory

        def broken(sid, msg):
            raise RuntimeError("db down")

        mem = ConversationMemory(system_prompt="s", persist=broken, session_id="s1")
        mem.add_user_message("还是能正常聊")
        assert mem.messages[-1]["content"] == "还是能正常聊"
