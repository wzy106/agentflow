"""
memory.py 单元测试 —— 对话记忆与滑动窗口
"""

from memory import ConversationMemory


class TestConversationMemoryInit:
    """初始化"""

    def test_empty_init(self):
        mem = ConversationMemory()
        assert mem.messages == []
        assert mem.system_prompt == ""

    def test_with_system_prompt(self):
        mem = ConversationMemory(system_prompt="你是助手")
        assert len(mem.messages) == 1
        assert mem.messages[0] == {"role": "system", "content": "你是助手"}

    def test_custom_max_messages(self):
        mem = ConversationMemory(max_messages=10)
        assert mem.max_messages == 10

    def test_default_max_messages(self):
        mem = ConversationMemory()
        assert mem.max_messages == 20


class TestConversationMemoryAdd:
    """add() 通用方法"""

    def test_add_user_message(self, sample_memory):
        sample_memory.add("user", "你好")
        assert sample_memory.messages[-1] == {"role": "user", "content": "你好"}

    def test_add_with_extra_kwargs(self, sample_memory):
        sample_memory.add("tool", "结果", tool_call_id="abc123")
        assert sample_memory.messages[-1] == {
            "role": "tool",
            "content": "结果",
            "tool_call_id": "abc123",
        }

    def test_add_multiple_messages(self, sample_memory):
        sample_memory.add("user", "msg1")
        sample_memory.add("assistant", "msg2")
        sample_memory.add("user", "msg3")
        # 1 system + 3 = 4
        assert len(sample_memory.messages) == 4


class TestConversationMemoryConvenience:
    """便捷方法"""

    def test_add_user_message(self, sample_memory):
        sample_memory.add_user_message("用户消息")
        assert sample_memory.messages[-1] == {"role": "user", "content": "用户消息"}

    def test_add_assistant_message_plain(self, sample_memory):
        sample_memory.add_assistant_message("AI 回复")
        assert sample_memory.messages[-1] == {"role": "assistant", "content": "AI 回复"}

    def test_add_assistant_message_with_tool_calls(self, sample_memory):
        tool_calls = [
            {"id": "t1", "type": "function", "function": {"name": "calc", "arguments": "{}"}}
        ]
        sample_memory.add_assistant_message("我来算一下", tool_calls)
        msg = sample_memory.messages[-1]
        assert msg["role"] == "assistant"
        assert msg["tool_calls"] == tool_calls

    def test_add_assistant_message_none_content(self, sample_memory):
        """AI 只调工具不说话时，content 应该是 "" 而不是 None"""
        sample_memory.add_assistant_message(None)
        assert sample_memory.messages[-1]["content"] == ""

    def test_add_assistant_message_empty_no_tool_calls(self, sample_memory):
        """tool_calls 为空列表时不写入 tool_calls 字段"""
        sample_memory.add_assistant_message("hello", [])
        msg = sample_memory.messages[-1]
        assert "tool_calls" not in msg

    def test_add_tool_result(self, sample_memory):
        sample_memory.add_user_message("1+1")
        sample_memory.add_assistant_message(
            "",
            [{"id": "call_1", "type": "function", "function": {"name": "calc", "arguments": "{}"}}],
        )
        sample_memory.add_tool_result("call_1", "2")
        tool_msg = sample_memory.messages[-1]
        assert tool_msg["role"] == "tool"
        assert tool_msg["tool_call_id"] == "call_1"
        assert tool_msg["content"] == "2"


class TestConversationMemoryGetMessages:
    """get_messages() 滑动窗口"""

    def test_returns_all_when_under_limit(self, sample_memory):
        sample_memory.add_user_message("hello")
        msgs = sample_memory.get_messages()
        # 1 system + 1 user = 2
        assert len(msgs) == 2

    def test_sliding_window_applies(self):
        mem = ConversationMemory(system_prompt="S", max_messages=3)
        for i in range(10):
            mem.add_user_message(f"msg{i}")
        msgs = mem.get_messages()
        # system prompt 永远保留在第一条，总共不超过 max_messages + 1
        assert msgs[0]["role"] == "system"
        assert msgs[0]["content"] == "S"
        assert len(msgs) <= 4  # 3 条历史 + 1 条 system prompt

    def test_oldest_messages_dropped(self):
        mem = ConversationMemory(max_messages=3)
        mem.add_user_message("first")
        mem.add_user_message("second")
        mem.add_user_message("third")
        mem.add_user_message("fourth")
        msgs = mem.get_messages()
        # "first" 应该被裁剪掉了
        contents = [m["content"] for m in msgs]
        assert "first" not in contents
        assert "fourth" in contents


class TestConversationMemoryTrim:
    """_trim() 自动裁剪"""

    def test_trim_triggers_at_double_max(self):
        mem = ConversationMemory(max_messages=5)  # 无 system_prompt，初始 messages=[]
        for i in range(11):
            mem.add_user_message(f"msg{i}")
        # 11 > 5*2=10 触发 _trim，keep=min(7,11)=7，保留最后 7 条
        assert len(mem.messages) == 7

    def test_trim_preserves_system_prompt(self):
        """带 system_prompt 触发裁剪后，system 消息仍在第一条"""
        mem = ConversationMemory(system_prompt="你是助手", max_messages=5)
        for i in range(11):
            mem.add_user_message(f"msg{i}")
        # 触发裁剪后 system prompt 必须在 index 0
        assert mem.messages[0]["role"] == "system"
        assert mem.messages[0]["content"] == "你是助手"

    def test_trim_does_not_trigger_early(self):
        mem = ConversationMemory(max_messages=10)
        for i in range(15):
            mem.add_user_message(f"msg{i}")
        # 15 < 20，不触发裁剪
        assert len(mem.messages) == 15

    def test_trim_survives_fully_cleaned_window(self):
        """窗口全是孤儿 tool 消息时 _clean_window 会清空窗口——_trim 必须不抛 IndexError（回归）"""
        mem = ConversationMemory(system_prompt="s", max_messages=2)  # keep = 2*3//2 = 3
        for i in range(20):
            mem.add_tool_result(f"tc{i}", "r")  # 直接 append，不触发 _trim
        # add() 触发 _trim：窗口取最后 3 条，全是 tool → _clean_window 清空
        mem.add("tool", "last", tool_call_id="x")
        # 到达这里说明 _trim 没在空窗口上取 [0]
        assert mem.messages == []


class TestConversationMemoryClear:
    """clear() 重置"""

    def test_clear_removes_all_messages(self, sample_memory):
        sample_memory.add_user_message("test")
        sample_memory.clear()
        # system prompt 保留
        assert len(sample_memory.messages) == 1
        assert sample_memory.messages[0]["role"] == "system"

    def test_clear_without_system_prompt(self):
        mem = ConversationMemory()
        mem.add_user_message("test")
        mem.clear()
        assert mem.messages == []

    def test_multiple_clear_idempotent(self, sample_memory):
        sample_memory.clear()
        sample_memory.clear()
        assert len(sample_memory.messages) == 1


class TestConversationMemoryToolSequence:
    """滑动窗口不能切断 tool_calls 与其结果的配对（OpenAI API 会 400）"""

    def test_window_drops_orphan_tool_results(self):
        """窗口开头不能出现无主 tool 结果（它对应的 assistant 已被裁掉）"""
        mem = ConversationMemory(system_prompt="s", max_messages=5)
        mem.add("user", "u0")
        mem.add("assistant", "a0")
        mem.add_assistant_message(
            "", [{"id": "tc1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]
        )
        mem.add_tool_result("tc1", "r1")
        mem.add("user", "u1")
        mem.add("assistant", "a1")
        mem.add("user", "u2")
        mem.add("assistant", "a2")
        msgs = mem.get_messages()
        assert all(m["role"] != "tool" for m in msgs)

    def test_window_drops_dangling_tool_calls(self):
        """窗口末尾不能留下悬空 assistant(tool_calls)（其结果已被裁掉）"""
        mem = ConversationMemory(system_prompt="s", max_messages=4)
        mem.add("user", "q0")
        mem.add("assistant", "a0")
        mem.add("user", "q1")
        mem.add("assistant", "a1")
        mem.add("user", "q2")
        mem.add("assistant", "a2")
        mem.add_assistant_message(
            "", [{"id": "tc2", "type": "function", "function": {"name": "x", "arguments": "{}"}}]
        )
        msgs = mem.get_messages()
        assert not (msgs[-1]["role"] == "assistant" and msgs[-1].get("tool_calls"))


class TestConversationMemoryIntegration:
    """完整对话流程"""

    def test_full_conversation_flow(self, sample_memory):
        # 用户问
        sample_memory.add_user_message("我叫小明")
        # AI 回答
        sample_memory.add_assistant_message("你好小明！")
        # 用户又问
        sample_memory.add_user_message("我叫什么名字？")
        # AI 应该能从历史中看到
        msgs = sample_memory.get_messages()
        contents = [m["content"] for m in msgs]
        assert "我叫小明" in contents

    def test_memory_preserves_system_prompt_first(self, sample_memory):
        sample_memory.add_user_message("hello")
        msgs = sample_memory.get_messages()
        assert msgs[0]["role"] == "system"
