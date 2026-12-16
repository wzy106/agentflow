"""
agent_factory.py 单元测试 —— Agent 工厂
"""

import pytest


class TestAgentFactoryGet:
    """factory.get() —— 按类型获取 Agent"""

    def test_get_search_agent(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        agent = factory.get("search")
        assert agent.name == "search"
        assert agent.allowed_tools == ["web_search", "search_docs"]
        assert agent.temperature == 0.3

    def test_get_analyze_agent(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        agent = factory.get("analyze")
        assert agent.name == "analyze"
        assert agent.allowed_tools == ["calculate", "execute_code", "compare_price"]
        assert agent.temperature == 0.1

    def test_get_audit_agent(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        agent = factory.get("audit")
        assert agent.name == "audit"
        assert agent.allowed_tools == ["check_fraud_risk"]
        assert agent.temperature == 0.2

    def test_get_default_agent(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        agent = factory.get("default")
        assert agent.name == "default"
        assert agent.allowed_tools is None  # None = 全部工具

    def test_unknown_type_falls_back_to_default(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        agent = factory.get("nonexistent_type_xyz")
        assert agent.name == "default"


class TestAgentFactoryCache:
    """factory 缓存行为"""

    def test_same_type_returns_same_instance(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        a1 = factory.get("search")
        a2 = factory.get("search")
        assert a1 is a2

    def test_different_types_return_different_instances(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        a1 = factory.get("search")
        a2 = factory.get("analyze")
        assert a1 is not a2

    def test_list_cached(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        assert factory.list_cached() == []
        factory.get("search")
        assert "search" in factory.list_cached()
        factory.get("analyze")
        assert set(factory.list_cached()) == {"search", "analyze"}

    def test_clear_cache(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        factory.get("search")
        factory.get("analyze")
        assert len(factory.list_cached()) == 2
        factory.clear_cache()
        assert factory.list_cached() == []

    def test_cache_disabled(self):
        from agent_factory import AgentFactory

        factory = AgentFactory(cache_agents=False)
        a1 = factory.get("search")
        a2 = factory.get("search")
        assert a1 is not a2  # 不缓存，每次都新建
        assert factory.list_cached() == []


class TestAgentFactoryCreate:
    """factory.create() —— 自定义 Agent"""

    def test_create_custom_agent(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        agent = factory.create(
            name="mybot",
            tools=["calculate"],
            system_prompt="你是一个数学老师。",
            temperature=0.5,
        )
        assert agent.name == "mybot"
        assert agent.allowed_tools == ["calculate"]
        assert agent.temperature == 0.5

    def test_create_with_cache_key(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        agent = factory.create(
            name="cached_custom",
            tools=["web_search"],
            cache_key="my_cached",
        )
        assert "my_cached" in factory.list_cached()
        # 通过 cache_key 获取同一实例
        cached = factory.get("my_cached")
        assert cached is agent

    def test_create_defaults(self):
        from agent_factory import AgentFactory
        from config import config

        factory = AgentFactory()
        agent = factory.create(name="minimal")
        assert agent.name == "minimal"
        assert agent.allowed_tools is None
        assert agent.temperature == config.temperature


class TestAgentFactoryBlueprint:
    """蓝图管理"""

    def test_register_blueprint(self):
        from agent_factory import AGENT_BLUEPRINTS, AgentFactory

        factory = AgentFactory()
        try:
            factory.register_blueprint(
                "greeter",
                tools=[],
                system_prompt="你是一个问候机器人。",
                temperature=0.9,
            )
            assert "greeter" in factory.list_blueprints()

            agent = factory.get("greeter")
            assert agent.name == "greeter"
            assert agent.allowed_tools == []
            assert agent.temperature == 0.9
        finally:
            AGENT_BLUEPRINTS.pop("greeter", None)

    def test_register_blueprint_invalidates_cache(self):
        from agent_factory import AGENT_BLUEPRINTS, AgentFactory

        factory = AgentFactory()
        old = factory.get("cache_inval_test")
        assert old.name == "default"

        try:
            factory.register_blueprint(
                "cache_inval_test",
                tools=["calculate"],
                system_prompt="Hello.",
            )
            new = factory.get("cache_inval_test")
            assert new.name == "cache_inval_test"
            assert new.allowed_tools == ["calculate"]
        finally:
            AGENT_BLUEPRINTS.pop("cache_inval_test", None)

    def test_list_blueprints_includes_default(self):
        from agent_factory import AgentFactory

        blueprints = AgentFactory.list_blueprints()
        assert "search" in blueprints
        assert "analyze" in blueprints
        assert "audit" in blueprints
        assert "default" in blueprints
        assert len(blueprints) >= 4

    @pytest.mark.parametrize(
        "agent_type,expected_tools",
        [
            ("search", ["web_search", "search_docs"]),
            ("analyze", ["calculate", "execute_code", "compare_price"]),
            ("audit", ["check_fraud_risk"]),
            ("default", None),
        ],
    )
    def test_blueprint_tool_assignment(self, agent_type, expected_tools):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        agent = factory.get(agent_type)
        assert agent.allowed_tools == expected_tools


class TestAgentFactorySpawn:
    """spawn()：为并发子任务造全新实例——有状态对象不能共享"""

    def test_spawn_returns_fresh_instance(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        a1 = factory.spawn("search")
        a2 = factory.spawn("search")
        assert a1 is not a2
        assert a1.memory is not a2.memory
        assert a1.allowed_tools == ["web_search", "search_docs"]

    def test_spawn_does_not_use_or_fill_cache(self):
        from agent_factory import AgentFactory

        factory = AgentFactory()
        cached = factory.get("search")
        fresh = factory.spawn("search")
        assert fresh is not cached
        assert factory.list_cached() == ["search"]  # spawn 不碰缓存

    def test_spawn_unknown_falls_back_to_default(self):
        from agent_factory import AgentFactory

        agent = AgentFactory().spawn("no_such_agent")
        assert agent.name == "default"
