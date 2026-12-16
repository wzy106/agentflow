"""
Day 37：Agent 工厂 —— 按任务类型动态创建子 Agent
===================================================
工厂模式（Factory Pattern）：把对象创建逻辑从业务代码中抽离。
Orchestrator 不需要知道 Agent 怎么造——只要说"给我一个搜索 Agent"，
工厂负责装配好工具、prompt、温度参数，返回一个 ready-to-use 的 Agent。

和 Orchestrator._get_agent() 的区别：
  旧：Orchestrator 维护 AGENT_TOOL_MAP + _agent_cache + 创建逻辑
  新：Orchestrator → AgentFactory.get("search") → Agent 实例
      工厂负责"怎么造"，调度器只负责"怎么用"

设计要点：
  1. 蓝图（Blueprint）= Agent 类型的预设配置单（工具 + prompt + 温度）
  2. 缓存：同类型 Agent 只创建一次，后续复用
  3. 可扩展：register_blueprint() 随时加新的 Agent 类型，不改核心代码
"""

from agent import Agent
from config import config
from logger import get_logger

logger = get_logger(__name__)

# ====== Agent 蓝图 ======
# 每种 Agent 类型的预设配置：工具集 + 系统提示词 + 模型温度
# 搜索型配搜索工具（低温度=事实准确），分析型配计算+代码工具（极低温度=精确）
# None 工具 = 全部工具可用

AGENT_BLUEPRINTS = {
    "search": {
        "tools": ["web_search", "search_docs"],
        "system_prompt": (
            "你是一个搜索专家。你的任务是从互联网和知识库中查找信息。"
            "遇到任何需要实时信息的问题都先搜索，不要凭记忆回答。用中文回答。"
        ),
        "temperature": 0.3,
    },
    "analyze": {
        "tools": ["calculate", "execute_code", "compare_price"],
        "system_prompt": (
            "你是一个数据分析专家。擅长数学计算、编写代码分析数据、对比价格。"
            "对于任何计算任务必须使用 calculate 工具，不要心算。"
            "复杂的数据处理用 execute_code 写 Python 代码完成。"
            "当用户提供商品和价格需要比价时，使用 compare_price 工具查询市场参考价。"
            "用中文回答。"
        ),
        "temperature": 0.1,
    },
    "audit": {
        "tools": ["check_fraud_risk"],
        "system_prompt": (
            "你是一个安全审计专家。负责检查信息中的风险、矛盾和不合规之处。"
            "对于任何可疑内容，先使用 check_fraud_risk 工具扫描文本，"
            "然后结合扫描结果给出最终风险评估和理由。用中文回答。"
        ),
        "temperature": 0.2,
    },
    "default": {
        "tools": None,  # None = 全部工具
        "system_prompt": config.system_prompt,
        "temperature": config.temperature,
    },
}


class AgentFactory:
    """Agent 工厂——按需生产配置好的 Agent 实例。

    职责：
    1. 管理 Agent 蓝图（工具 + prompt + 参数）
    2. 按类型名获取 Agent（search / analyze / audit / default）
    3. 支持创建自定义 Agent（传 tools + system_prompt）
    4. 内置缓存——同类型不重复创建

    用法：
        factory = AgentFactory()
        agent = factory.get("search")
        result = agent.chat("搜索 Python 最新版本")
    """

    def __init__(self, cache_agents=True):
        self._cache = {} if cache_agents else None

    # ====================================================================
    # 主接口：按类型获取 Agent
    # ====================================================================

    def get(self, agent_type: str) -> Agent:
        """按预设类型获取 Agent 实例（优先从缓存取）。

        参数：
            agent_type: "search" | "analyze" | "audit" | "default"
                       未注册的类型回退到 "default"
        返回：
            配置好的 Agent 实例
        """
        if self._cache is not None and agent_type in self._cache:
            logger.debug("从缓存获取 Agent：%s", agent_type)
            return self._cache[agent_type]

        blueprint = AGENT_BLUEPRINTS.get(agent_type)
        if blueprint is None:
            logger.warning("未知 Agent 类型 '%s'，回退到 default", agent_type)
            blueprint = AGENT_BLUEPRINTS["default"]
            agent_type = "default"

        agent = self._build_from_blueprint(agent_type, blueprint)

        if self._cache is not None:
            self._cache[agent_type] = agent

        logger.info(
            "工厂生产 Agent：%s（工具=%s, 温度=%.2f）",
            agent_type,
            blueprint["tools"] or "全部",
            blueprint["temperature"],
        )
        return agent

    def spawn(self, agent_type: str) -> Agent:
        """按蓝图新建一个全新的 Agent 实例（不读缓存、不写缓存）。

        为什么需要它？
        Agent 是【有状态】的——自带 ConversationMemory 和 SessionGuard。
        factory.get() 的缓存适合"无状态配置"，但把同一个有状态 Agent 交给
        并行的多个子任务（Orchestrator.dispatch 用 asyncio.gather 并发跑）
        会让两个线程同时写同一本记忆 → 上下文串台 + 竞态。
        所以：需要并发隔离时用 spawn()（每次新建）；单例复用才用 get()。
        """
        blueprint = AGENT_BLUEPRINTS.get(agent_type)
        if blueprint is None:
            logger.warning("未知 Agent 类型 '%s'，回退到 default", agent_type)
            blueprint = AGENT_BLUEPRINTS["default"]
            agent_type = "default"
        logger.debug("为一次性任务新建 Agent：%s", agent_type)
        return self._build_from_blueprint(agent_type, blueprint)

    # ====================================================================
    # 自定义 Agent
    # ====================================================================

    def create(
        self,
        name="custom",
        tools=None,
        system_prompt=None,
        temperature=None,
        cache_key=None,
    ) -> Agent:
        """创建自定义 Agent——不限于预设蓝图。

        参数：
            name: Agent 名字（日志和调试用）
            tools: 工具名列表，None = 全部工具
            system_prompt: 自定义系统提示词，None = 使用 config 默认值
            temperature: 模型温度，None = 使用 config 默认值
            cache_key: 如果提供，存入缓存供后续 get(cache_key) 复用
        返回：
            配置好的 Agent 实例
        """
        agent = Agent(
            name=name,
            allowed_tools=tools,
            system_prompt=system_prompt,
            temperature=temperature,
        )

        if self._cache is not None and cache_key:
            self._cache[cache_key] = agent
            logger.info("自定义 Agent 已缓存：%s → %s", cache_key, name)

        logger.info("工厂自定义 Agent：%s（工具=%s）", name, tools or "全部")
        return agent

    # ====================================================================
    # 蓝图管理
    # ====================================================================

    def register_blueprint(self, name, tools, system_prompt, temperature=None):
        """注册新的 Agent 蓝图——扩展工厂的生产能力。

        注册后可通过 factory.get(name) 获取该类型 Agent。
        如果缓存中已有同名 Agent，会被清除（下次 get 用新蓝图重建）。
        """
        AGENT_BLUEPRINTS[name] = {
            "tools": tools,
            "system_prompt": system_prompt,
            "temperature": temperature if temperature is not None else config.temperature,
        }
        if self._cache is not None and name in self._cache:
            del self._cache[name]
        logger.info("注册 Agent 蓝图：%s（工具=%s）", name, tools or "全部")

    @staticmethod
    def list_blueprints() -> list[str]:
        """列出所有可用的 Agent 蓝图名"""
        return list(AGENT_BLUEPRINTS.keys())

    # ====================================================================
    # 缓存管理
    # ====================================================================

    def clear_cache(self):
        """清空 Agent 缓存"""
        if self._cache is not None:
            count = len(self._cache)
            self._cache.clear()
            logger.info("Agent 缓存已清空（%d 个）", count)

    def list_cached(self) -> list[str]:
        """列出缓存中的 Agent 名"""
        if self._cache is None:
            return []
        return list(self._cache.keys())

    # ====================================================================
    # 内部方法
    # ====================================================================

    def _build_from_blueprint(self, agent_type: str, blueprint: dict) -> Agent:
        """根据蓝图字典构造 Agent 实例"""
        return Agent(
            name=agent_type,
            allowed_tools=blueprint["tools"],
            system_prompt=blueprint.get("system_prompt"),
            temperature=blueprint.get("temperature"),
        )


# ====== 测试 ======
if __name__ == "__main__":
    factory = AgentFactory()

    print("=" * 60)
    print("测试 1：按类型获取 Agent")
    search_agent = factory.get("search")
    print(f"  name={search_agent.name}")
    print(f"  tools={search_agent.allowed_tools}")
    print(f"  temperature={search_agent.temperature}")

    analyze_agent = factory.get("analyze")
    print(f"  name={analyze_agent.name}")
    print(f"  tools={analyze_agent.allowed_tools}")
    print(f"  temperature={analyze_agent.temperature}")

    print("\n" + "=" * 60)
    print("测试 2：缓存——同一类型只创建一次")
    a1 = factory.get("search")
    a2 = factory.get("search")
    print(f"  a1 is a2: {a1 is a2}")

    print("\n" + "=" * 60)
    print("测试 3：自定义 Agent")
    custom = factory.create(
        name="translator",
        tools=[],
        system_prompt="你是翻译专家。",
        temperature=0.1,
    )
    print(f"  name={custom.name}, tools={custom.allowed_tools}, temp={custom.temperature}")

    print("\n" + "=" * 60)
    print("测试 4：注册新蓝图")
    factory.register_blueprint(
        "translator",
        tools=[],
        system_prompt="你是翻译专家。",
        temperature=0.1,
    )
    print(f"  可用蓝图: {factory.list_blueprints()}")

    print("\n" + "=" * 60)
    print("测试 5：缓存管理")
    print(f"  缓存中: {factory.list_cached()}")
    factory.clear_cache()
    print(f"  清空后: {factory.list_cached()}")

    print("\n" + "=" * 60)
    print("测试 6：实际调用搜索 Agent")
    result = search_agent.chat("1+1等于多少")
    print(f"  结果: {result}")
