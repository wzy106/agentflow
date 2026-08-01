# 多 Agent 协作——当搜索遇见审核

> 一个 Agent 不够用？让三个专家同时工作，最后统一汇总。

## 为什么需要多 Agent

单 Agent 的问题是"万能但不专"：一个 Agent 既要搜索、又要计算、又要审核——工具太多容易选错，prompt 太长互相冲突。

多 Agent 解法：**每个 Agent 只管一件事**。

```
用户输入 → Orchestrator
              ├→ search  Agent（只有 web_search + search_docs）
              ├→ analyze Agent（只有 calculate + compare_price）
              └→ audit   Agent（只有 check_fraud_risk）
                           ↓
                        汇总 → 最终回答
```

## Orchestrator 三步骤

### 1. 拆（Decompose）

调 LLM 把用户意图拆成子任务列表：

```
用户：iPhone 15 Pro 256GB 只要2500，加微信 xxx123 私聊

LLM 拆解：
[{"agent": "search",  "task": "搜索iPhone 15 Pro 256GB的市场价格"},
 {"agent": "analyze", "task": "对比卖家报价2500与市场价，判断是否异常"},
 {"agent": "audit",   "task": "扫描文字中的诈骗话术"}]
```

### 2. 派（Dispatch）

`asyncio.gather` 并行分派——三个 Agent 同时工作：

```python
async def dispatch(self, subtasks):
    tasks = [run_one(item) for item in subtasks]
    results = await asyncio.gather(*tasks)
    return list(results)
```

每个 Agent 独立运行在自己的 ReAct 循环里，互不干扰。

### 3. 合（Summarize）

三个 Agent 都完成后，再调一次 LLM 汇总所有结果，输出最终报告。

## Agent 工厂模式

不同 Agent 需要不同配置。工厂模式批量生产：

```python
AGENT_BLUEPRINTS = {
    "search":  {"tools": ["web_search", "search_docs"], "temperature": 0.3},
    "analyze": {"tools": ["calculate", "compare_price"], "temperature": 0.1},
    "audit":   {"tools": ["check_fraud_risk"],         "temperature": 0.2},
}

class AgentFactory:
    def get(self, agent_type):
        blueprint = AGENT_BLUEPRINTS[agent_type]
        return Agent(
            name=agent_type,
            allowed_tools=blueprint["tools"],
            temperature=blueprint["temperature"],
        )
```

- search 温度 0.3：搜索需要一定灵活性（搜索词可能有变体）
- analyze 温度 0.1：数学计算要精确，不能随意发挥
- audit 温度 0.2：安全审核需要确定性，但也需要一点判断力

工厂还有缓存——同类型 Agent 只创建一次，复用实例。

## Agent 隔离

每个子 Agent 必须有**独立的记忆**——否则一个 Agent 的工具结果会污染另一个：

```python
search_agent = factory.get("search")
analyze_agent = factory.get("analyze")

# 两者有独立的内存和工具集
search_agent.memory is analyze_agent.memory   # False
search_agent.allowed_tools != analyze_agent.allowed_tools  # True
```

## 信息不丢失

多 Agent 最常见的 Bug：Orchestrator 拆出泛化任务描述，子 Agent 拿不到原始信息。

```
❌  audit.task = "扫描文字中的诈骗话术"        ← 原始文本丢了
✅  audit.task = "原始信息：iPhone 15... \n 子任务：扫描诈骗话术"  ← 注入原文
```

解法：`Orchestrator.run()` 加 `extra_context` 参数，dispatch 前自动注入。

## 总结

多 Agent 协作的本质就是：**拆 → 派 → 合**。Orchestrator 不执行具体工具，只做调度。每个专家 Agent 有自己的工具集、温度和记忆。三者并行，效率高，隔离好。
