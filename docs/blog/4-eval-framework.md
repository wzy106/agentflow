# Agent 评测框架——如何量化 Agent 能力

> 不说"我觉得效果还行"，而是"工具准确率 91.1%，F1=0.84"。

## 为什么要评测

Agent 和普通函数不同——同样的输入可能调不同的工具，同样的工具可能产生不同结果。不评测就是瞎调。

评测框架回答三个问题：
1. **Agent 会调工具吗？** → 工具调用准确率
2. **调完结果对吗？** → 关键词命中率
3. **有多快？** → 平均响应时间

## 测试集设计

110 条手工标注用例，4 个类别：

| 类别 | 数量 | 示例 |
|------|:--:|------|
| 计算 | 50 | "1+1等于多少" → expect: `calculate` |
| RAG 检索 | 20 | "AgentFlow 是什么项目" → expect: `search_docs` |
| 普通对话 | 20 | "你好" → expect: 不调工具 |
| 欺诈检测 | 20 | "加微信私聊" → expect: `check_fraud_risk` |

每条标注格式：

```python
{
    "id": "calc_001",
    "category": "calculation",
    "input": "1+1等于多少",
    "expected_tool": ["calculate"],          # 期望调用的工具
    "expected_keywords": ["2"],              # 回答中应出现的关键词
}
```

## 评测流程

```python
def run_one(case):
    agent = get_agent_for_case(case)         # 按类别创建 Agent
    start = time.perf_counter()
    result = agent.chat(case["input"])        # 跑 Agent
    elapsed = time.perf_counter() - start

    # 从 memory 中提取实际调用的工具
    actual_tools = extract_tool_calls(agent)

    # 对比期望 vs 实际
    tool_match = all(t in actual_tools for t in case["expected_tool"])
    kw_hit = [kw for kw in case["expected_keywords"] if kw in result]

    return {"tool_match": tool_match, "kw_hit": kw_hit, "elapsed": elapsed}
```

关键点：工具调用情况从 `agent.memory.messages` 中的 `tool_calls` 字段提取，不需要 mock 或 monkey-patch。

## 评测结果

qwen2.5:7b，110 条全量评测：

| 类别 | 数量 | 工具准确率 | 关键词命中 | 平均耗时 |
|------|:--:|:--:|:--:|:--:|
| 计算 | 50 | 100.0% | 84.4% | 4.97s |
| RAG 检索 | 20 | 70.0% | 16.7% | 6.09s |
| 对话 | 20 | 95.0% | 70.7% | 5.09s |
| 欺诈检测 | 20 | 90.0% | 43.8% | 5.87s |
| **总计** | **110** | **91.1%** | **53.5%** | **5.36s** |

RAG 关键词命中低（16.7%）的原因：知识库只有 30 篇项目文档，很多测试问题（如"默认端口是多少"）在知识库中没有精确答案。这不是 Agent 的问题，是知识库覆盖不全。

## 欺诈检测专项

```python
# 精确率：报出来的风险中有多少是真的
precision = TP / (TP + FP) = 13 / (13 + 5) = 72.2%

# 召回率：真的风险中报出来多少
recall = TP / (TP + FN) = 13 / (13 + 0) = 100.0%

# F1 = 精确率和召回率的调和平均
f1 = 2 * precision * recall / (precision + recall) = 0.84
```

召回率 100% 说明 12 条规则的覆盖面够——所有诈骗案例都被识别到了。
精确率 72.2% 说明有 5 个正常交易被误报——规则引擎的关键词匹配过于宽泛（比如"不加平台"就能命中"绕过平台"规则）。

## 总结

量化是 Agent 工程的及格线。110 条标注用例，5 分钟跑完，三个核心指标（工具准确率、召回率、F1），直接写进简历。

---

## 后续更新（Day 54）：RAG 命中率大幅提升

本文写于 Day 48，当时 RAG 关键词命中率 16.7%，文中归因于"知识库覆盖不全"。
Day 54 又发现了一个更重要的原因：**`all-MiniLM-L6-v2` 是英文模型，中文语义理解很弱**。

把默认 embedding 换成中文模型 `BAAI/bge-small-zh-v1.5` 后，同一知识库上：

| 指标 | 旧模型（all-MiniLM） | 新模型（bge-small-zh） |
|------|:--:|:--:|
| RAG 关键词命中率 | 33.3% | **50.0%** |
| 全量总关键词命中率 | 53.5% | **61.5%** |

教训：**评测数字低，先怀疑工具/模型选型，再怀疑数据覆盖**。详细复盘见《踩坑复盘_Day53-55.md》第 12 节。
