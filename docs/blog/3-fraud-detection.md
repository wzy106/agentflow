# 二手交易防骗 Agent——真实落地的 AI 安全应用

> 一条二手信息粘贴进去，三个 Agent 协作，实时返回风险评估报告。

## 场景

校园二手群每条消息都可能是陷阱：
- "iPhone 15 Pro 只要 2500，加微信私聊"
- "人在外地，先付款后发货，先交 200 定金留货"
- "走平台手续费太贵了，加 QQ 我给你发链接直接拍"

如果能做一个 AI 工具：粘贴二手信息，自动判断风险——这就是多 Agent 防骗平台。

## 架构

```
二手交易信息
  → fraud_pipeline.py
    → Orchestrator（拆任务）
      ├→ search  Agent → web_search 查市场行情
      ├→ analyze Agent → compare_price 对比价格偏离
      └→ audit   Agent → check_fraud_risk 扫描诈骗话术
    → summarize（汇总风险评估报告）
```

## 诈骗规则引擎

12 条规则，每条是一个独立的 `check_xxx(text)` 函数：

```python
def check_private_deal(text):
    keywords = ["加微信", "加我微信", "加QQ", "加好友私聊"]
    for kw in keywords:
        if kw in text:
            return {"rule": "引导私下交易", "risk": "high",
                    "reason": f"文本包含「{kw}」，诱导用户离开平台"}

def check_prepay(text):
    keywords = ["先付款", "先打钱", "先交定金再", "预付全款"]
    ...
```

设计原则：
- **子串匹配不用正则**：诈骗话术变异快，"加我微信"和"微信加我"都要命中
- **宁可漏报不要误报**：正常交易被标记为诈骗比漏掉诈骗更影响体验
- **规则是信号不是判决**：LLM 拿到命中规则后做最终判断

## 比价工具

基于 RAG 检索市场均价，计算偏离幅度：

```python
def compare_price(item, price):
    market_min, market_max = rag_query(item)  # 从知识库检索
    deviation = (price - market_median) / market_median
    if deviation < -0.3:
        return f"价格偏离 {abs(deviation)*100}%，低于市场价——可疑"
    elif deviation > 0.3:
        return f"价格偏离 {deviation*100}%，虚高"
    return "价格在合理范围内"
```

偏离超过 ±30% 自动预警。

## 流水线

```python
async def check_listing(text):
    orch = Orchestrator()
    prompt = f"请对以下二手信息进行风险评估...\n{text}"
    result = await orch.run(prompt, extra_context=text)
    return result
```

一行调用，三个 Agent 并行 30 秒内出结果。

## 真实测试

8 个模拟案例（来自 QQ/微信二手群常见信息）：

| 案例 | 描述 | 结果 |
|------|------|:--:|
| 正常 iPhone | 走闲鱼，信用分 750+ | 低风险 |
| 正常键盘 | 箱说全，平台交易 | 低风险 |
| 低价 iPhone | 2500 块，加微信私聊 | **高危** |
| 高价 MacBook | 6000 元，只走微信转账 | 中风险 |
| 先付款 PS5 | 先付后发，200 定金 | **高危** |
| 引导私下 iPad | 不走平台，加 QQ | **高危** |
| 低价+私下 AirPods | 500 块，加微信，先付先得 | **高危** |
| 正常山地车 | 同校当面试车 | 低风险 |

## 总结

防骗 Agent 是多 Agent 架构的真实落地——不是玩具 demo，是真的能判断风险的。12 条规则 + 市场比价 + LLM 推理 = 三位一体的风险评估系统。
