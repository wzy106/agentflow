# AgentFlow — 简历项目描述

> 适用于简历「项目经验」栏。准备了两个版本：详细版放 GitHub/作品集，精简版放一页简历。

---

## 精简版（放简历，~150 字）

### AI Agent 框架 · AgentFlow | Python, FastAPI, Docker

- 从零实现 ReAct 推理循环（30 行核心），支持多工具调用、对话记忆滑动窗口、模型故障自动降级、SSE 流式打字机输出
- 实现多 Agent 协作：Orchestrator 拆解任务 → 3 Agent 并行执行 → LLM 汇总，Agent 间完全隔离
- 构建校园二手交易防骗流水线：12 条诈骗规则 + RAG 市场价比对 + SSE 流式推送
- 实现三层 AI 安全护栏（输入注入检测 + 输出 PII 脱敏 + 会话锁定），工具执行层按 allowed_tools 白名单拦截未授权调用
- 四层 AST 沙箱 + 计算量防护（超时/规模上限）安全执行 Python 代码，防止 prompt injection
- 适配 MCP 标准协议（JSON-RPC 2.0 via stdio），工具可被任意 MCP 客户端发现和调用
- 全量代码审查修复 14 个隐蔽问题（事件循环 asyncio、跨用户串号、XSS、子进程泄漏等）
- 298 个单元测试全部通过，110 条评测用例（工具准确率 91.1%；换中文 embedding 后 RAG 关键词命中率提升至 50%）
- Docker Compose 一键部署，撰写 5 篇技术博客

---

## 详细版（放 GitHub README 或作品集）

### AgentFlow — 从零构建的 AI Agent 框架

**一句话**：让 AI 从"只会说"变成"可以做"——自动调用计算器、网页搜索、代码执行等工具来解决问题。

**技术栈**：`Python 3.10+` `FastAPI` `Ollama (qwen2.5:7b)` `FAISS` `Docker` `asyncio`

#### 做了什么

**1. 核心 Agent 引擎**
- 实现了 ReAct 循环（Reasoning + Acting）：LLM 推理 → 决定调用工具 → 观察结果 → 继续循环，最多 10 轮
- 模型降级：主模型失败自动切换备用模型，每轮独立重试
- 滑动窗口记忆：惰性裁剪策略（超 2 倍窗口才触发），System Prompt 永久锚定
- 代码量 ~3000 行 Python，不依赖 LangChain 等框架

**2. 多 Agent 协作系统**
- 三阶段流水线：Decompose（任务拆分）→ Dispatch（`asyncio.gather` 并行）→ Summarize（LLM 汇总）
- Agent 隔离设计：每个 Agent 独立的 memory、工具集、temperature
- 工厂模式管理 Agent 生命周期，单例缓存避免重复创建
- 解决了 decomposition 信息丢失问题（extra_context 注入）

**3. 工具生态（6 个工具）**
- **安全计算器**：四层 AST 沙箱（白名单→compile→co_names→空 builtins）
- **网页搜索**：DuckDuckGo 搜索
- **代码执行**：异步子进程 + 双层超时（软超时/硬超时）
- **RAG 检索**：中文 bge-small-zh 向量语义搜索 + FAISS；换模型后同一知识库关键词命中率 33%→50%
- **诈骗扫描**：12 条正则规则（私聊引流/预付/钓鱼/信息窃取等）
- **价格比对**：RAG 查市场均价 → 计算偏离度 → 超 30% 预警

**4. 防骗流水线（端到端）**
- 输入二手交易信息 → 3 个 Agent 并行：查市场价、价格分析、诈骗扫描
- SSE 流式推送到前端，实时展示各 Agent 思考过程
- 110 条标注用例评测：精确率 72.2%，召回率 100%，F1=0.84

**5. 工程化**
- FastAPI 异步服务 + SSE 流式推送（手动 fetch ReadableStream，支持 POST + 自定义 Header）
- LLM 调用流式输出（stream=True），前端逐字渲染打字机效果
- 洋葱模型中间件：Bearer Token 认证 + 请求日志（带耗时）
- 会话级记忆隔离（按 session_id，LRU 淘汰），杜绝跨用户串号
- Docker 容器化（python:3.11-slim + docker-compose.yml 一键编排）
- 全量代码审查 + 修复 14 个隐蔽问题（asyncio 事件循环、XSS、子进程泄漏、计算器 DoS 等），沉淀踩坑复盘文档
- 16 个测试文件 298 个用例 + 自动化评测脚本 + 5 篇技术博客
- 日志系统（标准库 logging + RotatingFileHandler + agent 命名树）
- 代码规范（black + ruff + pyproject.toml）

#### 技术亮点

| 问题 | 常规做法 | 我的方案 |
|------|---------|---------|
| LLM 行为不可预测 | 接受不确定性 | 防御性 JSON 解析 + 优雅降级到单 Agent |
| 多 Agent 信息丢失 | 依赖 decompose 质量 | extra_context 注入原始输入 |
| Agent 间状态污染 | 加锁 | 完全无共享状态设计 |
| Prompt Injection | 信任 LLM 判断 | 四层 AST 沙箱多层防御 |
| SSE 不支持 POST | 降级为短轮询 | 手动 fetch + ReadableStream 解析 |
| 事件循环里跑协程 | 直接 asyncio.run() | 检测运行中循环 → to_thread / 线程池 |
| 多用户共享全局状态 | 全局单例 | 会话级隔离（session_id + LRU） |
| 大计算耗尽资源 | 无限制 | 计算器 AST 预检查 + 守护线程超时 |
| 英文模型检索中文 | 直接用 MiniLM | 换中文 bge-small-zh，命中率 33%→50% |
| LLM 幻觉调用未授权工具 | 只靠"不给它看" | 执行层 allowed_tools 白名单硬拦截 |

#### 为什么做这个项目

市面上很多 AI 项目是"套壳"——用 LangChain 封装的 Agent，几十行代码就能跑，但面试被追问底层原理就露馅。我选择从零手写，目的是彻底搞懂 Agent 的第一性原理。最终证明：ReAct 循环的核心只有 30 行代码，框架并不神秘。

#### 架构图

```
浏览器 (SSE流式)
  ↕
FastAPI (auth中间件 + log中间件)
  ├── /chat → Agent（ReAct循环 + 6工具 + 模型降级）
  ├── /orchestrate → Orchestrator（拆任务 → 并行 → 汇总）
  └── /fraud/check → 防骗流水线
       ├── search Agent  → web_search + search_docs
       ├── analyze Agent → calculate + execute_code + compare_price
       └── audit Agent   → check_fraud_risk (12 rules)
```

---

## STAR 法则面试版

**S — Situation**
独立学习 AI Agent 开发，目标是做完整项目用于大厂实习申请。

**T — Task**
从零手写一个 Agent 框架，不依赖 LangChain 等封装库，并应用到实际场景。

**A — Action**
- 用 ReAct 循环实现核心推理引擎
- 设计注册表模式实现工具系统热插拔
- 实现 Agent 隔离 + asyncio 并行调度做多 Agent 协作
- 构建防骗流水线作为实际应用场景
- 写评测框架验证系统质量

**R — Result**
- 6 个工具完整可用，3 个 Agent 并行协作正常
- 110 条评测：工具准确率 91.1%，诈骗召回 100%
- Docker 一键部署，5 篇技术博客，代码 ~3000 行
