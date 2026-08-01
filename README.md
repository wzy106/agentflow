# AgentFlow — 从零实现的 AI Agent 框架

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**教学级 AI Agent 框架 + 校园二手交易防骗平台。从 ReAct 循环到多 Agent 协作，全部从零手写。**

---

## 项目组合

| 项目 | 定位 | 证明什么 |
|------|------|---------|
| **AgentFlow** | 通用 Agent 框架 | 底层能力：ReAct、工具系统、沙箱、RAG、SSE |
| **校园多 Agent 安全平台** | 防骗场景落地 | 架构能力：调度/协作/安全 + 真实场景 |

---

## 架构图

```
浏览器 (localhost:9000)
  ↕ SSE 流式
FastAPI server.py
  ├── /chat → Agent 类（单 Agent ReAct 循环）
  └── /orchestrate → Orchestrator（多 Agent 调度）
                         ├── decompose: LLM 拆任务
                         ├── dispatch: asyncio.gather 并行分派
                         │    ├── search  (web_search + search_docs)
                         │    ├── analyze (calculate + compare_price)
                         │    └── audit   (check_fraud_risk)
                         └── summarize: LLM 汇总

Agent 核心
  ├── ReAct 循环: Think → Act → Observe → Answer
  ├── 工具注册表: 插件式，加工具不改核心代码
  ├── 对话记忆: 滑动窗口 + 上下文裁剪
  ├── 模型降级: 主模型失败自动切换备用
  └── 工具重试: 失败自动重试 3 次

安全沙箱
  ├── 计算器: 白名单 → compile → co_names → 空 __builtins__
  ├── 代码执行: 子进程隔离 + asyncio 双层超时
  └── 输入过滤: prompt 注入拦截 + 输出审核

RAG 向量检索
  ├── sentence-transformers (embedding)
  ├── FAISS (向量索引)
  └── pickle (持久化)
```

---

## 防骗流水线

```
用户发一条二手信息 →
  ① Orchestrator 拆为 3 个子任务
  ② search   Agent → web_search 查市场行情
     analyze  Agent → compare_price 对比价格偏离
     audit    Agent → check_fraud_risk 扫描诈骗话术（12条规则）
  ③ 汇总 → 风险评估报告（价格异常 + 诈骗信号 + 综合风险等级）
```

### 诈骗规则覆盖

| 规则类型 | 示例关键词 | 风险等级 |
|---------|-----------|:--:|
| 引导私下交易 | 加微信、加QQ私聊 | 高危 |
| 预付款诈骗 | 先付款、先付钱、预付全款 | 高危 |
| 绕过平台 | 不走平台、私下交易、微信直接转 | 高危 |
| 钓鱼链接 | 非白名单域名的 URL | 高危 |
| 投资诈骗 | 保证收益、稳赚不赔、躺赚 | 高危 |
| 信息窃取 | 验证码发我、身份证号发 | 高危 |
| 冒充官方 | 平台客服、账户异常 | 高危 |
| 押金诈骗 | 保证金、定金、诚意金 | 高危 |
| 扫码钓鱼 | 扫码入群、扫码领取 | 高危 |
| 紧迫话术 | 仅剩、错过就没了、手慢无 | 中危 |
| 运费诈骗 | 先付运费、货到付款+运费 | 中危 |
| 虚假免费 | 免费送、付邮送、白送 | 中危 |

---

## 评测数据

110 条标注测试用例，qwen2.5:7b，全量自动化评测：

| 类别 | 数量 | 工具准确率 | 关键词命中 |
|------|:--:|:--:|:--:|
| 计算 | 50 | 100.0% | 79.7% |
| RAG 检索 | 20 | 70.0% | 50.0% |
| 对话 | 20 | 90.0% | 65.9% |
| 欺诈检测 | 20 | 90.0% | 47.9% |
| **总计** | **110** | **91.1%** | **61.5%** |

欺诈检测专项：

| 指标 | 数值 |
|------|:--:|
| 精确率 (Precision) | 72.2% |
| 召回率 (Recall) | 100.0% |
| F1 分数 | 0.84 |
| 平均响应时间 | 5.73s |

> RAG 关键词命中率从 16.7% → 50.0%：原因是把默认 embedding 模型从
> `all-MiniLM-L6-v2`（英文模型）换成了 `BAAI/bge-small-zh-v1.5`（中文模型）。
> 同一知识库上对比：旧模型 33.3% vs 新模型 50.0%。

---

## 项目结构

```
myagent/
├── server.py             ← FastAPI Web 服务 + SSE 流式 + 网页界面
├── agent.py              ← Agent 核心：ReAct 循环 + 模型降级
├── orchestrator.py       ← 多 Agent 调度器：拆 → 派 → 合
├── agent_factory.py      ← Agent 工厂：蓝图 + 缓存 + 动态创建
├── tools.py              ← 工具注册表：register + execute + 重试
├── calculator.py         ← 安全计算器：四层沙箱
├── web_search.py         ← DuckDuckGo 网页搜索
├── code_exec.py          ← 子进程代码执行 + 双层超时
├── rag.py                ← FAISS 向量 RAG + pickle 持久化
├── memory.py             ← 对话记忆 + 滑动窗口
├── config.py             ← 统一配置管理
├── logger.py             ← 日志系统：命名树 + 轮转文件
├── fraud_rules.py        ← 12 条诈骗规则 + check_fraud_risk
├── fraud_pipeline.py     ← 防骗流水线（多 Agent 协作入口）
├── price_compare.py      ← 二手比价（RAG 市场价 + 偏离计算）
├── eval.py               ← 自动化评测脚本
├── eval_dataset.py       ← 110 条标注测试用例
├── seed_rag.py           ← 知识库构建脚本（灌入项目文档）
├── Dockerfile            ← 容器化构建
├── docker-compose.yml    ← 一键编排
├── requirements.txt      ← Python 依赖
└── tests/                ← pytest 单元测试（298 tests）
```

---

## 快速开始

### 1. 环境

- Python 3.10+
- Ollama（本地）或 DeepSeek API

### 2. 安装

```bash
pip install -r requirements.txt
```

### 3. 配置

```bash
# .env
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=qwen2.5:7b
```

### 4. 启动

```bash
python server.py           # Web 服务 → http://localhost:9000
```

### 5. 跑评测

```bash
python eval.py             # 全量 110 条评测
python eval.py --quick     # 快速模式（每类 5 条）
```

### ⚠️ 安全提示（部署前必读）

默认配置 `HOST=0.0.0.0` + **未设置 `API_AUTH_KEY` 时认证完全关闭**，且工具包含 `execute_code`（子进程任意代码执行）与 `/rag/upload` 文档上传。**直接按默认配置启动 = 对网络开放一个无鉴权、可执行任意代码的服务。**

- 本机开发 / 学习：没问题，`localhost` 只有你自己能访问。
- 局域网 / 公网演示：**务必先在 `.env` 设置 `API_AUTH_KEY`**，否则任何能访问 9000 端口的人都能执行代码。

```bash
# .env 增加一行
API_AUTH_KEY=换成你自己的强随机串
```

---

## 核心技术

### ReAct 循环
LLM 不是一次性回答——多轮 Think → Act → Observe，直到信息足够才输出答案。支持最大步数限制和提前退出。

### 工具注册表
新增工具不改 `agent.py`。`register(name, desc, params, func)` 同步更新 `_tools`（执行用）和 `_schemas`（给 LLM 看），遵循开闭原则。

### 多 Agent 调度
Orchestrator 拆解用户意图 → 3 个专家 Agent 并行执行 → 汇总。每个 Agent 有独立工具集、温度和记忆，互不干扰。

### 安全沙箱
- 计算器：白名单 → compile → co_names 审查 → 空 __builtins__
- 代码执行：子进程隔离 + asyncio 超时自动 kill
- 输入过滤：prompt 注入拦截

---

## 技术栈

| 技术 | 用途 |
|------|------|
| Python 3.10+ | 主语言 |
| FastAPI + Uvicorn | Web 服务 + SSE 流式 |
| OpenAI SDK | LLM 调用（兼容 Ollama/DeepSeek） |
| FAISS + sentence-transformers | 向量检索 (RAG) |
| DuckDuckGo Search | 免费网页搜索 |
| asyncio | 异步编程 |
| Docker + docker-compose | 容器化部署 |
| pytest | 单元测试 (298 tests) |
| black + ruff | 代码规范 |

---

## 面试亮点

> - 从零实现 ReAct 模式 AI Agent，支持 Think→Act→Observe 多轮推理
> - 设计多 Agent 调度系统（Orchestrator Pattern），3 个专家 Agent 并行协作
> - 实现安全沙箱：四层计算防护 + 子进程代码隔离 + 输入/输出安全过滤
> - 基于 FAISS 实现向量语义检索 RAG，支持文档上传与持久化
> - 落地校园二手交易防骗场景：12 条诈骗规则 + 比价预警 + 端到端风险评估
> - 构建 Agent 评测框架：110 条标注用例，工具准确率 91.1%，欺诈 F1=0.84
> - 全链路异步架构 + Docker 容器化 + 298 个单元测试 + 日志轮转

---

## License

MIT
