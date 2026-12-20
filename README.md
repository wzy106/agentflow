# AgentFlow — 从零实现的 AI Agent 框架

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**教学级 AI Agent 框架 + 校园二手交易防骗平台。从 ReAct 循环到多 Agent 协作，全部从零手写。**

---

## 笔记阅读顺序

> 配套学习笔记在本地 `docs/` 目录（6 册）。第一次观看本项目，按「原理实现 → 工程演进 → 项目叙述 → 对外输出 → 产品演示」主线走：

1. **本 README**：项目定位、架构图、快速开始——先建立全貌。
2. `docs/01_从零学习与代码走读.md`：Day 1-13 学习笔记 + Day 38-55 代码走读 + 知识点清单 + RAG/Docker 专题——搞懂核心是怎么从零写出来的。
3. `docs/02_项目演进与加固复盘.md`：项目全流程复盘 + 各轮加固记录（现象 → 根因 → 修复 → 知识点）——看它如何从「能跑」走到「能测、能扛、能观测」。
4. `docs/03_面试总册_项目面与八股.md`（上篇 · 项目面）：按模块的项目问答、追问与开放题——把前两册收敛成能讲清楚的项目叙述。
5. `docs/05_技术博客合集.md`：5 篇对外技术博客（ReAct / 多 Agent / 防骗 / 评测 / RAG）——用更凝练的叙事再过一遍亮点。
6. `docs/06_Demo演示脚本.md`：2-3 分钟演示镜头脚本 + 测试文本——看产品最终怎么展示。

**按需延伸**：

- 只想快速了解：`05` 技术博客 → 本 README 的架构/防骗/评测章节 → `06` Demo 脚本。
- 面试冲刺：`03` 下篇（八股速通）查漏补缺 → `02` 挑 5 个踩坑故事背熟 → `06` 口述一遍。
- 求职/简历：`docs/04_求职规划与简历.md`（学习规划 + 唯一简历主文件）。
- 继续开发/维护：`02` 当回归清单，改动后跑 `tests/` 并同步轮次记录与指标数字。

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
  ↕ SSE 流式（心跳 + 断连取消）
FastAPI server.py
  ├── 中间件：多用户令牌认证 + Redis 滑动窗口限流 + 请求日志(request_id)
  ├── /chat → react_stream 统一 ReAct 引擎（Agent / Web 共用）
  ├── /fraud/check → 确定性规则快路径 + Orchestrator 多 Agent 深度分析
  ├── /orchestrate → Orchestrator（多 Agent 调度）
  │                      ├── decompose: LLM 拆任务
  │                      ├── dispatch: asyncio.gather 并行分派
  │                      │    ├── search  (web_search + search_docs)
  │                      │    ├── analyze (calculate + execute_code + compare_price)
  │                      │    └── audit   (check_fraud_risk)
  │                      └── summarize: LLM 汇总
  └── /metrics（Prometheus，需鉴权） /me /health /health/ready /chat/history /rag/*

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
  └── JSON (持久化)  ← 惰性加载：import 秒开，不背 torch 包袱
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
├── server.py             ← FastAPI Web 服务 + SSE 流式 + 接口端点
├── static/index.html     ← 前端页面（对话 + 防骗检查卡片 + 访问令牌登录框，与后端代码解耦）
├── agent.py              ← Agent 核心：ReAct 循环 + 模型降级 + 可注入模型/client
├── orchestrator.py       ← 多 Agent 调度器：拆 → 派 → 合
├── agent_factory.py      ← Agent 工厂：蓝图 + 缓存 + 动态创建
├── tools.py              ← 工具注册表：register + execute + 重试
├── calculator.py         ← 安全计算器：四层沙箱
├── web_search.py         ← Bing RSS 网页搜索（无 API Key）
├── code_exec.py          ← 代码执行：子进程 + Docker 容器沙箱（禁网/限资源）
├── rag.py                ← FAISS 向量 RAG + 检索策略接口（vector / bm25 / hybrid）
├── bm25.py               ← 轻量 BM25 关键词检索（中文 bigram，零第三方依赖）
├── eval_rag.py           ← 检索层评测：按防骗比价 / 通用文档 / 反例分组统计 + 归档对比
├── rag_eval_dataset.py   ← 检索评测集（150 条：防骗比价 90 + 通用文档 40 + 反例 20）
├── eval_fraud.py         ← 防骗规则快路径评测（121 条，不调 LLM，毫秒级）
├── fraud_eval_dataset.py ← 防骗规则评测集（正常 40 + 单规则 61 + 多规则 20）
├── review_feedback.py    ← 反馈复核 CLI：统计反馈分布 + 筛选/导出待复核样本
├── memory.py             ← 对话记忆 + 滑动窗口 + 持久化回调
├── db.py                 ← MySQL 连接池 + 建表 + 消息读写（Day 56）
├── redis_cache.py        ← Redis 缓存封装（TTL + 自动降级）
├── config.py             ← 统一配置管理
├── logger.py             ← 日志系统：命名树 + 轮转文件 + request_id 追踪
├── guard.py              ← 三层安全护栏：输入注入检测 + 输出 PII 脱敏（含流式）+ 会话锁定
├── mcp_server.py         ← MCP 协议适配（JSON-RPC 2.0 / stdio：initialize + tools/list + tools/call）
├── fraud_rules.py        ← 12 条诈骗规则 + check_fraud_risk
├── fraud_pipeline.py     ← 防骗流水线（规则快路径 + 多 Agent 协作 + 结构化事件流）
├── feedback.py           ← 防骗反馈闭环：用户纠错 JSONL 落盘待复核
├── auth.py               ← 多用户令牌认证 + Redis 滑动窗口限流（Lua 原子 + 内存降级）
├── metrics.py            ← 轻量指标注册表 + Prometheus /metrics 文本输出
├── session_store.py      ← Redis 会话快照缓存（多 worker 共享对话，TTL 24h）
├── distributed_lock.py   ← Redis 分布式会话锁（SET NX PX + Lua 校验释放/续期）
├── price_compare.py      ← 二手比价（RAG 市场价 + 偏离计算）
├── eval.py               ← 自动化评测脚本
├── eval_compare.py       ← 多 Provider 对比评测（ollama vs deepseek）
├── eval_dataset.py       ← 110 条标注测试用例
├── seed_rag.py           ← 知识库构建脚本（灌入项目文档）
├── Dockerfile            ← 容器化构建
├── docker-compose.yml    ← 一键编排（含 MySQL 8 + Redis 7）
├── requirements.txt      ← Python 依赖
├── .github/workflows/ci.yml  ← CI：push 自动跑 ruff + black + pytest
└── tests/                ← pytest 单元测试（真实 LLM/DB 用例标 @slow）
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

打开页面后，在登录框输入 `.env` 中 `API_AUTH_KEY` 或 `API_TOKENS` 里的某个访问令牌（由管理员发放）；本地开发可清空这两个配置以关闭认证。

### 5. 跑评测

```bash
python eval.py             # 全量 110 条评测
python eval.py --quick     # 快速模式（每类 5 条）
python eval_rag.py         # 检索层评测：Hit@1/3/5 + MRR + P50/P95，vector/bm25/hybrid 对比
python eval_rag.py --retriever hybrid -v --repeat 3   # 单策略 + 失败详情 + 重复计时
python eval_fraud.py       # 防骗规则快路径评测（121 条，不调 LLM）
python review_feedback.py  # 复核防骗反馈：统计分布 + 导出待复核样本
```

### ⚠️ 安全提示（部署前必读）

默认监听 `127.0.0.1`（仅本机可访问），且**未设置 `API_AUTH_KEY` / `API_TOKENS` 时认证完全关闭**，工具包含 `execute_code`（子进程任意代码执行）与 `/rag/upload` 文档上传。

- 本机开发 / 学习：默认配置就安全，`localhost` 只有你自己能访问。
- 局域网 / 公网演示：**必须在 `.env` 显式设置 `HOST=0.0.0.0` 并配置 `API_AUTH_KEY` 或 `API_TOKENS`**，否则启动阶段 fail-closed 直接拒绝，避免任何能访问 9000 端口的人匿名执行代码。

```bash
# .env 增加两行
HOST=0.0.0.0
API_AUTH_KEY=换成你自己的强随机串

# 多用户（可选）：每个 token 对应一个用户，会话/限流按用户隔离
# API_TOKENS=tok-alice:alice,tok-bob:bob
# RATE_LIMIT_PER_MINUTE=120

# 部署在 nginx / SLB 后面时：信任反代追加的 X-Forwarded-For（默认 false）
# TRUST_PROXY_HEADERS=true
# 公网 Demo 建议去掉 execute_code 工具（留空 = 全部工具，本地/评测不受影响）
# WEB_ALLOWED_TOOLS=calculate,web_search,search_docs,compare_price,check_fraud_risk
```

> 补充：`execute_code` 是**子进程隔离，不是安全沙箱**（进程隔离 ≠ 权限隔离）。对不可信代码做权限隔离需走 Docker / seccomp，生产部署务必容器化。

---

## 部署就绪与监控

- **容器**：Dockerfile 以非 root 用户 `appuser` 运行，内置 `HEALTHCHECK` 探 `/health`；compose 给 agentflow 配 healthcheck（MySQL/Redis 健康后启动）
- **依赖可复现**：`requirements.lock`（`uv pip compile requirements.txt --universal --python-version 3.10 -o requirements.lock` 生成，99 个包；带平台/Python 版本 marker，3.10/3.11 与 Linux/Windows 通用）
- **监控可选栈**（`docker compose --profile monitoring up -d`）：
  - Prometheus：抓 `agentflow:9000/metrics`（`monitoring/prometheus.yml` 的 Bearer credentials 需与 `.env` 的 `API_AUTH_KEY` 一致）
  - 告警：`monitoring/alerts.yml` —— LLM 失败率 >20% / 429 速率 >1/s / 5xx / LLM 连续零成功
  - Grafana：`http://localhost:3000`（admin/agentflow），数据源与 8 面板看板自动装配
- CI：Python 3.10/3.11 矩阵 + `--cov-fail-under=50`；`integration-redis` job 用真实 Redis 7 service 跑 `@slow` 限流/分布式锁/会话快照集成测试
- 测试：30 个测试文件、529 条用例（非慢速 507 passed / 1 skipped / 21 @slow，本机真 Redis 环境）

## 核心技术

### ReAct 循环
LLM 不是一次性回答——多轮 Think → Act → Observe，直到信息足够才输出答案。支持最大步数限制和提前退出。

### 工具注册表
新增工具不改 `agent.py`。`register(name, desc, params, func)` 同步更新 `_tools`（执行用）和 `_schemas`（给 LLM 看），遵循开闭原则。

### RAG 检索策略（可插拔）
- `BaseRetriever` 策略接口：`vector`（FAISS 向量，默认）/ `bm25`（轻量关键词）/ `hybrid`（向量 + BM25 用 RRF 融合）
- `.env` 的 `RAG_RETRIEVER` 切换；`rag.retrieve()` 对外接口不变，缓存 key 带策略名避免串结果
- BM25 中文按 bigram 切词 + 英文/数字整词，零第三方依赖，对型号/价格等精确词更稳
- 检索层独立评测（150 条用例，不调 LLM；防骗 / 通用文档 / 反例分开统计；每条 3 次计时看 P50/P95）：

| 策略 | 防骗 Hit@1/3/5 | 防骗 MRR | 通用文档 Hit@1/3/5 | 通用文档 MRR | 域外反例 | 难负例 | P50/P95 |
|------|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| vector | 98.9% / 100% / 100% | **0.994** | 57.5% / 82.5% / 90.0% | 0.821 | 100% | 100% | 6.0 / 7.1ms |
| bm25 | 98.9% / 100% / 100% | **0.994** | 80.0% / 95.0% / 97.5% | 0.921 | 100% | 100% | 0.1 / 0.2ms |
| hybrid | 98.9% / 100% / 100% | **0.994** | 77.5% / 92.5% / 97.5% | 0.917 | 100% | 100% | 6.0 / 7.6ms |

> 评测集构成：防骗比价 90 条（30 直接 + 30 口语/别名 + 30 属性/型号混淆）、通用文档 40 条、反例 20 条（10 域外 + 10 同域难负例）；`tests/test_rag_eval_dataset.py` 在 CI 校验每个期望关键词真实存在于语料文件，防止 README 更新导致标注漂移。
> 答案可达性校验（`RAG_ANSWERABILITY_CHECK`，默认开启）：过滤不含查询强标识符（型号/数字/长英文词）的候选块并剥离价格/百分比/成色噪声数字；同域难负例 **0% → 100%**。
> BM25 停用词 + 协调性校验：过滤常见疑问虚词（什么/怎么/哪些/推荐），查询词 >2 个时要求至少命中 2 个不同词或命中英文/数字型号词；域外反例 **80% → 100%**。
> Markdown 感知切块：标题路径（# → ## → ###）作为上下文前缀、fenced 代码块不拆散；通用文档 MRR（README 本轮更新后重测）：vector 0.821、bm25 0.921、hybrid 0.917，BM25 通用 Hit@3 95.0%。

### 多 Agent 调度
Orchestrator 拆解用户意图 → 3 个专家 Agent 并行执行 → 汇总。每个 Agent 有独立工具集、温度和记忆，互不干扰。

### 安全沙箱
- 计算器：白名单 → compile → co_names 审查 → 空 __builtins__ + AST 计算量预检
- 代码执行：子进程隔离 / Docker 容器隔离（禁网 + 限内存/CPU/进程数）+ asyncio 超时自动清理 + 输出截断
- 安全护栏：输入 prompt 注入拦截（含会话锁定）+ 输出 PII 脱敏（含流式增量 `StreamingOutputGuard`）
- 认证与隔离：`API_TOKENS` 多用户令牌（兼容 `API_AUTH_KEY`）+ 会话按用户隔离 + 滑动窗口限流

### MCP 协议适配
- `mcp_server.py`：JSON-RPC 2.0 over stdio，零侵入复用工具注册表；支持 `initialize` 握手、`ping`、`tools/list`、`tools/call`
- 可直接作为 Claude Desktop 等 MCP 客户端的子进程接入

---

## 稳定性与安全加固（2026-08 全量扫描）

对全项目做了一次代码体检，修复安全、正确性、性能问题，每个都补了回归测试。

### 安全
- **默认监听 `127.0.0.1`**：之前默认 `0.0.0.0`，配合无鉴权 + `execute_code` 是 RCE 风险源
- **RAG 持久化 `pickle` → `JSON`**：消除 `pickle.load` 反序列化 RCE 面（旧数据自动迁移）
- **SSE 流异常兜底**：`/chat` 生成器包 `try/except/finally`，畸形返回不再静默断流，保证必有 `done`
- **认证恒定时间比较**：`hmac.compare_digest` 替代 `!=`，防时序侧信道
- **计算器补 Attribute 绕过**：`math.pow(2, 10**9)` 这类 `ast.Attribute` 写法不再漏检
- **代码执行输出截断**：`print` 海量数据不再撑爆结果

### 正确性
- **LLM 调用统一超时**（`LLM_TIMEOUT`，默认 60s）：模型卡死不再永久挂起
- **RAG 接口 `to_thread`**：`model.encode` CPU 密集不再阻塞事件循环
- **`/chat` 空消息校验**（返回 400）
- **记忆 `_trim()` 空窗口越界修复**

### 性能
- **RAG 惰性加载**：embedding 模型延迟到首次使用时加载 → pytest collection 107s → **0.7s**，`import server` 107s → **1.4s**
- **共享 LLM client**：多 Agent 复用单连接池，不再每请求建 3-4 个

### 健壮性
- `config.py` 数值解析容错（非法环境变量回退默认，不再 import 崩溃）
- `web_search` 响应大小上限、`tools` 线程池 atexit 回收
- 新增 `.env.example` 配置模板
- 真实 LLM 集成测试统一标记 `@slow`，默认 pytest 不触发真实调用

---

## 生产级增强（Day 56+：MySQL / Redis / Docker 沙箱 / 多模型评测 / CI）

从"教学级"迈向"生产级"的增强，每个都有配套测试 + 面试能讲深度。

### MySQL 对话持久化
- 对话记忆落 MySQL（`db.py`）：手写连接池 + 建表 + 消息读写，服务重启对话不丢
- 原生 SQL 而非 ORM——能讲清建表/连接池/事务，符合"从零手写"定位
- 默认 `MEMORY_STORAGE=memory` 纯内存；`mysql` 模式自动恢复会话，连不上自动降级
- `docker compose up -d mysql` 一键起 MySQL 8

### Redis 缓存
- RAG 检索结果缓存（`redis_cache.py`）：同 query 在 TTL 内直接命中，跳过编码+检索
- Cache-Aside 模式 + 自动降级：Redis 挂了返回 None，调用方回源，功能不受影响
- 只缓存非空结果，避免"查无此物"在 TTL 内残留

### Docker 代码沙箱
- `execute_code` 支持 `sandbox`：subprocess / docker / auto
- 容器隔离：`--network=none`（禁网）+ `--memory=128m` + `--cpus=0.5` + `--pids-limit=50` + `--rm`
- 从"崩溃隔离"升级为"权限隔离"——恶意代码无法外传数据

### 多 Provider 评测
- `eval_compare.py`：同一套用例分别跑本地 Ollama 和云端 DeepSeek，产出对比表
- Agent 支持注入 client + model——模型后端零改动，证明框架对 LLM 解耦

实测（quick 集，每类 5 条，`python eval_compare.py --quick`）：

| Provider | 模型 | 工具准确率 | 关键词命中 | 平均耗时 |
|----------|------|:--:|:--:|:--:|
| 本地 Ollama | qwen2.5:7b | 100% | 51.3% | 4.16s |
| 云端 DeepSeek | deepseek-chat | 100% | 74.4% | 3.68s |

工具准确率双 100% → Agent 框架对 LLM 后端完全解耦；云端模型关键词命中高 23 个百分点、耗时更短。

### CI（GitHub Actions）
- `.github/workflows/ci.yml`：push / PR 自动跑 ruff + black + pytest（排除 @slow）
- 500+ 非慢速测试每次提交自动验证，工程素养可视化

### 面试清单
- `docs/03_面试总册_项目面与八股.md`（上篇 · 项目面）：按模块的项目面试问答（含话术 + 追问 + 开放题），面试前过一遍

### 架构收敛与加固（2026-12）

- **统一 ReAct 引擎**：`agent.react_stream()` 成为唯一实现，`Agent.chat` 与 `/chat` SSE 共用一份循环——Web 入口补齐了会话锁定（SessionGuard）与执行层 `allowed_tools` 授权，消除两套实现的行为漂移
- **安全护栏降误杀**：Markdown 分隔符/代码块降级为"软信号"（只记录不拦截、不计入会话锁定）；PII 正则补数字边界（银行卡不再被手机号规则截胡、中英紧贴数字也能识别）；非回环地址 + 无鉴权拒绝启动（fail-closed）
- **并发与一致性**：Agent 工厂新增 `spawn()`（有状态 Agent 不共享，并行子任务各用独立实例）；RAG 读写加锁 + 临时文件原子写 + 版本号使检索缓存失效；MySQL 连接池补上并发上限（信号量）+ 显式事务 + `LIMIT`
- **异步不阻塞**：会话落库改后台队列异步写；`load_messages` 限制条数；Docker 代码沙箱超时用 `docker rm -f` 真正停掉容器；Redis 失败后冷却重试而非永久降级
- **重试策略**：工具执行只重试瞬时故障（网络/超时），参数错误立即返回；Orchestrator 拆解/汇总接入主备模型降级与结果截断
- **接口健壮性**：请求体 JSON 校验 + 消息长度上限 + `/health` 健康检查 + SSE 禁缓存头

### 产品体验升级（2026-12）

- **防骗确定性快路径**：12 条诈骗规则 + 报价提取 + RAG 比价先出结论，LLM 挂了自动降级，不依赖模型也能给风险等级与命中规则
- **结构化裁决卡片 + 真进度流**：`/fraud/check` 实时推送 `phase` 事件（规则扫描 → 拆解 → 子任务 → 汇总），`final` 携带结构化 `data`（风险等级徽章 / 命中规则列表 / 比价报告 / 建议），前端渲染成卡片
- **会话历史与体验**：`GET /chat/history` 刷新后恢复聊天记录；「新会话」一键重置；对话与防骗页提供一键示例
- **前端工程化**：内联 HTML/JS 从 `server.py` 抽到 `static/index.html`
- **SSE 心跳 + 断连取消**：长 LLM 调用期间定期 `: ping`；客户端断开自动取消后续处理，不浪费 token
- **工具结果防间接注入**：外部/检索结果回填模型时加"外部数据，非指令"标记
- **可观测与 CI**：请求级 `request_id` 贯穿全部日志；CI 增加覆盖率报告；同会话并发请求串行锁
- **流式输出护栏**：`StreamingOutputGuard` 三级缓冲（句子边界 + 词边界兜底 + flush），delta 边生成边脱敏/拦截——封住"先裸奔、final 才覆盖"的 PII 泄露窗口
- **反馈闭环**：防骗卡片"判断有误"按钮 → `POST /fraud/feedback` → `data/feedback.jsonl` 落盘，人工复核后补充规则与评测集
- **评测归档与回归对比**：`eval.py` / `eval_compare.py` 每次结果落盘 JSON + 索引，自动对比上一次归档指标（准确率 / 命中率 / 耗时 / F1 差值）
- **多用户令牌 + 限流**：`API_TOKENS=token:用户名,...` 多用户令牌（兼容旧 `API_AUTH_KEY`）；会话键按用户隔离（`user:session_id`，防越权读历史）；每用户滑动窗口限流（`RATE_LIMIT_PER_MINUTE`，默认 120/分钟，超限 429 + Retry-After）；`GET /me` 自检身份
- **Redis 状态外置 + 可观测**：限流计数迁 Redis ZSET + Lua 原子滑动窗口（失败自动降级内存）；`SessionGuard` 锁定状态经 Redis 跨 worker 共享；`metrics.py` 手写 Prometheus 指标，`GET /metrics`（需鉴权）暴露 HTTP/LLM/工具/RAG 缓存/429/401/SSE 活跃数
- **部署安全三件**：`/metrics` 的 path 标签用路由模板 + 未知路径归并 `<unmatched>`（防时间序列基数爆炸）；`TRUST_PROXY_HEADERS` 默认关、开启后取 `X-Forwarded-For` 最右合法 IP 并校验（反代后限流仍按真实客户端）；`WEB_ALLOWED_TOOLS` 白名单可给 `/chat` 去掉 `execute_code`（留空=全部工具）

### 上线后巡检（2026-12 第十轮）

- **启动守卫修缺**：`HOST=0.0.0.0` 的 fail-closed 同时认可 `API_TOKENS` 与 `API_AUTH_KEY`（之前只配多用户令牌会被误拒启动）
- **流式不卡事件循环**：`_stream_llm` 的同步 OpenAI `create()` / `next(chunk)` 全部移入 `asyncio.to_thread`，等待 chunk 期间其他 SSE 与心跳照常调度
- **断连真取消**：防骗流水线客户端断开时 `finally` 取消后台 Orchestrator 任务，不再白烧 token
- **历史恢复兜底**：`/chat/history` 在 Redis 无快照且本地无记忆时（MySQL 模式）从库恢复；`session_id` 校验长度/控制字符，反馈信息限制长度
- **MCP 协议补全**：`initialize` 握手 / `notifications/initialized` / `ping` + 非对象请求、错误版本、畸形 params/arguments 全部返回规范 JSON-RPC 错误
- **输入校验加固**：Orchestrator 过滤缺 `task`/空白子任务并限制最多 8 个；比价工具容错字符串/NaN/Inf 价格并跳过 0 元/倒置的脏市场区间；Redis 客户端懒加载加锁避免并发重复建连
- **前端体验**：本地无鉴权模式下不再弹登录框（先探测 `/me` 的 `auth_enabled`），刷新后可直接恢复历史；登录框文案统一为「访问令牌」，旁注「由管理员发放」

### RAG 检索增强（2026-12 第十一轮）

- **检索评测自动化**：`eval_rag.py` + `rag_eval_dataset.py`（150 条：防骗比价 90 + 通用文档 40 + 反例 20），按业务分组分别输出 Hit@k / 关键词召回 / MRR / 无结果准确率 / 平均耗时；结果归档 `data/rag_eval/` 并自动对比上次差值；评测期间关闭 Redis 缓存并预热，避免耗时失真
- **轻量策略接口**：`BaseRetriever` + `VectorRetriever`（默认，行为与旧版完全一致）/ `BM25Retriever` / `HybridRetriever`；`RAG_RETRIEVER=vector|bm25|hybrid` 配置切换，未知值告警回退 vector
- **BM25 + 向量 RRF 混合**：`bm25.py` 纯 Python 实现（中文 bigram + 英文/数字整词，Okapi BM25）；两路各取至少 10 个候选后用 RRF（k=60）融合；语料版本变化自动重建 BM25 索引
- **答案可达性校验（第十二轮）**：从查询抽强标识符（数字段/型号英文段/长英文词），过滤不含标识符的候选块；先剥离"价格3800元/92%/9成新"等噪声数字避免误杀真实商品查询；纯中文问题不启用该校验；支持 `RAG_ANSWERABILITY_CHECK=false` 关闭
- **BM25 停用词 + 协调性校验（第十三轮）**：索引/查询两侧过滤中文常见疑问虚词（什么/怎么/哪些/推荐等）；候选文档在查询词 >2 个时至少命中 2 个不同词，或命中英文/数字型号词；短查询与英文标识符单命中放行
- **实测（150 条）**：同域难负例 0%→100%；域外反例 BM25/hybrid 80%→100%；防骗比价三策略 Hit@3 100%、MRR 0.994
- **第十四轮（评测可信度 + 切块 + CI 真 Redis）**：评测集标注守卫测试；Hit@1/3/5 + 3 次计时 P50/P95；Markdown 感知切块（标题路径前缀 + 代码块完整）；CI 新增 `integration-redis` job 起真实 Redis 7 service 跑 `@slow` Lua 限流/分布式锁/会话快照测试

### 防骗快路径评测与安全运维（2026-12 第十五轮）

- **防骗规则快路径独立评测**：`eval_fraud.py` + `fraud_eval_dataset.py`（121 条：正常 40 + 单规则 61 + 多规则 20，不调 LLM）；指标：风险二分类 P/R/F1、风险等级匹配率、规则级多标签 micro P/R/F1、正常误报数、平均耗时；`assess_listing_fast(with_price=False)` 隔离 RAG 依赖。本机实测：Precision 100% / Recall 100% / F1 1.000，规则级 F1 1.000，正常样本误报 0，平均 0.038ms
- **反馈复核工具**：`review_feedback.py` 统计 `data/feedback.jsonl` 的反馈类型/预测等级分布，支持 `--type false_positive|false_negative` 筛选和 `--export` 导出待复核 JSONL（人工确认后补规则/评测集）
- **知识库写保护**：启用认证时 `/rag/upload` 仅管理员可调用（`admin` 或 `ADMIN_USERS` 名单，普通用户 403）；未启用认证的本机模式保持放行
- **容量上限**：`RAG_MAX_CHUNKS`（默认 5000）达到上限后拒绝上传，防止内存/持久化文件被撑爆
- **就绪探针 `/health/ready`**（免鉴权）：区分 `ready / degraded / not_ready`——MySQL（mysql 模式下必需，失败返回 503）、Redis（可选降级记 degraded 仍 200）、LLM 配置；`/health` 保持纯 liveness

### 全面复检与加固（2026-12 第十六轮）

- **Redis 限流 reset 真清共享计数**：`RedisRateLimiter.reset()` 之前只清本地内存，真 Redis 下测试/配置重载后残留计数继续 429；现按 `ratelimit:*` 扫描删除（Redis 异常只记日志并降级）
- **RAG 容量上限在锁内校验**：`ingest` 增加 `max_chunks`，单次大文档/并发上传拆出多个块也会整批拒绝，不再只依赖上传前预检查；拒绝不留下半截状态
- **切块退化防护**：超长 Markdown 标题会把前缀撑满窗口 → 可用空间 100 + 重叠 100 步长退化为 1；前缀截断至 300 字符 + 步长至少半个窗口，块数线性可控
- **可达性噪声规则修正**：`9成新` 仍剥离，但 `iPhone 16 成色/新机` 不再把型号数字当噪声吞掉，避免难负例误放行
- **防骗报价提取与断连清理**：报价支持 `价格：3800` / `报价: 1999` 冒号写法；流式事件转发断连时连队列读取 task 一并取消，不留 pending task
- **Redis 缓存命令失败进冷却**：连接中途断开后置失败哨兵，冷却 30s 直接回源，不再每个请求都等网络超时；恢复后自动重连
- **代码执行取消清理**：协程被取消（`CancelledError` 属 BaseException）时同样 kill 子进程 / `docker rm -f` 容器
- **测试与前端健壮性**：MySQL 集成测试按真实可登录探测跳过并归入 `@slow`；前端对 `/chat`、`/fraud/check` 的 429/400 等非 2xx 展示错误并解锁按钮；`review_feedback --show 0` 不再打印全部样本

### CI 稳定性修复（2026-12 第十七轮）

- **现象**：CI `lint-and-test (3.10)` 的 `test_simple_print` 偶发 `错误：代码执行超时（>10秒）`，3.11 与 `integration-redis` 通过
- **根因**：GitHub runner 自带 Docker daemon，`execute_code(sandbox="auto")` 自动走容器；首次 `docker run` 边拉 `python:3.11-slim` 镜像边启动，拉取耗时挤占 10s 执行超时（覆盖率日志显示 `_run_subprocess` 成功路径 0 命中、`_run_docker` 超时分支被执行）
- **修复**：`_ensure_docker_image()` 先 `docker image inspect`，缺失则单独 `docker pull`（独立 120s 超时，不占执行超时）；单元测试通过 `conftest.py` 的 autouse fixture 固定走子进程沙箱，避免依赖宿主 Docker；显式 `sandbox="docker"` 用例不受影响

---

## 技术栈

| 技术 | 用途 |
|------|------|
| Python 3.10+ | 主语言 |
| FastAPI + Uvicorn | Web 服务 + SSE 流式 |
| OpenAI SDK | LLM 调用（兼容 Ollama/DeepSeek） |
| FAISS + sentence-transformers | 向量检索 (RAG) |
| Bing RSS | 网页搜索（标准库直连，无需 API Key） |
| asyncio | 异步编程 |
| Docker + docker-compose | 容器化部署 |
| pytest | 单元测试 (529 tests) |
| black + ruff | 代码规范 |

---

## 面试亮点

> - 从零实现 ReAct 模式 AI Agent，支持 Think→Act→Observe 多轮推理
> - 设计多 Agent 调度系统（Orchestrator Pattern），3 个专家 Agent 并行协作
> - 实现安全沙箱：四层计算防护 + 子进程代码隔离 + 输入/输出安全过滤
> - 基于 FAISS 实现向量语义检索 RAG，支持文档上传与持久化
> - 落地校园二手交易防骗场景：12 条诈骗规则 + 比价预警 + 端到端风险评估
> - 构建 Agent 评测框架：110 条标注用例，工具准确率 91.1%，欺诈 F1=0.84
> - 全链路异步架构 + Docker 容器化 + 529 个单元测试 + 日志轮转

---

## License

MIT
