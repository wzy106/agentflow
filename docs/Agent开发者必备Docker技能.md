# Agent 开发者必备 Docker 技能

> 从 AgentFlow 的 Docker 化实战中提炼面试和日常开发真正用得到的内容。
> 不讲 TCP 握手，不讲内核源码——只讲你能在简历上写、面试能说、日常能用的。

---

## 目录

1. [为什么 Agent 开发者必须会 Docker](#1-为什么-agent-开发者必须会-docker)
2. [核心技能一：写 Dockerfile（打包你的 Agent）](#2-核心技能一写-dockerfile打包你的-agent)
3. [核心技能二：写 docker-compose.yml（编排服务）](#3-核心技能二写-docker-composeyml编排服务)
4. [核心技能三：网络连通性（Agent 怎么连 LLM）](#4-核心技能三网络连通性agent-怎么连-llm)
5. [核心技能四：数据持久化（Agent 记忆不能丢）](#5-核心技能四数据持久化agent-记忆不能丢)
6. [核心技能五：环境变量管理（API Key 不入镜像）](#6-核心技能五环境变量管理api-key-不入镜像)
7. [核心技能六：构建优化（改了代码不重装依赖）](#7-核心技能六构建优化改了代码不重装依赖)
8. [面试速答：Agent 岗位必问的 Docker 问题](#8-面试速答agent-岗位必问的-docker-问题)

---

## 1. 为什么 Agent 开发者必须会 Docker

### Agent 开发的特殊需求

和普通 Web 后端不同，Agent 开发有几个特殊需求：

| 需求 | 为什么 Docker 是最优解 |
|------|----------------------|
| **沙箱安全** | Agent 会执行未知代码（你的 `code_exec.py`），容器提供进程级隔离——代码炸了不影响宿主机 |
| **环境一致性** | Agent 依赖 AI 模型（sentence-transformers、torch），版本不对整个 pipeline 崩 |
| **多服务协作** | Agent 服务 + LLM 服务（Ollama）+ 向量数据库 + RAG 存储，docker-compose 一键编排 |
| **快速交付** | 面试官/同事想跑你的 Agent？`docker compose up` 一条命令，不需要配环境 |

### Agent 实习/岗位面试中 Docker 出现的场景

- "你部署过 Agent 吗？用什么部署的？"
- "你的 Agent 怎么保证执行代码时的安全性？"
- "同事怎么一键启动你的 Agent 项目？"
- "API Key 你怎么管理？会不会泄露到 Git 上？"

这 4 个问题的答案里，Docker 都有一席之地。

---

## 2. 核心技能一：写 Dockerfile（打包你的 Agent）

### 你只需要记住一个模板

```dockerfile
# ① 选基础镜像：Python 版本跟你的开发环境一致
FROM python:3.11-slim

# ② 装系统依赖：只装必需的（比如 FAISS 需要 libgomp1）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ③ 设工作目录
WORKDIR /app

# ④ 先复制依赖清单（变化少）→ 利用层缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ⑤ 再复制源码（变化频繁）
COPY *.py .

# ⑥ 声明端口
EXPOSE 9000

# ⑦ 启动命令
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "9000"]
```

### 每一条的背后逻辑

| 指令 | 为什么这样写 | 背后的原理 | 写错了会怎样 |
|------|-------------|-----------|------------|
| `FROM python:3.11-slim` | `slim`（~150MB）是精简版 Debian + Python，比完整版小 80% | slim 用 **glibc**（GNU C Library），torch/faiss 的预编译 wheel 都是为 glibc 编译的，直接 `pip install` 就能用 | 用 `alpine` 更小（50MB），但它用 **musl libc**——pip 找不到 musl 版 wheel → 下源码包编译 → 30 分钟 + 大概率失败 |
| `apt-get install libgomp1` | FAISS 的 C++ 底层用 OpenMP 做并行计算，`libgomp` 是 OpenMP 的运行时库 | `import faiss` → 加载 faiss 的 `.so` 动态库 → C++ 代码里 `#include <omp.h>` → 系统找 `libgomp.so.1` → 找不到就崩 | `ImportError: libgomp.so.1: cannot open shared object file` |
| `&& rm -rf /var/lib/apt/lists/*` | 删掉 apt 的软件包索引（~50MB），容器运行时再也用不到 | **必须和前一条用 `&&` 串成一条 RUN**——跨层删不掉前面层的东西（Docker 层是只读快照） | 分开写两条 RUN：索引冻在前一层，后一层删不掉 → 镜像无端大几十 MB |
| `COPY requirements.txt` 在 `COPY *.py` 之前 | 依赖清单很少改，放前面让 pip install 层缓存命中；源码经常改，放后面只重建这轻量的一层 | Docker 层缓存规则：**某层变了，它及之后所有层重建**。依赖在前 → 改代码只重建 COPY 层（2 秒）；依赖在后 → 改代码也重建 pip install（5 分钟） | 改了 `agent.py` 就要重装整个 torch，每次 build 等 5 分钟 |
| `--no-cache-dir` | pip 默认缓存下载的 wheel 到 `~/.cache/pip/`，torch 的 wheel 约 700MB | 如果下次 build 依赖没变 → 直接走 Docker 层缓存，pip 根本不跑，缓存用不上；如果变了 → 重新下载，旧缓存也用不上。**pip 缓存永远是废物** | 镜像白多 ~2GB |
| `EXPOSE 9000` | 声明"这个容器里的应用监听 9000 端口" | **纯粹是文档标签**——不会真的打开任何端口。真正让外面能访问的是 `docker-compose.yml` 里的 `ports: "9000:9000"` | 删了也不影响运行，但别人读 Dockerfile 不知道你的应用用哪个端口 |
| `CMD ["uvicorn", ...]` | 容器启动时自动执行，相当于终端里敲 `uvicorn server:app ...` | **exec 格式**（JSON 数组）不经过 shell，直接执行；**shell 格式**（`CMD uvicorn ...`）要先启动 `/bin/sh`，多一层进程。`--host 0.0.0.0` 而非 `127.0.0.1`——因为容器和宿主机是两台"逻辑机器"，各有各的 localhost | `--host 127.0.0.1`：浏览器请求被 Docker 转发到容器后，被当成"外部请求"拒之门外 |

### 怎么理解"Dockerfile 就是一份自动化安装脚本"？

假设你要把 Agent 部署到一台**全新的空白 Linux 服务器**上，你会手动敲这些命令：

```bash
# 1. 装 Python（服务器可能没有）
# 2. 装系统库（FAISS 需要 libgomp）
# 3. 创建项目目录 → cd 进去
# 4. 把 requirements.txt 拷过去 → pip install
# 5. 把源码拷过去
# 6. uvicorn server:app --host 0.0.0.0 --port 9000
```

Dockerfile 就是把这 6 步**写成代码**，让 Docker 自动执行。每一条指令对应一步。

### 层缓存机制——整个 Dockerfile 最值钱的设计

Docker 把每条指令的结果保存为一个**层（Layer）**——只读快照。构建时：

> **某层变了，它及之后所有层全部重建。前面的层没变 → 直接用缓存。**

用"盖楼"来理解你的 Dockerfile：

```
第 6 层：CMD               ← 几乎不变
第 5 层：COPY *.py         ← 经常变（改代码），但这层很轻，2 秒
第 4 层：pip install        ← 很少变（依赖不改就不重建），但这层很重，5 分钟
第 3 层：COPY requirements  ← 很少变
第 2 层：apt-get install    ← 几乎不变
第 1 层：FROM python:slim   ← 基本不变
──────────────────────────────────────
盖楼原则：第 3 层要是没动，第 4 层就不用重建（直接用上回的）
```

你改 `agent.py` 的代码后重新 build：
- 第 3 层（requirements.txt）→ 没变 → 缓存命中 ✅
- 第 4 层（pip install）→ 因为第 3 层没变，这层也用缓存 ✅ → **跳过，省 5 分钟**
- 第 5 层（COPY *.py）→ 变了 → 重建，**2 秒完成**

如果把顺序写反了（先 COPY *.py 再 COPY requirements.txt 再 pip install）：
- 第 3 层（COPY *.py）→ 变了 ❌
- 第 4 层（COPY requirements.txt）→ 虽然内容没变，但被迫重建 ❌
- 第 5 层（pip install）→ 被迫重建 ❌ → **重装 torch，每次 5 分钟**

这就是为什么面试官爱问"COPY 的顺序有什么讲究"——答出来就证明你懂了 Docker 的核心设计。

**同一个 `&&` 串一条 RUN 也是这个道理：**

```dockerfile
# ❌ 分开写：层 A 里有缓存 → 层 B 删不掉层 A 的东西
RUN apt-get update
RUN apt-get install -y libgomp1
RUN rm -rf /var/lib/apt/lists/*

# ✅ 用 && 串：更新→安装→清理 在同一个层里完成，最后留下最干净的状态
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
```

### CMD 的两个细节：exec vs shell，0.0.0.0 vs 127.0.0.1

**exec 格式 vs shell 格式：**

```dockerfile
# exec 格式（推荐）：每个参数独立拆分，不经过 /bin/sh，直接执行 uvicorn
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "9000"]

# shell 格式：先启动 /bin/sh，再由 sh 执行你的命令（多一层不必要的进程）
CMD uvicorn server:app --host 0.0.0.0 --port 9000
```

**为什么 `--host 0.0.0.0` 而不是 `127.0.0.1`？**

因为**容器和宿主机是两台"逻辑机器"**——Docker 给每个容器分配了独立的网络命名空间（network namespace），包括独立的 IP、网卡和 localhost。

```
宿主机 Windows (IP: 192.168.1.x)        容器（IP: 172.17.0.2）
┌─────────────────────┐                ┌─────────────────────┐
│ 浏览器 localhost     │                │ localhost 指向容器自己 │
│ → 指向 Windows 自己   │  Docker 端口映射 │ uvicorn 监听在这里     │
│                     │ ──────────────→ │                     │
│                     │  请求来源 IP 是   │ --host 127.0.0.1    │
│                     │  172.17.0.1     │ → 只接"容器内部"请求  │
│                     │  ≠ 127.0.0.1   │ → 拒绝！❌           │
│                     │                │                     │
│                     │                │ --host 0.0.0.0      │
│                     │                │ → 不挑来源，都接       │
│                     │                │ → 接受！✅           │
└─────────────────────┘                └─────────────────────┘
```

`127.0.0.1` = 回环地址，永远指向"本机自己"。在容器里调用它，指的是容器自己，不是宿主机。
`0.0.0.0` = 通配地址，监听"所有网络接口"，不挑请求来源。

类比：你在酒店房间里，`127.0.0.1` 是"只接房间内线"，`0.0.0.0` 是"内线外线都接"。浏览器从外面打进来，必须经过 Docker 前台的端口映射转发——对容器来说这是"外线"，所以必须用 `0.0.0.0`。

### 常见错误（面试官喜欢追问）

**Q：为什么不用 alpine？**
A：alpine 用 **musl libc** 而非 **glibc**——这是两种不同的 C 标准库实现。torch、faiss-cpu 等 AI 包的预编译 wheel 全部基于 glibc 编译。alpine 的 pip 找不到 musl 版 wheel，只能下载 `.tar.gz` 源码包，然后从 C++ 源码开始编译 torch——耗时 30 分钟以上，且极易因缺少编译工具链而失败。Agent/AI 项目无脑选 `slim`。

**Q：pip install 为什么不用 `--upgrade pip`？**
A：基础镜像自带的 pip 装你的依赖完全够用。升级 pip 本身创建一层新缓存，且会让后续层失效——零收益 + 缓存失效，纯亏。

---

## 3. 核心技能二：写 docker-compose.yml（编排服务）

### 先理解"编排"是什么意思

Dockerfile 管的是**一个容器**怎么构建（"怎么做一道菜"）。docker-compose.yml 管的是**一组容器**怎么协作（"怎么做一桌菜"）。

```
Dockerfile              docker-compose.yml
  ↓                        ↓
单容器菜谱              多容器套餐菜单
  - 用料                   - 哪几道菜
  - 步骤                   - 每道菜用什么盘子
  - 成品规格               - 菜之间的顺序
                           - 客人从哪个门上菜
```

Agent 项目虽然目前只有一个容器（agentflow），但用 docker-compose.yml 的好处是：**运行参数全部写文件里**，不用每次敲一长串 `docker run` 命令。将来如果加了数据库、Ollama 等更多服务，直接在同一个文件里加就行。

### Agent 项目最少需要什么

```yaml
services:
  agentflow:
    build: .                           # 从当前目录的 Dockerfile 构建
    container_name: agentflow
    ports:
      - "9000:9000"                    # 宿主机端口:容器端口
    env_file:
      - .env                           # 把 API Key 注入容器
    environment:
      - OPENAI_BASE_URL=http://host.docker.internal:11434/v1
    volumes:
      - ./data/rag:/app/data/rag       # 知识库持久化
      - ~/.cache/huggingface:/root/.cache/huggingface  # AI 模型缓存
    restart: unless-stopped            # 崩了自动重启
```

### 逐字段拆解

**① `services:` — 声明"我要跑哪些东西"**

```yaml
services:
  agentflow:        # 服务名，随便起，但要有意义
    ...
```

一个 service（服务）就是一个"长期运行的容器"。你的 Agent 项目目前只有一个服务，就叫 `agentflow`。将来如果加一个数据库：

```yaml
services:
  agentflow:
    ...
  postgres:         # 第二个服务
    image: postgres:16
    ...
```

Docker Compose 会自动让这些服务在同一个虚拟网络里，通过服务名互相发现（比如 `agentflow` 想连数据库，直接用 `postgres` 这个服务名当域名就行）。

**② `build: .` — "用当前目录的 Dockerfile 构建镜像"**

```yaml
build: .            # 在当前目录找 Dockerfile → docker build
```

等价于你手动敲 `docker build -t agentflow .`。Docker Compose 在启动前先构建镜像。如果镜像已经有了且没变化，就跳过构建。

和 `image:` 的区别：

```yaml
# build：从本地 Dockerfile 构建（开发阶段用这个）
build: .

# image：直接拉已发布在 Docker Hub 上的镜像（生产环境或第三方服务用这个）
image: postgres:16
```

**③ `container_name: agentflow` — "给容器起个固定名字"**

不写这个的话，Docker Compose 会自动生成名字，格式为 `项目名-服务名-序号`（比如 `myagent-agentflow-1`）。写死了名字之后，`docker logs agentflow`、`docker exec -it agentflow bash` 这些调试命令用起来更方便——不用先 `docker ps` 查随机名字。

**④ `ports: "9000:9000"` — "把宿主机 9000 端口映射到容器 9000 端口"**

这是整个文件里最容易写错也最需要理解的字段。格式永远是：

```
"宿主机端口:容器端口"
     ↑          ↑
  浏览器访问    容器里 uvicorn 监听
  的地址        的地址
```

背后发生了什么？Docker 在宿主机的 iptables（Linux 内核防火墙）里加了一条 **DNAT（目标地址转换）** 规则：

```
你浏览器访问 localhost:9000
  → 数据包目标地址 = 127.0.0.1:9000（宿主机）
  → iptables DNAT 规则拦截
  → 改写目标地址 → 172.17.0.2:9000（容器）
  → 数据包被转发到容器的虚拟网卡 eth0
  → uvicorn（监听 0.0.0.0:9000）收到请求
```

整个过程你完全不用感知——Docker 自动配置好了。你只需要记住：**冒号左边是自己（宿主机），冒号右边是容器**。

常见错误：

```yaml
# ❌ 写反了
ports:
  - "9000:8000"    # 容器里 uvicorn 监听 9000，但你映射到了容器的 8000 → 连不上

# ❌ 容器里 --host 127.0.0.1
# ports 映射没问题，但 uvicorn 只接"容器内部"请求 → 宿主机来的被拒绝
```

**⑤ `env_file: .env` — "把 .env 文件的内容全部注入容器"**

Docker Compose 在启动容器前，读取 `.env` 文件的每一行（`KEY=VALUE`），全部设为容器的环境变量。

```
.env 文件内容：                   容器内的环境变量表：
OPENAI_API_KEY=sk-abc123         OPENAI_API_KEY=sk-abc123
OPENAI_BASE_URL=http://...       OPENAI_BASE_URL=http://...
API_AUTH_KEY=my-secret           API_AUTH_KEY=my-secret
```

关键：`.env` 文件在 `.dockerignore` 里被排除了——它**不会被 COPY 进镜像**。它只在容器启动时通过 `env_file` 注入。别人即使拿到了你的镜像，也拿不到你的 API Key。

**⑥ `environment:` — "单独覆盖某一条环境变量"**

```yaml
env_file:
  - .env                               # 先全量导入 .env
environment:
  - OPENAI_BASE_URL=http://host.docker.internal:11434/v1  # 覆盖这一条
```

为什么需要覆盖？因为 `.env` 里写的是 `OPENAI_BASE_URL=http://localhost:11434/v1`——这是在宿主机**直接运行**时的地址。但容器里 `localhost` 指向容器自己，访问不到宿主机上的 Ollama，所以必须覆盖为 `host.docker.internal`。

**环境变量优先级（Docker Compose 中）：**

```
docker-compose 的 environment（最高）
    ↓ 覆盖
env_file 文件里的值
    ↓ 覆盖
Dockerfile 里 ENV 指令的值（最低）
```

**⑦ `volumes:` — "把宿主机目录挂载进容器"**

```yaml
volumes:
  - ./data/rag:/app/data/rag             # 知识库持久化
  #  ^^^^^^^^^^^^ ^^^^^^^^^^^^^
  #  宿主机路径    容器内路径
```

**Volume 和 COPY 的本质区别：**

| | COPY（Dockerfile 里） | Volume 挂载（docker-compose 里） |
|------|------|------|
| 发生时机 | **构建时**（docker build） | **运行时**（docker compose up） |
| 数据方向 | 宿主机 → 镜像（单向，冻住） | 宿主机 ↔ 容器（双向，实时同步） |
| 改宿主机文件 | 必须重新 build 才生效 | 容器立刻看到（同一个文件） |
| 容器删了 | 数据在镜像里还有（但镜像也删了就没了） | 数据在宿主机硬盘上，不受容器删除影响 |
| 典型用途 | 源码、静态配置 | 数据库文件、用户上传内容、日志、模型缓存 |

用生活场景来说：COPY 是"把食材做熟了冻进便当"——打开就能吃，但改不了配方。Volume 是"便当盒旁边放了个共享冰箱"——便当能吃，冰箱里的东西也能拿，便当丢了冰箱还在。

**为什么 RAG 知识库和 HuggingFace 模型必须用 volume？**

- `./data/rag`：用户上传的文档存在这里。容器删了 → 重建 → 文档还在。
- `~/.cache/huggingface`：sentence-transformers 的 AI 模型文件（约 80MB）。宿主机已经下载过了，挂载进去避免容器内重新下载（跨洋网络 + 80MB → 浪费几分钟）。

**⑧ `restart: unless-stopped` — "崩了自动重启"**

Docker 的四种重启策略：

| 策略 | 行为 | 适用场景 |
|------|------|---------|
| `no`（默认） | 绝不自动重启 | 一次性任务 |
| `always` | 任何原因挂了都重启 | 生产环境关键服务 |
| `on-failure` | 只有异常退出才重启（退出码非 0） | 不想在正常停止后重启 |
| `unless-stopped` | 除非你手动 `docker stop`，否则总重启 | **开发环境推荐** |

`unless-stopped` 的好处：你手动 `docker compose down` 停止 → 它不会"诈尸"自己重启。但如果容器内 Python 程序崩溃了 → 自动拉起来。

### 日常三条命令的背后

```bash
docker compose up -d              # 启动（-d = daemon，后台运行）
docker compose down               # 停止
docker compose up -d --build      # 改代码后重新构建+启动
```

| 命令 | 背后做了什么 |
|------|------------|
| `up -d` | 读取 compose.yml → 构建镜像（如需要）→ 创建网络 → 启动容器 → 挂载 volume → 后台运行，返回终端 |
| `down` | 停止容器 → 删除容器 → 删除 compose 创建的网络（**不会删 volume 数据**，加了 `-v` 才会删） |
| `up -d --build` | 强制重新 `docker build`（即使有缓存），然后 `up -d` |

这三条就是你 90% 的日常操作。记住 `down` 默认**不删 volume 数据**——你的 RAG 知识库和 HuggingFace 模型文件是安全的。

---

## 4. 核心技能三：网络连通性（Agent 怎么连 LLM）

### 先搞清楚三个"角色"

当你运行 `docker compose up` 后，你的电脑上其实是这样的：

```
┌─────────────────────────────────────────────────────┐
│              你的 Windows 电脑（宿主机）               │
│                                                     │
│   浏览器 Chrome/Edge  ← 你在这输入 localhost:9000     │
│   Ollama 服务  ← 监听 localhost:11434                │
│                                                     │
│   ┌─────────────────────────────────────────────┐   │
│   │       Docker 容器（一个隔离的小 Linux）        │   │
│   │   IP: 172.17.0.2（Docker 内部分配）           │   │
│   │   localhost → 指向容器自己，不是 Windows       │   │
│   │   uvicorn server:app 跑在这里                  │   │
│   └─────────────────────────────────────────────┘   │
│                                                     │
└─────────────────────────────────────────────────────┘
```

**三个角色**：
- **宿主机（Host）**：你的 Windows 电脑本身
- **容器（Container）**：Docker 创建的微型隔离 Linux 环境
- **容器里的程序**：你的 Agent/uvicorn，活在容器的"平行世界"里

### 问题本质

你在本机跑 Ollama（`localhost:11434`），Docker 容器里的 Agent 访问不到它。因为：

> **容器有自己的网络命名空间（network namespace）——包括独立的 IP 地址、网卡、路由表、以及 localhost。容器的 localhost 指向容器自己，不是你的 Windows。**

这是 Linux 内核的 namespace 隔离机制。每个容器被分配一套独立的网络"身份证"：

| 资源 | 宿主机拥有的 | 容器拥有的 |
|------|-----------|---------|
| IP 地址 | 192.168.1.x（你的局域网IP） | 172.17.0.2（Docker 虚拟网络分配） |
| 网卡 | 真实的 WiFi/以太网卡 | 虚拟网卡 eth0 |
| localhost | 指向宿主机自己 | **指向容器自己** |
| 路由表 | 宿主机自己的路由 | Docker 创建的独立路由 |

可以理解为：**容器活在自己的"平行世界"里**，它不知道宿主机长什么样，只能看到自己的那一亩三分地。

### `127.0.0.1` vs `0.0.0.0` 的本质区别

| 地址 | 含义 | Docker 场景下的表现 |
|------|------|-------------------|
| `127.0.0.1`（回环地址） | 永远指向"本机自己" | 容器里指容器自己，**拒绝所有外部请求** |
| `0.0.0.0`（通配地址） | 监听本机所有网络接口 | 容器里**不挑请求来源**，外部转发来的也接 |

当你在容器里写 `--host 127.0.0.1`：

```
宿主机浏览器
  → 请求 http://localhost:9000
  → Docker 端口映射转发到容器 172.17.0.2:9000
  → uvicorn 检查：请求来源是 172.17.0.1（Docker 网关），不是 127.0.0.1
  → 丢弃！❌
```

当你在容器里写 `--host 0.0.0.0`：

```
宿主机浏览器
  → 请求 http://localhost:9000
  → Docker 端口映射转发到容器 172.17.0.2:9000
  → uvicorn 检查：0.0.0.0 不挑来源，谁发来的都收
  → 接受！✅
```

**类比**：在酒店里，`127.0.0.1` 是"只接房间内线"，`0.0.0.0` 是"内线外线都接"。浏览器请求经过 Docker 前台转接——对容器来说这是外线，所以必须用 `0.0.0.0`。

### 三种解决方案（面试常考）

| 方案 | 写法 | 原理 | 适用场景 | 优缺点 |
|------|------|------|---------|--------|
| **host.docker.internal** | `OPENAI_BASE_URL=http://host.docker.internal:11434/v1` | Docker Desktop 在容器的 `/etc/hosts` 里自动加了 `192.168.65.254 host.docker.internal`，指向宿主机虚拟网卡 | Docker Desktop（Windows/Mac） | 最简单；但纯 Linux Docker（非 Desktop）不一定有这个 DNS |
| **host 网络模式** | `network_mode: host` | 容器直接共享宿主机的网络命名空间——localhost 就通了，因为不再隔离 | Linux 宿主机 | 最直接；但牺牲了网络隔离，安全性降低 |
| **docker-compose 里的 Ollama 服务** | 把 Ollama 写成 compose 的另一个 service，Agent 用服务名访问 | Docker 内置 DNS 把 service 名解析为容器 IP（如 `ollama` → `172.17.0.3`） | 生产环境 | 最规范，全部容器化；但 Ollama 镜像体积大（几个 G） |

**面试推荐答案**："本地开发用 `host.docker.internal`，生产环境把 LLM 服务和 Agent 服务写在同一个 docker-compose 里，用服务名互相发现——Docker 内置 DNS 会自动把服务名解析成容器 IP。"

---

## 5. 核心技能四：数据持久化（Agent 记忆不能丢）

### Agent 有两类数据不能丢

| 数据类型 | 存哪里 | Docker 方案 |
|---------|--------|-----------|
| RAG 知识库（用户上传的文档） | `./data/rag/` | `volumes: ./data/rag:/app/data/rag` |
| AI 模型文件（sentence-transformers、torch） | `~/.cache/huggingface/` | `volumes: ~/.cache/huggingface:/root/.cache/huggingface` |

### Volume 挂载的本质

```yaml
volumes:
  - ./data/rag:/app/data/rag
#    ^^^^^^^^^^^^ ^^^^^^^^^^^^^
#    宿主机路径     容器内路径
#    （真实硬盘）    （容器看到的"虚拟"路径）
```

容器里对 `/app/data/rag` 的所有写操作，实际都写到了宿主机 `./data/rag`。删了容器再 `docker compose up`——数据还在。

### 面试会问：Volume 和 COPY 有什么区别？

| | COPY | Volume 挂载 |
|------|------|-----------|
| 数据来源 | 构建时从宿主机**复制进镜像** | 运行时从宿主机**映射进容器** |
| 数据更新 | 改宿主机文件 → 必须重新 build | 改宿主机文件 → 容器立刻看到 |
| 典型用途 | 源码、静态配置 | 数据库文件、用户上传内容、日志 |

**关键认知**：COPY 的东西是"冻在镜像里的"——别人拉你的镜像就有。Volume 挂载的东西是"运行时注入的"——必须宿主机上有。

---

## 6. 核心技能五：环境变量管理（API Key 不入镜像）

### 三层防护

```
第 1 层：.env 文件
  → 纯文本，存 API Key
  → 不提交到 Git（.gitignore 里有 .env）

第 2 层：.dockerignore 里排除 .env
  → .env 不会被 COPY 进镜像
  → 公开分享镜像也不会泄露 Key

第 3 层：docker-compose 通过 env_file 注入
  → 只在容器启动时读取
  → 容器里能读到，镜像里没有
```

### 环境变量的优先级（在 Docker 中）

```
docker-compose environment 指定的值（最高优先级）
    ↓ 覆盖
.env 文件里的值
    ↓ 覆盖
Dockerfile 里 ENV 指令的值（最低优先级）
```

实践意义：`docker-compose.yml` 里写 `OPENAI_BASE_URL=http://host.docker.internal:11434/v1` 会覆盖 `.env` 里可能写的 `http://localhost:11434/v1`——这正是你需要的（容器里不能用 localhost）。

---

## 7. 核心技能六：构建优化（改了代码不重装依赖）

### 这条规则值 5 分钟 × 你 build 的次数

```dockerfile
# ✅ 正确的顺序
COPY requirements.txt .     # 第 1 步：依赖清单（很少变）
RUN pip install ...          # 第 2 步：装依赖（走缓存！）
COPY *.py .                  # 第 3 步：源码（经常变）

# ❌ 错误的顺序
COPY *.py .                  # 改了代码，这层变了
COPY requirements.txt .     # 这层也失效了
RUN pip install ...          # 这层也失效了 → 重新装 torch
```

### Docker 层缓存规则

1. 每条 `RUN`/`COPY`/`ADD` 指令生成一个**层（Layer）**——只读快照
2. 构建时，Docker 检查每层的输入是否变化（COPY 检查文件 checksum，RUN 检查指令文本 + 父层 hash）
3. **某层变了 → 它及之后所有层都重建**（像扑克牌塔：抽掉第 3 层，4 层及以上全倒）
4. 前面的层没变 → 直接用缓存

你的 Dockerfile 各层的"重量级"：

```
第 6 层：CMD               ← 几乎不变，秒级
第 5 层：COPY *.py         ← 经常变（改代码），但很轻（2 秒）
第 4 层：pip install        ← 很少变，但很重（5 分钟）
第 3 层：COPY requirements  ← 很少变
第 2 层：apt-get install    ← 几乎不变
第 1 层：FROM python:slim   ← 基本不变
──────────────────────────────────────
核心：把"重但不变"的放下面，"轻但常变"的放上面
      → 每次 build，重的走缓存，轻的才重建
```

**面向 Agent 开发的优化建议**：把 `pip install` 放在 `COPY *.py` 之前。把 `apt-get install` 放在 `pip install` 之前。变动频率越低的放越前面。

**同一个 `&&` 串一条 RUN 也是层缓存逻辑：**

```dockerfile
# ❌ 分开写三条 RUN → 生成 3 个独立层
RUN apt-get update          # 层 A：包含 50MB 缓存
RUN apt-get install libgomp1
RUN rm -rf /var/lib/apt/lists/*  # 层 C：删不掉层 A 的缓存！
# → 镜像里，层 A 的缓存文件永远存在

# ✅ 用 && 串成一条 RUN → 1 个层搞定
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# → update→install→clean 在一个层内闭环，最终状态干净
```

**关键认知**：跨层删不掉东西。在同一层里删的才是真删。

---

## 8. 面试速答：Agent 岗位必问的 Docker 问题

### Q1：你怎么部署你的 Agent 项目？

> 我用 Docker 部署。项目里写了 Dockerfile 和 docker-compose.yml，别人 clone 仓库后一条 `docker compose up -d` 就能跑起来。API Key 通过 `.env` 文件注入，不会打包进镜像。

### Q2：你的 Agent 执行代码时怎么保证安全？

> AgentFlow 有计算器沙箱：白名单过滤 → AST 编译检查 → `__builtins__` 置空。在 Docker 环境中，容器本身提供了额外一层隔离——就算沙箱被突破，攻击者也只拿到容器内的权限，不是宿主机。这是**纵深防御**的理念。

### Q3：容器里怎么访问本地的 LLM 服务（Ollama）？

> 这是一个网络命名空间（network namespace）隔离的问题——Docker 给每个容器分配了独立的 IP、网卡和 localhost，所以容器里的 `localhost` 指向容器自己，不是宿主机。
>
> 本地开发用 `host.docker.internal`——Docker Desktop 在容器的 `/etc/hosts` 里自动添加了一条记录，把这个域名解析到宿主机的虚拟网卡地址（`192.168.65.254`）。生产环境会把 Ollama 也写成 docker-compose 的一个 service，利用 Docker 内置 DNS 用服务名互相发现（如 `http://ollama:11434/v1`）。
>
> 另外，容器里的服务自身必须监听 `0.0.0.0` 而非 `127.0.0.1`——因为 `127.0.0.1` 只接受"本机内部"的连接，来自宿主机的转发请求会被当成外部请求而拒绝。

### Q4：怎么管理 API Key 不泄露？

> 三层防护：`.gitignore` 排除 `.env`、`.dockerignore` 排除 `.env`、`docker-compose` 通过 `env_file` 在运行时注入。Key 永远在宿主机硬盘上，不进 Git 也不进镜像。

### Q5：Docker 和虚拟机的区别？（高频）

> 容器是进程级隔离——共享宿主机内核，启动秒级；虚拟机是硬件级模拟——各自有 OS，启动分钟级。Docker 更轻量，适合微服务部署。对于 Agent 项目，容器的秒级启动意味着代码改了能立刻测试，不用等虚拟机重启。

---

## 附录：你自己的 Docker 文件速查

你项目里已经有这些文件，直接看就行了：

| 文件 | 路径 | 核心内容 |
|------|------|---------|
| Dockerfile | `myagent/Dockerfile` | 7 条指令，模板通用 |
| docker-compose.yml | `myagent/docker-compose.yml` | 带中文注释 |
| .dockerignore | `myagent/.dockerignore` | 排除规则 |
| requirements.txt | `myagent/requirements.txt` | 依赖清单 |

今天的内容，**只记这份文档**就够了。另外三份（零基础前置知识、踩坑总结、补齐计划）留着，大二学专业课的时候翻出来对照着看——那时候你会发现"原来当时我在项目中遇到的就是这个"。
