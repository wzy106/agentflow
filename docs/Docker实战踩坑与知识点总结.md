# Docker 实战踩坑与知识点总结

> Day 23：将 AgentFlow 容器化全过程的实录。本文档不是教程——教程告诉你"怎么做"，本文档告诉你"为什么踩坑"以及"坑底是什么"。

---

## 目录

1. [前置：Docker 在 Windows 上的架构](#1-前置docker-在-windows-上的架构)
2. [坑 1：Docker Hub 拉不下镜像](#2-坑-1docker-hub-拉不下镜像)
3. [坑 2：容器内 localhost 访问不到宿主机服务](#3-坑-2容器内-localhost-访问不到宿主机服务)
4. [坑 3：HuggingFace 模型下载失败](#4-坑-3huggingface-模型下载失败)
5. [坑 4：pip 安装依赖极慢](#5-坑-4pip-安装依赖极慢)
6. [坑 5：Dockerfile 层缓存失效](#6-坑-5dockerfile-层缓存失效)
7. [知识地图：这些坑分别触及了计算机科学的哪些领域](#7-知识地图)

---

## 1. 前置：Docker 在 Windows 上的架构

### 为什么需要知道这个？

不了解架构，你连"Docker 装好了怎么还用不了"的原因都无法排查。理解架构是排查所有后续坑的前提。

### Windows 上的三层结构

```
┌─────────────────────────────────────────────┐
│            Windows 宿主系统                   │
│  ┌───────────────────────────────────────┐  │
│  │        Docker Desktop (GUI)           │  │
│  │  ┌─────────────────────────────────┐  │  │
│  │  │      Docker CLI (docker.exe)    │  │  │  ← 你敲命令的地方
│  │  └────────────┬────────────────────┘  │  │
│  │               │ Unix Socket / TCP      │  │
│  │  ┌────────────▼────────────────────┐  │  │
│  │  │    Docker Engine (dockerd)      │  │  │  ← 真正的"大脑"
│  │  │    ┌─────────────────────────┐  │  │  │
│  │  │    │  WSL 2 轻量虚拟机        │  │  │  │  ← 引擎跑在 Linux 虚拟机里！
│  │  │    │  ┌───────────────────┐  │  │  │  │
│  │  │    │  │  Linux 内核       │  │  │  │  │
│  │  │    │  │  ├─ Container 1   │  │  │  │  │
│  │  │    │  │  └─ Container 2   │  │  │  │  │
│  │  │    │  └───────────────────┘  │  │  │  │
│  │  │    └─────────────────────────┘  │  │  │
│  │  └────────────────────────────────┘  │  │
│  └───────────────────────────────────────┘  │
└─────────────────────────────────────────────┘
```

**关键事实**：

| 组件 | 运行在哪里 | 作用 |
|------|-----------|------|
| Docker CLI (`docker.exe`) | Windows 原生 | 接收你的命令（`docker build`、`docker run`） |
| Docker Engine (`dockerd`) | WSL 2 里的 Linux | 管理镜像、创建容器、分配网络 |
| 容器（Container） | WSL 2 里的 Linux | 你的应用实际运行的地方 |

**推论**（这是理解后续所有坑的关键）：
- 容器运行在一个**独立的 Linux 虚拟机**里，不是 Windows 里
- 容器有自己的**网络命名空间**（network namespace），有独立的 IP 地址
- 容器里的 `localhost` 指向**容器自己**，不是 Windows 宿主机
- Docker CLI 只是一个"遥控器"——它把命令发给 WSL 2 里的 Engine，自己不干活

### WSL 2 是什么？

WSL 2（Windows Subsystem for Linux 2）是微软在 Windows 里内置的轻量级 Linux 虚拟机。它和传统虚拟机（VMware/VirtualBox）的区别：

| | WSL 2 | 传统虚拟机 |
|------|------|------|
| 启动速度 | 秒级 | 分钟级 |
| 内存占用 | 动态分配（用多少占多少） | 预分配固定大小 |
| 文件系统互通 | Windows 和 Linux 互访 | 需要额外配置 |
| 内核 | 真实的 Linux 内核（微软编译的） | 你自己装的 |

Docker Desktop 选 WSL 2 作为后端的原因：容器本质上是 Linux 技术（namespace + cgroup），必须跑在 Linux 内核上。Windows 没有 Linux 内核，所以需要一个 Linux 虚拟机。

---

## 2. 坑 1：Docker Hub 拉不下镜像

### 现象

```bash
$ docker pull python:3.11-slim
Error: dial tcp 31.13.80.169:443: connectex: A connection attempt failed
```

### 排查过程

1. 确认 Docker Engine 在跑：`docker ps` 返回正常。Engine 没问题。
2. 确认网络通：`curl https://hf-mirror.com` 返回 200。宿主机网络没问题。
3. 确认 DNS 解析正常：`nslookup registry-1.docker.io` 返回了 IP。DNS 没问题。
4. 直接 ping IP：`ping 31.13.80.169` 超时。**问题找到了：TCP 连接被阻断。**

### 根本原因

中国防火长城（GFW）对 Docker Hub 的 CDN 节点（Fastly/AWS CloudFront）进行了 IP 层面的阻断。这不是 DNS 污染（域名还能解析），而是 **TCP 层阻断**——SYN 包发不出去，三次握手完成不了。

深入一层：GFW 的 TCP 阻断通常有两种方式：
- **TCP RST 注入**：伪造一个 RST 包发给你，连接立刻断开
- **SYN 包丢弃**：直接丢弃你发出的 SYN 包，客户端不断重试直到超时

Docker Hub 遇到的是第二种——SYN 包被静默丢弃，最终客户端报 `connection failed`。

### 解决方案

使用**国内镜像站**（registry mirror）。镜像站是一台在国内的服务器，它代理了对 Docker Hub 的访问：

```
你的 Docker → 国内镜像站（例如 docker.m.daocloud.io）→ Docker Hub
                  ↑ 国内服务器，连接通畅               ↑ 海外，但镜像站有专线
```

具体操作：

```bash
# 方法 1：直接拉取时指定镜像站
docker pull docker.m.daocloud.io/library/python:3.11-slim
docker tag docker.m.daocloud.io/library/python:3.11-slim python:3.11-slim

# 方法 2：配置 daemon.json（需要重启 Docker Desktop）
# 写入 ~/.docker/daemon.json：
{
  "registry-mirrors": [
    "https://docker.m.daocloud.io",
    "https://dockerhub.timeweb.cloud"
  ]
}
```

### 涉及的知识点

| 知识点 | 说明 |
|--------|------|
| **TCP 三次握手** | SYN → SYN-ACK → ACK；GFW 阻断发生在第一步 |
| **DNS 解析 vs TCP 阻断** | 域名能解析（DNS 正常），但 IP 连不上（TCP 被阻）——说明阻断在传输层而非应用层 |
| **CDN** | Docker Hub 用 Fastly CDN 分发镜像，GFW 封的是 CDN 节点 IP |
| **反向代理 / 镜像站** | 镜像站 = 国内服务器做反向代理，中转对 Docker Hub 的请求 |
| **Docker Registry 协议** | Docker 的镜像拉取走 HTTPS，路径格式为 `/v2/<image>/manifests/<tag>` |

### 延伸思考

为什么不是 DNS 污染而是 TCP 阻断？因为 Docker Hub 用的 CDN IP 是全球共享的——同一个 IP 可能同时服务 GitHub、Stack Overflow 等。DNS 污染会误伤这些正常服务。TCP 阻断可以精确针对特定端口（443）和特定 IP 范围。这是 GFW 多年"进化"的结果——从早期的 DNS 污染逐步升级到更细粒度的 TCP/IP 层阻断。

---

## 3. 坑 2：容器内 localhost 访问不到宿主机服务

### 现象

容器里的 Agent 调用 LLM 时报错：`Connection error`。但宿主机上 `curl http://localhost:11434/api/tags` 返回正常。

### 排查过程

1. 在宿主机确认 Ollama 在跑：`curl localhost:11434/api/tags` → 正常返回模型列表
2. 在容器内确认：`docker exec agentflow python -c "..."` → 连接失败
3. 查 `.env`：`OPENAI_BASE_URL=http://localhost:11434/v1`
4. 问题锁定：**容器内的 `localhost` 和宿主机的 `localhost` 不是同一个地方**

### 根本原因

这是 Linux **网络命名空间（network namespace）**隔离的直接后果。

每个 Docker 容器有自己的网络命名空间，包括：
- 独立的网络接口（`eth0`）
- 独立的 IP 地址（通常是 `172.17.x.x`）
- 独立的路由表
- 独立的 `localhost`（`127.0.0.1`）

当你在容器里访问 `localhost:11434` 时，你访问的是**容器自己**的 11434 端口——那个端口上什么都没跑，所以连接被拒绝。

```
┌──────────────────────────────────────────┐
│              宿主机 Windows              │
│  Ollama 监听 0.0.0.0:11434              │
│  localhost:11434 → 能连上 Ollama         │
│                                          │
│  ┌────────────────────────────────────┐  │
│  │         WSL 2 虚拟机               │  │
│  │  宿主机 localhost 在这里不可见      │  │
│  │  ┌──────────────────────────┐     │  │
│  │  │   Docker 容器             │     │  │
│  │  │  localhost:11434          │     │  │
│  │  │  → 指容器自己              │     │  │
│  │  │  → 容器里没 Ollama        │     │  │
│  │  │  → Connection refused!    │     │  │
│  │  └──────────────────────────┘     │  │
│  └────────────────────────────────────┘  │
└──────────────────────────────────────────┘
```

### 解决方案

Docker Desktop 提供了一个特殊 DNS 名 `host.docker.internal`，它解析为宿主机的 IP 地址。这是 Docker Desktop 在容器 DNS 里额外添加的一条记录。

```yaml
# docker-compose.yml
environment:
  - OPENAI_BASE_URL=http://host.docker.internal:11434/v1
```

这背后是 Docker Desktop 在容器的 `/etc/hosts` 里自动添加了一条记录：

```
192.168.65.254  host.docker.internal
```

其中 `192.168.65.254` 是宿主机的虚拟网络接口地址（由 Docker Desktop 维护）。

### 涉及的知识点

| 知识点 | 说明 |
|--------|------|
| **网络命名空间（network namespace）** | Linux 内核特性，每个容器有独立的网络栈（接口、IP、路由、iptables） |
| **localhost / 127.0.0.1** | 回环地址（loopback），永远指向"本机"——在容器里就是容器自己 |
| **Docker 网络模式** | bridge（默认，独立命名空间）、host（共享宿主机命名空间）、none |
| **host.docker.internal** | Docker Desktop 的特殊 DNS，解析为宿主机地址 |
| **DNS 解析** | 容器从 `/etc/resolv.conf` 找 DNS 服务器，从 `/etc/hosts` 找静态映射 |
| **NAT（网络地址转换）** | 宿主机端口映射（-p 9000:9000）本质是 iptables DNAT 规则 |

### 延伸思考

如果你用的是 Linux 上的原生 Docker（非 Docker Desktop），`host.docker.internal` 不一定可用。替代方案：
- 用 `--network host`（容器直接共享宿主机网络栈，localhost 就通了）
- 用 `--add-host host.docker.internal:host-gateway`（手动添加 hosts 记录）
- 从容器访问宿主机的 LAN IP（如 `192.168.1.100:11434`）

---

## 4. 坑 3：HuggingFace 模型下载失败

### 现象

```
OSError: Can't load the model for 'sentence-transformers/all-MiniLM-L6-v2'.
Make sure 'sentence-transformers/all-MiniLM-L6-v2' is the correct path
to a directory containing a file named pytorch_model.bin.
```

### 排查过程

1. 确认 `HF_ENDPOINT` 环境变量已设置：`docker exec agentflow bash -c 'echo $HF_ENDPOINT'` → `https://hf-mirror.com`
2. 确认镜像站可达：`docker exec agentflow python -c "import urllib.request; urllib.request.urlopen('https://hf-mirror.com')"` → 成功
3. 问题不在网络，在**模型文件本身**——容器里没有已下载的模型，也没有在构建时预装

### 根本原因

两层原因：

**表层**：`sentence-transformers` 在调用时（`SentenceTransformer(model_name)`）才会去下载模型。第一次下载约 80MB，需要时间。更糟的是，某些版本的 huggingface-hub 与 hf-mirror.com 的兼容性问题导致下载失败。

**深层**：Docker 镜像构建和容器运行是分离的。你在 `docker build` 时下载的模型，如果用了 `HF_ENDPOINT` 镜像但网络不稳定，可能下载不完整。Dockerfile 里没有显式预下载模型的步骤。

### 解决方案

挂载宿主机已下载好的 HuggingFace 缓存目录：

```yaml
# docker-compose.yml
volumes:
  - ~/.cache/huggingface:/root/.cache/huggingface
```

宿主机上缓存位置：`C:\Users\wzyls\.cache\huggingface\hub\models--sentence-transformers--all-MiniLM-L6-v2\`

容器内对应位置：`/root/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/`

`sentence-transformers` 在加载模型时优先检查本地缓存——发现已经有完整的模型文件（`model.safetensors`、`config.json`、`tokenizer.json` 等），就不再联网下载。

**更好的做法**（生产级）：在 Dockerfile 里显式预下载：

```dockerfile
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('all-MiniLM-L6-v2')"
```

这样模型会被打包进镜像——任何运行镜像的人都不用再下载。代价是镜像体积增加约 80MB。

### 涉及的知识点

| 知识点 | 说明 |
|--------|------|
| **sentence-transformers 的模型加载流程** | `SentenceTransformer(name)` → 检查本地缓存 → 有则加载，无则从 HuggingFace Hub 下载 |
| **HuggingFace Hub 缓存目录结构** | `~/.cache/huggingface/hub/models--<org>--<model>/snapshots/<hash>/` |
| **safetensors vs pytorch_model.bin** | safetensors 是安全格式（不含可执行代码），新版本默认使用 |
| **Volume 挂载 vs 镜像内打包** | 挂载 = 宿主机提供文件；打包 = 镜像自包含。前者省空间、后者更便携 |
| **ENV 与 ARG 的区别** | ENV 在构建和运行时都生效；ARG 只在构建时生效。HF_ENDPOINT 应该是 ENV |

---

## 5. 坑 4：pip 安装依赖极慢

### 现象

`docker build` 时，`pip install -r requirements.txt` 阶段花了 5+ 分钟还没装完 `torch`（约 2GB）。

### 根本原因

默认 pip 从 PyPI 官方源（`https://pypi.org`）下载，服务器在海外。每个包都要穿越国际网络，torch 这种大包尤其慢。更重要的是，Docker 构建每次都是干净环境，没有包缓存——这意味着每次 `docker build` 都要重新下载全部依赖。

### 解决方案

在 Dockerfile 里使用国内镜像：

```dockerfile
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
RUN pip install --no-cache-dir -r requirements.txt
```

`--no-cache-dir` 不做额外缓存——镜像层本身已经保留了已安装的包，再 cache 只会白占空间。

国内常用 pip 镜像源：

| 源名 | URL |
|------|-----|
| 清华大学 | `https://pypi.tuna.tsinghua.edu.cn/simple` |
| 阿里云 | `https://mirrors.aliyun.com/pypi/simple/` |
| 中科大 | `https://pypi.mirrors.ustc.edu.cn/simple/` |
| 豆瓣 | `https://pypi.douban.com/simple/` |

### 涉及的知识点

| 知识点 | 说明 |
|--------|------|
| **PyPI 仓库协议** | pip 访问 `/simple/<package>/` 路径获取包的可用版本和下载链接 |
| **Docker 层缓存** | 每条 RUN 指令生成一层；COPY requirements.txt 和 COPY *.py 分开 → 改了代码不重装依赖 |
| **--no-cache-dir** | pip 默认缓存下载的 wheel 到 `~/.cache/pip/`；Docker 镜像中不需要，用此标志跳过 |
| **wheel vs sdist** | wheel(.whl) 是预编译包（直接安装），sdist(.tar.gz) 是源码包（需要编译）。torch 的 wheel 约 700MB |

---

## 6. 坑 5：Dockerfile 层缓存失效

### 原理（不是坑，是设计）

我们的 Dockerfile 有意利用了层缓存：

```dockerfile
# 第 1 步：先复制依赖清单（变化频率低）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 第 2 步：再复制源码（变化频率高）
COPY *.py .
```

当你改了 `agent.py` 的代码后重新 `docker build`：
- 第 1 步的缓存命中（`requirements.txt` 没变）→ 跳过 pip install（省 5 分钟）
- 第 2 步的缓存失效（`*.py` 变了）→ 只重新复制源码（2 秒）

如果你把顺序写反了（先 COPY *.py 再 COPY requirements.txt），改一行代码就要重新跑整个 pip install。

### 层缓存规则（补充知识点）

Docker 的层缓存机制：
- **缓存 key** = 指令文本 + 父层的 hash
- **COPY/ADD** 额外看文件内容的 checksum
- 一旦某一层缓存未命中，后续所有层都失效（即使它们的指令没变）

类比：你改了一张扑克牌塔的第 3 层，第 4 层及以上必须重建，即使它们和之前一模一样。

---

## 7. 知识地图

这些坑分别触及了计算机科学的哪些领域：

```
Docker 实战踩坑
    │
    ├── 坑 1：Docker Hub 连不上
    │   ├── 计算机网络：TCP/IP 协议栈、三次握手
    │   ├── 网络安全：GFW 阻断机制（DNS 污染 vs TCP RST vs SYN Drop）
    │   ├── 分布式系统：CDN 原理、镜像/缓存策略
    │   └── 网络协议：HTTPS、TLS 握手
    │
    ├── 坑 2：容器 localhost 不通宿主机
    │   ├── 操作系统：namespace（网络命名空间）、cgroup
    │   ├── 计算机网络：NAT、iptables、回环地址、DNS
    │   ├── 虚拟化：WSL 2 架构、Hyper-V
    │   └── Linux：/etc/hosts、/etc/resolv.conf
    │
    ├── 坑 3：HuggingFace 模型下载
    │   ├── 机器学习工程：模型分发、缓存策略
    │   ├── 文件系统：Volume 挂载、bind mount
    │   └── 包管理：类似 PyPI 的模型注册中心
    │
    ├── 坑 4：pip 安装慢
    │   ├── 包管理：PyPI 协议、wheel 格式
    │   ├── 编译原理：sdist → wheel 的编译过程
    │   └── 构建系统：缓存策略、增量构建
    │
    └── 坑 5：层缓存设计
        ├── 构建系统：增量构建、缓存失效策略
        ├── 文件系统：checksum、copy-on-write
        └── 软件工程：依赖管理、关注点分离
```

---

## 附录：常用 Docker 命令速查

```bash
# 构建
docker compose build          # 构建镜像
docker compose up -d          # 后台启动
docker compose up -d --build  # 重新构建并启动
docker compose down           # 停止并清理

# 调试
docker logs agentflow         # 查看日志
docker logs -f agentflow      # 实时跟踪日志
docker exec -it agentflow bash # 进容器交互式 shell
docker inspect agentflow      # 查看容器详细信息（IP、网络、挂载等）

# 清理
docker system prune -a        # 清理所有未使用的镜像/容器/网络/缓存
docker compose down -v        # 停止并删除数据卷（小心！会丢 RAG 数据）
```
