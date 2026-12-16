# ====== 基础镜像 ======
# python:3.11-slim = 精简版 Debian + Python 3.11（约 150MB）
# 选 slim 而非 alpine：faiss-cpu 和 torch 在 slim 上有预编译 wheel，不用装编译器
FROM python:3.11-slim

# ====== 系统依赖 ======
# faiss-cpu 的 C++ 底层需要 libgomp（OpenMP 运行时库）
# 不装的话 import faiss 时报 libgomp.so.1 not found
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ====== 工作目录 ======
WORKDIR /app

# ====== 安装 Python 依赖 ======
# 先单独复制依赖清单——利用 Docker 层缓存：
#   改了代码 → 前面依赖层不重建（依赖没变）
#   改了依赖 → 前面层才重建
# requirements.lock 是 uv 锁定的全量依赖（含传递依赖），保证构建可复现；
# 改依赖后重新生成（universal + 锚定最低支持 3.10：跨平台/跨 Python 版本 marker，一份通用）：
#   uv pip compile requirements.txt --universal --python-version 3.10 -o requirements.lock
COPY requirements.txt requirements.lock .

# 使用国内 pip 镜像（清华源，速度快 10 倍+）
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
RUN pip install --no-cache-dir -r requirements.lock

# ====== 复制源码 ======
# 依赖装完后再复制源码——修改代码不影响 pip 安装那层
COPY *.py .
COPY static ./static

# ====== 非 root 运行用户 ======
# 容器内进程被攻破时，非 root 账号不能改系统文件/依赖包，缩小爆炸半径
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser

# ====== RAG 数据 / 日志 / 缓存目录 ======
# 容器里创建数据目录，运行时可挂载宿主机目录覆盖；统一 chown 给非 root 用户
RUN mkdir -p /app/data/rag /app/logs /home/appuser/.cache && chown -R appuser:appuser /app /home/appuser/.cache

# ====== HuggingFace 镜像（国内加速） ======
# 设为环境变量，可在 docker-compose 中覆盖
ENV HF_ENDPOINT=https://hf-mirror.com
ENV HOME=/home/appuser

USER appuser

# ====== 暴露端口 ======
EXPOSE 9000

# ====== 健康检查 ======
# 用标准库 urllib（slim 镜像没有 curl）探测 /health；容器编排据此判断实例是否可用
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9000/health', timeout=3)" || exit 1

# ====== 启动命令 ======
# 用 python server.py 而非 uvicorn CLI：
#   uvicorn CLI 会重新配置 logging，覆盖 StreamHandler 的格式
#   python server.py 走 uvicorn.run() + access_log=False，保留自定义格式
CMD ["python", "server.py"]
