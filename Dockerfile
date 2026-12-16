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
# 先单独复制 requirements.txt——利用 Docker 层缓存：
#   改了代码 → 前面依赖层不重建（如果 requirements.txt 没变）
#   改了依赖 → 前面层才重建
COPY requirements.txt .

# 使用国内 pip 镜像（清华源，速度快 10 倍+）
RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
RUN pip install --no-cache-dir -r requirements.txt

# ====== 复制源码 ======
# 依赖装完后再复制源码——修改代码不影响 pip 安装那层
COPY *.py .
COPY static ./static

# ====== RAG 数据目录 ======
# 容器里创建数据目录，运行时可挂载宿主机目录覆盖
RUN mkdir -p /app/data/rag

# ====== HuggingFace 镜像（国内加速） ======
# 设为环境变量，可在 docker-compose 中覆盖
ENV HF_ENDPOINT=https://hf-mirror.com

# ====== 暴露端口 ======
EXPOSE 9000

# ====== 启动命令 ======
# 用 python server.py 而非 uvicorn CLI：
#   uvicorn CLI 会重新配置 logging，覆盖 StreamHandler 的格式
#   python server.py 走 uvicorn.run() + access_log=False，保留自定义格式
CMD ["python", "server.py"]
