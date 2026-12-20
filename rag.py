"""
Day 18：FAISS 向量 RAG —— 语义匹配 + 持久化
==============================================
Day 15 的简化版用关键词/字符重叠匹配——"退货"搜不到"退款"。
Day 18 升级为向量语义匹配——意思相近就能搜到，重启数据不丢。
"""

import os

# 国内镜像必须在 import sentence_transformers 之前设置！
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import json
import pickle  # 仅用于兼容迁移旧版 meta.pkl，新数据一律写 JSON
import re
import threading
import uuid
from collections import defaultdict

import faiss
import numpy as np

import metrics
from bm25 import BM25Index

# 注意：sentence_transformers 不在顶部 import——它连带加载 torch，import 就要
# 十几秒。延迟到 _load_embedding_model() 里再 import，让"import rag / 启动
# server / pytest collection"不背这个包袱。（faiss/numpy 本身轻量，放顶部）
from config import config
from logger import get_logger
from redis_cache import get as cache_get
from redis_cache import set as cache_set

logger = get_logger(__name__)
# __name__ = "rag" → logger 名字 "agent.rag"


def _load_embedding_model(model_name: str):
    """加载 embedding 模型。

    正常环境直接按 ID 下载/加载；国内网络 huggingface_hub 连不上 hub 时，
    若模型已在本地缓存，退回离线模式加载（避免每次启动联网校验失败）。
    """
    from sentence_transformers import SentenceTransformer  # 延迟导入，避免拖累 import

    try:
        return SentenceTransformer(model_name)
    except Exception as e:
        logger.warning("模型 %s 联网加载失败（%s），尝试本地离线缓存...", model_name, e)
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            return SentenceTransformer(model_name)
        finally:
            os.environ.pop("HF_HUB_OFFLINE", None)


# ============================================================================
# 答案可达性校验（answerability gate）
# ============================================================================
# 问题：向量检索是"总会返回最近邻"——查询 "iPhone 16" 时库里的 iPhone 14/15 块
# 距离也很近（0.3~0.5），BM25 也会因共享 iphone/二手/价格 等词命中；结果就是
# "库里没有的型号"被硬凑召回，下游 LLM 可能拿 iPhone 14 的价格去答 iPhone 16。
#
# 做法：从查询里抽取"强标识符"（英文/数字 token，如 16、5090、M3、128GB、Pro Max），
# 要求候选块必须包含这些标识符：
#   - 数字串按完整数字段比对（14 ≠ 1400）；同时先剔除价格/百分比/成色等噪声数字
#     （"价格3800元" "92%" "9成新"），避免把用户报价当成型号去过滤；
#   - 英文段（长度 ≥ 2）做子串匹配（128GB 的 G 能匹配 128G；Mini3 匹配 Mini 3）；
#   - 纯英文 token 长度 ≥ 4（slim/mini/AgentFlow）也参与校验；短词（Pro/Max/RAG）
#     不强制，避免中文问答里"问到概念但文档块没重复品牌词"被误杀。
# 纯中文查询没有强标识符 → 不做校验（交给向量距离阈值/BM25 正常处理）。
_ALNUM_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_ALNUM_RUN_RE = re.compile(r"[A-Za-z]+|[0-9]+")
_DIGIT_RUN_RE = re.compile(r"[0-9]+")
# 查询里的"噪声数字"：价格、百分比、成色/计量描述——不是型号标识符
_NOISE_NUMBER_PATTERNS = (
    r"(?:价格|报价|售价|要价)\s*[:：]?\s*\d+(?:\.\d+)?",
    r"[¥￥]\s*\d+(?:\.\d+)?",
    # 只把明确的计量/成色单位当噪声："9成新" 要被剥离，但 "iPhone 16 成色好" /
    # "iPhone 16 全新" 里的 16 是型号标识符——不能因为后面跟着"成/新"就被吃掉。
    r"\d+(?:\.\d+)?\s*(?:元|块|rmb|RMB|%|％|℃|度|公里|km|kg|克|斤|次|天|小时|分钟|岁|年|个月|成\s*新)",
)


def _identifier_requirements(query: str) -> list[tuple[list[str], list[str]]]:
    """从查询抽强标识符要求：[(必须出现的数字段, 必须出现的英文段), ...]。

    带数字的 token（16 / 128GB / M3 / PS5）：数字段全部必填，英文段（长度≥2）必填；
    够长的纯英文 token（长度≥4，如 slim / mini / AgentFlow）：整体必填；
    其余（纯中文、短英文 Pro/Max/RAG）不强制，避免误杀。
    """
    cleaned = query or ""
    for pattern in _NOISE_NUMBER_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned)
    requirements: list[tuple[list[str], list[str]]] = []
    for token in _ALNUM_TOKEN_RE.findall(cleaned.lower()):
        runs = _ALNUM_RUN_RE.findall(token)
        digits = [run for run in runs if run.isdigit()]
        letters = [run for run in runs if not run.isdigit()]
        if digits:
            requirements.append((digits, [run for run in letters if len(run) >= 2]))
        elif any(len(run) >= 4 for run in letters):
            requirements.append(([], [token]))
    return requirements


def _chunk_supports_requirements(
    requirements: list[tuple[list[str], list[str]]], chunk: str
) -> bool:
    if not requirements:
        return True
    candidate = (chunk or "").lower()
    candidate_digits = set(_DIGIT_RUN_RE.findall(candidate))
    for digits, letters in requirements:
        # 数字段必须全部命中（iPhone 16 ≠ iPhone 14；RTX 5090 ≠ RTX 4060）
        if any(digit not in candidate_digits for digit in digits):
            return False
        # 英文段做子串匹配：128GB 的 G 匹配 128G；Mini3 匹配 Mini 3；slim 必须出现
        if any(letter not in candidate for letter in letters):
            return False
    return True


def chunk_supports_identifiers(query: str, chunk: str) -> bool:
    """候选块是否包含查询里的强标识符？用于过滤难负例误召回。"""
    return _chunk_supports_requirements(_identifier_requirements(query), chunk)


class BaseRetriever:
    """检索策略接口（Strategy Pattern）：只负责打分排序，不碰持久化/缓存/锁。

    retrieve() 返回 [(chunk_idx, 相关度标签), ...]，由 VectorRAG 统一格式化输出。
    默认实现 VectorRetriever 保持旧行为；HybridRetriever 可插拔替换——
    加/换检索算法不改 ingest、缓存、接口层。
    """

    name = "base"

    def retrieve(
        self, owner: "VectorRAG", query: str, top_k: int, distance_threshold: float
    ) -> list[tuple[int, str]]:
        raise NotImplementedError


class VectorRetriever(BaseRetriever):
    """FAISS 向量语义检索（默认策略）——L2 距离越小越相关，超过阈值丢弃。"""

    name = "vector"

    def retrieve(self, owner, query, top_k, distance_threshold):
        if owner.index is None or owner.index.ntotal == 0:
            return []
        query_vec = owner.model.encode([query]).astype(np.float32)
        k = min(top_k, owner.index.ntotal)
        distances, indices = owner.index.search(query_vec, k)
        results: list[tuple[int, str]] = []
        for i, idx in enumerate(indices[0]):
            if 0 <= idx < len(owner.chunks):
                dist = round(float(distances[0][i]), 4)
                if dist > distance_threshold:
                    continue  # 距离太远——不相关内容，跳过
                results.append((int(idx), f"相关度：{dist}"))
        return results


class BM25Retriever(BaseRetriever):
    """纯关键词检索（BM25）——对型号/价格/专有名词等精确匹配更稳。"""

    name = "bm25"

    def __init__(self):
        self._index: BM25Index | None = None
        self._built_version: int | None = None

    def _ensure_index(self, owner) -> BM25Index:
        # 语料版本变化（ingest/clear）才重建索引；调用方已持 owner._lock
        if self._index is None or self._built_version != owner._corpus_version:
            self._index = BM25Index(owner.chunks)
            self._built_version = owner._corpus_version
        return self._index

    def retrieve(self, owner, query, top_k, distance_threshold):
        index = self._ensure_index(owner)
        hits = index.search(query, top_k)
        return [(int(idx), f"BM25相关度：{score:.3f}") for idx, score in hits]


class HybridRetriever(BaseRetriever):
    """混合检索：向量 top 候选 + BM25 top 候选，用 RRF 融合排序。

    RRF（Reciprocal Rank Fusion）只依赖名次、不依赖两路分数量纲：
      score(d) = Σ 1 / (k + rank_i(d))，k=60（业界常用平滑常数）
    两路都命中的块会获得叠加分数排到最前；某一路分数异常也不会压垮另一路。
    """

    name = "hybrid"
    RRF_K = 60

    def __init__(self):
        self._vector = VectorRetriever()
        self._bm25 = BM25Retriever()

    def retrieve(self, owner, query, top_k, distance_threshold):
        # 每路多取一些候选（至少 10 个），融合后再截断到 top_k，避免过早丢失好结果
        candidate_k = max(top_k * 3, 10)
        vector_hits = self._vector.retrieve(owner, query, candidate_k, distance_threshold)
        bm25_hits = self._bm25.retrieve(owner, query, candidate_k, distance_threshold)

        fused: dict[int, float] = defaultdict(float)
        for rank, (idx, _) in enumerate(vector_hits, 1):
            fused[idx] += 1.0 / (self.RRF_K + rank)
        for rank, (idx, _) in enumerate(bm25_hits, 1):
            fused[idx] += 1.0 / (self.RRF_K + rank)

        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [(idx, f"混合相关度：{score:.4f}") for idx, score in ranked]


_RETRIEVER_REGISTRY: dict[str, type[BaseRetriever]] = {
    "vector": VectorRetriever,
    "faiss": VectorRetriever,
    "bm25": BM25Retriever,
    "hybrid": HybridRetriever,
}


def make_retriever(name: str) -> BaseRetriever:
    """按名字构造检索策略；未知名字告警并回退默认 FAISS 向量检索。"""
    key = (name or "vector").strip().lower()
    retriever_cls = _RETRIEVER_REGISTRY.get(key)
    if retriever_cls is None:
        logger.warning("未知 RAG 检索策略 %r，回退默认 vector", name)
        retriever_cls = VectorRetriever
    return retriever_cls()


class VectorRAG:
    """向量语义检索——把文字变成数字，找最近的"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        data_dir: str = "./data/rag",
        retriever: str | None = None,
    ):
        # 惰性加载：这里只存配置，模型等首次 ingest/retrieve/clear 时再加载。
        # 否则 import rag 就触发下载/加载 512 维模型（几十秒），拖慢一切 import
        # （如 pytest 的 collection 阶段）。加载见 _ensure_loaded()。
        self.model_name = model_name
        self.model = None
        self.dim = 0
        self.index = None  # IndexFlatL2 = 暴力 L2 距离搜索（精确但较慢）

        # 文档元数据
        self.chunks = []  # 文档块原文
        self.sources = []  # 每块来源
        # 语料版本号：每次 ingest/clear 自增，BM25Retriever 据此判断是否重建倒排索引
        self._corpus_version = 0
        self.retriever: BaseRetriever = make_retriever(
            retriever if retriever is not None else getattr(config, "rag_retriever", "vector")
        )

        # 持久化路径
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        # 并发锁：server 用 asyncio.to_thread 并发调 ingest/retrieve/clear，
        # FAISS 索引和 chunks 列表不是线程安全的——加可重入锁串行化访问
        self._lock = threading.RLock()

    def set_retriever(self, name: str) -> None:
        """运行时切换检索策略（评测对比 / 配置热切换用）。"""
        with self._lock:
            self.retriever = make_retriever(name)
            logger.info("RAG 检索策略切换为：%s", self.retriever.name)

    def _ensure_loaded(self) -> None:
        """首次需要时才加载 embedding 模型 + FAISS 索引 + 硬盘数据"""
        with self._lock:
            if self.model is not None:
                return
            logger.info("正在加载 embedding 模型：%s ...", self.model_name)
            self.model = _load_embedding_model(self.model_name)
            self.dim = self.model.get_embedding_dimension()  # 512（bge-small-zh）
            self.index = faiss.IndexFlatL2(self.dim)
            # 尝试从硬盘加载已有数据
            self._load()

    # 分块参数：长段落按滑动窗口切分（带重叠），避免直接截断丢掉后半段内容
    _CHUNK_SIZE = 1000
    _CHUNK_OVERLAP = 100
    _MIN_CHUNK_LEN = 30
    # 标题路径前缀上限：畸形超长标题会把前缀撑到接近 _CHUNK_SIZE，
    # 正文可用空间被压到 100 字符 + 重叠 100 → 步长退化成 1，块数按字符数爆炸。
    _MAX_PREFIX_CHARS = 300

    @classmethod
    def _split_chunks(cls, text: str) -> list[str]:
        """Markdown 感知切块（兼容普通纯文本）。

        比原来"按空行直接 split"多做了三件事：
          1. 标题（#/##/###...）作为上下文前缀带入本节每个块——
             表格/代码块离开了标题，向量模型就不知道它在讲"技术栈"还是"安全沙箱"；
          2. fenced code block（```...```）整体保留，不因代码内部有空行被切碎；
          3. 普通段落仍按空行切分，超长正文用重叠滑动窗口切（每块 ≤ _CHUNK_SIZE）。
        过短正文（< _MIN_CHUNK_LEN）跳过——标题前缀不计入最短长度。
        """
        chunks: list[str] = []
        heading_re = re.compile(r"^(#{1,6})\s+")
        headings: dict[int, str] = {}

        def current_prefix() -> str:
            # 把当前标题路径（# → ## → ###）作为上下文前缀：
            # 小节内容离开标题后（如表格只写"策略/结果"）向量模型不知道主题；
            # 一级标题同时承担文档名作用，保证"AgentFlow 是什么"这类查询能命中。
            stack = [headings[level] for level in sorted(headings)]
            if not stack:
                return ""
            prefix = "\n".join(stack) + "\n"
            return prefix[-cls._MAX_PREFIX_CHARS :]

        def emit(body: str, prefix: str) -> None:
            body = body.strip()
            if len(body) < cls._MIN_CHUNK_LEN:
                return
            room = max(cls._CHUNK_SIZE - len(prefix), 100)
            if len(body) <= room:
                chunks.append(prefix + body)
                return
            # 步长至少留出半个窗口，保证 blocks 数随正文长度线性增长而不是按字符数爆炸
            step = max(room - cls._CHUNK_OVERLAP, room // 2, 1)
            for start in range(0, len(body), step):
                piece = body[start : start + room]
                if len(piece) >= cls._MIN_CHUNK_LEN:
                    chunks.append(prefix + piece)
                if start + room >= len(body):
                    break

        buffer: list[str] = []
        fence_buffer: list[str] = []
        in_fence = False

        def flush_buffer() -> None:
            nonlocal buffer
            body = "\n".join(buffer).strip()
            buffer = []
            if body:
                emit(body, current_prefix())

        for line in (text or "").splitlines():
            stripped = line.strip()
            if in_fence:
                fence_buffer.append(line)
                if stripped.startswith("```"):
                    in_fence = False
                    emit("\n".join(fence_buffer), current_prefix())
                    fence_buffer = []
                continue
            if stripped.startswith("```"):
                flush_buffer()
                in_fence = True
                fence_buffer = [line]
                continue
            heading_match = heading_re.match(line)
            if heading_match:
                flush_buffer()
                level = len(heading_match.group(1))
                headings[level] = stripped
                # 更深的子标题不再属于新章节
                for deeper in [lvl for lvl in headings if lvl > level]:
                    del headings[deeper]
                continue
            if not stripped:
                flush_buffer()
                continue
            buffer.append(line)

        flush_buffer()
        if fence_buffer:  # 未闭合的代码块也别丢
            emit("\n".join(fence_buffer), current_prefix())
        return chunks

    def ingest(self, text: str, source: str = "上传文件", max_chunks: int | None = None) -> int:
        """切块 → 向量化 → 存进 FAISS → 保存到硬盘。

        max_chunks：知识库总块数上限（<=0 或 None 时读取 config.rag_max_chunks）。
        在持锁状态下先算新块数再入库，避免并发/单次大文档把总量冲过上限。
        超过上限抛 ValueError（调用方转成友好错误），且不修改任何内存/磁盘状态。
        """
        with self._lock:
            self._ensure_loaded()
            new_chunks = self._split_chunks(text)

            if not new_chunks:
                return 0

            limit = getattr(config, "rag_max_chunks", 0) if max_chunks is None else max_chunks
            if limit and limit > 0 and len(self.chunks) + len(new_chunks) > limit:
                raise ValueError(
                    f"知识库已达容量上限（{limit} 块），本次需要新增 {len(new_chunks)} 块，"
                    f"当前已有 {len(self.chunks)} 块"
                )

            # 把文字变成向量
            vectors = self.model.encode(new_chunks)
            # vectors.shape = (块数, 512)

            # 加进 FAISS 索引
            self.index.add(vectors.astype(np.float32))

            # 记录原文和来源
            for chunk in new_chunks:
                self.chunks.append(chunk)
                self.sources.append(source)
            self._corpus_version += 1

            # 保存到硬盘（重启不丢）
            self._save()
            # 知识库变了 → 让旧的 Redis 检索缓存全部失效（版本号自增，key 自动换前缀）
            self._bump_cache_version()

            logger.info(
                "RAG 入库：%d 个新文档块（来源：%s），当前共 %d 块",
                len(new_chunks),
                source,
                len(self.chunks),
            )
            return len(new_chunks)

    # 缓存版本 key：写入时存随机 token，检索 key 里带上版本——
    # 入库/清空后换 token，旧缓存立刻失效（不必扫描删除所有 rag:* 键）
    _CACHE_VERSION_KEY = "rag:index_version"

    def _cache_key(self, query: str, top_k: int, distance_threshold: float) -> str:
        version = cache_get(self._CACHE_VERSION_KEY) or "v0"
        mode = self.retriever.name
        gate = "g1" if getattr(config, "rag_answerability_check", True) else "g0"
        return f"rag:{version}:{mode}:{gate}:{query}:{top_k}:{distance_threshold}"

    def _bump_cache_version(self) -> None:
        # ttl=None → 永不过期：版本号本身过期会导致旧 key 复活
        cache_set(self._CACHE_VERSION_KEY, uuid.uuid4().hex[:12], ttl=None)

    def retrieve(self, query: str, top_k: int = 3, distance_threshold: float = 1.1) -> list[str]:
        """问题 → 检索策略（vector / bm25 / hybrid）→ 返回格式化的 top_k 原文块。

        distance_threshold: 向量检索的 L2 距离上限，超过此值的结果会被丢弃（hybrid/bm25 仅用于向量那一路）。
        1.1 是按 bge-small-zh 调过的经验值——同主题中文距离约 0.6~1.0，
        不相关主题通常 > 1.2。
        """
        with self._lock:
            self._ensure_loaded()

            # ---- Redis 缓存（Day 56）：同样的 query 在 TTL 内直接命中，跳过编码+检索 ----
            cache_key = self._cache_key(query, top_k, distance_threshold)
            cached = cache_get(cache_key)
            if cached is not None:
                metrics.inc("agentflow_rag_queries_total", {"result": "cache_hit"})
                logger.debug("RAG 缓存命中：%r", query)
                return cached
            metrics.inc("agentflow_rag_queries_total", {"result": "cache_miss"})

            if not self.chunks:
                return []

            # 多取一些候选（至少 10 个）：答案可达性过滤可能砍掉部分块，留足余量再截到 top_k
            fetch_k = max(top_k * 3, 10)
            raw_hits = self.retriever.retrieve(self, query, fetch_k, distance_threshold)
            requirements = (
                _identifier_requirements(query)
                if getattr(config, "rag_answerability_check", True)
                else []
            )
            hits = []
            for idx, rel_label in raw_hits:
                if not (0 <= idx < len(self.chunks)):
                    continue
                if not _chunk_supports_requirements(requirements, self.chunks[idx]):
                    continue
                hits.append((idx, rel_label))
                if len(hits) >= top_k:
                    break
            results = [
                f"[来源：{self.sources[idx]}] ({rel_label})\n{self.chunks[idx]}"
                for idx, rel_label in hits
            ]

            # 只缓存非空结果——空结果不缓存，避免知识库更新后旧"查无此物"在 TTL 内残留
            if results:
                cache_set(cache_key, results)

            # DEBUG：检索细节，平时不看，调阈值/查"为什么没搜到"时开 DEBUG 看
            logger.debug(
                "RAG 检索[%s]：query=%r，命中 %d 条（top_k=%d）",
                self.retriever.name,
                query,
                len(results),
                top_k,
            )
            return results

    def _save(self) -> None:
        """保存到硬盘——FAISS 索引 + 文档元数据（临时文件 + 原子替换）。

        元数据用 JSON 而不是 pickle：pickle.load 反序列化不可信文件可执行任意代码
        （RCE 面），而 chunks/sources 只是纯字符串列表，JSON 完全够用且安全。

        原子写：先写 .tmp 再 os.replace。直接覆盖时若进程在写中途崩溃，
        会留下半截 index/meta——两者还可能版本错位（索引多一块、元数据少一块）。
        """
        idx_path = os.path.join(self.data_dir, "faiss.index")
        meta_path = os.path.join(self.data_dir, "meta.json")
        tmp_idx = idx_path + ".tmp"
        tmp_meta = meta_path + ".tmp"

        faiss.write_index(self.index, tmp_idx)
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump({"chunks": self.chunks, "sources": self.sources}, f, ensure_ascii=False)
        os.replace(tmp_idx, idx_path)
        os.replace(tmp_meta, meta_path)
        logger.debug("RAG 索引已保存到 %s", self.data_dir)

    def _load(self) -> None:
        """从硬盘加载——如果有的话"""
        idx_path = os.path.join(self.data_dir, "faiss.index")
        meta_path = os.path.join(self.data_dir, "meta.json")

        if not os.path.exists(idx_path):
            return

        self.index = faiss.read_index(idx_path)
        if self.index.d != self.dim:
            # 模型维度变了（如 384 维 all-MiniLM → 512 维 bge）——旧索引不兼容
            logger.warning(
                "旧索引维度 %d 与当前模型维度 %d 不符，重建索引",
                self.index.d,
                self.dim,
            )
            self.index = faiss.IndexFlatL2(self.dim)
            self.chunks = []
            self.sources = []
            return

        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            self.chunks = meta["chunks"]
            self.sources = meta["sources"]
        else:
            # 兼容旧版 meta.pkl：仅做一次性迁移到 JSON，之后不再读写 pickle
            legacy = os.path.join(self.data_dir, "meta.pkl")
            if os.path.exists(legacy):
                logger.warning("检测到旧版 meta.pkl，正在迁移为 meta.json ...")
                with open(legacy, "rb") as f:
                    meta = pickle.load(f)
                self.chunks = meta["chunks"]
                self.sources = meta["sources"]
                self._save()
                os.remove(legacy)
            else:
                logger.warning("存在 faiss.index 但缺少 meta 文件，忽略元数据")
                self.chunks = []
                self.sources = []
                return
        logger.info("从硬盘加载了 %d 个文档块", len(self.chunks))

    def clear(self) -> None:
        """清空全部——内存 + 硬盘"""
        with self._lock:
            self._ensure_loaded()
            self.chunks = []
            self.sources = []
            self.index = faiss.IndexFlatL2(self.dim)
            self._corpus_version += 1

            idx_path = os.path.join(self.data_dir, "faiss.index")
            for meta_path in (
                os.path.join(self.data_dir, "meta.json"),
                os.path.join(self.data_dir, "meta.pkl"),
            ):
                if os.path.exists(meta_path):
                    os.remove(meta_path)
            if os.path.exists(idx_path):
                os.remove(idx_path)
            # 清空同样让检索缓存失效
            self._bump_cache_version()


# 全局实例
rag = VectorRAG(model_name=config.embedding_model, data_dir=config.rag_data_dir)
# import 时只创建轻量实例（不加载模型）。tools.py 里 from rag import rag 共用同一个实例。
# 首次 ingest/retrieve/clear 时才真正加载 embedding 模型——见 _ensure_loaded()。


# ====== Q&A 问答笔记（Day 17-18） ======
#
# Q1: SentenceTransformer 是什么？下载了什么？
# A1: 把文字变成向量的工具。第一次运行时从镜像下载 all-MiniLM-L6-v2 模型（约 80MB），
#     存到 C:\Users\wzyls\.cache\huggingface\ 里。下载一次以后从本地加载，不联网。
#
# Q2: all-MiniLM-L6-v2 是什么？
# A2: 微软训练好的文字转向量模型。all=通用，MiniLM=轻量架构，L6=6层，v2=第二版。
#     输出 384 维向量。主要支持英文，中文效果一般。中文专用模型用 text2vec-base-chinese。
#
# Q3: FAISS 是什么？
# A3: Meta 开源的向量搜索引擎——给一个向量，在几百万个向量里快速找最近的几个。
#     用 C++ 写的，比 Python for 循环快几百倍。IndexFlatL2 = 暴力 L2 距离搜索。
#
# Q4: 为什么国内要设 HF_ENDPOINT 镜像？
# A4: HuggingFace（模型托管网站）在国内连不上。hf-mirror.com 是国内镜像站——
#     内容一样，服务器在国内。必须在 import sentence_transformers 之前设置，否则太晚。
#
# Q5: get_embedding_dimension() 是干什么的？
# A5: 问模型"你输出的向量是几维的"。all-MiniLM-L6-v2 返回 384。
#     换模型时不用手改维度——这个方法自动返回正确值。
#     注意：旧版叫 get_sentence_embedding_dimension()，新版改名了。
#
# Q6: ./data/rag 是哪里？os.makedirs 是干什么的？
# A6: ./ = 你运行 python 命令时所在的文件夹。在 myagent 下跑就是 myagent/data/rag/。
#     os.makedirs(路径, exist_ok=True) = 创建文件夹。exist_ok=True = 已存在不报错。
#     创建一次就行，以后每次启动自动跳过。
#
# Q7: 哪些是自己起的名字，哪些是系统定的？
# A7: 自己起的：model_name, data_dir, self.model, self.dim, self.index,
#              self.chunks, self.sources, self.data_dir, VectorRAG
#     系统定的：__init__, self, SentenceTransformer, get_embedding_dimension(),
#              faiss, IndexFlatL2, os.makedirs, exist_ok
#     模型名 "all-MiniLM-L6-v2" 是模型作者起的——改了找不到模型。
#     记忆口诀：self. 后面的属性名 = 你起的。import 进来的 = 别人定的。
#
# Q8: 向量距离怎么算的？
# A8: L2 欧氏距离 = √((a₁-b₁)² + (a₂-b₂)² + ... + (a₃₈₄-b₃₈₄)²)
#     就是线性代数里两点距离公式——从二维推广到 384 维。
#     Python 写法：sum((a-b)**2 for a,b in zip(v1,v2))**0.5
#     zip() 配对 → (a-b)**2 差的平方 → sum() 求和 → **0.5 开根号
#
# Q9: 为什么测试 3（"今天天气怎么样"）也返回了结果？（已修复）
# A9: FAISS 总是返回最近的 top_k 个，不管多远。知识库只有一块——
#     不管问什么都返回那一块。
#     修复方案：retrieve() 加了 distance_threshold=1.2 参数，
#     L2 距离超过 1.2 的结果直接丢弃。同主题中文文本距离 0.3~1.2，
#     不相关内容通常 > 1.3。
#
# Q10: pickle 存了什么？存在哪？
# A10: _save() 存两个文件到 ./data/rag/：
#      faiss.index = FAISS 向量索引（二进制）
#      meta.pkl = 文档原文和来源（pickle 序列化的 Python 字典）
#      _load() 启动时从这两个文件恢复——重启 server.py 数据不丢。
#
# Q11: 这些知识是哪个阶段学的？
# A11: FAISS/Embedding/sentence-transformers = 研究生或 AI 工程师入职培训。
#      pickle/numpy/os.makedirs = 大二 Python 进阶。
#      L2 距离 = 大一线性代数（你已经学了）。
#      你大一用研究生的工具，但用的是工程方式（调 API），不是研究方式（推公式）。
#
# Q12: os.path.join() 为什么不直接写路径字符串？
# A12: Windows 用 \，Linux 用 /。os.path.join() 自动适配——代码搬到服务器也能跑。
#      os.path.join("./data/rag", "faiss.index") → Windows: .\data\rag\faiss.index
#                                                  → Linux: ./data/rag/faiss.index
#
# Q13: open("wb") 和 open("rb") 里的 b 是什么？
# A13: b = binary（二进制）。pickle 存的是二进制数据不是文本。
#      写用 "wb"（write binary），读用 "rb"（read binary）。
#      不加 b 用文本模式会报错或数据损坏。
#
# Q14: pickle.dump 和 pickle.load 分别做什么？
# A14: dump = 把 Python 对象变成二进制写进文件（序列化）。
#      load = 从文件读二进制还原成 Python 对象（反序列化）。
#      存进去是字典，读出来还是字典——格式不变。
#      注意：不要 load 不信任来源的 .pkl 文件——攻击者可以在里面藏恶意代码。
#
# Q15: with open(...) as f 为什么不用手动 f.close()？
# A15: with 是上下文管理器——写完/读完自动关文件。
#      就算中间报错也会自动关——不会留下没关的文件句柄。
#
# Q16: model.encode([query]) 为什么要套方括号？
# A16: encode("你好") 返回一维数组 (384,)——FAISS 不认。
#      encode(["你好"]) 返回二维数组 (1, 384)——FAISS 要这个。
#      FAISS 的 search() 要求输入是二维的，即使只搜一条也要包成列表。
#
# Q17: .astype(np.float32) 为什么必须加？
# A17: model.encode() 输出 float64，FAISS 只认 float32。不转直接报错。
#      float32 精度够用（384 维不需要 64 位），还省一半内存。
#
# Q18: clear() 为什么要同时清内存和硬盘？
# A18: 只清内存不清硬盘 → 重启后 _load() 又读回来了，没清干净。
#      只清硬盘不清内存 → 当前会话还能搜到旧内容，重启后才真正干净。
#      两边都清 → 立刻生效，不用等重启。
#
# Q19: FAISS 索引为什么不能 clear() 只能重建？
# A19: FAISS 的 IndexFlatL2 没有清空方法。
#      self.index = faiss.IndexFlatL2(self.dim) 直接造一个新的空索引替换旧的。
#      旧索引没人引用后被 Python 垃圾回收自动释放内存。
#
# Q20: self.index 是什么？为什么要 faiss.IndexFlatL2(self.dim)？
# A20: self.index 是向量仓库——存向量、搜向量的容器。
#      faiss.IndexFlatL2(384) = 创建一个空仓库：能存 384 维向量，用 L2 距离搜索。
#      Index=索引，Flat=暴力逐个对比，L2=欧氏距离。
#      创建后能干三件事：.add(向量) 存入，.search(向量, k) 搜索，.ntotal 查数量。
#      类比：chunks 是书架（存原文），index 是目录（存向量，按距离快速查找）。
#
# Q21: distances 和 indices 分别是什么？怎么配合使用？
# A21: self.index.search(query_vec, 3) 返回两个数组：
#      distances = [[0.38, 1.15, 1.42]] — 每个结果离问题多远（越小越相关）
#      indices   = [[0, 3, 1]]          — 每个结果在 chunks 列表里的位置（门牌号）
#      distances 告诉你"靠不靠谱"，indices 告诉你"去哪找内容"。
#      用 indices 的值去 self.chunks[idx] 取原文，用 distances 的值显示相关度。
#      类比：distances = 每家店离你多远，indices = 每家店的门牌号。
#
# Q22: 为什么 _save/_load/clear 三个函数重复写 os.path.join？
# A22: 因为 idx_path 和 meta_path 是局部变量——函数结束就消失。
#      三个函数各自独立，一个函数的局部变量另一个看不到。
#      更好的写法：在 __init__ 里存成 self.idx_path 和 self.meta_path，
#      三个函数共享——算一次，到处用。现在的写法不是错，只是重复了。
