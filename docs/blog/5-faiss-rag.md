# FAISS + pickle——我的向量 RAG 实践

> 从词重叠匹配到向量语义检索，30 篇文档 + FAISS + pickle 持久化。

## RAG 是什么

Retrieval-Augmented Generation = 检索 + 生成。LLM 知识有截止日期，RAG 给它外挂一个"知识库"——先检索相关内容，再基于内容回答。

简单流程：

```
用户提问 → embedding 转向量 → FAISS 检索相似文档 → 拼接结果给 LLM → 回答
```

## 从词重叠到向量

**最早版本**：用 `in` 做关键词匹配。

```python
def retrieve(self, query):
    results = []
    for doc in self.documents:
        if query in doc:           # 查"AgentFlow 架构"
            results.append(doc)    # 可能漏掉"AgentFlow 设计"——词不完全匹配
    return results
```

问题："ReAct 循环"和"推理与行动循环"说的是同一件事，但 `in` 匹配不上。

**升级版**：用 embedding 模型把文字变成 384 维向量，然后用 FAISS 做余弦相似度检索。

```python
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(documents)   # N 篇文档 → N×384 的矩阵

index = faiss.IndexFlatL2(384)         # L2 距离索引
index.add(embeddings.astype("float32"))
```

检索时：

```python
def retrieve(self, query, top_k=3):
    query_vec = model.encode([query])
    distances, indices = index.search(query_vec, top_k)
    return [self.documents[i] for i in indices[0]]
```

"ReAct 循环"和"推理与行动循环"在向量空间里距离很近——语义检索解决了词重叠匹配的死穴。

## FAISS 基础

FAISS 是 Meta 的向量搜索引擎，核心概念：

| 概念 | 说明 |
|------|------|
| `IndexFlatL2` | 暴力搜索，对每个查询遍历所有向量，算 L2 距离 |
| `d` (dimension) | 向量维度，all-MiniLM-L6-v2 是 384 |
| `search(xq, k)` | 查询 k 个最近邻，返回距离 + 索引 |
| `add(xb)` | 把向量矩阵添加到索引 |

`IndexFlatL2` 适合小规模（< 10 万条），数据量大了需要 `IndexIVFFlat` 做近似搜索。

## pickle 持久化

FAISS 索引在内存里，重启就没了。用 `pickle` 把索引和元数据一起序列化：

```python
import pickle

def save(self, path):
    data = {
        "index": faiss.serialize_index(self.index),
        "chunks": self.chunks,
        "filenames": self.filenames,
    }
    with open(path, "wb") as f:
        pickle.dump(data, f)

def load(self, path):
    with open(path, "rb") as f:
        data = pickle.load(f)
    self.index = faiss.deserialize_index(data["index"])
    self.chunks = data["chunks"]
```

这样 `server.py` 重启后文档还在——不用每次重新 embedding。

## embedding 模型选择

`all-MiniLM-L6-v2`：
- 384 维，体积小（约 90MB），速度快
- 英文为主但中文也能用（sentence-transformers 的多语言模型）
- 适合本地开发和快速原型

生产环境考虑：
- `paraphrase-multilingual-MiniLM-L12-v2`：多语言支持更好
- `text2vec-large-chinese`：中文专用，效果更好但更慢

## 实践踩坑

1. **FAISS 不支持增量删除**：`IndexFlatL2` 不能删单个向量，只能重建索引。数据变动频繁的场景用数据库 + pgvector。

2. **pickle 兼容性**：`faiss.serialize_index()` 返回的是字节串，不能直接用 `pickle` 存 FAISS 对象——需要手动序列化/反序列化。

3. **embedding 维度匹配**：换 embedding 模型后维度变了，老的 FAISS 索引要重建——否则 `search()` 报维度不匹配。

4. **距离阈值**：加 `distance_threshold` 过滤不相关的结果。没有阈值的话，FAISS 即使全部不相关也会返回最近 N 个（全是噪声）。

## 总结

RAG 三步走：embedding 转向量 → FAISS 找最近邻 → LLM 基于检索结果回答。词重叠匹配到向量语义检索是质的飞跃，pickle 持久化让系统可以重启不丢数据。30 篇文档 + all-MiniLM-L6-v2 + FAISS IndexFlatL2，所有组件都是本地跑，零外部依赖。

---

## 后续更新（Day 54）：换成中文 embedding 模型

本文写于 Day 48，使用 `all-MiniLM-L6-v2`（英文模型）。Day 54 换成了中文模型 `BAAI/bge-small-zh-v1.5`：

- **维度 384 → 512**：旧 FAISS 索引不兼容 → 加了"维度不匹配自动重建索引"的保护（正是本文踩坑 3 的实战验证）
- **L2 距离分布不同**：检索距离阈值从 1.2 重调为 1.1（按 bge 的实测相关/无关距离调的，不是拍脑袋）
- **效果**：RAG 关键词命中率 33.3% → **50.0%**

一句话：**中文场景别用英文 embedding 模型**——这是 RAG 检索质量提升里最便宜、最明显的一步。详细复盘见《踩坑复盘_Day53-55.md》第 12 节。
