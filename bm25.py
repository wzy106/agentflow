"""
轻量 BM25 关键词检索（零第三方依赖）
=====================================
为什么需要它？
  FAISS 向量检索擅长"语义相近、用词不同"（退货 ≈ 退款），
  但对商品型号、配置参数、专有名词这类"精确字面"容易漏召回。
  BM25 基于词频 + 逆文档频率 + 文档长度归一化，正好补上这一块。

中文分词怎么办？
  不引入 jieba 等大依赖——中文连续段切成 **bigram（相邻两字）**：
  "二手市场均价" → 二手 / 手市 / 市场 / 场均 / 均价。
  配合英文/数字整词（RTX、4060、128GB），对短文档检索足够有效，
  且行为完全确定、无需词典。

被谁使用？
  rag.HybridRetriever —— 与向量检索结果做 RRF 融合。
"""

import math
import re
from collections import Counter, defaultdict

# 英文/数字串整体保留（rtx / 4060 / 128gb），中文连续段后续切 bigram
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """把文本切成检索词：英文/数字按词，中文按相邻两字（bigram）。"""
    tokens: list[str] = []
    for part in _TOKEN_RE.findall((text or "").lower()):
        if part[0].isascii() or len(part) == 1:
            tokens.append(part)
        else:
            tokens.extend(part[i : i + 2] for i in range(len(part) - 1))
    return tokens


class BM25Index:
    """Okapi BM25 索引：对一组文档建倒排索引并打分。

    公式（k1=1.5, b=0.75 为常用默认值）：
      score(q, d) = Σ idf(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1-b + b*|d|/avgdl))
      idf(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    用 ln(1 + ...) 形式保证 idf 非负（词出现在全部文档时也不会把分数拉成负）。
    """

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_count = len(docs)
        tokenized = [tokenize(doc) for doc in docs]
        self._doc_lens = [len(tokens) for tokens in tokenized]
        self._avgdl = (sum(self._doc_lens) / self.doc_count) if self.doc_count else 0.0
        # 倒排表：term -> [(doc_idx, tf), ...]
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter = Counter()
        for idx, tokens in enumerate(tokenized):
            for term, tf in Counter(tokens).items():
                df[term] += 1
                self._postings[term].append((idx, tf))
        self._idf = {
            term: math.log(1 + (self.doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """返回 [(doc_idx, score), ...]，按分数降序；只返回 score > 0 的文档。"""
        if self.doc_count == 0 or top_k <= 0:
            return []
        query_tokens = Counter(tokenize(query))
        if not query_tokens:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term, qtf in query_tokens.items():
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            for idx, tf in postings:
                dl = self._doc_lens[idx]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                scores[idx] += qtf * idf * (tf * (self.k1 + 1)) / denom
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:top_k]
