"""
RAG 知识库构建脚本 —— 把项目文档灌入向量库（一次性脚本）

用法：
    python seed_rag.py

作用：清空 RAG → 读入 README + CLAUDE + docs 下所有 markdown + 市场价数据
      → 向量化入库。之后 eval.py --category rag 和 search_docs 工具就有内容可查。

注意：会清空现有知识库再重建。换 embedding 模型后（如 all-MiniLM → bge）也必须重跑，
因为旧索引的向量维度/语义与新模型不兼容。
"""

import glob
import os

from rag import rag

SOURCE_FILES = ["README.md", ".claude/CLAUDE.md", "data/market_prices.txt"] + sorted(
    glob.glob("docs/*.md")
)


def main():
    rag.clear()
    total = 0
    for path in SOURCE_FILES:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        n = rag.ingest(text, source=path)
        total += n
        print(f"  已入库 {n} 块：{path}")
    print(f"完成：共 {total} 个文档块，RAG 当前 {len(rag.chunks)} 块")


if __name__ == "__main__":
    main()
