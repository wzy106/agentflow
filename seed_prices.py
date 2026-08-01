"""
Day 40：市场价格数据导入 RAG（一次性脚本）

用法：
    python seed_prices.py

作用：读取 data/market_prices.txt，将常见商品市场均价导入 RAG 知识库。
      之后 compare_price 工具就能从 RAG 检索到市场参考价了。
"""

from rag import rag

DATA_FILE = "data/market_prices.txt"

with open(DATA_FILE, "r", encoding="utf-8") as f:
    text = f.read()

count = rag.ingest(text, source="市场价格数据库")
print(f"入库完成：{count} 个商品条目，RAG 共 {len(rag.chunks)} 个文档块")
