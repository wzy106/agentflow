"""
RAG 检索评测集 —— 只看"检索有没有召回对"，不调用 LLM
====================================================
和 eval_dataset.py（评测 Agent 端到端行为）互补：
  - eval.py       跑完整 Agent（含 LLM 调工具 + 生成回答），慢、受模型影响
  - eval_rag.py   直接测 rag.retrieve()，快、确定，专门对比检索策略（vector / bm25 / hybrid）

评分口径（eval_rag.py 实现）：
  - expected_source   命中的文档块必须来自这个来源（result 里带 `[来源：xxx]`）
  - expected_keywords 该题答案必须包含的关键词（全部出现在 top-k 结果里才算 hit）
  - expect_empty      反例题：知识库没有答案，期望返回空列表（不误召回）

语料固定为仓库内可追踪的两个文件（README.md + data/market_prices.txt），
不依赖本地 docs/ 或个人文件，clone 下来即可复现。
"""

CORPUS_FILES = ["README.md", "data/market_prices.txt"]

MARKET_SOURCE = "data/market_prices.txt"
README_SOURCE = "README.md"


def _case(cid, query, source, keywords, category):
    return {
        "id": cid,
        "query": query,
        "expected_source": source,
        "expected_keywords": keywords,
        "category": category,
        "expect_empty": False,
    }


CASES = [
    # ---------------- 二手市场价（型号/配置精确词多，向量容易漏） ----------------
    _case(
        "price_001",
        "iPhone 14 128GB 二手市场均价是多少",
        MARKET_SOURCE,
        ["iPhone 14 128GB", "3500", "4200"],
        "market",
    ),
    _case(
        "price_002",
        "iPhone 15 128GB 二手多少钱",
        MARKET_SOURCE,
        ["iPhone 15 128GB", "4300", "5000"],
        "market",
    ),
    _case(
        "price_003",
        "iPhone 14 Pro 128GB 二手价格",
        MARKET_SOURCE,
        ["iPhone 14 Pro", "4800", "5500"],
        "market",
    ),
    _case(
        "price_004",
        "iPhone 13 128GB 二手市场价",
        MARKET_SOURCE,
        ["iPhone 13", "2200", "2800"],
        "market",
    ),
    _case(
        "price_005",
        "MacBook Air M1 8GB 256GB 二手均价",
        MARKET_SOURCE,
        ["MacBook Air M1", "3800", "4500"],
        "market",
    ),
    _case(
        "price_006",
        "MacBook Air M2 二手价格",
        MARKET_SOURCE,
        ["MacBook Air M2", "5000", "5800"],
        "market",
    ),
    _case(
        "price_007",
        "MacBook Pro 14 M1 Pro 16GB 512GB 二手均价",
        MARKET_SOURCE,
        ["MacBook Pro 14", "7500", "8800"],
        "market",
    ),
    _case(
        "price_008",
        "iPad Air 5 M1 64GB 二手价格",
        MARKET_SOURCE,
        ["iPad Air 5", "2800", "3400"],
        "market",
    ),
    _case(
        "price_009",
        "iPad Pro 11 M2 128GB 二手均价",
        MARKET_SOURCE,
        ["iPad Pro 11", "4500", "5300"],
        "market",
    ),
    _case(
        "price_010",
        "华为 Mate 60 Pro 256GB 二手价格",
        MARKET_SOURCE,
        ["Mate 60 Pro", "4700", "5400"],
        "market",
    ),
    _case(
        "price_011", "小米14 256GB 二手市场价", MARKET_SOURCE, ["小米14", "2500", "3000"], "market"
    ),
    _case(
        "price_012",
        "AirPods Pro 2 二手多少钱",
        MARKET_SOURCE,
        ["AirPods Pro 2", "900", "1200"],
        "market",
    ),
    _case(
        "price_013",
        "Sony WH-1000XM5 头戴耳机二手均价",
        MARKET_SOURCE,
        ["WH-1000XM5", "1400", "1800"],
        "market",
    ),
    _case(
        "price_014",
        "Nintendo Switch OLED 二手价格",
        MARKET_SOURCE,
        ["Switch OLED", "1400", "1700"],
        "market",
    ),
    _case("price_015", "PS5 光驱版二手市场价", MARKET_SOURCE, ["PS5", "2200", "2800"], "market"),
    _case(
        "price_016",
        "RTX 4060 显卡二手多少钱",
        MARKET_SOURCE,
        ["RTX 4060", "1600", "2000"],
        "market",
    ),
    _case(
        "price_017",
        "RTX 3060 12GB 显卡二手均价",
        MARKET_SOURCE,
        ["RTX 3060", "1000", "1300"],
        "market",
    ),
    _case("price_018", "Sony A7M3 机身二手价格", MARKET_SOURCE, ["A7M3", "6500", "7500"], "market"),
    _case(
        "price_019",
        "DJI Mini 3 Pro 无人机二手均价",
        MARKET_SOURCE,
        ["Mini 3 Pro", "2800", "3500"],
        "market",
    ),
    _case(
        "price_020",
        "山地自行车捷安特美利达入门款二手价格",
        MARKET_SOURCE,
        ["山地自行车", "500", "900"],
        "market",
    ),
    _case(
        "price_021", "27寸 2K IPS 显示器二手市场价", MARKET_SOURCE, ["27寸", "600", "900"], "market"
    ),
    _case(
        "price_022", "人体工学椅二手多少钱", MARKET_SOURCE, ["人体工学椅", "400", "700"], "market"
    ),
    # ---------------- README 项目知识 ----------------
    _case("doc_001", "AgentFlow 是什么项目", README_SOURCE, ["AgentFlow", "AI Agent"], "docs"),
    _case("doc_002", "AgentFlow 的技术栈有哪些", README_SOURCE, ["FastAPI", "FAISS"], "docs"),
    _case("doc_003", "项目默认端口是多少", README_SOURCE, ["9000"], "docs"),
    _case("doc_004", "怎么配置多用户令牌 API_TOKENS", README_SOURCE, ["API_TOKENS"], "docs"),
    _case(
        "doc_005", "MCP 协议适配支持哪些方法", README_SOURCE, ["initialize", "tools/list"], "docs"
    ),
    _case(
        "doc_006", "流式输出 PII 脱敏用什么组件", README_SOURCE, ["StreamingOutputGuard"], "docs"
    ),
    _case("doc_007", "项目一共有多少条测试", README_SOURCE, ["459"], "docs"),
    _case("doc_008", "评测工具准确率是多少", README_SOURCE, ["91.1%"], "docs"),
    _case("doc_009", "诈骗规则有多少条", README_SOURCE, ["12 条诈骗规则"], "docs"),
    _case(
        "doc_010",
        "Docker 沙箱有哪些安全限制参数",
        README_SOURCE,
        ["--network=none", "128m"],
        "docs",
    ),
    _case("doc_011", "Redis 在项目里用来做什么", README_SOURCE, ["Redis", "缓存"], "docs"),
    _case("doc_012", "限流超限返回什么状态码", README_SOURCE, ["429", "Retry-After"], "docs"),
    _case("doc_013", "日志系统用的什么轮转方式", README_SOURCE, ["RotatingFileHandler"], "docs"),
    _case("doc_014", "Prometheus 监控怎么开启", README_SOURCE, ["monitoring", "Grafana"], "docs"),
    _case(
        "doc_015", "RAG 检索用的中文 embedding 模型是什么", README_SOURCE, ["bge-small-zh"], "docs"
    ),
    _case("doc_016", "项目怎么启动 Web 服务", README_SOURCE, ["python server.py"], "docs"),
    # ---------------- 反例：知识库没有答案，期望不返回结果 ----------------
    {
        "id": "neg_001",
        "query": "今天天气怎么样",
        "expected_source": "",
        "expected_keywords": [],
        "category": "negative",
        "expect_empty": True,
    },
    {
        "id": "neg_002",
        "query": "火星的首都是哪里",
        "expected_source": "",
        "expected_keywords": [],
        "category": "negative",
        "expect_empty": True,
    },
]
