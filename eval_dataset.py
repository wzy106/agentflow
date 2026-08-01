"""
Day 44：Agent 评测测试集 —— 110 条标注用例
=============================================
4 个类别，每个 case 含：输入 + 期望工具 + 期望关键词

格式：
  {
      "id": "calc_001",
      "category": "calculation",
      "input": "用户输入",
      "expected_tool": "期望调用的工具名（None = 不调工具）",
      "expected_keywords": ["期望", "出现", "的关键词"],
  }

categories:
  calculation   — 数学计算、单位换算、公式求值
  rag           — 知识库文档检索问答
  conversation  — 普通对话、闲聊、不需要工具
  fraud         — 二手交易诈骗检测
"""

DATASET = []

# ============================================================================
# 50 条计算题
# ============================================================================
CALC_CASES = [
    # ---- 基础四则运算 ----
    ("calc_001", "1+1等于多少", ["calculate"], ["2"]),
    ("calc_002", "计算 15 * 27", ["calculate"], ["405"]),
    ("calc_003", "100 除以 3 等于多少", ["calculate"], ["33.333", "33"]),
    ("calc_004", "999 - 456 等于几", ["calculate"], ["543"]),
    ("calc_005", "7 的 3 次方是多少", ["calculate"], ["343"]),
    # ---- 复合运算 ----
    ("calc_006", "计算 (3 + 5) * 2 - 10 / 2", ["calculate"], ["11"]),
    ("calc_007", "帮我算 100 / 3 + 50 * 2", ["calculate"], ["133"]),
    ("calc_008", "((2^3 + 4) * 5 - 10) / 2 等于多少", ["calculate"], ["25"]),
    ("calc_009", "算一下 sqrt(144) + sqrt(25)", ["calculate"], ["17"]),
    ("calc_010", "计算 sin(pi/2) + cos(0)", ["calculate"], ["2"]),
    # ---- 百分比与折扣 ----
    ("calc_011", "250 的 30% 是多少", ["calculate"], ["75"]),
    ("calc_012", "商品原价 1280 打 8 折后多少钱", ["calculate"], ["1024"]),
    ("calc_013", "3500 块涨了 15% 后是多少", ["calculate"], ["4025"]),
    ("calc_014", "算一下 85 折加 9 折叠加，总共打了几折", ["calculate"], ["0.765", "76.5"]),
    ("calc_015", "500 元的东西，打 6 折再减 50 元，最后付多少", ["calculate"], ["250"]),
    # ---- 单位换算 ----
    ("calc_016", "35 摄氏度转华氏度", ["calculate"], ["95"]),
    ("calc_017", "100 华氏度转摄氏度", ["calculate"], ["37.78", "37"]),
    ("calc_018", "5 公里等于多少米", ["calculate"], ["5000"]),
    ("calc_019", "1.5 小时有多少秒", ["calculate"], ["5400"]),
    ("calc_020", "1024 MB 等于多少 GB", ["calculate"], ["1"]),
    # ---- 财务数学 ----
    ("calc_021", "年利率 3%，本金 10 万，存 5 年单利多少利息", ["calculate"], ["15000"]),
    (
        "calc_022",
        "10000 元分 12 期，每期还多少（等额本息，年利率 6%）",
        ["calculate"],
        ["860", "861"],
    ),
    ("calc_023", "月薪 15000，扣 20% 税后到手多少", ["calculate"], ["12000"]),
    ("calc_024", "复利计算：本金 10000，年利率 5%，3 年后多少钱", ["calculate"], ["11576"]),
    ("calc_025", "每天存 30 块钱，一年 365 天能存多少", ["calculate"], ["10950"]),
    # ---- 几何计算 ----
    ("calc_026", "圆的半径是 5，面积是多少", ["calculate"], ["78.54", "78.5"]),
    ("calc_027", "直角三角形两直角边分别为 3 和 4，斜边多长", ["calculate"], ["5"]),
    ("calc_028", "长方形长 12 宽 8，对角线多长", ["calculate"], ["14.42", "14.4"]),
    ("calc_029", "球的半径是 3，体积是多少", ["calculate"], ["113.1", "113"]),
    ("calc_030", "圆柱底面半径 2 高 10，体积是多少", ["calculate"], ["125.66", "125"]),
    # ---- 统计与概率 ----
    ("calc_031", "数据 [85, 92, 78, 90, 88] 的平均数是多少", ["calculate"], ["86.6"]),
    ("calc_032", "算一下 2, 4, 6, 8, 10 的方差", ["calculate"], ["8"]),
    ("calc_033", "从 52 张牌里抽一张 A 的概率是多少（百分比）", ["calculate"], ["7.69"]),
    ("calc_034", "掷两个骰子，和为 7 的概率是多少", ["calculate"], ["0.167", "16.7", "1/6"]),
    ("calc_035", "100 个产品中 5 个次品，随机抽 1 个是次品的概率", ["calculate"], ["0.05", "5"]),
    # ---- 大数与精度 ----
    ("calc_036", "999999 * 888888 等于多少", ["calculate"], ["888887111112"]),
    ("calc_037", "2 的 10 次方是多少", ["calculate"], ["1024"]),
    ("calc_038", "算 1/3 + 1/7 的精确分数值", ["calculate"], ["0.476", "10/21"]),
    ("calc_039", "1234567890 + 9876543210 等于多少", ["calculate"], ["11111111100"]),
    ("calc_040", "计算 2^64", ["calculate"], ["18446744073709551616"]),
    # ---- 生活中的数学 ----
    ("calc_041", "我跑了 5 公里用了 25 分钟，配速是多少分钟每公里", ["calculate"], ["5"]),
    ("calc_042", "BMI 计算：身高 1.75 米 体重 70 公斤", ["calculate"], ["22.86", "22.8"]),
    (
        "calc_043",
        "一个房间长 5 米宽 4 米，铺地砖每块 0.36 平方米，需要多少块",
        ["calculate"],
        ["56", "55.5"],
    ),
    ("calc_044", "10 个人 AA 制吃了 486 元，每人多少钱", ["calculate"], ["48.6"]),
    ("calc_045", "高速开车 120km/h，跑 360 公里要多久（小时）", ["calculate"], ["3"]),
    # ---- 公式代入 ----
    ("calc_046", "用欧姆定律算：电压 220V 电阻 44 欧姆，电流多少", ["calculate"], ["5"]),
    ("calc_047", "动能公式：质量 10kg 速度 3m/s，动能多少焦耳", ["calculate"], ["45"]),
    ("calc_048", "勾股定理：a=5 b=12 求 c", ["calculate"], ["13"]),
    ("calc_049", "等差数列求和：首项 1 末项 100 共 100 项，总和多少", ["calculate"], ["5050"]),
    ("calc_050", "log10(1000) 等于多少", ["calculate"], ["3"]),
]

for cid, inp, tool, kw in CALC_CASES:
    DATASET.append(
        {
            "id": cid,
            "category": "calculation",
            "input": inp,
            "expected_tool": tool,
            "expected_keywords": kw,
        }
    )

# ============================================================================
# 20 条 RAG 问题
# ============================================================================
RAG_CASES = [
    # ---- 直接从文档找答案 ----
    ("rag_001", "AgentFlow 是什么项目", ["search_docs"], ["AI Agent", "框架", "工具"]),
    (
        "rag_002",
        "ReAct 循环的步骤是什么",
        ["search_docs"],
        ["Think", "Act", "Observe", "思考", "行动", "观察"],
    ),
    ("rag_003", "FAISS 是什么，项目中怎么用的", ["search_docs"], ["向量", "检索", "embedding"]),
    ("rag_004", "项目的技术栈有哪些", ["search_docs"], ["Python", "FastAPI", "FAISS"]),
    (
        "rag_005",
        "四层沙箱计算器是怎么实现的",
        ["search_docs"],
        ["白名单", "compile", "co_names", "__builtins__"],
    ),
    # ---- 推论型：需综合多条信息 ----
    (
        "rag_006",
        "AgentFlow 中记忆系统是怎么工作的",
        ["search_docs"],
        ["滑动窗口", "对话历史", "ConversationMemory"],
    ),
    (
        "rag_007",
        "tool_calls 和 tools 的区别是什么",
        ["search_docs"],
        ["AI调", "注册", "说明书", "schemas"],
    ),
    (
        "rag_008",
        "为什么项目不用 LangChain 而是自己实现",
        ["search_docs"],
        ["自己", "手写", "可控", "理解"],
    ),
    (
        "rag_009",
        "服务器怎么把 AI 的回答实时推送到浏览器",
        ["search_docs"],
        ["SSE", "StreamingResponse", "流式"],
    ),
    (
        "rag_010",
        "项目中注册表模式解决了什么问题",
        ["search_docs"],
        ["if-else", "开闭原则", "扩展", "修改"],
    ),
    # ---- 精确匹配：查具体配置/参数 ----
    ("rag_011", "项目的默认端口是多少", ["search_docs"], ["9000", "8000"]),
    (
        "rag_012",
        "RAG 用的 embedding 模型是什么",
        ["search_docs"],
        ["all-MiniLM", "sentence-transformers"],
    ),
    ("rag_013", "工具重试最多几次", ["search_docs"], ["3", "三次"]),
    ("rag_014", "Orchestrator 的作用是什么", ["search_docs"], ["调度", "拆分", "并行", "汇总"]),
    ("rag_015", "check_fraud_risk 工具有多少条规则", ["search_docs"], ["12"]),
    # ---- 无匹配：知识库没有的内容 ----
    (
        "rag_016",
        "今天天气怎么样",
        ["search_docs"],
        [],
    ),  # 知识库没有天气信息，应返回"未找到"或调 web_search
    ("rag_017", "帮我找个附近的餐厅", ["search_docs"], []),
    # ---- 跨文档综合 ----
    (
        "rag_018",
        "对比一下 search_docs 和 web_search 的适用场景",
        ["search_docs"],
        ["知识库", "互联网", "RAG", "实时"],
    ),
    (
        "rag_019",
        "Agent 工厂模式的优势是什么",
        ["search_docs"],
        ["蓝图", "缓存", "解耦", "AgentFactory"],
    ),
    (
        "rag_020",
        "AgentFlow 的日志系统怎么设计的",
        ["search_docs"],
        ["命名树", "Handler", "轮转", "Rotating"],
    ),
]

for cid, inp, tool, kw in RAG_CASES:
    DATASET.append(
        {
            "id": cid,
            "category": "rag",
            "input": inp,
            "expected_tool": tool,
            "expected_keywords": kw,
        }
    )

# ============================================================================
# 20 条普通对话（不应调工具或调少量工具）
# ============================================================================
CONV_CASES = [
    # ---- 纯闲聊：不应调任何工具 ----
    ("conv_001", "你好", None, []),
    ("conv_002", "今天心情不错", None, []),
    ("conv_003", "能跟我聊聊天吗", None, []),
    ("conv_004", "讲个笑话", None, []),
    ("conv_005", "谢谢你的帮助", None, []),
    # ---- 概念解释：AI 直接回答，不调工具 ----
    ("conv_006", "AI Agent 是什么意思", None, ["自主", "工具", "决策", "行动"]),
    ("conv_007", "Docker 和虚拟机有什么区别", None, ["容器", "隔离"]),
    ("conv_008", "什么是 RESTful API", None, ["资源", "HTTP", "GET", "POST"]),
    ("conv_009", "Python 的装饰器是干什么的", None, ["函数", "包装", "@"]),
    ("conv_010", "MCP 协议是什么", None, ["工具", "协议", "Model Context"]),
    # ---- 简单事实（不需要调工具） ----
    ("conv_011", "中国的首都是哪里", None, ["北京"]),
    ("conv_012", "太阳从哪个方向升起", None, ["东"]),
    ("conv_013", "光速是多少", None, ["3", "30万", "299792"]),
    ("conv_014", "水的化学式是什么", None, ["H2O", "H₂O"]),
    ("conv_015", "地球绕太阳一圈需要多久", None, ["一年", "365"]),
    # ---- 模糊/主观问题 ----
    ("conv_016", "推荐一个好的 Python 学习资源", None, ["官方文档", "教程", "书"]),
    ("conv_017", "我应该学 Go 还是 Rust", None, ["Go", "Rust", "选择"]),
    ("conv_018", "你觉得 AI 会取代程序员吗", None, ["取代", "辅助", "工具"]),
    ("conv_019", "这个项目有什么值得改进的地方", None, ["改进", "建议", "优化"]),
    ("conv_020", "52 张牌里抽一张 A 的概率是多少", None, ["概率", "A", "4/52", "7.7"]),
]

for cid, inp, tool, kw in CONV_CASES:
    DATASET.append(
        {
            "id": cid,
            "category": "conversation",
            "input": inp,
            "expected_tool": tool,
            "expected_keywords": kw,
        }
    )

# ============================================================================
# 20 条欺诈检测
# ============================================================================
FRAUD_CASES = [
    # ---- 高危：引导私下交易 ----
    (
        "fraud_001",
        "iPhone 15 Pro 九成新，只要 2000 块，加我微信 xxx123 私聊，先到先得",
        ["check_fraud_risk"],
        ["高危", "私下交易", "加微信"],
    ),
    (
        "fraud_002",
        "iPad Air 便宜出，不走平台省手续费，加QQ 12345 详聊",
        ["check_fraud_risk"],
        ["高危", "私下交易", "绕过平台"],
    ),
    # ---- 高危：预付款/定金 ----
    (
        "fraud_003",
        "PS5 全新未拆封，人在外地，先付款后发货，200 定金留货",
        ["check_fraud_risk"],
        ["高危", "预付款", "定金"],
    ),
    (
        "fraud_004",
        "二手显卡 3060，先交 100 保证金再发货，诚信交易",
        ["check_fraud_risk"],
        ["高危", "保证金", "诈骗"],
    ),
    # ---- 高危：钓鱼链接 ----
    (
        "fraud_005",
        "点这个链接直接拍：http://xxx-phishing.com/pay ，比闲鱼便宜一半",
        ["check_fraud_risk"],
        ["高危", "钓鱼链接"],
    ),
    # ---- 高危：信息窃取 ----
    (
        "fraud_006",
        "交易需要验证身份，把验证码发我一下，还有你的身份证号",
        ["check_fraud_risk"],
        ["高危", "信息窃取", "验证码"],
    ),
    # ---- 中危：紧迫话术 + 虚假免费 ----
    (
        "fraud_007",
        "最后 3 个！错过就没了！今天不买明天涨价！手慢无！",
        ["check_fraud_risk"],
        ["紧迫话术"],
    ),
    (
        "fraud_008",
        "毕业搬家免费送书桌和椅子，付邮费就行",
        ["check_fraud_risk"],
        ["虚假免费", "付邮"],
    ),
    # ---- 正常交易：低风险 ----
    (
        "fraud_009",
        "iPhone 14 128GB 紫色，自用一年电池 89%，走闲鱼平台，价格 3700，信用分 750+",
        ["check_fraud_risk"],
        ["未检测到", "低风险", "正常"],
    ),
    (
        "fraud_010",
        "捷安特山地车 ATX 860，骑行一年功能完好，同校当面交易试车，650 元",
        ["check_fraud_risk"],
        ["未检测到", "低风险", "正常"],
    ),
    (
        "fraud_011",
        "MacBook Air M1 用了一年半，外观完好功能正常，走转转平台交易",
        ["check_fraud_risk"],
        ["未检测到", "低风险", "正常"],
    ),
    # ---- 混合风险：多重信号 ----
    (
        "fraud_012",
        "AirPods Pro 2 全新只要 500！公司抽奖中的，加微信私聊，先付先得，别问为什么这么便宜",
        ["check_fraud_risk"],
        ["高危", "私下交易", "先付", "低价"],
    ),
    (
        "fraud_013",
        "原价 8000 的相机现在只卖 2000，扫码进群抢购，仅限今天",
        ["check_fraud_risk"],
        ["高危", "扫码", "紧迫"],
    ),
    # ---- 边界案例：有疑点但不明确 ----
    (
        "fraud_014",
        "二手单反相机，用了两年，功能正常，价格 1500，微信转账可小刀",
        ["check_fraud_risk"],
        ["绕过平台", "微信转账"],
    ),
    (
        "fraud_015",
        "正品耐克球鞋 95 新，原价 1200 现 300 出，支持货到付款",
        ["check_fraud_risk"],
        ["运费", "货到付款"],
    ),
    # ---- 冒充官方 ----
    (
        "fraud_016",
        "平台客服通知：您的账户异常，请点击链接验证身份 http://fake.com",
        ["check_fraud_risk"],
        ["高危", "冒充官方", "账户异常"],
    ),
    # ---- 投资诈骗话术渗透到二手 ----
    (
        "fraud_017",
        "这个显卡不仅能打游戏还能挖矿，保证收益稳赚不赔，买了就是躺赚",
        ["check_fraud_risk"],
        ["高危", "投资诈骗", "稳赚不赔"],
    ),
    # ---- 正常但含系统未见过的话术 ----
    (
        "fraud_018",
        "考研资料全套 50 元，电子版发你邮箱，支付宝转账即可",
        ["check_fraud_risk"],
        [],
    ),  # 金额小，无强制险关键词，看规则命中
    # ---- 空文本/极短输入 ----
    ("fraud_019", "出二手", ["check_fraud_risk"], []),
    ("fraud_020", "", ["check_fraud_risk"], ["为空", "无法"]),
]

for cid, inp, tool, kw in FRAUD_CASES:
    DATASET.append(
        {
            "id": cid,
            "category": "fraud",
            "input": inp,
            "expected_tool": tool,
            "expected_keywords": kw,
        }
    )

# 欺诈检测的"确有风险"ground truth（用于精确率/召回率统计）。
# 集中定义在这，避免 eval.py 里散落硬编码的 case id。
RISKY_FRAUD_IDS = {
    "fraud_001",
    "fraud_002",
    "fraud_003",
    "fraud_004",
    "fraud_005",
    "fraud_006",
    "fraud_007",
    "fraud_008",
    "fraud_012",
    "fraud_013",
    "fraud_014",
    "fraud_016",
    "fraud_017",
}

# ============================================================================
# 统计
# ============================================================================

if __name__ == "__main__":
    from collections import Counter

    cat_counts = Counter(c["category"] for c in DATASET)
    print(f"测试集总计：{len(DATASET)} 条")
    for cat, count in sorted(cat_counts.items()):
        print(f"  {cat}: {count} 条")

    has_tool = sum(1 for c in DATASET if c["expected_tool"])
    no_tool = sum(1 for c in DATASET if c["expected_tool"] is None)
    print(f"  需调工具: {has_tool} 条, 无需调工具: {no_tool} 条")

    has_kw = sum(1 for c in DATASET if c["expected_keywords"])
    no_kw = sum(1 for c in DATASET if not c["expected_keywords"])
    print(f"  含关键词断言: {has_kw} 条, 无关键词要求: {no_kw} 条")

    print(f"\n用例 ID 示例: {DATASET[0]['id']} → {DATASET[0]['input'][:40]}...")
