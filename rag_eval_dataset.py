"""
RAG 检索评测集（150 条）—— 按业务场景分组，分开汇报指标
========================================================
语料固定为仓库内可追踪的两个文件：README.md + data/market_prices.txt，
clone 即可复现，不依赖本地 docs/ 或个人文件。

三类用例（eval_rag.py 按 group 分开统计，不把通用能力混进防骗指标）：
  fraud_price  90 条 —— 防骗核心链路：市场价比价检索
      ├ direct        30 条：30 个商品各 1 条直接查询
      ├ paraphrase    30 条：口语/别名/缩写改写（苹果14、M1 8+256、XM5…）
      └ attribute     30 条：成色/在保/矿卡/配件/检查项等属性问题（含型号混淆）
  general_docs 40 条 —— 通用知识库/框架文档检索能力（README 知识问答）
  negative     20 条 —— 反例：期望检索不到（不误召回）
      ├ domain_out    10 条：完全域外问题（天气、电影、菜谱…）
      └ hard_negative 10 条：同域但知识库没有的型号（iPhone 16、RTX 5090…）

每条 case：
  id / query / expected_source / expected_keywords / category / subcategory / expect_empty
  - expected_source   命中块必须来自该来源（结果里的 `[来源：xxx]`）
  - expected_keywords 全部出现在 top-k 结果里才算 Hit
  - expect_empty      反例题：检索结果必须为空

注意：约 10 条 hard_negative 是知识库确实没有的型号，理想检索应返回空；
当前向量/BM25 很可能召回相似的在库型号——这组就是用来量化"误召回"的，
如实看各策略分数，不要为了好看删掉它们。
"""

CORPUS_FILES = ["README.md", "data/market_prices.txt"]
MARKET_SOURCE = "data/market_prices.txt"
README_SOURCE = "README.md"


def _case(cid, query, source, keywords, category, subcategory):
    return {
        "id": cid,
        "query": query,
        "expected_source": source,
        "expected_keywords": keywords,
        "category": category,
        "subcategory": subcategory,
        "expect_empty": False,
    }


def _price(cid, query, keywords, subcategory):
    return _case(cid, query, MARKET_SOURCE, keywords, "fraud_price", subcategory)


def _doc(cid, query, keywords):
    return _case(cid, query, README_SOURCE, keywords, "general_docs", "docs")


def _neg(cid, query, subcategory):
    return {
        "id": cid,
        "query": query,
        "expected_source": "",
        "expected_keywords": [],
        "category": "negative",
        "subcategory": subcategory,
        "expect_empty": True,
    }


# ============================================================================
# fraud_price 90 条：防骗比价核心
# ============================================================================

# ---- direct 30：30 个商品各 1 条直接查询 ----
PRICE_DIRECT = [
    ("fp_d01", "iPhone 14 128GB 二手市场均价是多少", ["iPhone 14 128GB", "3500", "4200"]),
    ("fp_d02", "iPhone 14 Pro 128GB 二手价格", ["iPhone 14 Pro 128GB", "4800", "5500"]),
    ("fp_d03", "iPhone 13 128GB 二手市场均价", ["iPhone 13 128GB", "2200", "2800"]),
    ("fp_d04", "iPhone 15 128GB 二手多少钱", ["iPhone 15 128GB", "4300", "5000"]),
    (
        "fp_d05",
        "MacBook Air M1 8GB 256GB 二手均价",
        ["MacBook Air M1 8GB 256GB", "3800", "4500"],
    ),
    (
        "fp_d06",
        "MacBook Air M2 8GB 256GB 二手价格",
        ["MacBook Air M2 8GB 256GB", "5000", "5800"],
    ),
    (
        "fp_d07",
        "MacBook Pro 14 M1 Pro 16GB 512GB 二手均价",
        ["MacBook Pro 14 M1 Pro 16GB 512GB", "7500", "8800"],
    ),
    ("fp_d08", "iPad 9代 64GB WiFi 二手价格", ["iPad 9代 64GB WiFi", "1400", "1800"]),
    ("fp_d09", "iPad Air 5 M1 64GB WiFi 二手均价", ["iPad Air 5 M1 64GB WiFi", "2800", "3400"]),
    (
        "fp_d10",
        "iPad Pro 11 M2 128GB WiFi 二手价格",
        ["iPad Pro 11 M2 128GB WiFi", "4500", "5300"],
    ),
    ("fp_d11", "华为Mate 60 Pro 256GB 二手市场价", ["Mate 60 Pro 256GB", "4700", "5400"]),
    ("fp_d12", "小米14 256GB 二手多少钱", ["小米14 256GB", "2500", "3000"]),
    ("fp_d13", "AirPods Pro 2 二手市场均价", ["AirPods Pro 2", "900", "1200"]),
    ("fp_d14", "Sony WH-1000XM5 头戴耳机二手价格", ["Sony WH-1000XM5", "1400", "1800"]),
    ("fp_d15", "Nintendo Switch OLED 二手市场价", ["Nintendo Switch OLED", "1400", "1700"]),
    ("fp_d16", "PS5 光驱版二手均价", ["PS5 光驱版", "2200", "2800"]),
    ("fp_d17", "RTX 4060 显卡二手多少钱", ["RTX 4060 显卡", "1600", "2000"]),
    ("fp_d18", "RTX 3060 12GB 显卡二手市场价", ["RTX 3060 12GB 显卡", "1000", "1300"]),
    ("fp_d19", "Sony A7M3 机身二手价格", ["Sony A7M3 机身", "6500", "7500"]),
    ("fp_d20", "DJI Mini 3 Pro 无人机二手均价", ["DJI Mini 3 Pro 无人机", "2800", "3500"]),
    ("fp_d21", "电动车 48V20Ah 二手市场价", ["电动车 48V20Ah", "600", "1000"]),
    (
        "fp_d22",
        "山地自行车（捷安特/美利达入门款）二手价格",
        ["山地自行车", "500", "900"],
    ),
    (
        "fp_d23",
        "人体工学椅（网易严选/西昊入门款）二手均价",
        ["人体工学椅", "400", "700"],
    ),
    ("fp_d24", "显示器 27寸 2K IPS 二手市场价", ["显示器 27寸 2K IPS", "600", "900"]),
    (
        "fp_d25",
        "显示器 24寸 1080P 144Hz 二手价格",
        ["显示器 24寸 1080P 144Hz", "400", "650"],
    ),
    ("fp_d26", "机械键盘（Cherry轴/国产轴）二手均价", ["机械键盘", "150", "350"]),
    ("fp_d27", "大学教材（专业课）二手多少钱", ["大学教材", "10", "30"]),
    ("fp_d28", "考研/考公辅导书（当年版）二手价格", ["考研/考公辅导书", "15", "40"]),
    ("fp_d29", "洗衣机（5-7公斤波轮）二手市场价", ["洗衣机", "200", "400"]),
    ("fp_d30", "小冰箱（50-100L）二手价格", ["小冰箱", "250", "450"]),
]

# ---- paraphrase 30：口语/别名/缩写，不完全等于文档原词 ----
PRICE_PARAPHRASE = [
    ("fp_p01", "苹果14 128G 二手大概能卖多少钱", ["iPhone 14 128GB", "3500", "4200"]),
    ("fp_p02", "苹果14 Pro 128G 二手行情", ["iPhone 14 Pro 128GB", "4800", "5500"]),
    ("fp_p03", "旧款苹果13 128G现在二手多少钱", ["iPhone 13 128GB", "2200", "2800"]),
    ("fp_p04", "苹果15 128GB 二手参考价", ["iPhone 15 128GB", "4300", "5000"]),
    (
        "fp_p05",
        "M1芯片 MacBook Air 8+256 二手能卖多少",
        ["MacBook Air M1", "3800", "4500"],
    ),
    (
        "fp_p06",
        "M2版 MacBook Air 8GB 256GB 二手行情",
        ["MacBook Air M2", "5000", "5800"],
    ),
    (
        "fp_p07",
        "14寸 M1 Pro MacBook Pro 16G 512G 二手价格",
        ["MacBook Pro 14", "7500", "8800"],
    ),
    ("fp_p08", "苹果平板9代 64G WiFi 二手多少钱", ["iPad 9代", "1400", "1800"]),
    ("fp_p09", "iPad Air 第五代 M1 二手行情", ["iPad Air 5", "2800", "3400"]),
    ("fp_p10", "11寸 iPad Pro M2 128G WiFi 二手价", ["iPad Pro 11", "4500", "5300"]),
    ("fp_p11", "华为Mate60 Pro 256G 二手还能卖多少", ["Mate 60 Pro", "4700", "5400"]),
    ("fp_p12", "小米14手机 256G 二手行情", ["小米14", "2500", "3000"]),
    ("fp_p13", "苹果降噪耳机 Pro 二代二手价格", ["AirPods Pro 2", "900", "1200"]),
    ("fp_p14", "索尼XM5头戴降噪耳机二手多少钱", ["WH-1000XM5", "1400", "1800"]),
    ("fp_p15", "Switch OLED版二手能卖多少钱", ["Switch OLED", "1400", "1700"]),
    ("fp_p16", "PS5光驱版游戏机二手行情", ["PS5", "2200", "2800"]),
    ("fp_p17", "4060显卡二手多少钱", ["RTX 4060", "1600", "2000"]),
    ("fp_p18", "3060 12G显卡二手行情", ["RTX 3060", "1000", "1300"]),
    ("fp_p19", "索尼A7M3微单机身二手价", ["A7M3", "6500", "7500"]),
    ("fp_p20", "大疆Mini3 Pro无人机二手多少钱", ["Mini 3 Pro", "2800", "3500"]),
    ("fp_p21", "48V20Ah电瓶车二手行情", ["电动车", "600", "1000"]),
    ("fp_p22", "捷安特入门山地车二手价格", ["山地自行车", "500", "900"]),
    ("fp_p23", "西昊人体工学椅二手多少钱", ["人体工学椅", "400", "700"]),
    ("fp_p24", "27寸2K显示器二手行情", ["27寸", "600", "900"]),
    ("fp_p25", "24寸1080P 144Hz电竞屏二手价", ["24寸", "400", "650"]),
    ("fp_p26", "Cherry轴机械键盘二手多少钱", ["机械键盘", "150", "350"]),
    ("fp_p27", "大学专业课教材二手回收价", ["大学教材", "10", "30"]),
    ("fp_p28", "考研辅导书当年版二手多少钱", ["辅导书", "15", "40"]),
    ("fp_p29", "5公斤波轮洗衣机二手价格", ["洗衣机", "200", "400"]),
    ("fp_p30", "50L小冰箱二手多少钱", ["小冰箱", "250", "450"]),
]

# ---- attribute 30：成色/在保/矿卡/配件/检查项 + 型号混淆 ----
PRICE_ATTRIBUTE = [
    (
        "fp_a01",
        "iPhone 14 Pro 有明显磕碰价格取上限还是下限",
        ["iPhone 14 Pro", "磕碰", "下限"],
    ),
    ("fp_a02", "iPhone 14 9成新二手价格接近区间哪里", ["iPhone 14", "9成新", "上限"]),
    ("fp_a03", "iPhone 13 电池健康低于80%要扣多少钱", ["iPhone 13", "电池健康", "300-500"]),
    ("fp_a04", "iPhone 13 屏幕无划痕能加多少钱", ["iPhone 13", "划痕", "200"]),
    ("fp_a05", "iPhone 15 在保二手能加价多少", ["iPhone 15", "在保", "300-500"]),
    (
        "fp_a06",
        "MacBook Air M1 键盘有油光二手价怎么算",
        ["MacBook Air M1", "油光", "下限"],
    ),
    (
        "fp_a07",
        "MacBook Air M1 屏幕完美无划痕价格",
        ["MacBook Air M1", "划痕", "上限"],
    ),
    ("fp_a08", "MacBook Air M2 带保修能加多少钱", ["MacBook Air M2", "在保", "500"]),
    ("fp_a09", "MacBook Pro 14 电池循环次数对二手价影响", ["MacBook Pro 14", "电池循环"]),
    ("fp_a10", "MacBook Pro 14 适合哪些人买", ["MacBook Pro 14", "剪视频"]),
    ("fp_a11", "iPad 9代屏幕有划痕影响二手价吗", ["iPad 9代", "划痕"]),
    ("fp_a12", "iPad Air 5 在保能加多少钱", ["iPad Air 5", "在保", "300"]),
    (
        "fp_a13",
        "iPad Pro 11 带Apple Pencil能加多少钱",
        ["iPad Pro 11", "Apple Pencil", "400-600"],
    ),
    ("fp_a14", "华为Mate 60 Pro 在保价格接近上限吗", ["Mate 60 Pro", "在保"]),
    ("fp_a15", "小米14 在保能加多少钱", ["小米14", "在保", "200"]),
    ("fp_a16", "AirPods Pro 2 二手耳塞需要更换吗", ["AirPods Pro 2", "耳塞"]),
    ("fp_a17", "Sony WH-1000XM5 耳罩磨损二手价格", ["WH-1000XM5", "耳罩"]),
    (
        "fp_a18",
        "Switch OLED 带游戏卡带和Pro手柄能加价吗",
        ["Switch OLED", "游戏卡带", "Pro手柄"],
    ),
    ("fp_a19", "PS5 光驱版二手要检查光驱读盘和风扇异响吗", ["PS5", "读盘", "异响"]),
    ("fp_a20", "RTX 4060 挖矿卡二手怎么折价", ["RTX 4060", "矿卡", "折价"]),
    ("fp_a21", "RTX 3060 矿卡和非矿卡二手差多少钱", ["RTX 3060", "矿卡", "溢价200"]),
    ("fp_a22", "Sony A7M3 快门数多少影响二手价格", ["A7M3", "快门数"]),
    (
        "fp_a23",
        "DJI Mini 3 Pro 畅飞套装二手能加多少钱",
        ["Mini 3 Pro", "畅飞套装", "500-800"],
    ),
    ("fp_a24", "电动车二手电池续航低于30公里扣多少钱", ["电动车", "续航", "200-300"]),
    ("fp_a25", "山地自行车二手要检查车架裂纹吗", ["山地自行车", "车架", "裂纹"]),
    ("fp_a26", "人体工学椅二手网面塌陷和气杆怎么检查", ["人体工学椅", "气杆"]),
    ("fp_a27", "27寸2K显示器二手要检查HDMI和DP接口吗", ["27寸", "HDMI", "DP"]),
    ("fp_a28", "24寸144Hz电竞屏二手怎么检查拖影", ["24寸", "拖影"]),
    ("fp_a29", "Cherry轴机械键盘二手怎么检查轴体连击", ["机械键盘", "轴体", "连击"]),
    ("fp_a30", "小冰箱二手搬运后要静置多久", ["小冰箱", "静置2小时"]),
]

# ============================================================================
# general_docs 40 条：README 知识（通用 Agent 框架能力，非防骗指标）
# ============================================================================
DOCS_CASES = [
    ("gd_01", "AgentFlow 是什么项目", ["AgentFlow", "AI Agent"]),
    ("gd_02", "AgentFlow 的技术栈有哪些", ["FastAPI", "FAISS"]),
    ("gd_03", "项目的默认端口是多少", ["9000"]),
    ("gd_04", "怎么配置多用户令牌 API_TOKENS", ["API_TOKENS"]),
    ("gd_05", "MCP 协议适配支持哪些方法", ["initialize", "tools/list"]),
    ("gd_06", "流式输出 PII 脱敏用什么组件", ["StreamingOutputGuard"]),
    # 用稳定词而非会随测试数量增删变化的数字，避免 README 更新后标注漂移
    ("gd_07", "项目一共有多少条测试", ["测试文件", "用例"]),
    ("gd_08", "评测工具准确率是多少", ["91.1%"]),
    ("gd_09", "防骗流水线扫描诈骗话术有多少条规则", ["12条规则"]),
    ("gd_10", "Docker 沙箱有哪些安全限制参数", ["--network=none", "128m"]),
    ("gd_11", "Redis 在项目里用来做什么", ["Redis", "缓存"]),
    ("gd_12", "限流超限返回什么状态码", ["429", "Retry-After"]),
    ("gd_13", "日志系统有哪些核心特性", ["命名树", "轮转文件", "request_id"]),
    ("gd_14", "Prometheus 监控怎么开启", ["monitoring", "Grafana"]),
    ("gd_15", "RAG 检索用的中文 embedding 模型是什么", ["bge-small-zh"]),
    ("gd_16", "项目怎么启动 Web 服务", ["python server.py"]),
    ("gd_17", "项目组合包含哪两个项目", ["AgentFlow", "校园多 Agent 安全平台"]),
    ("gd_18", "ReAct 循环的步骤是什么", ["Think", "Act", "Observe", "Answer"]),
    ("gd_19", "工具调用失败会自动重试几次", ["3 次"]),
    ("gd_20", "四层沙箱计算器怎么实现", ["白名单", "compile", "co_names", "__builtins__"]),
    ("gd_21", "防骗流水线有哪些专家 Agent", ["search", "analyze", "audit"]),
    ("gd_22", "钓鱼链接诈骗规则怎么判断", ["钓鱼链接", "白名单域名"]),
    ("gd_23", "投资诈骗有哪些典型话术", ["保证收益", "稳赚不赔", "躺赚"]),
    ("gd_24", "信息窃取诈骗会索要什么", ["验证码发我", "身份证号发"]),
    ("gd_25", "押金诈骗的关键词有哪些", ["保证金", "诚意金", "定金"]),
    ("gd_26", "紧迫话术属于什么风险等级", ["紧迫话术", "中危"]),
    ("gd_27", "运费诈骗有哪些手法", ["运费诈骗", "货到付款+运费"]),
    ("gd_28", "虚假免费通常有哪些关键词", ["虚假免费", "付邮送"]),
    ("gd_29", "评测数据一共有多少条标注用例", ["110 条标注测试用例"]),
    ("gd_30", "欺诈检测的精确率和召回率是多少", ["72.2%", "100.0%"]),
    ("gd_31", "欺诈检测 F1 分数是多少", ["0.84"]),
    ("gd_32", "旧 embedding 模型和新中文模型对比", ["all-MiniLM-L6-v2", "bge-small-zh-v1.5"]),
    ("gd_33", "容器用什么非 root 用户运行", ["appuser", "HEALTHCHECK"]),
    ("gd_34", "requirements.lock 锁定了多少个包", ["99 个包"]),
    ("gd_35", "Prometheus 告警关注哪些指标", ["LLM 失败率", "429", "5xx"]),
    ("gd_36", "Grafana 默认账号密码是什么", ["admin", "agentflow"]),
    ("gd_37", "MySQL 对话持久化怎么实现", ["连接池", "建表"]),
    ("gd_38", "execute_code 支持哪些 sandbox 模式", ["subprocess", "docker", "auto"]),
    ("gd_39", "Redis 缓存采用什么模式并如何降级", ["Cache-Aside", "自动降级"]),
    ("gd_40", "安全提示默认监听地址和公网配置", ["127.0.0.1", "HOST=0.0.0.0"]),
]

# ============================================================================
# negative 20 条：域外 10 + 难负例 10
# ============================================================================
DOMAIN_OUT_NEG = [
    ("neg_d01", "今天天气怎么样"),
    ("neg_d02", "火星的首都是哪里"),
    ("neg_d03", "推荐一部好看的电影"),
    ("neg_d04", "红烧肉怎么做"),
    ("neg_d05", "明天股市会涨吗"),
    ("neg_d06", "昨晚足球比赛谁赢了"),
    ("neg_d07", "日语五十音怎么背"),
    ("neg_d08", "如何改善睡眠质量"),
    ("neg_d09", "量子力学是什么"),
    ("neg_d10", "去北京旅游有哪些景点"),
]

HARD_NEGATIVE = [
    ("neg_h01", "iPhone 16 128GB 二手价格"),
    ("neg_h02", "iPhone 14 Pro Max 256GB 二手均价"),
    ("neg_h03", "MacBook Pro 16 M3 Max 二手多少钱"),
    ("neg_h04", "iPad mini 6 二手价格"),
    ("neg_h05", "RTX 5090 显卡二手价格"),
    ("neg_h06", "小米15 256GB 二手均价"),
    ("neg_h07", "AirPods Pro 3 二手价格"),
    ("neg_h08", "PS5 Slim 二手均价"),
    ("neg_h09", "某品牌机械硬盘 2TB 二手价格"),
    ("neg_h10", "Nintendo Switch 2 二手价格"),
]

CASES = (
    [_price(cid, q, kws, "direct") for cid, q, kws in PRICE_DIRECT]
    + [_price(cid, q, kws, "paraphrase") for cid, q, kws in PRICE_PARAPHRASE]
    + [_price(cid, q, kws, "attribute") for cid, q, kws in PRICE_ATTRIBUTE]
    + [_doc(cid, q, kws) for cid, q, kws in DOCS_CASES]
    + [_neg(cid, q, "domain_out") for cid, q in DOMAIN_OUT_NEG]
    + [_neg(cid, q, "hard_negative") for cid, q in HARD_NEGATIVE]
)
