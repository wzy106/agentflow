"""
price_compare.py 单元测试 —— 比价逻辑 + 偏离预警
"""


class TestExtractMarketPrice:
    """_extract_market_price() 正则提取"""

    def test_extract_chinese_colon(self):
        from price_compare import _extract_market_price

        results = ["市场均价：3500-4200元\n成色影响：9成新接近上限"]
        r = _extract_market_price(results)
        assert r == (3500.0, 4200.0)

    def test_extract_english_colon(self):
        from price_compare import _extract_market_price

        results = ["市场均价: 1000-1300元\n备注：矿卡重灾区"]
        r = _extract_market_price(results)
        assert r == (1000.0, 1300.0)

    def test_extract_tilde_separator(self):
        from price_compare import _extract_market_price

        results = ["商品：RTX 4060 二手\n市场均价：1600~2000元"]
        r = _extract_market_price(results)
        assert r == (1600.0, 2000.0)

    def test_extract_from_first_valid_result(self):
        from price_compare import _extract_market_price

        results = [
            "无价格信息的摘要...",
            "市场均价：500-900元\n备注：校园常见二手",
            "市场均价：2000-3000元",  # 不应该取这条
        ]
        r = _extract_market_price(results)
        assert r == (500.0, 900.0)

    def test_no_match_returns_none(self):
        from price_compare import _extract_market_price

        results = ["这是一段没有价格信息的文本"]
        assert _extract_market_price(results) is None

    def test_empty_list_returns_none(self):
        from price_compare import _extract_market_price

        assert _extract_market_price([]) is None


class TestComparePriceNormal:
    """compare_price() —— 价格在正常范围内"""

    def test_price_in_range(self, clean_rag):
        from price_compare import compare_price

        clean_rag.ingest(
            "商品：iPhone 14 128GB 二手\n市场均价：3500-4200元\n成色影响：9成新接近上限",
            "测试数据",
        )
        result = compare_price("iPhone 14 128GB 二手", 3800.0)
        assert "正常范围" in result
        assert "高价预警" not in result
        assert "低价可疑" not in result

    def test_price_at_lower_bound(self, clean_rag):
        from price_compare import compare_price

        clean_rag.ingest(
            "商品：MacBook Air M1 二手\n市场均价：3800-4500元",
            "测试数据",
        )
        result = compare_price("MacBook Air M1", 3800.0)
        assert "正常范围" in result

    def test_price_at_upper_bound(self, clean_rag):
        from price_compare import compare_price

        clean_rag.ingest(
            "商品：iPad Air 5 二手\n市场均价：2800-3400元",
            "测试数据",
        )
        result = compare_price("iPad Air 5", 3400.0)
        assert "正常范围" in result


class TestComparePriceWarningHigh:
    """compare_price() —— 高价预警（报价远超市场均价）"""

    def test_price_50_percent_above(self, clean_rag):
        from price_compare import compare_price

        clean_rag.ingest(
            "商品：PS5 光驱版 二手游戏主机\n市场均价：2200-2800元\n成色影响：带手柄和游戏光盘可适当加价，注意检查光驱是否正常",
            "测试数据",
        )
        # 市场高 2800，报价 4500 → 偏离 (4500-2800)/2800 = 60.7%
        result = compare_price("PS5 光驱版 二手", 4500.0)
        assert "高价预警" in result
        assert "30%" in result or "61%" in result

    def test_price_35_percent_above(self, clean_rag):
        from price_compare import compare_price

        clean_rag.ingest(
            "商品：Nintendo Switch OLED 二手\n市场均价：1400-1700元",
            "测试数据",
        )
        # 市场高 1700，报价 2300 → 偏离 (2300-1700)/1700 = 35.3%
        result = compare_price("Switch OLED 二手", 2300.0)
        assert "高价预警" in result


class TestComparePriceWarningLow:
    """compare_price() —— 低价可疑（报价远低于市场均价）"""

    def test_price_50_percent_below(self, clean_rag):
        from price_compare import compare_price

        clean_rag.ingest(
            "商品：MacBook Pro 14 M1 Pro 二手\n市场均价：7500-8800元",
            "测试数据",
        )
        # 市场低 7500，报价 3000 → 偏离 (7500-3000)/7500 = 60%
        result = compare_price("MacBook Pro 14", 3000.0)
        assert "低价可疑" in result

    def test_price_40_percent_below(self, clean_rag):
        from price_compare import compare_price

        clean_rag.ingest(
            "商品：Sony A7M3 机身 二手\n市场均价：6500-7500元",
            "测试数据",
        )
        # 市场低 6500，报价 3500 → 偏离 (6500-3500)/6500 = 46.2%
        result = compare_price("Sony A7M3", 3500.0)
        assert "低价可疑" in result


class TestComparePriceNoData:
    """compare_price() —— RAG 无数据时"""

    def test_empty_rag(self, clean_rag):
        from price_compare import compare_price

        result = compare_price("不存在的商品", 1000.0)
        assert "未在知识库中找到" in result or "无法比价" in result

    def test_no_price_pattern_in_rag(self, clean_rag):
        from price_compare import compare_price

        clean_rag.ingest(
            "这是一段描述文字但没有市场均价信息的文档块。需要超过三十个字符才能被ingest保留下来确保测试有效。",
            "测试",
        )
        result = compare_price("描述文字 文档块", 500.0)
        assert "未解析到市场均价" in result


class TestComparePriceEdgeCases:
    """compare_price() —— 边界情况"""

    def test_zero_price(self, clean_rag):
        from price_compare import compare_price

        result = compare_price("任何商品", 0)
        assert "必须大于 0" in result

    def test_negative_price(self, clean_rag):
        from price_compare import compare_price

        result = compare_price("任何商品", -100.0)
        assert "必须大于 0" in result

    def test_slight_deviation_no_warning(self, clean_rag):
        from price_compare import compare_price

        clean_rag.ingest(
            "商品：小米14 256GB 二手\n市场均价：2500-3000元",
            "测试数据",
        )
        # 市场高 3000，报价 3500 → 偏离 (3500-3000)/3000 = 16.7%，不到 30%
        result = compare_price("小米14", 3500.0)
        assert "高价预警" not in result


class TestInputCoercionAndDirtyData:
    """价格类型容错 + 市场均价脏数据跳过"""

    def test_numeric_string_price_accepted(self, clean_rag):
        from price_compare import compare_price

        clean_rag.ingest(
            "商品：测试相机 128GB 二手 9成新\n市场均价：1000-2000元\n成色影响：全新可加价", "测试"
        )
        result = compare_price("测试相机 128GB 二手", "1500")
        assert "正常范围" in result

    def test_non_numeric_price_rejected(self):
        from price_compare import compare_price

        assert "必须是数字" in compare_price("测试商品", "很便宜")
        assert "必须是数字" in compare_price("测试商品", None)

    def test_nan_and_inf_price_rejected(self):
        from price_compare import compare_price

        assert "必须大于 0" in compare_price("测试商品", float("nan"))
        assert "必须大于 0" in compare_price("测试商品", float("inf"))

    def test_empty_item_rejected(self):
        from price_compare import compare_price

        assert "商品描述为空" in compare_price("   ", 100)

    def test_dirty_market_range_skipped(self):
        from price_compare import _extract_market_price

        # 0 元区间会导致除零、倒置区间会导致偏离方向错误 → 跳过取下一条
        results = ["市场均价：0-100元", "市场均价：5000-1000元", "市场均价：600-900元"]
        assert _extract_market_price(results) == (600.0, 900.0)


class TestFullListingQuery:
    """防骗快路径传整段二手描述当查询：价格/百分比/成色数字不能触发标识符误过滤"""

    def test_full_listing_still_matches_market_chunk(self, clean_rag):
        from price_compare import compare_price

        clean_rag.ingest(
            "商品：iPhone 14 128GB 二手\n市场均价：3500-4200元\n成色影响：9成新接近上限",
            "市场价",
        )
        listing = (
            "iPhone 14 128GB 9成新，电池健康92%，箱说齐全，无拆无修，"
            "走闲鱼平台交易，价格3800元。"
        )
        result = compare_price(listing, 3800.0)
        assert "未在知识库中找到" not in result
        assert "正常范围" in result
