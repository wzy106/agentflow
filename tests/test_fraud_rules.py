"""
fraud_rules.py 单元测试 —— 每条规则的正例、负例 + 总入口
"""

# ====================================================================
# 12 条规则的独立测试：每条至少测 1 个正例（应命中）和 1 个负例（不应命中）
# ====================================================================


class TestCheckPrivateDeal:
    def test_hit_wechat(self):
        from fraud_rules import check_private_deal

        result = check_private_deal("加我微信聊，给你最低价")
        assert result is not None
        assert result["risk"] == "high"
        assert "微信" in result["reason"]

    def test_hit_qq(self):
        from fraud_rules import check_private_deal

        result = check_private_deal("加QQ私聊，价格好商量")
        assert result is not None
        assert result["risk"] == "high"

    def test_miss_normal(self):
        from fraud_rules import check_private_deal

        result = check_private_deal("走闲鱼平台交易，大家都放心")
        assert result is None


class TestCheckPrepay:
    def test_hit(self):
        from fraud_rules import check_prepay

        result = check_prepay("先付款后发货，信得过就来")
        assert result is not None
        assert result["risk"] == "high"

    def test_miss(self):
        from fraud_rules import check_prepay

        result = check_prepay("货到付款，当面验货")
        assert result is None


class TestCheckBypassPlatform:
    def test_hit(self):
        from fraud_rules import check_bypass_platform

        result = check_bypass_platform("我们不走平台，私下交易省手续费")
        assert result is not None
        assert result["risk"] == "high"

    def test_hit_direct_transfer(self):
        from fraud_rules import check_bypass_platform

        result = check_bypass_platform("微信直接转给我就行")
        assert result is not None

    def test_miss(self):
        from fraud_rules import check_bypass_platform

        result = check_bypass_platform("走平台担保交易，双方都有保障")
        assert result is None


class TestCheckPhishingUrl:
    def test_hit_non_safe_domain(self):
        from fraud_rules import check_phishing_url

        result = check_phishing_url("点这个链接抢购 http://fake-xianyu.com/item/123")
        assert result is not None
        assert result["risk"] == "high"

    def test_miss_safe_domain(self):
        from fraud_rules import check_phishing_url

        result = check_phishing_url("在闲鱼上发布了 https://goofish.com/item/123")
        assert result is None

    def test_miss_no_url(self):
        from fraud_rules import check_phishing_url

        result = check_phishing_url("没有链接的普通文本")
        assert result is None

    def test_domain_suffix_spoof_detected(self):
        """域名后缀伪造：goofish.com.evil.com 必须判为钓鱼——
        不能因为 URL 里含有 'goofish.com' 子串就放行"""
        from fraud_rules import check_phishing_url

        result = check_phishing_url("点这个 http://goofish.com.evil.com/pay 便宜出")
        assert result is not None
        assert result["risk"] == "high"

    def test_safe_subdomain_allowed(self):
        """安全的子域名仍应放行"""
        from fraud_rules import check_phishing_url

        result = check_phishing_url("https://item.goofish.com/123 在闲鱼官方链接")
        assert result is None


class TestCheckInvestmentScam:
    def test_hit(self):
        from fraud_rules import check_investment_scam

        result = check_investment_scam("保证收益年化50%，稳赚不赔！")
        assert result is not None
        assert result["risk"] == "high"

    def test_miss(self):
        from fraud_rules import check_investment_scam

        result = check_investment_scam("这个理财产品历史收益表现不错")
        assert result is None


class TestCheckQRPhishing:
    def test_hit(self):
        from fraud_rules import check_qr_phishing

        result = check_qr_phishing("扫码入群领取新人红包！")
        assert result is not None
        assert result["risk"] == "high"

    def test_miss(self):
        from fraud_rules import check_qr_phishing

        result = check_qr_phishing("用闲鱼扫一扫功能查看商品详情")
        assert result is None


class TestCheckUrgencyTrap:
    def test_hit(self):
        from fraud_rules import check_urgency_trap

        result = check_urgency_trap("仅剩最后3件，错过就没了！")
        assert result is not None
        assert result["risk"] == "medium"

    def test_miss(self):
        from fraud_rules import check_urgency_trap

        result = check_urgency_trap("商品库存充足，欢迎随时下单")
        assert result is None


class TestCheckShippingScam:
    def test_hit_prepay_shipping(self):
        from fraud_rules import check_shipping_scam

        result = check_shipping_scam("先付运费，收到了再付尾款")
        assert result is not None

    def test_miss(self):
        from fraud_rules import check_shipping_scam

        result = check_shipping_scam("全国包邮，顺丰发货")
        assert result is None


class TestCheckInfoTheft:
    def test_hit(self):
        from fraud_rules import check_info_theft

        result = check_info_theft("把验证码发我一下，系统需要验证")
        assert result is not None
        assert result["risk"] == "high"

    def test_miss(self):
        from fraud_rules import check_info_theft

        result = check_info_theft("请确认收货地址是否正确")
        assert result is None


class TestCheckDepositScam:
    def test_hit(self):
        from fraud_rules import check_deposit_scam

        result = check_deposit_scam("需要先交200保证金，交易完退还")
        assert result is not None
        assert result["risk"] == "high"

    def test_miss(self):
        from fraud_rules import check_deposit_scam

        result = check_deposit_scam("价格已经是最低了，诚心要可以小刀")
        assert result is None


class TestCheckFakeOfficial:
    def test_hit(self):
        from fraud_rules import check_fake_official

        result = check_fake_official("平台客服通知：您的账户存在异常，请点击链接处理")
        assert result is not None
        assert result["risk"] == "high"

    def test_miss(self):
        from fraud_rules import check_fake_official

        result = check_fake_official("有问题可以联系平台在线客服")
        assert result is None


class TestCheckFakeFree:
    def test_hit(self):
        from fraud_rules import check_fake_free

        result = check_fake_free("免费送全新未拆封耳机，付邮即可")
        assert result is not None
        assert result["risk"] == "medium"

    def test_miss(self):
        from fraud_rules import check_fake_free

        result = check_fake_free("价格实惠，性价比很高")
        assert result is None


# ====================================================================
# check_fraud_risk 总入口
# ====================================================================


class TestCheckFraudRisk:
    def test_multiple_rules_hit(self):
        from fraud_rules import check_fraud_risk

        text = "加我微信转账，先付款后发货，稳赚不赔，扫码入群领福利！"
        result = check_fraud_risk(text)
        assert "风险评估报告" in result
        assert "高危" in result
        # 至少命中 3 条：私下交易 + 预付款 + 投资诈骗 + 扫码钓鱼
        hit_count = result.count("[高危]") + result.count("[中危]") + result.count("[低危]")
        assert hit_count >= 3

    def test_no_risk(self):
        from fraud_rules import check_fraud_risk

        result = check_fraud_risk("iPhone 15 Pro 走闲鱼平台交易，面交验货。")
        assert "未检测到已知诈骗模式" in result

    def test_empty_text(self):
        from fraud_rules import check_fraud_risk

        result = check_fraud_risk("")
        assert "输入为空" in result

    def test_whitespace_only(self):
        from fraud_rules import check_fraud_risk

        result = check_fraud_risk("   ")
        assert "输入为空" in result

    def test_high_risk_overall_judgment(self):
        from fraud_rules import check_fraud_risk

        text = "加我微信先付款，保证稳赚不赔高回报！"
        result = check_fraud_risk(text)
        assert "高度可疑" in result or "存在高危信号" in result

    def test_medium_risk_without_high(self):
        from fraud_rules import check_fraud_risk

        text = "仅剩最后3件错过就没了，付邮免费送！"
        result = check_fraud_risk(text)
        assert "可疑" in result or "风险较低" in result or "轻微可疑" in result


# ====================================================================
# 规则注册表完整性
# ====================================================================


class TestRulesRegistry:
    def test_all_12_rules_registered(self):
        from fraud_rules import _RULES

        assert len(_RULES) == 12

    def test_each_rule_is_callable(self):
        from fraud_rules import _RULES

        for rule_func in _RULES:
            assert callable(rule_func)

    def test_each_rule_returns_none_or_dict(self):
        from fraud_rules import _RULES

        for rule_func in _RULES:
            # 正常文本应该返回 None
            result = rule_func("这是一段正常的商品描述文本。")
            assert result is None or isinstance(result, dict)
            if result is not None:
                assert "rule" in result
                assert "risk" in result
                assert "reason" in result
                assert result["risk"] in ("high", "medium", "low")
