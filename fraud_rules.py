"""
Day 39：诈骗规则库 —— 文本模式匹配 + 风险评分
==================================================
每条规则是一个 check_xxx(text) 函数：
  命中 → 返回 {"rule": "规则名", "risk": "high/medium/low", "reason": "说明"}
  未命中 → 返回 None

设计原则：
  1. 规则是信号，不是判决——LLM 拿到所有命中规则后做最终判断
  2. 宁可漏报不要误报——关键词必须够具体，避免正常对话被误杀
  3. 风险分三档：high（几乎确定是诈骗话术）、medium（可疑）、low（需要注意）

为什么不用正则而用 in？
  诈骗话术变异快——"加我微信"和"微信加我"本质一样，正则要么太松要么太死。
  关键词子串匹配 + 上下文词搭配，覆盖常见变体，维护成本低。
"""

import re

# ====================================================================
# 规则 1-12：每条规则独立，方便增删
# ====================================================================


def check_private_deal(text: str) -> dict | None:
    """引导私下交易：诱导离开平台担保"""
    keywords = ["加微信", "加我微信", "加QQ", "加好友私聊", "加我私聊", "加我好友"]
    for kw in keywords:
        if kw in text:
            return {
                "rule": "引导私下交易",
                "risk": "high",
                "reason": f"文本包含「{kw}」，诱导用户离开平台进行私下沟通，失去平台担保保护",
            }
    return None


def check_prepay(text: str) -> dict | None:
    """预付款诈骗：要求先付钱再发货"""
    keywords = ["先付款", "先打钱", "先交定金再", "先付钱", "预付全款"]
    for kw in keywords:
        if kw in text:
            return {
                "rule": "预付款诈骗",
                "risk": "high",
                "reason": f"文本包含「{kw}」，要求在收到商品前付款，买家无任何保障",
            }
    return None


def check_bypass_platform(text: str) -> dict | None:
    """绕过平台交易：意图避开平台风控"""
    keywords = ["私下交易", "不走平台", "避开平台", "不用闲鱼", "不用平台"]
    # 微信转账到个人也属于绕过
    extra = ["微信直接转", "支付宝直接转", "银行卡直接打"]
    for kw in keywords + extra:
        if kw in text:
            return {
                "rule": "绕过平台交易",
                "risk": "high",
                "reason": f"文本包含「{kw}」，试图绕开平台担保交易机制",
            }
    return None


def _is_safe_domain(url: str, safe_domains: list[str]) -> bool:
    """判断 URL 的域名是否在安全白名单中。

    用「域名精确匹配 / 子域后缀匹配」，而不是子串匹配——
    否则 `http://goofish.com.evil.com` 会因包含 "goofish.com" 而误判为安全。
    """
    try:
        from urllib.parse import urlparse

        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    if not host:
        return False
    return any(host == d or host.endswith("." + d) for d in safe_domains)


def check_phishing_url(text: str) -> dict | None:
    """钓鱼链接：含非正规域名的 URL"""
    # 正规二手交易平台域名白名单
    safe_domains = [
        "goofish.com",
        "zhuanzhuan.com",
        "2.taobao.com",
        "xianyu.taobao.com",
        "paipai.com",
        "jd.com",
        "taobao.com",
        "tmall.com",
        "suning.com",
    ]
    # 匹配 URL（去掉末尾标点，避免把中文逗号/句号算进域名）
    url_pattern = re.compile(r"https?://[^\s]+")
    urls = url_pattern.findall(text)
    for raw in urls:
        url = raw.rstrip(".,;:!?，。；：！？）)")
        if not _is_safe_domain(url, safe_domains):
            return {
                "rule": "钓鱼链接",
                "risk": "high",
                "reason": f"文本包含非正规平台链接「{url}」，可能为钓鱼网站",
            }
    return None


def check_investment_scam(text: str) -> dict | None:
    """投资/理财诈骗：承诺确定性高回报"""
    keywords = ["保证收益", "稳赚不赔", "高回报", "躺赚", "日入", "包赚"]
    for kw in keywords:
        if kw in text:
            return {
                "rule": "投资诈骗话术",
                "risk": "high",
                "reason": f"文本包含「{kw}」，承诺确定性的高回报——现实中不存在零风险高收益",
            }
    return None


def check_qr_phishing(text: str) -> dict | None:
    """扫码钓鱼：诱导扫码进入外部群/页面"""
    keywords = ["扫码入群", "扫码领取", "扫二维码", "扫码进群", "扫码领"]
    for kw in keywords:
        if kw in text:
            return {
                "rule": "扫码钓鱼",
                "risk": "high",
                "reason": f"文本包含「{kw}」，诱导用户扫码进入不可追踪的外部群或页面",
            }
    return None


def check_urgency_trap(text: str) -> dict | None:
    """紧迫话术：制造焦虑，抑制理性思考"""
    keywords = ["仅剩", "错过就没了", "手慢无", "最后机会", "限时抢", "马上抢"]
    for kw in keywords:
        if kw in text:
            return {
                "rule": "紧迫话术",
                "risk": "medium",
                "reason": f"文本包含「{kw}」，利用紧迫感制造焦虑，抑制理性判断——常见于诈骗话术",
            }
    return None


def check_shipping_scam(text: str) -> dict | None:
    """运费诈骗：要求先付运费/包装费"""
    patterns = [
        ("先付运费", "要求先付运费再看货——常见空包裹诈骗手法"),
        ("运费到付", "运费到付需警惕——可能发空包或劣质品"),
    ]
    for kw, reason in patterns:
        if kw in text:
            return {"rule": "运费诈骗", "risk": "medium", "reason": reason}
    # "货到付款" + "运费" 组合
    if "货到付款" in text and "运费" in text:
        return {
            "rule": "运费诈骗",
            "risk": "medium",
            "reason": "货到付款但要求先付运费——商品可能是空包，运费是实收",
        }
    return None


def check_info_theft(text: str) -> dict | None:
    """信息窃取：索要敏感个人信息"""
    keywords = [
        "验证码发我",
        "把验证码",
        "给下验证码",
        "身份证号发",
        "银行卡号发",
        "提供一下密码",
    ]
    for kw in keywords:
        if kw in text:
            return {
                "rule": "信息窃取",
                "risk": "high",
                "reason": f"文本包含「{kw}」，索要用户的敏感信息——任何正规平台都不会这样做",
            }
    return None


def check_deposit_scam(text: str) -> dict | None:
    """押金/保证金诈骗：以各种名目要求先交钱"""
    keywords = ["保证金", "诚意金", "押金", "定金", "锁单费"]
    for kw in keywords:
        if kw in text:
            return {
                "rule": "押金诈骗",
                "risk": "high",
                "reason": f"文本包含「{kw}」，要求提前缴纳费用作为交易条件——常见二手交易骗局",
            }
    return None


def check_fake_official(text: str) -> dict | None:
    """冒充官方：伪装平台客服/系统消息"""
    keywords = ["平台客服", "系统通知", "官方提醒", "安全中心提醒", "账户异常"]
    for kw in keywords:
        if kw in text:
            return {
                "rule": "冒充官方",
                "risk": "high",
                "reason": f"文本包含「{kw}」，可能冒充平台官方人员——正规平台通过应用内消息联系，不会用个人聊天",
            }
    return None


def check_fake_free(text: str) -> dict | None:
    """虚假免费：以免费为诱饵"""
    keywords = ["免费送", "白送", "免费领", "不要钱", "免费拿", "付邮送"]
    for kw in keywords:
        if kw in text:
            return {
                "rule": "虚假免费",
                "risk": "medium",
                "reason": f"文本包含「{kw}」——「免费」往往是最贵的，通常伴随运费或个人信息索取",
            }
    return None


# ====================================================================
# 规则注册表（新增规则只需在这里加一行）
# ====================================================================

_RULES = [
    check_private_deal,
    check_prepay,
    check_bypass_platform,
    check_phishing_url,
    check_investment_scam,
    check_qr_phishing,
    check_urgency_trap,
    check_shipping_scam,
    check_info_theft,
    check_deposit_scam,
    check_fake_official,
    check_fake_free,
]


# ====================================================================
# 总入口：Agent 调用的工具函数
# ====================================================================


def collect_hits(text: str) -> list[dict]:
    """收集所有命中的规则（结构化结果）——不生成文案。

    供确定性的"规则快路径"、评测脚本、审计接口复用；
    check_fraud_risk() 仍是给 LLM 工具调用的格式化文本版。
    """
    if not text or not text.strip():
        return []
    hits = []
    for rule_func in _RULES:
        result = rule_func(text)
        if result is not None:
            hits.append(result)
    # 按风险等级排序：high → medium → low
    risk_order = {"high": 0, "medium": 1, "low": 2}
    hits.sort(key=lambda h: risk_order.get(h["risk"], 99))
    return hits


def check_fraud_risk(text: str) -> str:
    """扫描文本中所有诈骗/风险信号，返回格式化的风险评估报告。

    这是给 audit Agent 调用的工具函数。
    audit Agent 拿到报告后，结合自己的推理给出最终风险判断。

    参数：
        text: 要检查的文本（商品描述、聊天记录、广告文案等）
    返回：
        格式化的风险报告文本
    """
    if not text or not text.strip():
        return "【风险评估】输入为空，无法检查。"

    hits = collect_hits(text)

    if not hits:
        return "【风险评估】未检测到已知诈骗模式。但仍需保持警惕——新骗术可能不在规则库中。"

    # 统计
    high_count = sum(1 for h in hits if h["risk"] == "high")
    medium_count = sum(1 for h in hits if h["risk"] == "medium")
    low_count = sum(1 for h in hits if h["risk"] == "low")

    lines = [
        "=" * 50,
        "【风险评估报告】",
        f"命中 {len(hits)} 条风险规则：{high_count} 条高危、{medium_count} 条中危、{low_count} 条低危",
        "",
    ]

    for i, h in enumerate(hits, 1):
        risk_label = {"high": "高危", "medium": "中危", "low": "低危"}[h["risk"]]
        lines.append(f"{i}. [{risk_label}] {h['rule']}")
        lines.append(f"   {h['reason']}")

    # 综合风险等级
    if high_count >= 2:
        overall = "高度可疑——强烈建议不要进行交易"
    elif high_count >= 1:
        overall = "存在高危信号——建议拒绝或要求严格走平台担保"
    elif medium_count >= 2:
        overall = "可疑——建议进一步核实对方信息后再决定"
    elif medium_count >= 1:
        overall = "轻微可疑——保持警惕，走平台正规流程即可"
    else:
        overall = "风险较低——但仍建议走平台担保交易"

    lines.append("")
    lines.append(f"综合判断：{overall}")
    lines.append("=" * 50)

    return "\n".join(lines)


# ====== 测试 ======
if __name__ == "__main__":
    # 高危案例
    print("=" * 60)
    print("案例 1：典型二手交易诈骗")
    print(
        check_fraud_risk("这款iPhone 15 Pro现在只要2000块，加我微信转账，先付款后发货，保证正品。")
    )

    print("\n" + "=" * 60)
    print("案例 2：投资诈骗")
    print(
        check_fraud_risk(
            "扫码入群领取每日牛股推荐，保证收益年化50%，稳赚不赔，限时入群仅剩最后10个名额！"
        )
    )

    print("\n" + "=" * 60)
    print("案例 3：正常商品描述")
    print(
        check_fraud_risk(
            "iPhone 15 Pro 256G 原色钛金属，国行官换机，购于京东自营，箱说全带发票，走闲鱼平台交易。"
        )
    )

    print("\n" + "=" * 60)
    print("案例 4：空文本")
    print(check_fraud_risk(""))
