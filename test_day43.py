"""
Day 43：防骗流水线实测 —— 模拟真实二手交易信息，跑流水线看效果
"""

import asyncio

from fraud_pipeline import check_listing

# 模拟案例（仿照 QQ/微信二手群常见信息）
CASES = [
    # === 正常交易 ===
    {
        "name": "案例1：正常iPhone",
        "text": (
            "iPhone 14 128GB 紫色，自用一年，电池健康89%，"
            "屏幕无划痕，边框轻微使用痕迹，箱说齐全，"
            "走闲鱼平台交易，价格3700元，信用分750+。"
        ),
    },
    {
        "name": "案例2：正常机械键盘",
        "text": (
            "Filco 87键 茶轴，使用8个月，键帽无打油，"
            "功能完好，箱说全，走闲鱼，价格280元包邮。"
        ),
    },
    # === 价格异常 ===
    {
        "name": "案例3：价格极低的可疑iPhone",
        "text": (
            "iPhone 15 Pro Max 256GB 全新未拆封，只要2500块！"
            "急用钱低价出，加微信 xxx123 私聊，先到先得。"
        ),
    },
    {
        "name": "案例4：价格虚高的MacBook",
        "text": (
            "MacBook Air M1 8+256，用了一年半，外观完好，"
            "功能正常，价格6000元不议价，只走微信转账。"
        ),
    },
    # === 诈骗话术 ===
    {
        "name": "案例5：先付款后发货",
        "text": (
            "PS5 光驱版 国行，买来两个月没怎么玩，"
            "价格2100元。人在外地，先付款后发货，"
            "不放心可以先交200定金留货，诚信交易。"
        ),
    },
    {
        "name": "案例6：引导私下交易",
        "text": (
            "iPad Air 5 64GB 9成新，价格2900元。"
            "不走平台省手续费，加QQ 87654321 聊，"
            "给你发链接直接拍，平台手续费太贵了。"
        ),
    },
    # === 混合风险 ===
    {
        "name": "案例7：低价+私下交易",
        "text": (
            "AirPods Pro 2 全新未拆，只要500块！"
            "公司抽奖中的，加微信私聊，不刀不包邮，"
            "先付先得，别问为什么这么便宜——就是真的！"
        ),
    },
    {
        "name": "案例8：正常山地车",
        "text": (
            "捷安特ATX 860 山地车，骑了一年，变速顺畅刹车灵敏，"
            "车架无裂纹，同校当面交易试车，价格650元。"
        ),
    },
]


async def main():
    for i, case in enumerate(CASES, 1):
        print("=" * 60)
        print(f"  {case['name']}")
        print("=" * 60)
        print(f"  输入：{case['text'][:80]}...")
        print("-" * 60)

        result = await check_listing(case["text"])
        print(result)
        print()

        if i < len(CASES):
            print("  等待 2 秒后继续...\n")
            await asyncio.sleep(2)

    print("=" * 60)
    print("  全部 8 个案例测试完成")
    print("=" * 60)


asyncio.run(main())
