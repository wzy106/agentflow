"""
Day 5：网络搜索工具
====================
使用 Bing RSS 接口搜索互联网，返回格式化的搜索结果。
不需要 API Key，只用 Python 标准库（urllib + xml），无第三方依赖。

版本变更（2026-08-08）：
- 原实现用 DuckDuckGo 的 ddgs 库，其底层实际请求 www.bing.com，
  国内网络环境请求被拦截/重定向返回 None → 工具永远"搜索失败"。
- 现改为 Bing 官方 RSS 接口（cn.bing.com/search?q=...&format=rss），
  国内可直连，返回标准 XML，解析简单且稳定。
- 函数签名、返回格式、异常兜底与旧版完全一致，上层零改动。
"""

# 响应大小上限：Bing RSS 正常只有几 KB，防止异常/被攻击时返回超大响应撑爆内存
_MAX_RESPONSE_BYTES = 200_000


def web_search(query: str, max_results: int = 3) -> str:
    #               ^^^^^^^^^^^  ^^^^^^^^^^^^^^^^^^^^^^^^
    #          参数：搜索关键词          参数：最多返回几条，默认 3
    #          : str = 传字符串          : int = 3 = 默认值（不传自动用 3）
    #                                              -> str = 返回值是字符串
    """搜索互联网（Bing RSS），返回结果摘要"""

    try:
        # ====== 函数内部 import：只有调用时才加载模块 ======
        import urllib.parse
        import urllib.request
        import xml.etree.ElementTree as ET

        # query 里的中文/空格要 URL 编码，否则 URL 里出现非法字符
        encoded = urllib.parse.quote(query)
        # 不带 UA 的话 Bing 会拒绝请求或返回反爬页
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
        }

        # ====== 域名兜底：cn 主用，www 备用 ======
        # 国内 cn.bing.com 可直连；网络环境变化时换 www 再试一次
        body = None
        last_err = None
        for host in ("cn.bing.com", "www.bing.com"):
            try:
                url = f"https://{host}/search?q={encoded}&format=rss"
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=8) as resp:
                    raw = resp.read()
                    if len(raw) > _MAX_RESPONSE_BYTES:
                        raw = raw[:_MAX_RESPONSE_BYTES]
                    body = raw.decode("utf-8", "ignore")
                break  # 成功拿到内容就跳出循环
            except Exception as e:
                last_err = e  # 记下这次失败，留给兜底报错
        if not body:
            return f"搜索失败：{last_err}"

        # ====== 解析 RSS（XML）=======
        # 结构：<rss><channel><item>...</item>...</channel></rss>
        # 每个 <item> 里依次有 <title>/<link>/<description>
        root = ET.fromstring(body)
        results = []
        for item in root.findall(".//item"):
            if len(results) >= max_results:
                break
            title = item.findtext("title") or ""
            link = item.findtext("link") or ""
            desc = (item.findtext("description") or "").strip()
            results.append(f"[{title}]\n{link}\n{desc}")

        # ====== 无结果处理 ======
        if not results:
            return "没有找到相关结果"

        # ====== join 拼接 ======
        # "\n\n".join(results)
        #   双换行（空一行）把所有结果拼成一个大字符串
        #   列表 [结果1, 结果2, 结果3]
        #   → "结果1\n\n结果2\n\n结果3"
        return "\n\n".join(results)

    except Exception as e:
        # Exception = Python 所有"普通错误"的总父类
        # as e = 把异常对象存到变量 e
        # {e} = f-string 把异常描述拼进返回信息
        return f"搜索失败：{e}"


# ====== 旧版（DuckDuckGo/ddgs）Q&A 笔记 ======
# 以下笔记对应历史实现，已与当前 Bing RSS 代码无关，保留作学习参考。
#
# Q1: max_results: int = 3 中的 = 3 是什么？
# A1: 默认值。调用时不传这个参数自动用 3：web_search("Python") → max_results=3
#
# Q2: ddgs.text(query, max_results=max_results) 为什么左边右边名字一样？
# A2: 巧合。左边是 API 定死的参数名，右边是你定义的变量。只是恰好同名，
#     实际上它们是两个不同的东西。可以写成 ddgs.text(query=keyword, max_results=limit)。
#
# Q3: 为什么 query 没写 query=query？
# A3: query 是第一个参数，位置天然对应 API 的第一个参数，可以省略参数名。
#     max_results 不是第二个位置参数，所以需要写参数名指定。
#
# Q4: results.append(f"[{r['title']}]...") 中的各部分是干嘛的？
# A4: .append() 往列表加元素。f-string 花括号里取字典值（r['title']）。
#     \n 是换行符。拼成"标题+换行+网址+换行+摘要"的格式。
#
# Q5: .join() 是什么？
# A5: 字符串方法。"分隔符".join(列表) 把列表元素拼成一个大字符串，
#     中间插入分隔符。"\n\n".join(results) 用空行隔开每条结果。
#
# Q6: Exception 和 as e 是什么？
# A6: Exception 是 Python 所有普通错误的总父类（除 Ctrl+C 外）。
#     as e 把捕获到的异常对象存到变量 e。{e} 把具体错误描述拼进返回信息。
#     except 从上到下匹配，ImportError 先匹配，其他错误走 Exception 兜底。
