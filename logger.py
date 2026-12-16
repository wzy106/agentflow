"""
Day 25：日志系统 —— 从 print 到正规军
========================================
print 的四宗罪：没有级别、没有时间戳、只去终端（关掉就丢）、没法一键关闭。
logging 标准库四大组件一次解决：
  Logger    → 日志的"入口"，代码里调 logger.info(...) 的对象
  Handler   → 日志的"出口"，决定写到哪（终端？文件？网络？）
  Formatter → 日志的"排版"，决定每行长什么样（时间/级别/模块名/内容）
  Level     → 日志的"门槛"，低于门槛的直接丢弃（DEBUG < INFO < WARNING < ERROR < CRITICAL）

一条日志的完整旅程：
  logger.info("xxx")
    → 过 Logger 的级别门槛（不够级别？丢弃）
    → 交给挂在 Logger 上的每个 Handler
    → 每个 Handler 用自己的 Formatter 排版
    → 各自输出（StreamHandler → 终端；RotatingFileHandler → logs/agent.log）
"""

import contextvars
import logging
import os
from logging.handlers import RotatingFileHandler

# logging          → 标准库，零安装
# RotatingFileHandler → 会"轮转"的文件出口：文件写满自动换新的，防止占满硬盘
from config import config

# ========== 请求级追踪 ID（一次请求的所有日志共享同一个 rid） ==========
# contextvars 是"协程安全的全局变量"——每个 asyncio 任务/线程看到自己那份：
# server 的日志中间件给请求 set 一个随机 rid，下游所有 logger 自动带上，
# 并发几十条 SSE 时也能把同一次请求的日志串成一条链。
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    """给每条日志记录挂上当前请求的 request_id（format 里用 %(request_id)s）"""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


# ========== 项目专属的根 logger 名字 ==========
# 为什么叫 "agent" 而不用 logging 的全局 root？
#   全局 root 是所有第三方库共享的——接管它会把 httpx、sentence_transformers
#   的内部日志全部混进来，噪音淹没自己的日志。
#   用 "agent" 命名一棵自己的树：agent、agent.tools、agent.rag ...
#   handler 只挂在树根上，子 logger 的日志靠"向上传播"自动汇聚到根。
_ROOT_NAME = "agent"


def setup_logging(force: bool = False) -> logging.Logger:
    """配置项目日志——终端 + 文件双输出。多次调用安全（幂等）。

    force=True 时强制重建 handler——测试里改了 config.log_dir 后用它刷新。
    """
    root = logging.getLogger(_ROOT_NAME)
    # logging.getLogger(名字) 是"仓库模式"：同名永远返回同一个对象。
    # 任何文件里 getLogger("agent") 拿到的都是这一个——这就是全局配置一次就够的原因。

    # ====== 幂等保护：已经配置过就直接返回 ======
    # 没有这层保护的后果：setup_logging() 被调两次 → 挂 4 个 handler
    # → 每条日志打两遍。这是 logging 新手第一大坑。
    if root.handlers and not force:
        return root
    for h in root.handlers:
        h.close()
        # close() 必须调！只 clear() 不 close() 的话文件句柄还开着——
        # Windows 上旧的 agent.log 会被锁住，删不掉也挪不动。
    root.handlers.clear()

    # ====== 级别门槛 ======
    root.setLevel(config.log_level.upper())
    # .upper()：容错——.env 里写 "info" 小写也能认。
    # setLevel 接受字符串（"INFO"）或常量（logging.INFO），内部自动转换。

    # ====== 排版格式（两个出口共用一份） ======
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] [%(request_id)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # %(asctime)s    → 时间：2026-07-15 10:30:00
    # %(levelname)s  → 级别：INFO / WARNING / ERROR
    # %(request_id)s → 请求追踪 ID（无请求上下文时是 "-"）——并发日志按请求串联
    # %(name)s       → 谁打的：agent.tools / agent.rag（一眼定位到模块）
    # %(message)s    → 日志内容本身
    # 效果：2026-07-15 10:30:00 [WARNING] [a1b2c3d4] agent.tools: 工具 web_search 第 1 次失败...

    rid_filter = RequestIdFilter()

    # ====== 出口 1：终端（开发时肉眼看） ======
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    console.addFilter(rid_filter)
    root.addHandler(console)

    # ====== 出口 2：文件（留档，出问题回头查） ======
    os.makedirs(config.log_dir, exist_ok=True)
    file_handler = RotatingFileHandler(
        os.path.join(config.log_dir, "agent.log"),
        maxBytes=config.log_max_bytes,  # 单文件上限（默认 5MB）
        backupCount=config.log_backup_count,  # 保留几个旧文件（默认 3）
        encoding="utf-8",
        # encoding 必须显式写 utf-8！Windows 默认 GBK——
        # 不写的话中文日志在别的机器上打开就是乱码。
    )
    file_handler.setFormatter(fmt)
    file_handler.addFilter(rid_filter)
    root.addHandler(file_handler)
    # 轮转过程：agent.log 写到 5MB
    #   → agent.log 改名 agent.log.1（旧的 .1 变 .2，.2 变 .3，.3 删除）
    #   → 新建空的 agent.log 继续写
    # 最坏情况占硬盘 = 5MB × (1 + 3) = 20MB，永远不会撑爆。

    return root


def get_logger(name: str = "") -> logging.Logger:
    """各模块获取自己的 logger——用法：logger = get_logger(__name__)

    __name__ 是模块名（如 "tools"），拼成 "agent.tools" 挂到 agent 树下。
    点号是 logging 的层级分隔符：agent.tools 的日志会自动向上传播给 agent，
    agent 上挂的两个 handler 负责输出——子 logger 自己不用挂任何 handler。
    """
    setup_logging()
    # 懒初始化：第一个调 get_logger 的模块顺手完成全局配置。
    # 幂等保护保证之后 999 次调用都只是"确认已配置"，纳秒级开销。
    return logging.getLogger(f"{_ROOT_NAME}.{name}" if name else _ROOT_NAME)


# ====== Q&A 问答笔记 ======
#
# Q1: 为什么不直接用 print？
# A1: 四宗罪：
#     ① 没有级别——上线后想只看错误？做不到，要么全打要么全删。
#     ② 没有上下文——不知道几点打的、哪个模块打的。
#     ③ 只去终端——终端一关历史全丢，半夜的报错早上看不到。
#     ④ 没法统一开关——散落 50 个 print，想关得改 50 处。
#     logging 一行 LOG_LEVEL=ERROR 就能全局静音低级别日志。
#
# Q2: Logger / Handler / Formatter / Level 各自负责什么？
# A2: Logger = 入口（代码里调用的对象），Handler = 出口（写到哪），
#     Formatter = 排版（长什么样），Level = 门槛（打不打）。
#     一个 Logger 可以挂多个 Handler——本项目挂 2 个：终端 + 文件，
#     所以每条日志同时出现在两个地方。
#
# Q3: logging.getLogger("agent") 每次调用会新建对象吗？
# A3: 不会。logging 内部维护一个全局字典 {名字: Logger 对象}——
#     同名永远返回同一个实例（和 config.py 的单例是一个思路）。
#     所以 tools.py 和 rag.py 各自 getLogger 拿到的是同一棵树上的节点。
#
# Q4: "agent.tools" 里的点号有什么魔法？
# A4: 点号 = 父子关系。agent.tools 的父亲是 agent。
#     子 logger 的日志默认"向上传播"（propagate=True）——
#     自己没有 handler 没关系，传给父亲，父亲的 handler 负责输出。
#     好处：handler 只配置一处（树根），全项目模块共享。
#
# Q5: 为什么不给 logging 的全局 root 挂 handler？
# A5: 全局 root 是所有库共享的树根。给它挂 handler 后，
#     httpx / sentence_transformers / faiss 内部的日志全会冒出来。
#     用自己的 "agent" 树 → 只有自己项目的日志，干净。
#     另一个好处：pytest 的 caplog 把临时 handler 挂在全局 root 上，
#     我们保持 propagate=True，日志会一路传到全局 root——caplog 能抓到，测试好写。
#
# Q6: 幂等保护 if root.handlers 防的是什么？
# A6: 重复挂 handler。场景：server.py 和 agent.py 都 import logger，
#     如果 setup_logging 每次都无脑 addHandler，就挂了 4 个出口，
#     每条日志打两遍。判断"已有 handler 就返回"一劳永逸。
#
# Q7: RotatingFileHandler 的轮转是怎么发生的？
# A7: 每次写日志前检查文件大小，超过 maxBytes 就执行改名链：
#     agent.log.2 → agent.log.3（原 .3 被删）
#     agent.log.1 → agent.log.2
#     agent.log   → agent.log.1
#     新建 agent.log 继续写。全程自动，代码无感知。
#     另一个兄弟 TimedRotatingFileHandler 按时间轮转（每天一个文件），
#     生产环境更常用后者——按天查日志更符合运维习惯。
#
# Q8: logger.info("工具 %s 成功", name) 为什么用 %s 而不是 f-string？
# A8: 惰性求值。f"工具 {name} 成功" 无论日志打不打都先把字符串拼好——
#     级别不够被丢弃时白拼了。%s 风格把拼接推迟到"确定要输出"之后，
#     被丢弃的日志零成本。DEBUG 日志大量存在时差距明显。
#     （这也是 pylint 的 W1203 规则：logging 不建议用 f-string。）
#
# Q9: 日志级别怎么选？
# A9: 本项目的口径（也是业界通用口径）：
#     DEBUG   → 排障细节：工具入参、检索命中数。平时不看，出问题才开。
#     INFO    → 正常里程碑：服务启动、LLM 调用成功、每个 ReAct step。
#     WARNING → 出了问题但自救了：模型降级、工具重试、401 拒绝。
#     ERROR   → 功能失效：所有模型全挂、工具重试 3 次仍失败。
#     CRITICAL→ 整个服务要死了（本项目暂时用不到）。
#
# Q10: 和 uvicorn 自带的日志什么关系？
# A10: uvicorn 有自己的 logger（uvicorn.access 打请求行、uvicorn.error 打启动/错误）。
#      我们在 server.py 里 access_log=False 关掉它的请求日志，
#      用自己的 log_middleware 打——因为自己打能带耗时（ms），字段更全。
#      uvicorn.error 保留——启动信息让它自己打，不冲突。
