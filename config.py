"""
Day 20：统一配置管理 —— 一处改，处处生效
============================================

环境变量的完整链路（从硬盘到代码）：
  .env 文件（纯文本，硬盘）
    → load_dotenv() 打开文件 + 逐行解析 key=value + 注入 os.environ
    → os.getenv("KEY") 从内存字典取值
    → Config 类属性（集中整理 + 类型转换）
    → 其他模块通过 from config import config 使用

为什么 os.getenv() 全写在 config.py 而不是散落各处？
  1. Python import 顺序：config.py 最先被导入，load_dotenv() 最先执行，保证后续代码拿到值
  2. 单点真理：默认值、类型转换（int/float）集中管理，改一处全局生效
  3. IDE 友好：config.xxx 有自动补全，不用记环境变量名

为什么 .env 文件名能生效？
  python-dotenv 库在 load_dotenv() 里硬编码了默认名 ".env"：
    dotenv_path = ".env"   →   open(dotenv_path)   →   逐行 key=value 解析
  没有黑魔法——就是 open() 读普通文本文件。换成 load_dotenv(".env.prod") 也能跑。
  ".env" 只是社区约定（类似 .gitignore / Dockerfile），不是操作系统强制的。

为什么环境变量名全大写（OPENAI_API_KEY 而不是 openai_api_key）？
  POSIX 标准 + Unix 几十年传统。$PATH、$HOME 全大写，后人跟着写。
  Python 不强制大小写，但全大写约定让所有人一眼看出"这是环境变量"。
  Docker / K8s / CI/CD 也遵循此约定，统一风格避免额外映射。
"""

import logging
import os

from dotenv import load_dotenv

# config.py 用标准库 logging 打警告（不用项目的 logger 模块——避免循环导入）
_logger = logging.getLogger("config")


def _get_int(key: str, default: str) -> int:
    """读取整数环境变量，非法值回退默认并告警（MAX_STEPS=abc 不再导致 import 崩溃）"""
    raw = os.getenv(key, default)
    try:
        return int(raw)
    except (TypeError, ValueError):
        _logger.warning("环境变量 %s 不是合法整数（%r），已回退默认值 %s", key, raw, default)
        return int(default)


def _get_float(key: str, default: str) -> float:
    """读取浮点环境变量，非法值回退默认并告警"""
    raw = os.getenv(key, default)
    try:
        return float(raw)
    except (TypeError, ValueError):
        _logger.warning("环境变量 %s 不是合法数字（%r），已回退默认值 %s", key, raw, default)
        return float(default)


# ========== 第 1 步：把 .env 文件内容加载到 os.environ ==========
# load_dotenv() 内部做的事：
#   1. 找到 .env 文件（默认当前目录）
#   2. open() 打开，当普通文本逐行读
#   3. 按 = 号切分成 key 和 value
#   4. os.environ[key] = value  —— 注入进程环境变量字典
# 此后 os.getenv("KEY") 就能读到 .env 里的值了。
load_dotenv()


class Config:
    """统一管理所有配置。

    每条配置的写入/读取路径：
      .env 文件（硬盘）→ load_dotenv() → os.environ（内存）→ os.getenv() → Config 属性

    os.getenv("KEY", "默认值") 的参数：
      第 1 个参数：环境变量名（查 os.environ 字典的键）
      第 2 个参数：找不到时返回的默认值（不传则返回 None）
      返回值永远是 str，需要数字时用 int() / float() 包一层。
    """

    # ========== LLM 配置 ==========
    # llm_provider 目前是预留字段——未来可做条件逻辑（如 if provider == "ollama": ...）
    llm_provider = os.getenv("LLM_PROVIDER", "ollama")
    api_key = os.getenv("OPENAI_API_KEY", "ollama")
    base_url = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")

    primary_model = os.getenv("OPENAI_MODEL", "qwen2.5:3b")
    backup_model = os.getenv("BACKUP_MODEL", "deepseek-r1:7b")

    # ========== Agent 配置 ==========
    max_steps = _get_int("MAX_STEPS", "10")
    temperature = _get_float("TEMPERATURE", "0.7")
    max_tokens = _get_int("MAX_TOKENS", "4096")
    # LLM 单次调用超时（秒）——模型卡死时不再永久挂起请求
    llm_timeout = _get_int("LLM_TIMEOUT", "60")

    # ========== RAG 配置 ==========
    # 默认用中文 embedding 模型（BAAI/bge-small-zh-v1.5，512维）。
    # 相比 all-MiniLM-L6-v2（英文模型），中文检索质量明显更好。
    embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    rag_data_dir = os.getenv("RAG_DATA_DIR", "./data/rag")
    # 检索策略：vector=纯 FAISS 向量（默认，行为与旧版一致）/ bm25=纯关键词 /
    # hybrid=向量 + BM25 的 RRF 融合（推荐用于型号/价格等精确词较多的库）
    rag_retriever = os.getenv("RAG_RETRIEVER", "vector").strip().lower() or "vector"
    # 知识库容量上限（总文档块数）；<=0 表示不限制。防止上传把内存/持久化文件撑爆
    rag_max_chunks = _get_int("RAG_MAX_CHUNKS", "5000")
    # 答案可达性校验：过滤掉明显不支持查询型号/编号的候选块（防"库里没有的型号"被硬凑召回）
    rag_answerability_check = os.getenv("RAG_ANSWERABILITY_CHECK", "true").lower() in (
        "true",
        "1",
        "yes",
    )

    # ========== Auth 配置（空字符串 = 不启用认证） ==========
    api_auth_key = os.getenv("API_AUTH_KEY", "")
    # 多用户令牌：逗号分隔的 "token:用户名"，如 "tok-alice:alice,tok-bob:bob"
    # 与 API_AUTH_KEY 可共存（API_AUTH_KEY 视为用户 admin）；两者都空 = 不启用认证
    api_tokens = os.getenv("API_TOKENS", "")
    # 管理员用户名（逗号分隔）；用户 admin（API_AUTH_KEY 映射）默认也是管理员
    admin_users = os.getenv("ADMIN_USERS", "")
    # 限流：每个用户（未启用认证时按客户端 IP）每分钟最多请求数；<=0 关闭限流
    rate_limit_per_minute = _get_int("RATE_LIMIT_PER_MINUTE", "120")

    # ========== Server 配置 ==========
    # 默认只监听本机（127.0.0.1）——配合默认无鉴权，避免服务裸奔到局域网/公网。
    # 需要局域网/公网访问时显式设 HOST=0.0.0.0，并务必同时配置 API_AUTH_KEY。
    host = os.getenv("HOST", "127.0.0.1")
    port = _get_int("PORT", "9000")

    # ========== MySQL 配置（Day 56：对话持久化） ==========
    mysql_host = os.getenv("MYSQL_HOST", "127.0.0.1")
    mysql_port = _get_int("MYSQL_PORT", "3306")
    mysql_user = os.getenv("MYSQL_USER", "root")
    mysql_password = os.getenv("MYSQL_PASSWORD", "agentflow")
    mysql_db = os.getenv("MYSQL_DB", "agentflow")
    # 会话记忆存储后端：memory=内存（默认，零依赖）/ mysql=MySQL 持久化（重启不丢）
    memory_storage = os.getenv("MEMORY_STORAGE", "memory")

    # ========== Redis 配置（Day 56：缓存层） ==========
    redis_url = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    cache_enabled = os.getenv("CACHE_ENABLED", "true").lower() in ("true", "1", "yes")
    # RAG 检索结果缓存 TTL（秒）
    rag_cache_ttl = _get_int("RAG_CACHE_TTL", "300")

    # ========== 生产 API 配置（Day 56：对比评测） ==========
    # 不配置则 eval_compare.py 自动跳过该 provider，不影响本地 Ollama 运行
    deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", "")
    deepseek_base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    deepseek_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

    # ========== Log 配置（Day 25） ==========
    # log_level：日志级别门槛，低于它的日志直接丢弃。
    #   DEBUG < INFO < WARNING < ERROR < CRITICAL
    #   开发排障用 DEBUG，日常运行用 INFO。
    log_level = os.getenv("LOG_LEVEL", "INFO")
    # log_dir：日志文件存放目录（不存在会自动创建）
    log_dir = os.getenv("LOG_DIR", "./logs")
    # log_max_bytes：单个日志文件的最大字节数，超过就轮转（rotate）
    # 5242880 = 5 * 1024 * 1024 = 5MB
    log_max_bytes = _get_int("LOG_MAX_BYTES", "5242880")
    # log_backup_count：轮转时保留几个旧文件（agent.log.1 ~ agent.log.3）
    # 超过数量最老的被删——防止日志无限占满硬盘
    log_backup_count = _get_int("LOG_BACKUP_COUNT", "3")

    # ========== System Prompt ==========
    system_prompt = os.getenv(
        "SYSTEM_PROMPT", "你是一个助手。遇到计算、搜索、代码执行必须用工具。用中文回答。"
    )

    # ========== Guard 配置（Day 51） ==========
    # 是否启用安全护栏（输入检测 + 输出审核 + 会话追踪）
    guard_enabled = os.getenv("GUARD_ENABLED", "true").lower() in ("true", "1", "yes")

    # ========== 部署安全配置（Day 63） ==========
    # 是否信任反向代理的 X-Forwarded-For（默认 false：直连时客户端可伪造该头）
    trust_proxy_headers = os.getenv("TRUST_PROXY_HEADERS", "false").lower() in (
        "true",
        "1",
        "yes",
    )
    # Web /chat 默认可用工具白名单（逗号分隔）；留空 = 全部工具（默认 Agent 权限不变）
    # 公网演示建议去掉 execute_code：calculate,web_search,search_docs,compare_price,check_fraud_risk
    web_allowed_tools = os.getenv("WEB_ALLOWED_TOOLS", "")


# ========== 第 2 步：创建单例，供其他模块导入 ==========
# 其他模块通过 from config import config 拿到同一个实例。
# 模块加载时这行只执行一次——后续 import 都返回已创建好的对象。
config = Config()


# ========== Q&A 问答笔记 ==========
#
# Q1: load_dotenv() 为什么要放在 config.py 里？
# A1: config.py 是其他模块最先 import 的文件。Python 执行 import 时会把被导入
#     的模块从头到尾跑一遍——load_dotenv() 最先执行，后续代码用到 os.getenv()
#     时环境变量已经准备好了。放在这最安全——不会出现"还没加载就去取值"的问题。
#
# Q2: .env 是操作系统的东西吗？
# A2: 不是。OS 自带的环境变量是 PATH、HOME、USERNAME 这些，进程从父进程继承。
#     .env 是 python-dotenv 这个第三方库发明的约定——用一个纯文本文件存放敏感配置，
#     然后在进程启动时手动注入 os.environ，伪装成"OS 环境变量"的样子。
#     这也是为什么 .env 不上传 git——里面是 API Key，明文，谁捡到谁用。
#
# Q3: os.getenv() 和 os.environ.get() 有区别吗？
# A3: 几乎没有。os.getenv("KEY") 内部就是调 os.environ.get("KEY")。
#     os.getenv 多一层函数调用开销，但可忽略不计。习惯用 os.getenv 就好。
#
# Q4: 为什么不直接 os.getenv() 而是包一层 Config 类？
# A4: 裸调 os.getenv() 的问题：
#     ① 散落各处——改默认值要搜全项目
#     ② 每次调用都读字典——虽然快但不如一次读完存属性
#     ③ 没有类型——os.getenv 返回 str，数字要手动 int()，散落各处容易忘
#     ④ 没有补全——IDE 不知道有哪些可用的环境变量名
#     Config 类解决了所有四个问题。
#
# Q5: agent.py 和 server.py 也有 load_dotenv()，重复调用会有问题吗？
# A5: 不会。load_dotenv() 多次调用幂等——后面调用会覆盖前面同名 key 的值，
#     但值相同所以无实际影响。不过严格来说只需在 config.py 调用一次，
#     因为 config.py 一定是第一个被导入的。agent.py/server.py 里的 load_dotenv()
#     是历史遗留——早期没有 config.py 时写的，现在删掉也能正常跑。
#
# Q6: 环境变量名为什么全大写 + 下划线？
# A6: 源于 POSIX 标准 + Unix 几十年的惯例（PATH、HOME、USER）。
#     全大写 = 一眼识别这是环境变量，和普通 Python 变量区分。
#     Python 本身不强制大小写——os.getenv("openai_api_key") 也能读，
#     但所有工具链（Docker、K8s、CI/CD）都用大写下划线，不跟约定会被同事骂。
#
# Q7: 明明 .env 只有 3 行，为什么 Config 里这么多配置？
# A7: os.getenv 的第二参数给了默认值。.env 只覆盖需要改的——
#     不需要改的就用默认值。这叫"约定大于配置"：
#       开发环境：.env 只写 API Key + URL + 模型名
#       生产环境：.env 可以覆盖更多（如 MAX_STEPS、TEMPERATURE）
#
# Q8: 日志配置为什么也放 config.py 而不是写死在 logger.py？（Day 25）
# A8: 和其他配置同一个理由——单点真理。生产环境想把日志级别从 INFO 降到
#     DEBUG 排障，只需在 .env 加一行 LOG_LEVEL=DEBUG 重启，不用改代码。
#     Docker 里更方便：docker-compose.yml 的 env_file 直接注入，镜像都不用重新构建。
#
# Q9: LOG_MAX_BYTES 为什么存字节数而不是 "5MB" 这种人类可读格式？
# A9: 标准库 RotatingFileHandler 的 maxBytes 参数只认整数字节。
#     解析 "5MB" 字符串需要自己写转换逻辑——多余代码多余 bug。
#     loguru 支持 rotation="5 MB" 是它内部帮你做了解析，标准库没有这层糖。
