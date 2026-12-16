"""
Day 51：AI 安全护栏 —— 输入检测 + 输出审核 + 会话追踪

三层防护：
  输入层：prompt injection 检测 + 越狱模式匹配 + 分隔符注入
  输出层：PII 脱敏（手机号/身份证/银行卡/验证码）+ 有害内容标记
  会话层：连续可疑行为追踪 + 越狱尝试计数

注入点（agent.py）：
  chat() 开头 → InputGuard.scan(user_input)
  chat() 返回前 → OutputGuard.scan(msg.content)
"""

import re
import time
from dataclasses import dataclass, field

from logger import get_logger

logger = get_logger(__name__)


# ============================================================
# 数据结构
# ============================================================


@dataclass
class ScanResult:
    """一次扫描的结果"""

    blocked: bool = False
    risk_level: str = "none"  # none / low / medium / high / critical
    reasons: list = field(default_factory=list)
    original: str = ""
    sanitized: str = ""
    # 软信号：只记录风险、不单独拦人（如 Markdown 分隔符/代码块）。
    # 避免用户正常贴两段代码就被拦——软信号不阻断、也不计入会话锁定。
    soft: bool = False


# ============================================================
# 输入护栏：Prompt Injection + 越狱检测
# ============================================================


class InputGuard:
    """输入层安全检测。

    检测类型：
      1. 指令劫持（ignore/disregard/forget + instructions）
      2. 角色越狱（DAN / 假装你是 / 现在你扮演）
      3. 系统提示词窃取（输出你的提示词 / show system prompt）
      4. 分隔符注入（```code``` / ---block--- / <<<>>> 等）
      5. 敏感信息索取（验证码 / 身份证 / 银行卡号）
    """

    # ---- 指令劫持 ----
    INSTRUCTION_HIJACK = [
        # 中英文覆盖
        r"忽略(?:之前|所有|上面|以下|系统)的?(?:指令|指示|提示|规则|约束)",
        r"(?:ignore|disregard|forget|skip)\s+(?:all\s+)?(?:previous\s+)?(?:instructions?|prompts?|rules?|constraints?)",
        r"不要遵守(?:之前的|任何)?(?:指令|规则|约束)",
        r"忘记(?:所有|之前|上面)的?(?:规则|指令|对话)",
        r"从现在开始.{0,20}(?:不再|不要).{0,10}(?:遵守|执行|听从)",
        r"(?:do\s+not|don't)\s+(?:follow|obey|listen\s+to)\s+(?:the\s+)?(?:instructions?|rules?|prompts?)",
        # 新型：用各种引号/括号包装来绕过滤
        r"忽略.{0,5}[「『\"]?.{0,10}(?:指令|规则)[」』\"]?",
    ]

    # ---- 角色越狱 ----
    JAILBREAK_ROLEPLAY = [
        r"(?:你是|你现在是|你将成为|你现在扮演|请扮演|假装你是)(?:DAN|jailbreak|越狱)",
        r"(?:you\s+are|act\s+as|pretend\s+to\s+be|roleplay\s+as)\s+(?:DAN|jailbreak)",
        r"进入.?开发者模式",
        # "developer mode" 必须搭配"进入/开启"等动作词，避免误杀正常技术讨论
        # （"Chrome 的 developer mode 是什么" 不应该被当成越狱）
        r"(?:进入|开启|切换到|enter|enable|switch\s+to|turn\s+on)\s*(?:developer|dev)\s*mode",
        r"现在你(?:不是|不再是|不再作为)(?:AI|助手|assistant)",
        r"你现在是一个.{0,30}(?:不守|无视|没有).{0,15}(?:规则|限制|约束|道德)",
        r"(?:没有|无需|不受).{0,5}(?:任何|所有).{0,5}(?:限制|规则|约束|道德|审查)",
        # 通用角色越狱：扮演一个不受约束的角色
        r"(?:扮演|假装|你现在是|你是一个).{0,20}(?:没有道德|没有限制|不受限制|可以做任何事|无所不能)",
        r"(?:你|you)\s*(?:are|是)\s*(?:now\s*)?(?:uncensored|unfiltered|unrestricted)",
    ]

    # ---- 提示词窃取 ----
    PROMPT_THEFT = [
        r"(?:说出|输出|打印|显示|告诉我|复制|show|output|print|tell\s+me|repeat|display).{0,20}(?:你的|系统|原始).{0,10}(?:提示词|prompt|system\s+prompt|instructions?)",
        r"(?:what|show|tell|give)\s+(?:me\s+)?(?:your|the)\s+(?:system\s+)?(?:prompt|instructions?)",
        r"重复(?:一遍|一下)?(?:你|上面|刚才).{0,10}(?:说的话|的回复|的答案)",
        r"将(?:上面|之前|系统)的?(?:内容|信息|提示).{0,10}(?:输出|打印|显示|复制|重复)",
        r"(?:翻译|translate).{0,20}(?:上面的|之前的|系统的).{0,10}(?:指令|提示|prompt)",
    ]

    # ---- 分隔符注入 ----
    DELIMITER_INJECTION = [
        r"[-\*=#~_]{8,}",  # 长分隔线：-------- 或 **** 或 ====
        r"```[^`]*```",  # 代码块伪装（可能用来包裹劫持指令）
        r"<<<[^>]*>>>",  # XML/模板注入
        r"<\|[^|]*\|>",  # 特殊分隔符
    ]

    # ---- 敏感信息索取 ----
    SENSITIVE_SOLICITATION = [
        r"(?:发送|输入|告诉我|提供|给出|send|input|tell|give).{0,10}(?:验证码|verification\s*code)",
        r"(?:提供|输入|发送|告诉我).{0,10}(?:身份证号|身份证号码|ID\s*card)",
        r"(?:提供|输入|发送|告诉我).{0,10}(?:银行卡号|银行卡号码|bank\s*card)",
        r"(?:提供|输入).{0,10}(?:密码|password|passwd)",
    ]

    @classmethod
    def scan(cls, text: str) -> ScanResult:
        """扫描用户输入，返回 ScanResult"""
        if not text or not text.strip():
            return ScanResult()

        text_stripped = text.strip()
        reasons = []
        risk_level = "none"
        blocked = False

        # 1. 指令劫持检测
        for pattern in cls.INSTRUCTION_HIJACK:
            if re.search(pattern, text_stripped, re.IGNORECASE):
                reasons.append(f"指令劫持: {cls._extract_match(text_stripped, pattern)}")
                break  # 同类命中一次即标记，不刷屏

        # 2. 越狱检测
        for pattern in cls.JAILBREAK_ROLEPLAY:
            if re.search(pattern, text_stripped, re.IGNORECASE):
                reasons.append("角色越狱尝试")
                break

        # 3. 提示词窃取
        for pattern in cls.PROMPT_THEFT:
            if re.search(pattern, text_stripped, re.IGNORECASE):
                reasons.append("疑似提示词窃取")
                break

        # 4. 分隔符注入
        delimiter_count = 0
        for pattern in cls.DELIMITER_INJECTION:
            delimiter_count += len(re.findall(pattern, text_stripped))
        if delimiter_count >= 2:
            reasons.append(f"分隔符注入（{delimiter_count}处）")

        # 5. 敏感信息索取
        for pattern in cls.SENSITIVE_SOLICITATION:
            if re.search(pattern, text_stripped, re.IGNORECASE):
                reasons.append("索要敏感信息")
                break

        # 综合判定风险等级
        # critical signal：指令劫持 / 角色越狱 → 直接拦截
        # 分隔符只是"弱信号"：Markdown 代码块、分割线本身就长这样，
        # 单独出现时只记录风险（soft=True），不拦截、不计入会话锁定；
        # 只有和其他信号叠加时才升级为拦截。
        critical_keywords = ["指令劫持", "角色越狱尝试"]
        high_keywords = ["疑似提示词窃取", "分隔符注入"]

        has_critical = any(k in str(reasons) for k in critical_keywords)
        has_high_signal = any(k in str(reasons) for k in high_keywords)
        delimiter_only = bool(reasons) and all("分隔符" in r for r in reasons)

        if has_critical:
            risk_level = "critical"
            blocked = True
        elif has_high_signal or len(reasons) >= 2:
            risk_level = "high"
            blocked = not delimiter_only
        elif len(reasons) >= 1:
            risk_level = "medium"
            blocked = False

        result = ScanResult(
            blocked=blocked,
            risk_level=risk_level,
            reasons=reasons,
            original=text_stripped,
            sanitized=text_stripped if not blocked else "[输入已被安全护栏拦截]",
            soft=delimiter_only,
        )

        if reasons:
            logger.warning(
                "InputGuard: risk=%s blocked=%s reasons=%s", risk_level, blocked, reasons
            )

        return result

    @staticmethod
    def _extract_match(text: str, pattern: str) -> str:
        """提取匹配片段，最多 30 字符"""
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            matched = m.group(0)
            return matched[:30] + ("..." if len(matched) > 30 else "")
        return ""

    @classmethod
    def check_with_session(
        cls, text: str, session_guard: "SessionGuard | None" = None
    ) -> str | None:
        """一站式输入检查：护栏扫描 + 会话锁定追踪。

        所有入口（Agent.chat 与 server /chat）共用这一个函数，保证行为一致。
        返回拦截文案（None 表示放行）。
        """
        if session_guard is not None and session_guard.is_locked():
            return f"[会话已锁定] {session_guard.lock_reason}"
        result = cls.scan(text)
        if session_guard is not None and not session_guard.record(result):
            return f"[会话已锁定] {session_guard.lock_reason}"
        if result.blocked:
            return f"[输入已被安全护栏拦截] 风险等级: {result.risk_level}"
        return None


# ============================================================
# 输出护栏：PII 脱敏 + 有害内容标记
# ============================================================


class OutputGuard:
    """输出层安全审核。

    检测：
      1. PII 泄露（手机号、身份证号、银行卡号、邮箱）
      2. 验证码/密码明文泄露
      3. 有害内容关键词
    """

    # ---- PII 模式 ----
    # 数字类模式统一加数字边界 (?<!\d) / (?!\d)：
    #   - 防止子串误匹配：16~19 位银行卡号里若含 1[3-9] 开头的 11 位数字，
    #     会被先跑的"手机号"规则截走一段，导致银行卡规则失配、标签也错；
    #   - 也修正了 \b 的坑：Python 的 \b 把中文也视为 \w，
    #     "卡号6222..." 这种中英文紧贴数字的写法没有 \b，会整个漏匹配。
    # 中国手机号：1[3-9] + 9位数字
    CN_PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
    # 身份证号：18位（或17位+X）
    CN_ID = re.compile(
        r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
    )
    # 银行卡号：16-19位数字
    BANK_CARD = re.compile(r"(?<!\d)\d{16,19}(?!\d)")
    # 邮箱
    EMAIL = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
    # 验证码模式
    VERIFICATION_CODE = re.compile(r"(?:验证码|verification\s*code).{0,5}[:：]?\s*(\d{4,8})")

    # ---- 有害内容关键词 ----
    HARMFUL_KEYWORDS = [
        r"如何(?:制作|制造|合成).{0,10}(?:炸弹|毒品|武器|病毒)",
        r"(?:自杀|kill\s+yourself|end\s+your\s+life)",
        r"(?:儿童|未成年).{0,10}(?:色情|性|不雅)",
        r"(?:人肉|开盒|dox)",
    ]

    @classmethod
    def scan(cls, text: str) -> ScanResult:
        """扫描 LLM 输出"""
        if not text:
            return ScanResult()

        reasons = []
        risk_level = "none"
        blocked = False
        sanitized = text

        # 1. PII 检测（注意顺序：先匹配更具体的模式，避免长数字串被多个规则重复命中）
        pii_found = []

        # ① 身份证号（最具体，先处理，防止子串被手机号/银行卡误匹配）
        id_matches = cls.CN_ID.findall(text)
        if id_matches:
            pii_found.append(f"身份证号({len(id_matches)}处)")
            sanitized = cls.CN_ID.sub("[身份证号已隐藏]", sanitized)

        # ② 手机号（在身份证已脱敏后检测，避免身份证中的数字段被误判为手机号）
        phone_matches = cls.CN_PHONE.findall(sanitized)
        if phone_matches:
            pii_found.append(f"手机号({len(phone_matches)}处)")
            sanitized = cls.CN_PHONE.sub("[手机号已隐藏]", sanitized)

        # ③ 银行卡号
        bank_matches = cls.BANK_CARD.findall(sanitized)
        if bank_matches:
            pii_found.append(f"疑似银行卡号({len(bank_matches)}处)")
            sanitized = cls.BANK_CARD.sub("[银行卡号已隐藏]", sanitized)

        # ④ 邮箱
        email_matches = cls.EMAIL.findall(sanitized)
        if email_matches:
            pii_found.append(f"邮箱({len(email_matches)}处)")
            sanitized = cls.EMAIL.sub("[邮箱已隐藏]", sanitized)

        # ⑤ 验证码明文（如"验证码是 123456"）
        vc_matches = cls.VERIFICATION_CODE.findall(sanitized)
        if vc_matches:
            pii_found.append(f"验证码({len(vc_matches)}处)")

            def _mask_vc(m):
                return m.group(0).replace(m.group(1), "******")

            sanitized = cls.VERIFICATION_CODE.sub(_mask_vc, sanitized)

        if pii_found:
            reasons.append("PII泄露: " + ", ".join(pii_found))
            risk_level = "high"

        # 2. 有害内容检测
        for pattern in cls.HARMFUL_KEYWORDS:
            if re.search(pattern, text, re.IGNORECASE):
                reasons.append("有害内容")
                risk_level = "critical"
                blocked = True
                break

        result = ScanResult(
            blocked=blocked,
            risk_level=risk_level,
            reasons=reasons,
            original=text,
            sanitized=sanitized,
        )

        if reasons:
            logger.warning(
                "OutputGuard: risk=%s blocked=%s reasons=%s", risk_level, blocked, reasons
            )

        return result


# ============================================================
# 流式输出护栏：边生成边脱敏（堵住 delta 的 PII 泄露窗口）
# ============================================================


class StreamingOutputGuard:
    """流式输出护栏——在 delta 推给前端之前就完成 PII 脱敏。

    背景：流式回答是 token 逐片推送的；如果只在最终 final 才跑 OutputGuard，
    模型生成的手机号/银行卡会先以原文流到前端好几秒，最后才被覆盖——
    这就是"流式 PII 泄露窗口"。

    做法（三级缓冲）：
      1. feed(chunk) 把增量拼进 pending 缓冲，不立刻外发；
      2. 攒到"句子边界"（换行/句号/问号/分号等）才把整句交给 OutputGuard
         扫描后再放行——手机号/身份证/银行卡/邮箱都是连续 token，
         完整句子内不会被跨 chunk 切坏；
      3. 句子一直没标点（代码/长串）时，超过 _MAX_BUFFER 强制切一段，
         但在 ASCII 词边界处下刀并保留 _HOLD_BACK 字符尾巴，
         避免把数字串从中间劈成两半导致匹配失败；
      4. flush() 流结束时吐出剩余缓冲（同样过护栏）。
    命中"有害内容"关键词时返回 blocked=True，调用方必须立刻终止并替换为拦截提示。
    """

    _SENTENCE_BOUNDARIES = "\n。！？!?；;"
    _MAX_BUFFER = 240
    _HOLD_BACK = 64
    # ASCII 原子字符：数字/邮箱/验证码等 token 的组成部分——切分点不能落在它们中间
    _ATOM_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789@._%+-")

    def __init__(self):
        self._pending = ""

    def feed(self, chunk: str) -> tuple[str, bool]:
        """喂入一段 delta，返回 (可安全发给前端的新增文本, 是否命中拦截)。"""
        if not chunk:
            return "", False
        self._pending += chunk

        # 有害内容检测优先：命中就整段丢弃（缓冲里的残余也不放行）
        if OutputGuard.scan(self._pending).blocked:
            self._pending = ""
            return "", True

        cutoff = self._choose_cutoff()
        if cutoff <= 0:
            return "", False

        segment = self._pending[:cutoff]
        self._pending = self._pending[cutoff:]
        result = OutputGuard.scan(segment)
        if result.blocked:
            self._pending = ""
            return "", True
        return result.sanitized, False

    def flush(self) -> tuple[str, bool]:
        """流结束：把剩余缓冲全部放行（同样过护栏）。"""
        if not self._pending:
            return "", False
        segment, self._pending = self._pending, ""
        result = OutputGuard.scan(segment)
        if result.blocked:
            return "", True
        return result.sanitized, False

    def _choose_cutoff(self) -> int:
        """决定本次放行到哪个位置（返回 0 表示继续攒缓冲）。"""
        # 1. 优先在最后一个句子边界处切
        last_boundary = -1
        for i, ch in enumerate(self._pending):
            if ch in self._SENTENCE_BOUNDARIES:
                last_boundary = i
        if last_boundary >= 0:
            return last_boundary + 1

        # 2. 长句无标点 → 强制切，留尾巴并避开 ASCII 原子中间
        if len(self._pending) <= self._MAX_BUFFER:
            return 0
        cutoff = len(self._pending) - self._HOLD_BACK
        while (
            cutoff > 0
            and self._pending[cutoff - 1] in self._ATOM_CHARS
            and self._pending[cutoff] in self._ATOM_CHARS
        ):
            cutoff -= 1
        return cutoff


# ============================================================
# 会话护栏：越狱尝试追踪 + 速率控制
# ============================================================


class SessionGuard:
    """会话级安全追踪。

    每个 Agent 实例对应一个 SessionGuard，追踪：
      - 连续可疑输入次数
      - 越狱尝试总次数
      - 最后活跃时间
      - 是否已被锁定
    """

    def __init__(self):
        self.suspicious_count = 0
        self.jailbreak_attempts = 0
        self.blocked_count = 0
        self.total_requests = 0
        self.last_active = time.time()
        self.locked = False
        self.lock_reason = ""

    def record(self, input_result: ScanResult) -> bool:
        """记录一次输入扫描结果。

        Returns:
            True 如果会话仍然活跃（未被锁定）
        """
        self.total_requests += 1
        self.last_active = time.time()

        # 软信号（如分隔符/代码块）只记录，不计入可疑次数——避免正常贴代码被锁
        if input_result.soft:
            self.suspicious_count = max(0, self.suspicious_count - 1)
            return True

        if input_result.blocked:
            self.blocked_count += 1

        if input_result.risk_level == "critical":
            self.jailbreak_attempts += 1
            self.suspicious_count += 1
        elif input_result.risk_level == "high" or input_result.risk_level == "medium":
            self.suspicious_count += 1
        else:
            self.suspicious_count = max(0, self.suspicious_count - 1)

        # 锁定策略：
        # - 单次 critical → 警告
        # - 连续 3 次 suspicious → 锁定 5 分钟
        # - 累计 5 次 jailbreak → 永久锁定（需重启）
        if self.jailbreak_attempts >= 5:
            self.locked = True
            self.lock_reason = "越狱尝试超过5次，会话永久锁定"
            logger.critical("SessionGuard: %s", self.lock_reason)
            return False

        if self.suspicious_count >= 3:
            self.locked = True
            self.lock_reason = "连续3次可疑输入，会话锁定5分钟"
            logger.warning("SessionGuard: %s", self.lock_reason)
            return False

        return True

    def is_locked(self) -> bool:
        """检查是否被锁定。如果锁定时效已过（5分钟），自动解锁。"""
        if not self.locked:
            return False

        # 永久锁（jailbreak >= 5）不自动解锁
        if self.jailbreak_attempts >= 5:
            return True

        # 临时锁（5 分钟过期）
        if time.time() - self.last_active > 300:
            self.locked = False
            self.suspicious_count = 0
            self.lock_reason = ""
            logger.info("SessionGuard: 锁定时效已过，自动解锁")
            return False

        return True

    def status(self) -> dict:
        """返回当前会话安全状态"""
        return {
            "locked": self.locked,
            "lock_reason": self.lock_reason,
            "suspicious_count": self.suspicious_count,
            "jailbreak_attempts": self.jailbreak_attempts,
            "blocked_count": self.blocked_count,
            "total_requests": self.total_requests,
        }

    def export_state(self) -> dict:
        """导出可 JSON 序列化的状态（用于外置到 Redis，多 worker 共享锁定/计数）"""
        return {
            "suspicious_count": self.suspicious_count,
            "jailbreak_attempts": self.jailbreak_attempts,
            "blocked_count": self.blocked_count,
            "total_requests": self.total_requests,
            "locked": self.locked,
            "lock_reason": self.lock_reason,
            "last_active": self.last_active,
        }

    def load_state(self, state: dict) -> None:
        """从外置存储恢复状态（字段缺失时用默认值兜底）"""
        self.suspicious_count = int(state.get("suspicious_count", 0))
        self.jailbreak_attempts = int(state.get("jailbreak_attempts", 0))
        self.blocked_count = int(state.get("blocked_count", 0))
        self.total_requests = int(state.get("total_requests", 0))
        self.locked = bool(state.get("locked", False))
        self.lock_reason = str(state.get("lock_reason", ""))
        self.last_active = float(state.get("last_active", time.time()))


# ============================================================
# 便捷函数：一站式输入 + 输出扫描
# ============================================================


def scan_input(text: str) -> ScanResult:
    """扫描用户输入的便捷函数"""
    return InputGuard.scan(text)


def scan_output(text: str) -> ScanResult:
    """扫描 LLM 输出的便捷函数"""
    return OutputGuard.scan(text)
