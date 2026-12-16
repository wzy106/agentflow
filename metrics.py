"""
轻量指标采集 + Prometheus 文本格式输出（GET /metrics）
========================================================
不依赖 prometheus_client，手写最小注册表：
  - counter：只增不减（HTTP 请求数、LLM 调用数、工具调用数、429 次数…）
  - gauge：可增可减（当前活跃 SSE 连接数）
  - summary：sum + count（耗时类指标，如 LLM / 工具调用耗时）

render_prometheus() 输出 Prometheus text exposition format（0.0.4），
Prometheus 可直接抓取 /metrics；也可以直接用 curl 查看。

指标命名遵循 Prometheus 惯例：<项目前缀>_<对象>_<单位>，单位用秒（_seconds）。
"""

import threading
import time

_START_TIME = time.time()
_lock = threading.Lock()

# 所有键统一为 (指标名, ((label_key, label_value), ...)) —— label 排序后做 key 保证幂等
_counters: dict[tuple, float] = {}
_gauges: dict[tuple, float] = {}
_summaries: dict[tuple, list[float]] = {}  # 键 -> [sum, count]


def _key(name: str, labels: dict | None) -> tuple:
    return (name, tuple(sorted((labels or {}).items())))


def inc(name: str, labels: dict | None = None, value: float = 1.0) -> None:
    """计数器 +value"""
    key = _key(name, labels)
    with _lock:
        _counters[key] = _counters.get(key, 0.0) + value


def observe(name: str, value: float, labels: dict | None = None) -> None:
    """耗时/分布类观测：累计 sum 与 count"""
    key = _key(name, labels)
    with _lock:
        entry = _summaries.get(key)
        if entry is None:
            _summaries[key] = [float(value), 1]
        else:
            entry[0] += value
            entry[1] += 1


def gauge_set(name: str, value: float, labels: dict | None = None) -> None:
    key = _key(name, labels)
    with _lock:
        _gauges[key] = float(value)


def gauge_inc(name: str, labels: dict | None = None, value: float = 1.0) -> None:
    key = _key(name, labels)
    with _lock:
        _gauges[key] = _gauges.get(key, 0.0) + value


def gauge_dec(name: str, labels: dict | None = None, value: float = 1.0) -> None:
    gauge_inc(name, labels, -value)


def reset() -> None:
    """清空所有指标（测试用）"""
    with _lock:
        _counters.clear()
        _gauges.clear()
        _summaries.clear()


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt_labels(labels: tuple) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{_escape_label(str(v))}"' for k, v in labels)
    return "{" + inner + "}"


def _num(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def render_prometheus() -> str:
    """渲染为 Prometheus text exposition format（0.0.4）"""
    with _lock:
        counters = sorted(_counters.items())
        gauges = sorted(_gauges.items())
        summaries = sorted((k, list(v)) for k, v in _summaries.items())

    lines: list[str] = []
    seen: set[str] = set()

    for (name, labels), value in counters:
        if name not in seen:
            seen.add(name)
            lines.append(f"# TYPE {name} counter")
        lines.append(f"{name}{_fmt_labels(labels)} {_num(value)}")

    # 内置 gauge：进程运行时长
    lines.append("# TYPE agentflow_uptime_seconds gauge")
    lines.append(f"agentflow_uptime_seconds {_num(time.time() - _START_TIME)}")

    for (name, labels), value in gauges:
        if name not in seen:
            seen.add(name)
            lines.append(f"# TYPE {name} gauge")
        lines.append(f"{name}{_fmt_labels(labels)} {_num(value)}")

    last_summary_name = None
    for (name, labels), (total, count) in summaries:
        if name not in seen:
            seen.add(name)
            lines.append(f"# TYPE {name} summary")
        if name != last_summary_name:
            last_summary_name = name
        lines.append(f"{name}_sum{_fmt_labels(labels)} {_num(total)}")
        lines.append(f"{name}_count{_fmt_labels(labels)} {_num(count)}")

    return "\n".join(lines) + "\n"
