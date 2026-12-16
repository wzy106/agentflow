"""
requirements.lock 守卫测试 —— 防止 CI 矩阵再次因锁文件失效

历史事故：
  1) 58c4895：`--universal` 未锚定 Python → 选中要求 >=3.11 的版本，3.10 job 安装失败
  2) f7700bb：非 universal 在 Windows 本机解析 → 丢失 Linux 专属依赖，3.11 job 安装失败

本测试不联网、不安装：只对锁文件做静态结构校验（Python 3.10/3.11 marker + Linux 覆盖）。
"""

from pathlib import Path

from packaging.requirements import Requirement

LOCK_PATH = Path(__file__).resolve().parent.parent / "requirements.lock"


def _reqs() -> list[Requirement]:
    out = []
    for line in LOCK_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        out.append(Requirement(line))
    return out


def _env(pyver: str, platform: str) -> dict:
    return {
        "python_version": pyver,
        "python_full_version": pyver,
        "sys_platform": "linux" if platform == "linux" else "win32",
        "platform_system": "Linux" if platform == "linux" else "Windows",
        "platform_machine": "x86_64" if platform == "linux" else "AMD64",
        "os_name": "posix" if platform == "linux" else "nt",
        "implementation_name": "cpython",
        "implementation_version": pyver,
        "platform_python_implementation": "CPython",
    }


def _applicable(reqs: list[Requirement], env: dict) -> set[str]:
    return {r.name.lower() for r in reqs if r.marker is None or r.marker.evaluate(env)}


class TestRequirementsLock:
    def test_has_python_version_split_markers(self):
        """必须同时有 <3.11 与 >=3.11 的版本分流 marker（58c4895 事故：两者都没有）"""
        text = LOCK_PATH.read_text(encoding="utf-8")
        assert "python_full_version < '3.11'" in text
        assert "python_full_version >= '3.11'" in text

    def test_critical_deps_installable_on_linux_310_and_311(self):
        reqs = _reqs()
        required = {
            "numpy",
            "fastapi",
            "uvicorn",
            "torch",
            "sentence-transformers",
            "faiss-cpu",
            "redis",
            "pymysql",
            "pytest",
            "pytest-asyncio",
        }
        for pyver in ("3.10.0", "3.11.0"):
            available = _applicable(reqs, _env(pyver, "linux"))
            missing = required - available
            assert not missing, f"Python {pyver} Linux 缺少锁定依赖：{missing}"

    def test_keeps_linux_platform_specific_deps(self):
        """必须保留 Linux 专属依赖 marker（f7700bb 事故：75 包里 0 条 linux marker）"""
        reqs = _reqs()
        linux_env = _env("3.11.0", "linux")
        win_env = _env("3.11.0", "win32")
        linux_only = [
            r
            for r in reqs
            if r.marker is not None
            and r.marker.evaluate(linux_env)
            and not r.marker.evaluate(win_env)
        ]
        assert linux_only, "锁文件丢失了 Linux 平台专属依赖（如 nvidia/cuda marker 行）"
