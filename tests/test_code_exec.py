"""
code_exec.py 单元测试 —— 异步子进程代码执行
"""

import pytest

from code_exec import execute_code


class TestExecuteCodeBasic:
    """基本执行"""

    @pytest.mark.asyncio
    async def test_simple_print(self):
        result = await execute_code("print('hello')")
        assert "hello" in result

    @pytest.mark.asyncio
    async def test_math_calculation(self):
        result = await execute_code("print(2 + 3 * 4)")
        assert "14" in result

    @pytest.mark.asyncio
    async def test_fibonacci(self):
        code = """
a, b = 0, 1
total = 0
for _ in range(10):
    a, b = b, a + b
    total += a
print(total)
"""
        result = await execute_code(code)
        assert "143" in result  # 前10项和

    @pytest.mark.asyncio
    async def test_use_preamble_modules(self):
        """preamble 自动导入的模块可用"""
        result = await execute_code("print(math.sqrt(144))")
        assert "12" in result

    @pytest.mark.asyncio
    async def test_multiline_code(self):
        code = """
for i in range(3):
    print(f"line {i}")
"""
        result = await execute_code(code)
        assert "line 0" in result
        assert "line 1" in result
        assert "line 2" in result


class TestExecuteCodeEdgeCases:
    """边界情况"""

    @pytest.mark.asyncio
    async def test_empty_code(self):
        result = await execute_code("")
        assert "错误" in result

    @pytest.mark.asyncio
    async def test_whitespace_only(self):
        result = await execute_code("   \n  \t  ")
        assert "错误" in result

    @pytest.mark.asyncio
    async def test_no_output_code(self):
        """只计算不打印，返回 (无输出)"""
        result = await execute_code("x = 1 + 1")
        assert "无输出" in result

    @pytest.mark.asyncio
    async def test_huge_output_truncated(self):
        """海量输出被截断，不会让结果无限膨胀（回归）"""
        result = await execute_code("print('x' * 100000)")
        assert "已截断" in result
        assert len(result) < 50_000


class TestExecuteCodeErrors:
    """错误处理"""

    @pytest.mark.asyncio
    async def test_syntax_error(self):
        result = await execute_code("print(未完)")
        assert "错误" in result.lower() or "Error" in result

    @pytest.mark.asyncio
    async def test_runtime_error(self):
        result = await execute_code("print(1/0)")
        assert "ZeroDivisionError" in result or "division by zero" in result.lower()


class TestExecuteCodeDockerSandbox:
    """Docker 容器沙箱（Day 56）——需 Docker daemon 运行，标 @slow"""

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_docker_sandbox_runs_code(self):
        """容器里正常执行计算（首次会拉 python:3.11-slim 镜像，较慢）"""
        result = await execute_code("print(6 * 7)", sandbox="docker")
        assert "42" in result

    @pytest.mark.slow
    @pytest.mark.asyncio
    async def test_docker_sandbox_blocks_network(self):
        """容器沙箱 --network=none：联网请求必须失败（真权限隔离的关键）"""
        code = (
            "import urllib.request\n"
            "try:\n"
            "    urllib.request.urlopen('https://example.com', timeout=3)\n"
            "    print('CONNECTED')\n"
            "except Exception as e:\n"
            "    print('BLOCKED', type(e).__name__)\n"
        )
        result = await execute_code(code, sandbox="docker")
        assert "CONNECTED" not in result
        assert "BLOCKED" in result or "错误" in result


class TestExecuteCodeCancellation:
    """协程被取消时也必须回收子进程/容器（CancelledError 是 BaseException）"""

    @pytest.mark.asyncio
    async def test_cancel_kills_subprocess(self, monkeypatch):
        import asyncio

        import code_exec

        class HangProc:
            def __init__(self):
                self.killed = False
                self.waited = False
                self.communicating = asyncio.Event()

            async def communicate(self):
                self.communicating.set()
                await asyncio.sleep(30)

            def kill(self):
                self.killed = True

            async def wait(self):
                self.waited = True
                return 0

        proc = HangProc()

        async def fake_create(*args, **kwargs):
            return proc

        monkeypatch.setattr(code_exec, "_check_docker", lambda: False)
        monkeypatch.setattr(code_exec.asyncio, "create_subprocess_exec", fake_create)

        task = asyncio.create_task(code_exec.execute_code("print(1)"))
        await asyncio.wait_for(proc.communicating.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert proc.killed is True
        assert proc.waited is True

    @pytest.mark.asyncio
    async def test_cancel_removes_docker_container(self, monkeypatch):
        import asyncio

        import code_exec

        class HangProc:
            def __init__(self):
                self.killed = False
                self.waited = False
                self.communicating = asyncio.Event()

            async def communicate(self):
                self.communicating.set()
                await asyncio.sleep(30)

            def kill(self):
                self.killed = True

            async def wait(self):
                self.waited = True
                return 0

        proc = HangProc()

        async def fake_create(*args, **kwargs):
            return proc

        removed = []

        async def fake_remove(name):
            removed.append(name)

        monkeypatch.setattr(code_exec.asyncio, "create_subprocess_exec", fake_create)
        monkeypatch.setattr(code_exec, "_remove_docker_container", fake_remove)

        task = asyncio.create_task(code_exec.execute_code("print(1)", sandbox="docker"))
        await asyncio.wait_for(proc.communicating.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert proc.killed is True
        assert removed and removed[0].startswith("af-exec-")


class TestDockerImageEnsure:
    """镜像拉取与代码执行超时分离（CI 3.10 首次拉镜像挤占 10s 超时翻车）"""

    @pytest.mark.asyncio
    async def test_skips_pull_when_image_present(self, monkeypatch):
        import code_exec

        calls = []

        class DoneProc:
            async def wait(self):
                return 0

            def kill(self):
                pass

        async def fake_create(*args, **kwargs):
            calls.append(args[:2])
            return DoneProc()

        monkeypatch.setattr(code_exec.asyncio, "create_subprocess_exec", fake_create)
        await code_exec._ensure_docker_image()
        assert calls == [("docker", "image")]

    @pytest.mark.asyncio
    async def test_pulls_when_image_missing(self, monkeypatch):
        import code_exec

        calls = []
        codes = iter([1, 0])

        class DoneProc:
            async def wait(self):
                return next(codes)

            def kill(self):
                pass

        async def fake_create(*args, **kwargs):
            calls.append(args[:2])
            return DoneProc()

        monkeypatch.setattr(code_exec.asyncio, "create_subprocess_exec", fake_create)
        await code_exec._ensure_docker_image()
        assert calls == [("docker", "image"), ("docker", "pull")]

    @pytest.mark.asyncio
    async def test_pull_timeout_kills_process(self, monkeypatch):
        import asyncio

        import code_exec

        class Inspect:
            async def wait(self):
                return 1

            def kill(self):
                pass

        class SlowPull:
            def __init__(self):
                self.killed = False

            async def wait(self):
                await asyncio.sleep(30)

            def kill(self):
                self.killed = True

        pull_proc = SlowPull()

        async def fake_create(*args, **kwargs):
            return Inspect() if args[1] == "image" else pull_proc

        monkeypatch.setattr(code_exec.asyncio, "create_subprocess_exec", fake_create)
        monkeypatch.setattr(code_exec, "_DOCKER_PULL_TIMEOUT", 0.05)
        await code_exec._ensure_docker_image()  # 超时被吞掉，交给 docker run 报错
        assert pull_proc.killed is True
