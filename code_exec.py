"""
Day 5：代码执行工具（子进程沙箱）
==================================
在隔离的子进程里执行 AI 生成的 Python 代码。
子进程崩溃/死循环都不影响主程序——这是和 eval() 最大的区别。

⚠️ 安全说明：进程隔离 ≠ 权限隔离。这里只是让子进程崩溃不影响主进程，
子进程仍以主进程同等权限运行——可以读文件、联网、调用系统命令。
这不是安全沙箱，只能防"意外崩坏"，不能防"恶意代码"。
生产环境如需对不可信代码做权限隔离，必须用容器（项目已有 Dockerfile）或
seccomp / firejail 等内核级隔离方案。
"""

import asyncio

# asyncio = Python 自带的异步编程模块。
# 本文件用它三个功能：
#   1. asyncio.create_subprocess_exec() → 创建子进程
#   2. asyncio.wait_for()              → 超时自动 kill
#   3. asyncio.TimeoutError            → 超时的异常类型
#
# 课程归属：操作系统（并发/进程间通信）→ 大二下
import sys
import uuid

# 输出截断上限：print 大量数据（如 print("x"*10**9)）会被截断，避免结果撑爆内存/刷屏。
# 注意：communicate() 仍会一次性读入全部输出后才截断——真正的防 OOM 需要容器级
# 资源限制，这里只是限制返回给 LLM 的内容大小，防止结果无限膨胀。
_MAX_OUTPUT_CHARS = 20_000

# ====== Docker 沙箱配置（Day 56）：容器级权限隔离 ======
_DOCKER_IMAGE = "python:3.11-slim"  # 轻量 Python 镜像，无宿主文件系统/环境变量
_PREAMBLE = "import math, json, re, itertools, collections\n"  # 前导 import，两种沙箱共用
_docker_available = None  # docker 可用性缓存：None=未检测 / True / False
_DOCKER_PULL_TIMEOUT = 120  # 首次拉镜像单独计时（秒），不占用代码执行超时

# sys = Python 自带的系统信息模块。
# 本文件只用 sys.executable —— 当前 Python 解释器的完整路径。
# 例如你的电脑："D:\dev\python\python.exe"
# 为什么不写死？换个电脑路径就变了，sys.executable 自动适配。
#
# 课程归属：Python 程序设计 → 大一


async def execute_code(code: str, timeout: int = 10, sandbox: str = "auto") -> str:
    # ^^^^^              ^^^^         ^^^^^         ^^^^
    # async def = 异步函数  参数: 代码   参数: 超时秒数   参数: 沙箱模式
    # 可以"暂停"去          : str = 字符串  : int = 整数    : str = auto/subprocess/docker
    # 处理别的请求                        = 10 = 默认值    = auto（有 docker 用 docker）

    """执行 Python 代码并返回输出。

    sandbox 三种模式（Day 56）：
      subprocess   → 本机子进程（sys.executable -c）——崩溃隔离，无权限隔离
      docker       → Docker 容器：禁网 + 限内存/CPU/进程数 + 用完即弃——真权限隔离
      auto（默认） → 检测到 docker 则用容器，否则回退子进程（测试/无 docker 环境）
    """

    if not code.strip():
        return "错误：代码为空"

    if sandbox == "docker":
        return await _run_docker(code, timeout)
    if sandbox == "auto" and _check_docker():
        return await _run_docker(code, timeout)
    return await _run_subprocess(code, timeout)


async def _run_subprocess(code: str, timeout: int) -> str:
    """本机子进程执行——进程隔离（崩溃不影响主进程），但无权限隔离。

    为什么 preamble 不在 code_exec.py 开头 import？
    → 子进程是完全独立的 Python 解释器，看不到主进程 import 了什么。
      你在主进程 import math ≠ 子进程也有 math，必须子进程自己 import。
      就像你和你室友——你电脑装了软件，他电脑不会自动也有。
    """
    proc = None  # 预声明：超时分支里要 kill 它（可能还没创建）

    try:
        # ====== 第一层 wait_for：控制子进程启动超时 ======
        proc = await asyncio.wait_for(
            #                          ↑ 给下面的操作加超时限制
            #                            5 秒内没启动起来 → 抛 TimeoutError
            # ====== 创建子进程 ======
            asyncio.create_subprocess_exec(
                # ① 用哪个程序
                sys.executable,
                # 当前 Python 解释器的完整路径
                # ② 运行方式：-c = 执行字符串而不是文件
                "-c",
                # ③ 执行的代码：preamble（import）+ AI 写的代码
                _PREAMBLE + code,
                # ④ 标准输出：捕获 print() 出来的内容
                stdout=asyncio.subprocess.PIPE,
                # PIPE = 管道，把子进程的输出引导到主进程的变量里
                # 没有 PIPE → 输出直接打印到终端，程序拿不到
                # ⑤ 标准错误：捕获报错信息
                stderr=asyncio.subprocess.PIPE,
            ),
            timeout=5,  # 启动超时 5 秒
        )

        # ====== 第二层 wait_for：控制代码执行超时 ======
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(),
            # .communicate() = 等待子进程结束，一次性收回所有输出
            # 返回 (stdout, stderr) 两个字节串（bytes 类型）
            # 注意：是 b"5050" 不是 "5050"！b 前缀 = 字节串
            timeout=timeout,  # 默认 10 秒超时
        )

        # ====== 字节串 → 字符串 ======
        out = stdout.decode("utf-8", errors="replace").strip()
        #     .decode("utf-8") = 字节串 → UTF-8 编码的字符串
        #     errors="replace" = 解码不了的乱码用 � 替代
        #     .strip() = 去掉首尾空白（空格、换行、制表符）

        err = stderr.decode("utf-8", errors="replace").strip()
        # 错误输出做相同处理

        return _format_output(out, err)

    except asyncio.CancelledError:
        # 调用方协程被取消（超时/断连）时同样要杀掉子进程——CancelledError 是
        # BaseException，不会被下面的 except Exception 捕获，不显式处理就会漏杀。
        await _terminate(proc)
        raise

    except asyncio.TimeoutError:
        # 第一层或第二层 wait_for 超时了
        # 注意：wait_for 只是"取消等待"，并不会自动杀掉子进程！
        # 不 kill 的话，`while True: pass` 这类死循环会永远在后台占 CPU。
        # 必须手动 kill + 回收，才能真正释放资源。
        await _terminate(proc)
        return f"错误：代码执行超时（>{timeout}秒）"

    except Exception as e:
        # 兜底——其他所有想不到的错误
        return f"错误：{e}"


async def _terminate(proc) -> None:
    """kill 子进程并回收（吞掉已退出等异常）——超时/取消/清理共用。"""
    if proc is None:
        return
    try:
        proc.kill()
        await proc.wait()  # 回收僵尸进程，防止资源泄漏
    except Exception:
        pass


async def _ensure_docker_image() -> None:
    """确保镜像已就绪：缺失时先拉取，拉取耗时不挤占代码执行超时。

    旧实现直接 docker run，首次会"边拉镜像边启动"，拉取时间全算在 10s 执行
    超时里——干净机器/CI 上跑 print('hello') 都可能超时（CI Python 3.10 job
    就因此偶发失败）。这里先 inspect；缺失就 pull（独立 120s 超时）。
    任何失败都不在这里报错，交给后续 docker run 输出真实错误。
    """
    inspect = None
    pull = None
    try:
        inspect = await asyncio.create_subprocess_exec(
            "docker",
            "image",
            "inspect",
            _DOCKER_IMAGE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        rc = await asyncio.wait_for(inspect.wait(), timeout=5)
        inspect = None  # 已退出，无需再 kill
        if rc == 0:
            return
        pull = await asyncio.create_subprocess_exec(
            "docker",
            "pull",
            _DOCKER_IMAGE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(pull.wait(), timeout=_DOCKER_PULL_TIMEOUT)
        pull = None
    except asyncio.CancelledError:
        await _terminate(inspect)
        await _terminate(pull)
        raise
    except Exception:
        await _terminate(inspect)
        await _terminate(pull)


async def _remove_docker_container(container_name: str) -> None:
    """强制删除仍在运行的容器——超时兜底用。

    坑：proc.kill() 杀的是宿主机上的 docker CLI 客户端进程，
    docker run --rm 是"前台挂载"模式，CLI 被杀后容器会在后台继续跑
    （死循环代码仍占 CPU，直到自然结束才被 --rm 清掉）。
    所以超时后必须按容器名 docker rm -f 才能真正停掉它。
    """
    try:
        rm = await asyncio.create_subprocess_exec(
            "docker",
            "rm",
            "-f",
            container_name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(rm.wait(), timeout=5)
    except Exception:
        pass


async def _run_docker(code: str, timeout: int) -> str:
    """Docker 容器执行——真正的权限隔离（Day 56）。

    docker run 安全参数：
      --network=none  → 容器无法联网（禁外呼/数据外传）
      --memory=128m   → 内存上限（防 print("x"*10**9) 撑爆）
      --cpus=0.5      → CPU 配额（防死循环占满所有核）
      --pids-limit=50 → 进程数上限（防 fork 炸弹）
      --rm            → 运行完即删容器（不留垃圾）
      --name          → 固定容器名，超时可 docker rm -f 精确停止
      固定镜像        → 无宿主文件系统、无宿主环境变量，天然隔离
    """
    await _ensure_docker_image()
    container_name = f"af-exec-{uuid.uuid4().hex[:12]}"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--network=none",
        "--memory=128m",
        "--cpus=0.5",
        "--pids-limit=50",
        "-i",
        _DOCKER_IMAGE,
        "python",
        "-c",
        _PREAMBLE + code,
    ]
    proc = None
    try:
        proc = await asyncio.wait_for(
            asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,  # 不喂 stdin，防卡死等输入
            ),
            timeout=5,  # 首次拉镜像可能慢；已有镜像后很快
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        out = stdout.decode("utf-8", errors="replace").strip()
        err = stderr.decode("utf-8", errors="replace").strip()
        return _format_output(out, err)
    except asyncio.CancelledError:
        await _terminate(proc)
        await _remove_docker_container(container_name)
        raise

    except asyncio.TimeoutError:
        await _terminate(proc)
        # 关键：杀掉 CLI 之后，容器本身还活着——按名字强制删掉
        await _remove_docker_container(container_name)
        return f"错误：代码执行超时（>{timeout}秒）"
    except Exception as e:
        if proc is not None:
            await _remove_docker_container(container_name)
        return f"错误：{e}"


def _format_output(out: str, err: str) -> str:
    """统一输出格式：截断 + 错误优先展示（两种沙箱共用）"""
    # ====== 输出截断 ======
    # 防止 AI 写 print("x"*10**9) 这类海量输出把结果刷爆，限制返回内容长度
    if len(out) > _MAX_OUTPUT_CHARS:
        out = (
            out[:_MAX_OUTPUT_CHARS] + f"\n...(输出过长，已截断，仅保留前 {_MAX_OUTPUT_CHARS} 字符)"
        )
    if len(err) > _MAX_OUTPUT_CHARS:
        err = (
            err[:_MAX_OUTPUT_CHARS]
            + f"\n...(错误输出过长，已截断，仅保留前 {_MAX_OUTPUT_CHARS} 字符)"
        )

    # ====== 返回结果 ======
    if err:
        # 有错误输出 → 把错误和标准输出都展示
        return f"错误输出:\n{err}\n\n标准输出:\n{out}"
    return out or "(无输出)"
    # out or "(无输出)"：Python 的短路逻辑
    #   out = "5050"    → 真 → 返回 "5050"
    #   out = ""        → 假 → 返回 "(无输出)"


def _check_docker() -> bool:
    """检测 docker 是否可用（命令存在 + daemon 活着）。结果缓存，不重复探测。"""
    global _docker_available
    if _docker_available is not None:
        return _docker_available
    try:
        import subprocess

        r = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        _docker_available = r.returncode == 0 and bool(r.stdout.strip())
    except Exception:
        _docker_available = False
    return _docker_available


# ====== Q&A 问答笔记 ======
#
# Q1: import asyncio 和 import sys 是干什么的？
# A1: asyncio = 异步编程（子进程 + 超时控制）。
#     sys = 系统信息（sys.executable 取 Python 解释器路径）。
#     两个都是 Python 自带的，不需要 pip install。
#
# Q2: async def 和 def 有什么区别？
# A2: async def 定义的函数里可以用 await（等待时让出 CPU 去干别的事）。
#     子进程执行需要 5-10 秒，用 async 让等的时候不闲着。
#
# Q3: 为什么 preamble 不写在文件头部 import？
# A3: 文件头部的 import 是给主进程用的。子进程是独立的 Python 解释器，
#     有自己独立的内存空间，看不到主进程 import 了什么。
#
# Q4: 子进程的标志是什么？
# A4: 看代码里有没有 asyncio.create_subprocess_exec()。
#     有 → 代码跑在独立子进程。没有 → 跑在主进程。
#
# Q5: 为什么有两层 asyncio.wait_for？
# A5: 第一层管子进程启动（5 秒），第二层管代码执行（默认 10 秒）。
#     两道保险，防止不同阶段卡死。
#
# Q6: PIPE 是干什么的？
# A6: 管道。把子进程的 print 输出和报错信息"接"到主进程的变量里。
#     没有 PIPE → 输出直接打印到终端，主程序拿不到。
#
# Q7: .decode("utf-8") 是干什么？
# A7: 字节串（b"5050"）→ 字符串（"5050"）。
#     子进程返回的是原始字节，必须解码才能当普通文本用。
#     errors="replace" = 乱码用 � 替代，不崩溃。
#
# Q8: 子进程 vs eval() 的区别？
# A8: eval() 在当前进程跑代码 → 共享内存、文件、网络。
#     子进程在独立进程跑 → 崩溃、死循环、搞破坏都不影响主程序。
#     就像在一个隔音房间里拆弹——炸也炸隔壁，不影响你。
