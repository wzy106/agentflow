"""
pytest 共享 fixtures —— 所有测试文件都能直接用。
"""

import os
import sys

import pytest

# 把项目根目录加入 sys.path，确保测试能 import 项目模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def sample_memory():
    """创建一个带 system_prompt 的 ConversationMemory 实例"""
    from memory import ConversationMemory

    return ConversationMemory(system_prompt="你是一个测试助手")


@pytest.fixture
def clean_rag():
    """返回清空后的 RAG 实例，测试完自动清理"""
    from rag import rag

    rag.clear()
    yield rag
    rag.clear()


@pytest.fixture(autouse=True)
def disable_docker_autodetect(monkeypatch):
    """单元测试默认固定走子进程沙箱，避免宿主 Docker 影响用例。

    CI runner 自带 Docker daemon，execute_code(sandbox="auto") 会自动走容器；
    首次 docker run 要拉 python:3.11-slim 镜像，拉取时间挤占 10s 执行超时，
    会让 print('hello') 这类用例偶发超时（3.10 job 曾因此翻车）。
    显式 sandbox="docker" 的用例不走 auto 检测，不受影响。
    """
    import code_exec

    monkeypatch.setattr(code_exec, "_check_docker", lambda: False)


@pytest.fixture
def restore_config():
    """测试后 reload config 模块，恢复默认值——防止 TestConfigEnvOverride 的状态泄漏影响后续测试"""
    import importlib

    import config

    yield
    importlib.reload(config)
