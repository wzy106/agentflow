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


@pytest.fixture
def restore_config():
    """测试后 reload config 模块，恢复默认值——防止 TestConfigEnvOverride 的状态泄漏影响后续测试"""
    import importlib

    import config

    yield
    importlib.reload(config)
