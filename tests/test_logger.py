"""
logger.py 单元测试 —— 日志系统（Day 25）

测试要点：
  1. 幂等：setup_logging() 调多次不会重复挂 handler（防止日志打两遍）
  2. 命名：get_logger("xxx") 挂在 agent 树下（agent.xxx）
  3. 级别过滤：低于门槛的日志被丢弃（用 pytest 内置 caplog 捕获验证）
  4. 文件输出：日志真的写进了文件

caplog 是 pytest 内置 fixture——它往 logging 全局 root 挂一个临时 handler，
我们的 logger 保持 propagate=True，日志会一路传到 root，所以 caplog 抓得到。
"""

import logging
import os

import pytest

from logger import _ROOT_NAME, get_logger, setup_logging


class TestSetupLogging:
    """setup_logging() 的幂等性和 handler 配置"""

    def test_returns_agent_root_logger(self):
        root = setup_logging()
        assert root.name == _ROOT_NAME

    def test_has_two_handlers(self):
        """一个终端出口（StreamHandler）+ 一个文件出口（RotatingFileHandler）"""
        root = setup_logging()
        assert len(root.handlers) == 2

    def test_idempotent(self):
        """调两次不会变成 4 个 handler——幂等保护生效"""
        setup_logging()
        root = setup_logging()
        assert len(root.handlers) == 2

    def test_force_rebuilds_handlers(self):
        """force=True 强制重建，重建后仍是 2 个（旧的被 close + clear）"""
        root = setup_logging(force=True)
        assert len(root.handlers) == 2


class TestGetLogger:
    """get_logger() 的命名规则"""

    def test_named_logger_under_agent_tree(self):
        assert get_logger("rag").name == "agent.rag"

    def test_empty_name_returns_root(self):
        assert get_logger().name == "agent"

    def test_same_name_same_instance(self):
        """logging.getLogger 是仓库模式——同名返回同一个对象"""
        assert get_logger("tools") is get_logger("tools")


class TestLevelFilter:
    """级别门槛——低于门槛的日志被丢弃"""

    def test_info_captured_debug_dropped(self, caplog):
        lg = get_logger("test_levels")
        with caplog.at_level(logging.INFO, logger=_ROOT_NAME):
            lg.debug("debug 消息不该出现")
            lg.info("info 消息应该出现")
        assert "info 消息应该出现" in caplog.text
        assert "debug 消息不该出现" not in caplog.text

    def test_warning_captured_at_warning_level(self, caplog):
        lg = get_logger("test_levels")
        with caplog.at_level(logging.WARNING, logger=_ROOT_NAME):
            lg.info("info 被门槛拦住")
            lg.warning("warning 通过门槛")
        assert "warning 通过门槛" in caplog.text
        assert "info 被门槛拦住" not in caplog.text


class TestFileOutput:
    """日志写入文件"""

    @pytest.fixture
    def temp_log_dir(self, tmp_path):
        """把日志目录临时指到 pytest 的临时目录，测试完恢复原状。

        注意：必须改 logger 模块持有的那个 config 实例！
        test_config.py 会 importlib.reload(config)——重载后 config 模块里的
        config 是新实例，而 logger.py 在 import 时抓住的还是旧实例。
        直接 from config import config 改的是新实例，logger 根本看不到。

        不用 monkeypatch 的原因：恢复顺序要自己控制——
        必须先改回 log_dir 再 setup_logging(force=True)，让 handler 指回原目录。
        """
        import logger as logger_module

        old_dir = logger_module.config.log_dir
        logger_module.config.log_dir = str(tmp_path)
        setup_logging(force=True)  # 重建 handler，让文件出口指向临时目录
        yield tmp_path
        logger_module.config.log_dir = old_dir
        setup_logging(force=True)  # 恢复——handler 指回原目录（顺便 close 临时文件）

    def test_log_written_to_file(self, temp_log_dir):
        lg = get_logger("test_file")
        lg.info("写入文件测试消息")

        log_file = os.path.join(str(temp_log_dir), "agent.log")
        assert os.path.exists(log_file)
        with open(log_file, encoding="utf-8") as f:
            content = f.read()
        assert "写入文件测试消息" in content
        # 验证 Formatter 格式生效：级别 + 模块名都在
        assert "[INFO]" in content
        assert "agent.test_file" in content

    def test_request_id_in_log_line(self, temp_log_dir):
        """请求级追踪 ID：contextvar 设值后，同上下文的所有日志自动带上 [rid]"""
        from logger import request_id_var

        token = request_id_var.set("req12345")
        try:
            get_logger("test_rid").info("带请求ID的日志")
        finally:
            request_id_var.reset(token)

        log_file = os.path.join(str(temp_log_dir), "agent.log")
        with open(log_file, encoding="utf-8") as f:
            content = f.read()
        assert "[req12345]" in content
        assert "带请求ID的日志" in content
