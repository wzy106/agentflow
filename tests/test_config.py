"""
config.py 单元测试 —— 统一配置管理

Config 类的属性是类属性（class-level），在类定义时一次性求值。
测试环境变量覆盖时需要 reload 模块，让类重新求值。
"""

import importlib


class TestConfigDefaults:
    """Config 类属性类型与值"""

    def test_llm_provider_is_str(self):
        from config import Config

        assert isinstance(Config().llm_provider, str)

    def test_base_url_contains_port(self):
        from config import Config

        assert "http" in Config().base_url

    def test_max_steps_is_int(self):
        from config import Config

        assert isinstance(Config().max_steps, int)

    def test_temperature_is_float(self):
        from config import Config

        assert isinstance(Config().temperature, float)

    def test_max_tokens_is_int(self):
        from config import Config

        assert isinstance(Config().max_tokens, int)

    def test_embedding_model_is_str(self):
        from config import Config

        assert isinstance(Config().embedding_model, str)

    def test_rag_data_dir_contains_rag(self):
        from config import Config

        assert "rag" in Config().rag_data_dir

    def test_host_is_str(self):
        from config import Config

        assert isinstance(Config().host, str)

    def test_port_is_int(self):
        from config import Config

        assert isinstance(Config().port, int)

    def test_api_auth_key_is_str(self):
        from config import Config

        assert isinstance(Config().api_auth_key, str)

    def test_system_prompt_not_empty(self):
        from config import Config

        assert len(Config().system_prompt) > 0


class TestConfigEnvOverride:
    """环境变量覆盖——需 reload 模块使类属性重新求值"""

    def test_override_max_steps(self, monkeypatch):
        monkeypatch.setenv("MAX_STEPS", "5")
        import config

        importlib.reload(config)
        assert config.Config().max_steps == 5

    def test_override_temperature(self, monkeypatch):
        monkeypatch.setenv("TEMPERATURE", "0.3")
        import config

        importlib.reload(config)
        assert config.Config().temperature == 0.3

    def test_override_port(self, monkeypatch):
        monkeypatch.setenv("PORT", "8080")
        import config

        importlib.reload(config)
        assert config.Config().port == 8080

    def test_override_max_tokens(self, monkeypatch):
        monkeypatch.setenv("MAX_TOKENS", "2048")
        import config

        importlib.reload(config)
        assert config.Config().max_tokens == 2048

    def test_override_primary_model(self, monkeypatch):
        monkeypatch.setenv("OPENAI_MODEL", "test-model-x")
        import config

        importlib.reload(config)
        assert config.Config().primary_model == "test-model-x"

    def test_invalid_int_falls_back_to_default(self, monkeypatch):
        """非法整数环境变量（如 MAX_STEPS=abc）回退默认值，不再导致 import 崩溃"""
        monkeypatch.setenv("MAX_STEPS", "not-a-number")
        import config

        importlib.reload(config)
        assert config.Config().max_steps == 10

    def test_invalid_float_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("TEMPERATURE", "hot")
        import config

        importlib.reload(config)
        assert config.Config().temperature == 0.7

    def test_invalid_port_falls_back_to_default(self, monkeypatch):
        monkeypatch.setenv("PORT", "abc")
        import config

        importlib.reload(config)
        assert config.Config().port == 9000


class TestConfigSingleton:
    """config 单例"""

    def test_config_is_config_instance(self, restore_config):
        from config import Config, config

        assert isinstance(config, Config)

    def test_config_has_all_attributes(self, restore_config):
        from config import config

        attrs = [
            "llm_provider",
            "api_key",
            "base_url",
            "primary_model",
            "backup_model",
            "max_steps",
            "temperature",
            "max_tokens",
            "llm_timeout",
            "embedding_model",
            "rag_data_dir",
            "api_auth_key",
            "host",
            "port",
            "system_prompt",
        ]
        for attr in attrs:
            assert hasattr(config, attr), f"缺少属性: {attr}"

    def test_llm_timeout_is_int(self, restore_config):
        from config import config

        assert isinstance(config.llm_timeout, int)
        assert config.llm_timeout > 0
