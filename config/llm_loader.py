# config/llm_loader.py
import os
import yaml
from typing import Dict, Any, Optional
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


class LLMConfigLoader:
    """LLM配置加载器，支持环境变量替换"""

    def __init__(self, config_path: str = "config/llm_config.yaml"):
        self.config_path = Path(config_path)
        self.configs = {}
        self._load_config()

    def _load_config(self):
        """加载并解析配置文件"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            raw_config = yaml.safe_load(f)

        # 替换环境变量
        self.configs = self._substitute_env_vars(raw_config)

    def _substitute_env_vars(self, obj):
        """递归替换环境变量 ${VAR_NAME}"""
        if isinstance(obj, dict):
            return {k: self._substitute_env_vars(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._substitute_env_vars(item) for item in obj]
        elif isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
            env_var = obj[2:-1]
            return os.getenv(env_var, "")
        else:
            return obj

    def get_profile(self, profile_name: str) -> Dict[str, Any]:
        """获取指定profile的配置"""
        profiles = self.configs.get("llm_profiles", {})
        if profile_name not in profiles:
            raise ValueError(f"LLM profile '{profile_name}' not found")
        return profiles[profile_name]

    def list_profiles(self) -> list:
        """列出所有可用profile"""
        return list(self.configs.get("llm_profiles", {}).keys())


# 全局单例
llm_config_loader = LLMConfigLoader()