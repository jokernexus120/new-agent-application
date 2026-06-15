from typing import Dict, Any, List, Optional
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult, ChatGeneration
from langchain_openai import ChatOpenAI
from pydantic import Field
import asyncio
import json
from langchain_core.messages import AIMessage
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


class SceneAwareGateway(BaseChatModel):
    """
    场景感知的AI网关
    不同场景使用不同的模型配置和降级策略
    """

    # ── Pydantic fields (required by BaseChatModel / Pydantic v2) ──────────
    scene_name: str = Field(default="")
    config: Dict[str, Any] = Field(default_factory=dict)
    primary_config: Dict[str, Any] = Field(default_factory=dict)
    fallback_configs: List[Any] = Field(default_factory=list)
    cache_config: Dict[str, Any] = Field(default_factory=dict)
    circuit_config: Dict[str, Any] = Field(default_factory=dict)
    degradation_config: Dict[str, Any] = Field(default_factory=dict)
    models_status: Dict[str, Any] = Field(default_factory=dict)
    failure_counts: Dict[str, int] = Field(default_factory=dict)
    circuit_until: Dict[str, Any] = Field(default_factory=dict)
    stats: Dict[str, Any] = Field(default_factory=lambda: {
        "total_requests": 0,
        "cache_hits": 0,
        "fallback_used": 0,
        "circuit_breaker_trips": 0,
        "avg_response_time": 0,
    })
    cache: Optional[Any] = Field(default=None)

    def __init__(self, scene_name: str, scene_config: Dict[str, Any], **kwargs):
        super().__init__(
            scene_name=scene_name,
            config=scene_config,
            primary_config=scene_config.get("primary", {}),
            fallback_configs=scene_config.get("fallbacks", []),
            cache_config=scene_config.get("cache", {"enabled": False}),
            circuit_config=scene_config.get("circuit_breaker", {"threshold": 3, "timeout": 60}),
            degradation_config=scene_config.get("degradation", {}),
            **kwargs,
        )

    def _get_model_key(self, provider: str, model: str) -> str:
        return f"{provider}:{model}"

    def _should_degrade(self, provider: str, model: str) -> bool:
        key = self._get_model_key(provider, model)
        if key in self.circuit_until and datetime.now() < self.circuit_until[key]:
            return True
        fail_count = self.failure_counts.get(key, 0)
        if fail_count >= self.circuit_config.get("threshold", 3):
            self.circuit_until[key] = datetime.now() + timedelta(
                seconds=self.circuit_config.get("timeout", 60)
            )
            self.stats["circuit_breaker_trips"] += 1
            return True
        return False

    def _record_failure(self, provider: str, model: str):
        key = self._get_model_key(provider, model)
        self.failure_counts[key] = self.failure_counts.get(key, 0) + 1

    def _record_success(self, provider: str, model: str):
        key = self._get_model_key(provider, model)
        self.failure_counts[key] = 0
        if key in self.circuit_until:
            del self.circuit_until[key]

    async def _create_llm_instance(self, provider: str, model_config: Dict) -> ChatOpenAI:
        if provider == "dashscope":
            return ChatOpenAI(
                base_url=model_config.get("base_url"),
                api_key=model_config.get("api_key"),
                model=model_config.get("model"),
                temperature=model_config.get("temperature", 0),
                timeout=model_config.get("timeout", 30),
                max_retries=model_config.get("max_retries", 2),
            )
        elif provider == "openai":
            return ChatOpenAI(
                api_key=model_config.get("api_key"),
                model=model_config.get("model"),
                temperature=model_config.get("temperature", 0),
                timeout=model_config.get("timeout", 30),
            )
        else:
            raise ValueError(f"Unsupported provider: {provider}")

    async def _call_llm_with_timeout(self, provider: str, model_config: Dict,
                                     messages: List[BaseMessage]) -> str:
        llm = await self._create_llm_instance(provider, model_config)
        try:
            start_time = datetime.now()
            response = await asyncio.wait_for(
                llm.ainvoke(messages),
                timeout=model_config.get("timeout", 30),
            )
            elapsed = (datetime.now() - start_time).total_seconds()
            self.stats["avg_response_time"] = (
                self.stats["avg_response_time"] * 0.9 + elapsed * 0.1
            )
            return response.content
        except asyncio.TimeoutError:
            logger.warning(f"[{self.scene_name}] {provider}/{model_config.get('model')} timeout")
            raise
        except Exception as e:
            logger.error(f"[{self.scene_name}] {provider}/{model_config.get('model')} error: {e}")
            raise

    async def _get_simplified_response(self, messages: List[BaseMessage]) -> str:
        user_query = ""
        for msg in reversed(messages):
            if hasattr(msg, "type") and msg.type == "human":
                user_query = msg.content
                break
        if self.scene_name == "intent":
            default_intent = self.degradation_config.get("default_intent", "general_query")
            return json.dumps({"intent": default_intent, "confidence": 0.3, "degraded": True})
        elif self.scene_name == "extraction":
            return json.dumps({"extracted": {}, "degraded": True})
        else:
            return f"【系统提示】当前AI服务繁忙，您的消息已收到：\"{user_query[:50]}...\"。请稍后重试或联系人工客服。"

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs,
    ) -> ChatResult:
        self.stats["total_requests"] += 1

        # 1. Cache (if enabled)
        if self.cache_config.get("enabled", False):
            pass

        # 2. Try primary model
        response = None
        try:
            if not self._should_degrade(
                self.primary_config.get("provider"),
                self.primary_config.get("model"),
            ):
                response = await self._call_llm_with_timeout(
                    self.primary_config.get("provider"),
                    self.primary_config,
                    messages,
                )
                self._record_success(
                    self.primary_config.get("provider"),
                    self.primary_config.get("model"),
                )
                logger.info(f"[{self.scene_name}] Primary model succeeded")
        except Exception as e:
            logger.error(f"[{self.scene_name}] Primary model failed: {e}")
            self._record_failure(
                self.primary_config.get("provider"),
                self.primary_config.get("model"),
            )

        # 3. Try fallbacks
        if not response:
            for fallback in self.fallback_configs:
                if not self._should_degrade(fallback.get("provider"), fallback.get("model")):
                    try:
                        response = await self._call_llm_with_timeout(
                            fallback.get("provider"), fallback, messages
                        )
                        self._record_success(fallback.get("provider"), fallback.get("model"))
                        self.stats["fallback_used"] += 1
                        logger.info(
                            f"[{self.scene_name}] Fallback to {fallback.get('provider')}/{fallback.get('model')}"
                        )
                        break
                    except Exception as e:
                        logger.error(f"[{self.scene_name}] Fallback failed: {e}")
                        self._record_failure(fallback.get("provider"), fallback.get("model"))

        # 4. Degraded response
        if not response:
            if self.degradation_config.get("simplified_response", True):
                response = await self._get_simplified_response(messages)
                logger.warning(f"[{self.scene_name}] Using simplified degradation response")
            else:
                raise Exception(f"[{self.scene_name}] All models failed and no degradation available")

        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=response))]
        )

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs,
    ) -> ChatResult:
        # Sync path not used — all calls go through _agenerate
        raise NotImplementedError("SceneAwareGateway is async-only — use ainvoke()")

    def with_structured_output(self, schema, **kwargs):
        """Delegate structured output to a real ChatOpenAI instance built from primary config."""
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            base_url=self.primary_config.get("base_url"),
            api_key=self.primary_config.get("api_key"),
            model=self.primary_config.get("model"),
            temperature=self.primary_config.get("temperature", 0),
            timeout=self.primary_config.get("timeout", 30),
            max_retries=self.primary_config.get("max_retries", 2),
        )
        return llm.with_structured_output(schema, **kwargs)

    def bind_tools(self, tools, **kwargs):
        """Delegate tool binding to a real ChatOpenAI instance built from primary config."""
        llm = ChatOpenAI(
            base_url=self.primary_config.get("base_url"),
            api_key=self.primary_config.get("api_key"),
            model=self.primary_config.get("model"),
            temperature=self.primary_config.get("temperature", 0),
            timeout=self.primary_config.get("timeout", 30),
            max_retries=self.primary_config.get("max_retries", 2),
        )
        return llm.bind_tools(tools, **kwargs)

    @property
    def _llm_type(self) -> str:
        return f"scene_aware_gateway_{self.scene_name}"
