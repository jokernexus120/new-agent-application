"""
  Universal token counter with model-aware auto-selection.
  Supports exact tokenizers (HuggingFace), tiktoken fallback, and zero-dependency approximation.
  """

import re
import threading
from typing import List, Any, Optional, Callable, Dict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.messages.utils import trim_messages


class UniversalTokenCounter:
    """
    Three-layer fallback token counter:
    1. Injected exact tokenizer (most accurate)
    2. tiktoken cl100k_base (good for English/code models)
    3. Zero-dependency character-based approximation (always works)
    """

    # Format overhead per message: role markers, separators, etc.
    FORMAT_OVERHEAD = 4

    def __init__(
            self,
            model_name: Optional[str] = None,
            tokenizer: Optional[Callable[[str], int]] = None,
    ):
        self.model_name = (model_name or "unknown").lower()
        self._custom_tokenizer = tokenizer
        self._tiktoken_encoding = None

        # Only try tiktoken if no exact tokenizer injected
        if tokenizer is None:
            self._try_load_tiktoken()

    def _try_load_tiktoken(self):
        """Attempt to load tiktoken. Silently fail if not installed."""
        try:
            import tiktoken
            self._tiktoken_encoding = tiktoken.get_encoding("cl100k_base")
        except ImportError:
            pass

    def count(self, text: str) -> int:
        """Count tokens for a single text string."""
        if not text:
            return 0

            # Priority 1: Exact tokenizer (e.g., Qwen, LLaMA)
        if self._custom_tokenizer:
            return self._custom_tokenizer(text)

            # Priority 2: tiktoken (good for GPT/Claude/LLaMA)
        if self._tiktoken_encoding:
            return len(self._tiktoken_encoding.encode(text))

            # Priority 3: Universal approximation (zero dependency)
        return self._approximate_count(text)

    def count_messages(self, messages: List[Any]) -> int:
        """Count total tokens for a list of messages including format overhead."""
        total = 0
        for msg in messages:
            content = self._extract_content(msg)
            total += self.count(content)

            # Add per-message format overhead (role markers, separators)
        total += len(messages) * self.FORMAT_OVERHEAD
        return total

    @staticmethod
    def _extract_content(msg: Any) -> str:
        """Extract text content from various message formats."""
        if isinstance(msg, BaseMessage):
            return msg.content or ""
        elif isinstance(msg, dict):
            return msg.get("content", "") or ""
        return str(msg)

    @staticmethod
    def _approximate_count(text: str) -> int:
        """
        Zero-dependency approximation based on character language features.
        Accuracy: ~±15% for mixed CJK/English, sufficient for truncation.
        """
        # CJK Unified Ideographs + Hiragana/Katakana + Korean
        cjk = sum(
            1
            for c in text
            if (
                    "\u4e00" <= c <= "\u9fff"  # Chinese
                    or "\u3040" <= c <= "\u30ff"  # Japanese
                    or "\uac00" <= c <= "\ud7af"
            # Korean
            )
        )

        # English words (not characters)
        en_words = len(re.findall(r"[a-zA-Z]+", text))

        # Number sequences (not digits)
        numbers = len(re.findall(r"\d+", text))

        # Calculate remaining characters (punctuation, spaces, symbols)
        accounted = cjk
        for word in re.findall(r"[a-zA-Z]+", text):
            accounted += len(word)
        for num in re.findall(r"\d+", text):
            accounted += len(num)
        others = max(len(text) - accounted, 0)

        # Weighted sum based on empirical token density
        total = (
                cjk * 1.0  # Chinese: ~1 token per character
                + en_words * 1.3  # English: ~1.3 tokens per word
                + numbers * 0.5  # Numbers: ~0.5 tokens per sequence
                + others * 0.5
        # Other: ~0.5 tokens per character
        )
        return max(int(total), 1)

    def __call__(self, messages: list) -> int:
        """Compatible with trim_messages token_counter interface."""
        return self.count_messages(messages)


class TokenCounterFactory:
    """
    Factory that creates the appropriate TokenCounter based on model name.
    Features:
    - Lazy-loads tokenizers on first use
    - Thread-safe singleton cache
    - Graceful fallback on load failure
    """

    _lock = threading.Lock()
    _cache: Dict[str, UniversalTokenCounter] = {}

    # Model name -> HuggingFace tokenizer path mapping
    _HF_MODEL_MAP: Dict[str, str] = {
        # Qwen series
        "qwen": "Qwen/Qwen2-7B-Instruct",
        "qwen2": "Qwen/Qwen2-7B-Instruct",
        "qwen2.5": "Qwen/Qwen2.5-7B-Instruct",
        "qwen-plus": "Qwen/Qwen2.5-72B-Instruct",
        "qwen-max": "Qwen/Qwen2.5-72B-Instruct",
        "qwen-turbo": "Qwen/Qwen2-7B-Instruct",
        "qwen-long": "Qwen/Qwen2-7B-Instruct",
        # ChatGLM series
        "chatglm": "THUDM/chatglm3-6b",
        "glm": "THUDM/chatglm3-6b",
        "glm-4": "THUDM/glm-4-9b-chat",
        "glm-4-plus": "THUDM/glm-4-9b-chat",
        # Baichuan series
        "baichuan": "baichuan-inc/Baichuan2-7B-Chat",
        "baichuan2": "baichuan-inc/Baichuan2-7B-Chat",
        # Yi series
        "yi": "01-ai/Yi-6B-Chat",
        "yi-34b": "01-ai/Yi-34B-Chat",
        # InternLM series
        "internlm": "internlm/internlm2-chat-7b",
        "internlm2": "internlm/internlm2-chat-7b",
        # DeepSeek series
        "deepseek": "deepseek-ai/deepseek-llm-7b-chat",
        "deepseek-chat": "deepseek-ai/deepseek-llm-7b-chat",
    }

    @classmethod
    def create(cls, model_name: Optional[str] = None) -> UniversalTokenCounter:
        """
        Create a TokenCounter for the given model.
        Returns cached instance if available.
        """
        if not model_name:
            return UniversalTokenCounter()

        model_key = model_name.lower().strip()

        # Check cache first
        with cls._lock:
            if model_key in cls._cache:
                return cls._cache[model_key]

                # Create new counter
        counter = cls._create_for_model(model_key)

        # Cache it
        with cls._lock:
            cls._cache[model_key] = counter

        return counter

    @classmethod
    def _create_for_model(cls, model_name: str) -> UniversalTokenCounter:
        """Internal factory method with fallback chain."""
        # Try 1: Load exact HuggingFace tokenizer for CJK models
        hf_path = cls._resolve_hf_path(model_name)
        if hf_path:
            tokenizer = cls._load_hf_tokenizer(hf_path)
            if tokenizer:
                return UniversalTokenCounter(
                    model_name=model_name,
                    tokenizer=lambda t: len(tokenizer.encode(t, add_special_tokens=False)),
                )

                # Try 2: Use tiktoken for Western models
        if cls._is_tiktoken_model(model_name):
            counter = UniversalTokenCounter(model_name=model_name)
            if counter._tiktoken_encoding:
                return counter

                # Fallback: Zero-dependency approximation
        return UniversalTokenCounter(model_name=model_name)

    @classmethod
    def _resolve_hf_path(cls, model_name: str) -> Optional[str]:
        """Map model name to HuggingFace tokenizer path."""
        # Exact match
        if model_name in cls._HF_MODEL_MAP:
            return cls._HF_MODEL_MAP[model_name]

            # Prefix match (e.g., "qwen-plus-latest" matches "qwen-plus")
        for key, path in sorted(cls._HF_MODEL_MAP.items(), key=lambda x: -len(x[0])):
            if model_name.startswith(key):
                return path

        return None

    @classmethod
    def _is_tiktoken_model(cls, model_name: str) -> bool:
        """Check if model is likely compatible with tiktoken."""
        keywords = [
            "gpt",
            "claude",
            "llama",
            "mistral",
            "mixtral",
            "gemma",
            "phi",
            "vicuna",
            "alpaca",
            "openai",
            "anthropic",
        ]
        return any(kw in model_name for kw in keywords)

    @classmethod
    def _load_hf_tokenizer(cls, model_path: str):
        """
        Lazy-load a HuggingFace tokenizer.
        Returns None on failure to allow graceful fallback.
        """
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
            )
        except Exception as e:
            import logging

            logging.getLogger(__name__).warning(
                f"Failed to load tokenizer '{model_path}': {e}. "
                f"Falling back to approximate counting."
            )
            return None