import logging
import tiktoken
from typing import Any, Dict, List
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_core.messages import BaseMessage

logger = logging.getLogger(__name__)

PRICE_PER_1K_TOKENS = {
    "qwen-turbo": {"input": 0.0005, "output": 0.0012},
    "qwen-turbo-latest": {"input": 0.0005, "output": 0.0012},
    "qwen-plus": {"input": 0.0008, "output": 0.002},
    "qwen-plus-latest": {"input": 0.0008, "output": 0.002},
    "qwen-max": {"input": 0.004, "output": 0.008},
    "qwen-max-latest": {"input": 0.004, "output": 0.008},
}


def count_string_tokens(text: str, encoding_name="cl100k_base") -> int:
    """Count tokens using tiktoken (cl100k_base is closest to Qwen tokenizer)."""
    if not text:
        return 0
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(text))


class TokenCostCallback(AsyncCallbackHandler):
    def __init__(self):
        self.calls: List[Dict[str, Any]] = []
        self._pending_prompts: List[str] = []

    async def on_llm_start(self, serialized, prompts, **kwargs) -> None:
        """Capture input before the call."""
        self._pending_prompts = []
        for p in prompts:
            if isinstance(p, BaseMessage):
                self._pending_prompts.append(p.content or "")
            elif isinstance(p, dict):
                self._pending_prompts.append(p.get("content", "") or "")
            elif isinstance(p, str):
                self._pending_prompts.append(p)
            else:
                self._pending_prompts.append(str(p))

    async def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        for generation_list in response.generations:
            for gen in generation_list:
                # Try exact usage from provider first
                usage = {}
                gen_info = getattr(gen, "generation_info", None) or {}
                if isinstance(gen_info, dict):
                    usage = gen_info.get("usage") or gen_info.get("token_usage") or {}

                if not usage and response.llm_output:
                    usage = response.llm_output.get("usage") or response.llm_output.get("token_usage") or {}

                    # Extract model name
                model = "unknown"
                if response.llm_output:
                    model = response.llm_output.get("model_name", "unknown")
                if model == "unknown" and hasattr(gen, "message"):
                    model = getattr(gen.message, "response_metadata", {}).get("model_name", "unknown")

                if usage and (usage.get("prompt_tokens") or usage.get("total_tokens")):
                    # Use provider-reported exact numbers
                    prompt_tokens = usage.get("prompt_tokens", 0) or usage.get("input_tokens", 0)
                    completion_tokens = usage.get("completion_tokens", 0) or usage.get("output_tokens", 0)
                    total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)
                else:
                    # Fallback: count with tiktoken
                    prompt_text = "\n".join(self._pending_prompts)
                    output_text = getattr(gen, "text", "") or ""
                    if not output_text and hasattr(gen, "message"):
                        output_text = getattr(gen.message, "content", "") or ""

                    prompt_tokens = count_string_tokens(prompt_text)
                    completion_tokens = count_string_tokens(output_text)
                    total_tokens = prompt_tokens + completion_tokens

                pricing = PRICE_PER_1K_TOKENS.get(model, {"input": 0.001, "output": 0.002})
                input_cost = (prompt_tokens / 1000) * pricing["input"]
                output_cost = (completion_tokens / 1000) * pricing["output"]
                total_cost = input_cost + output_cost

                call_info = {
                    "model": model,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "input_cost_cny": round(input_cost, 6),
                    "output_cost_cny": round(output_cost, 6),
                    "total_cost_cny": round(total_cost, 6),
                }
                self.calls.append(call_info)

                logger.info(
                    f"LLM call: {model} | tokens={total_tokens} "
                    f"(in={prompt_tokens}, out={completion_tokens}) | "
                    f"cost=¥{total_cost:.6f}"
                )

    def get_summary(self) -> Dict[str, Any]:
        if not self.calls:
            return {"calls": 0, "total_tokens": 0, "total_cost_cny": 0.0}
        return {
            "calls": len(self.calls),
            "total_tokens": sum(c["total_tokens"] for c in self.calls),
            "total_prompt_tokens": sum(c["prompt_tokens"] for c in self.calls),
            "total_completion_tokens": sum(c["completion_tokens"] for c in self.calls),
            "total_cost_cny": round(sum(c["total_cost_cny"] for c in self.calls), 6),
            "breakdown": self.calls,
        }

    def reset(self):
        self.calls = []
        self._pending_prompts = []