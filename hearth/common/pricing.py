"""Token estimates and $ pricing. Prices are USD per million tokens, list price, no batch discount.

Estimates (est_*) are for the live ledger. Pitch numbers come from measured bench A/B runs.
"""
import os

# (input, output, cache_read, cache_write) USD per 1M tokens, matched by model-name prefix.
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-4": (5.0, 25.0, 0.50, 6.25),
    "claude-sonnet-4": (3.0, 15.0, 0.30, 3.75),
    "claude-haiku-4": (1.0, 5.0, 0.10, 1.25),
    "claude-3-5-haiku": (0.8, 4.0, 0.08, 1.0),
    "gpt-5-mini": (0.25, 2.0, 0.025, 0.0),
    "gpt-5": (1.25, 10.0, 0.125, 0.0),
}
DEFAULT_PRICE = PRICES["claude-sonnet-4"]

GPU_USD_PER_HOUR = float(os.environ.get("HEARTH_GPU_USD_PER_HOUR", "0.55"))  # A6000 median rental
# Tokens a frontier agent spends per delegated task beyond the raw content (reading tool output, re-reasoning).
ANSWER_OVERHEAD_TOKENS = int(os.environ.get("HEARTH_ANSWER_OVERHEAD_TOKENS", "300"))


def price_for(model: str | None) -> tuple[float, float, float, float]:
    if model:
        m = model.lower()
        for prefix in sorted(PRICES, key=len, reverse=True):
            if m.startswith(prefix):
                return PRICES[prefix]
    return DEFAULT_PRICE


def estimate_tokens(text: str | None) -> int:
    return 0 if not text else max(1, len(text) // 4)


def usd(model: str | None, input_tokens=0, output_tokens=0, cache_read=0, cache_write=0) -> float:
    pi, po, pr, pw = price_for(model)
    return (input_tokens * pi + output_tokens * po + cache_read * pr + cache_write * pw) / 1e6


def delegated_savings(content_tokens: int, answer_tokens: int, frontier_model: str | None) -> tuple[int, float]:
    """Frontier input tokens avoided because the helper read the content instead of the main agent."""
    saved = max(0, content_tokens + ANSWER_OVERHEAD_TOKENS - answer_tokens)
    return saved, usd(frontier_model, input_tokens=saved)


def gpu_cost(gpu_seconds: float) -> float:
    return gpu_seconds * GPU_USD_PER_HOUR / 3600
