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
    # OpenAI list prices from https://models.dev/api.json (provider "openai", fetched 2026-12-12; base tier,
    # i.e. prompts under 272k tokens). No cache_read price listed -> cached input priced as input.
    "gpt-4.1": (2.0, 8.0, 0.5, 0.0),
    "gpt-4.1-mini": (0.4, 1.6, 0.1, 0.0),
    "gpt-4o": (2.5, 10.0, 1.25, 0.0),
    "gpt-4o-2024-08-06": (2.5, 10.0, 1.25, 0.0),
    "gpt-4o-2024-11-20": (2.5, 10.0, 1.25, 0.0),
    "gpt-4o-mini": (0.15, 0.6, 0.075, 0.0),
    "gpt-5-nano": (0.05, 0.4, 0.005, 0.0),
    "gpt-5-pro": (15.0, 120.0, 15.0, 0.0),
    "gpt-5.1": (1.25, 10.0, 0.125, 0.0),
    "gpt-5.2": (1.75, 14.0, 0.175, 0.0),
    "gpt-5.2-pro": (21.0, 168.0, 21.0, 0.0),
    "gpt-5.3-codex": (1.75, 14.0, 0.175, 0.0),
    "gpt-5.4": (2.5, 15.0, 0.25, 0.0),
    "gpt-5.4-mini": (0.75, 4.5, 0.075, 0.0),
    "gpt-5.4-nano": (0.2, 1.25, 0.02, 0.0),
    "gpt-5.4-pro": (30.0, 180.0, 30.0, 0.0),
    "gpt-5.5": (5.0, 30.0, 0.5, 0.0),
    "gpt-5.5-pro": (30.0, 180.0, 30.0, 0.0),
    "gpt-5.6": (5.0, 30.0, 0.5, 6.25),
    "gpt-5.6-luna": (0.2, 1.2, 0.02, 0.25),
    "gpt-5.6-sol": (5.0, 30.0, 0.5, 6.25),
    "gpt-5.6-terra": (2.0, 12.0, 0.2, 2.5),
    "gpt-6-astra": (10.0, 50.0, 1.0, 12.5),
    "gpt-6-astra-healthcare": (10.0, 50.0, 1.0, 0.0),
    "gpt-6-luna": (0.1, 0.5, 0.01, 0.125),
    "gpt-6-sol": (2.0, 10.0, 0.2, 2.5),
    "gpt-6.1-sol": (2.0, 10.0, 0.1, 2.5),
    "gpt-6.1-sol-healthcare": (2.0, 10.0, 0.1, 0.0),
    "gpt-6.1-terra": (1.0, 5.0, 0.05, 1.25),
    "gpt-6.2-astra": (8.0, 40.0, 0.4, 10.0),
    "gpt-6.2-astra-healthcare": (8.0, 40.0, 0.4, 10.0),
    "gpt-6.2-sol": (2.0, 10.0, 0.1, 2.5),
    "gpt-6.2-sol-healthcare": (2.0, 10.0, 0.1, 2.5),
    "gpt-6.3-astra": (8.0, 40.0, 0.4, 10.0),
    "gpt-daybreak-blue-latest": (5.0, 30.0, 0.5, 6.25),
    "gpt-daybreak-red-latest": (12.5, 75.0, 1.25, 15.625),
    "o3": (2.0, 8.0, 0.5, 0.0),
    "o3-pro": (20.0, 80.0, 20.0, 0.0),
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
