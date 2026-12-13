"""Mistral API prices and cost computation.

Prices in USD per million tokens, read on 2026-10-06 from https://docs.mistral.ai/inference/pricing
and the model pages (mistral-embed: https://docs.mistral.ai/models/mistral-embed-23-12).
EUR conversion: ECB reference rate of 2026-10-05, 1 EUR = 1.1204 USD.
"""

from __future__ import annotations

USD_PER_EUR = 1.1204
PRICES_SOURCE = "docs.mistral.ai/inference/pricing (2026-10-06), ECB 1 EUR = 1.1204 USD (2026-10-05)"

# (input, output) in USD per 1M tokens. Keys are matched as prefixes of the model id.
PRICES_USD_PER_M: dict[str, tuple[float, float]] = {
    "mistral-embed": (0.10, 0.0),
    "codestral-embed": (0.15, 0.0),
    "ministral-3b": (0.10, 0.10),
    "ministral-8b": (0.15, 0.15),
    "ministral-14b": (0.20, 0.20),
    "mistral-small": (0.15, 0.60),
    "mistral-medium": (1.50, 7.50),
    "mistral-large": (0.50, 1.50),
    "codestral": (0.30, 0.90),
}
# Unknown models are billed at the most expensive known rate, so budgets stay conservative.
_FALLBACK = (1.50, 7.50)


def price_for(model: str) -> tuple[float, float]:
    best = None
    for prefix, price in PRICES_USD_PER_M.items():
        if model.startswith(prefix) and (best is None or len(prefix) > len(best[0])):
            best = (prefix, price)
    return best[1] if best else _FALLBACK


def cost_eur(model: str, tokens_in: int, tokens_out: int = 0) -> float:
    price_in, price_out = price_for(model)
    usd = (tokens_in * price_in + tokens_out * price_out) / 1_000_000
    return usd / USD_PER_EUR
