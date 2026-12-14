"""
HydraBot free-tier guard for Gemini API.

Free-tier limits observed 14 Dec 2026 (per project, per model):
  - Gemini Flash: 5 requests / minute, 20 requests / day
  - Gemma 4 31B: 16,000 input tokens / minute (GenerateContentInputTokensPerModelPerMinute-FreeTier)
Daily quotas reset at midnight Pacific time.

What this does (patched onto GeneralLlm at import time):
  1. Paces calls per model: at most one call every MIN_INTERVAL_S seconds.
  2. On a per-minute 429: waits the server's retryDelay, retries the same model.
  3. On a per-day 429: marks that model exhausted and moves the llm to the next
     model in its pool. If every model in the pool is exhausted, raises.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time

from forecasting_tools import GeneralLlm

logger = logging.getLogger(__name__)

MIN_INTERVAL_S = 13.0  # 5 RPM -> one call per 12 s; 1 s safety margin
MAX_MINUTE_RETRIES = 6

# Fallback order inside each pool. Each model has its own 20/day free quota.
POOLS: list[list[str]] = [
    [
        "gemini/gemini-3.8-flash",
        "gemini/gemini-3.7-flash",
        "gemini/gemini-3.6-flash",
        "gemini/gemini-3.5-flash",
        "gemini/gemini-3.1-flash-lite",
    ],
    [
        "gemini/gemma-4-31b-it",
        "gemini/gemini-3.1-flash-lite",
        "gemini/gemini-3.5-flash",
    ],
]

_locks: dict[str, asyncio.Lock] = {}
_last_call: dict[str, float] = {}
_exhausted_until: dict[str, float] = {}


def _pool_for(model: str) -> list[str]:
    for pool in POOLS:
        if model in pool:
            return pool
    return [model]


def _is_exhausted(model: str) -> bool:
    return _exhausted_until.get(model, 0.0) > time.time()


def _retry_delay_s(msg: str, default: float) -> float:
    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', msg)
    if m:
        return float(m.group(1))
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg)
    if m:
        return float(m.group(1))
    return default


def _classify_429(msg: str) -> str | None:
    if "RESOURCE_EXHAUSTED" not in msg and "429" not in msg:
        return None
    if "PerDay" in msg or "per day" in msg:
        return "day"
    if "InputTokens" in msg or "input_token" in msg:
        return "tokens"
    if "PerMinute" in msg or "per minute" in msg:
        return "minute"
    return "minute"


_original = GeneralLlm._mockable_direct_call_to_model


async def _guarded_call(self: GeneralLlm, prompt, *args, **kwargs):
    if not str(self.model).startswith("gemini/"):
        return await _original(self, prompt, *args, **kwargs)

    minute_retries = 0
    while True:
        pool = _pool_for(self.model)
        if _is_exhausted(self.model):
            alternatives = [m for m in pool if not _is_exhausted(m)]
            if not alternatives:
                raise RuntimeError(
                    f"HydraBot: all models in pool {pool} have hit their free daily quota"
                )
            logger.warning(f"HydraBot: {self.model} exhausted today -> switching to {alternatives[0]}")
            self.model = alternatives[0]

        model = self.model
        lock = _locks.setdefault(model, asyncio.Lock())
        async with lock:
            wait = MIN_INTERVAL_S - (time.time() - _last_call.get(model, 0.0))
            if wait > 0:
                await asyncio.sleep(wait)
            _last_call[model] = time.time()
            try:
                return await _original(self, prompt, *args, **kwargs)
            except Exception as e:  # litellm.RateLimitError and wrappers
                msg = str(e)
                kind = _classify_429(msg)
                if kind == "day":
                    delay = _retry_delay_s(msg, 3600.0)
                    _exhausted_until[model] = time.time() + delay
                    logger.warning(f"HydraBot: daily quota hit on {model}; exhausted for {delay:.0f}s")
                    continue
                if kind == "tokens":
                    # Prompt too large for this model's tokens-per-minute cap
                    # (Gemma free tier: 16k input tokens/min). Rest it briefly, move on.
                    _exhausted_until[model] = time.time() + 90.0
                    logger.warning(f"HydraBot: token-per-minute cap on {model}; trying next model in pool")
                    continue
                if kind == "minute" and minute_retries < MAX_MINUTE_RETRIES:
                    minute_retries += 1
                    delay = _retry_delay_s(msg, 60.0) + 1.0
                    logger.warning(f"HydraBot: per-minute limit on {model}; sleeping {delay:.0f}s")
                    _last_call[model] = time.time() + delay
                    await asyncio.sleep(delay)
                    continue
                raise


GeneralLlm._mockable_direct_call_to_model = _guarded_call  # type: ignore[method-assign]
