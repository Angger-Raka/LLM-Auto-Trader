"""Pydantic models for structured LLM response validation.

The trade-action symbol regex is built dynamically from the configured quote
currency at module import time, so the bot supports USDT, USDC, BUSD, USD, etc.
without code edits.
"""

from __future__ import annotations

import json
import os
import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from src.utils.errors import LLMParseError
from src.utils.logger import get_logger

log = get_logger(__name__)


def _quote_ccy() -> str:
    """Quote currency, read at validator-build time from env.

    We intentionally read the env var rather than importing ``Settings`` here
    to avoid a circular import (``Settings`` may import LLM modules).
    """
    return (os.getenv("EXCHANGE_QUOTE_CCY") or "USDT").upper()


_SYMBOL_PATTERN = rf"^[A-Z0-9]+/{_quote_ccy()}(:.+)?$"


class ActionType(str, Enum):
    OPEN_LONG = "open_long"
    OPEN_SHORT = "open_short"
    CLOSE = "close"
    ADJUST_SL = "adjust_sl"
    ADJUST_TP = "adjust_tp"
    ADD_TO_POSITION = "add_to_position"
    REDUCE_POSITION = "reduce_position"
    HOLD = "hold"


class TradeAction(BaseModel):
    """A single trading action from the LLM."""

    action: ActionType
    symbol: str = Field(pattern=_SYMBOL_PATTERN)
    size_pct: float | None = Field(default=None, ge=1, le=25)
    leverage: int | None = Field(default=None, ge=1, le=5)
    order_type: Literal["market", "limit"] = "market"
    entry_price: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    reasoning: str = Field(min_length=5, max_length=500)

    @model_validator(mode="after")
    def validate_new_position_requirements(self) -> TradeAction:
        if self.action in (ActionType.OPEN_LONG, ActionType.OPEN_SHORT):
            if self.stop_loss is None:
                raise ValueError("stop_loss is required for new positions")
            if self.size_pct is None:
                raise ValueError("size_pct is required for new positions")
            if self.leverage is None:
                raise ValueError("leverage is required for new positions")
            if self.take_profit is not None and self.stop_loss is not None:
                if self.action == ActionType.OPEN_LONG:
                    if self.entry_price and self.take_profit <= self.entry_price:
                        raise ValueError("take_profit must be above entry for long")
                    if self.entry_price and self.stop_loss >= self.entry_price:
                        raise ValueError("stop_loss must be below entry for long")
                elif self.action == ActionType.OPEN_SHORT:
                    if self.entry_price and self.take_profit >= self.entry_price:
                        raise ValueError("take_profit must be below entry for short")
                    if self.entry_price and self.stop_loss <= self.entry_price:
                        raise ValueError("stop_loss must be above entry for short")
        return self


class MarketAssessment(BaseModel):
    """LLM's market assessment."""

    trend: Literal["bullish", "bearish", "neutral"]
    confidence: float = Field(ge=0.0, le=1.0)
    regime: Literal["trending_up", "trending_down", "ranging", "volatile"]
    key_factors: list[str] = Field(min_length=1, max_length=5)


class LLMResponse(BaseModel):
    """Complete validated LLM response."""

    market_assessment: MarketAssessment
    actions: list[TradeAction] = Field(max_length=4)
    next_check_minutes: int = Field(ge=5, le=120)
    risk_notes: str = ""


_TREND_SYNONYMS: dict[str, str] = {
    "bullish": "bullish",
    "up": "bullish",
    "uptrend": "bullish",
    "long": "bullish",
    "bearish": "bearish",
    "down": "bearish",
    "downtrend": "bearish",
    "short": "bearish",
    "neutral": "neutral",
    "sideways": "neutral",
    "flat": "neutral",
    "calm": "neutral",
    "mixed": "neutral",
}

_REGIME_SYNONYMS: dict[str, str] = {
    "trending_up": "trending_up",
    "bull": "trending_up",
    "bullish": "trending_up",
    "uptrend": "trending_up",
    "trend_up": "trending_up",
    "trending_down": "trending_down",
    "bear": "trending_down",
    "bearish": "trending_down",
    "downtrend": "trending_down",
    "trend_down": "trending_down",
    "ranging": "ranging",
    "calm": "ranging",
    "sideways": "ranging",
    "chop": "ranging",
    "choppy": "ranging",
    "consolidation": "ranging",
    "range": "ranging",
    "flat": "ranging",
    "neutral": "ranging",
    "volatile": "volatile",
    "high_vol": "volatile",
    "crisis": "volatile",
    "turbulent": "volatile",
    "whipsaw": "volatile",
    "stressed": "volatile",
}


_NO_ACTION_SYNONYMS = {
    "hold",
    "wait",
    "none",
    "no_action",
    "no_trade",
    "skip",
    "avoid",
    "close_or_avoid",
    "stay_flat",
}

_POSITION_SIZING_ACTIONS = {
    "open_long",
    "open_short",
    "add_to_position",
    "reduce_position",
}


def _normalize_response_data(data: dict) -> dict:
    """Coerce common LLM formatting deviations to match ``LLMResponse``."""
    out = dict(data)

    raw_ma = out.get("market_assessment")
    ma = dict(raw_ma) if isinstance(raw_ma, dict) else {}
    raw_trend = str(ma.get("trend") or "neutral").strip().lower()
    ma["trend"] = _TREND_SYNONYMS.get(raw_trend, "neutral")

    try:
        conf = float(ma.get("confidence", 0.5))
    except (TypeError, ValueError):
        conf = 0.5
    if 1.0 < conf <= 100.0:
        conf = conf / 100.0
    ma["confidence"] = max(0.0, min(1.0, conf))

    raw_regime = str(ma.get("regime") or "ranging").strip().lower()
    ma["regime"] = _REGIME_SYNONYMS.get(raw_regime, "ranging")

    raw_kf = ma.get("key_factors")
    if isinstance(raw_kf, list):
        kf = [str(item).strip() for item in raw_kf if str(item).strip()]
    else:
        kf = []
    if not kf:
        kf = ["Market conditions assessed"]
    ma["key_factors"] = kf[:5]
    out["market_assessment"] = ma

    raw_actions = out.get("actions")
    if not isinstance(raw_actions, list):
        raw_actions = []
    normalized_actions: list[dict] = []
    for idx, item in enumerate(raw_actions):
        if not isinstance(item, dict):
            continue
        act = dict(item)
        if isinstance(act.get("action"), str):
            action_slug = re.sub(r"[\s\-]+", "_", act["action"].strip().lower())
            if action_slug in _NO_ACTION_SYNONYMS:
                action_slug = "hold"
            act["action"] = action_slug

        if act.get("action") not in _POSITION_SIZING_ACTIONS:
            for num_field in ("size_pct", "leverage"):
                val = act.get(num_field)
                if val is not None:
                    try:
                        if float(val) <= 0:
                            act[num_field] = None
                    except (TypeError, ValueError):
                        act[num_field] = None

        reasoning = act.get("reasoning")
        if not isinstance(reasoning, str) or len(reasoning.strip()) < 5:
            fallback = ""
            for key in ("reason", "rationale", "explanation", "note", "summary"):
                val = act.get(key)
                if isinstance(val, str) and len(val.strip()) >= 5:
                    fallback = val.strip()
                    break
            if not fallback:
                act_name = act.get("action") or "hold"
                sym = act.get("symbol") or "market"
                fallback = f"{act_name} {sym} per market assessment"
            reasoning = fallback
        else:
            reasoning = reasoning.strip()
        if len(reasoning) < 5:
            reasoning = f"{reasoning} note".strip().ljust(5, ".")
        act["reasoning"] = reasoning[:500]

        try:
            TradeAction.model_validate(act)
        except Exception as e:
            log.warning(
                "llm_action_dropped",
                index=idx,
                action=act.get("action"),
                symbol=act.get("symbol"),
                error=str(e),
            )
            continue

        normalized_actions.append(act)

    if len(normalized_actions) > 4:
        non_hold = [a for a in normalized_actions if a.get("action") != "hold"]
        hold = [a for a in normalized_actions if a.get("action") == "hold"]
        normalized_actions = (non_hold + hold)[:4]
    out["actions"] = normalized_actions

    try:
        nc = int(float(out.get("next_check_minutes", 30)))
    except (TypeError, ValueError):
        nc = 30
    out["next_check_minutes"] = max(5, min(120, nc))

    risk_notes = out.get("risk_notes")
    if risk_notes is None:
        out["risk_notes"] = ""
    elif not isinstance(risk_notes, str):
        out["risk_notes"] = str(risk_notes)

    return out


def parse_llm_response(raw_text: str) -> LLMResponse:
    """Parse and validate raw LLM text into structured response.

    Tolerant of common formatting issues (markdown fences, extra whitespace,
    leading prose) that some models like to emit despite explicit instructions.
    """
    cleaned = raw_text.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("```", 1)[0]
    cleaned = cleaned.strip()

    if not cleaned.startswith("{"):
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match:
            cleaned = match.group()
        else:
            raise LLMParseError(f"No JSON object found in response: {raw_text[:200]}")

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise LLMParseError(f"Invalid JSON: {e}") from e

    if not isinstance(data, dict):
        raise LLMParseError("Validation error: root JSON value must be an object")

    try:
        normalized = _normalize_response_data(data)
        return LLMResponse.model_validate(normalized)
    except Exception as e:
        raise LLMParseError(f"Validation error: {e}") from e


def format_retry_prompt(error: LLMParseError) -> str:
    """Compose an instruction for the LLM telling it what went wrong."""
    return (
        f"Your previous response had a validation error:\n"
        f"{error}\n\n"
        f"Please fix the issue and respond with ONLY valid JSON matching the schema. "
        f"Remember: stop_loss is REQUIRED for open_long/open_short actions, "
        f"and all numeric fields must have valid values."
    )
