"""
Momentum Agent — Deterministic Risk Engine (Stage 1)
=====================================================

The compliance officer. Pure, deterministic, offline.

Design rules (do not violate):
  - NO LLM, NO network, NO broker calls in this module.
  - This module is the SINGLE SOURCE OF TRUTH for position sizing and limits.
    It NEVER trusts an upstream agent's share count or risk math — it recomputes
    everything itself and vetoes anything that doesn't reconcile.
  - Every public check returns a Decision (approve/veto + human-readable reasons).
    It can VETO a trade. It can never ORIGINATE one.
  - Fail closed: any ambiguity, missing data, or internal error => VETO.

This is v1: long-only, cash account, manual-approval workflow. The engine validates
a proposed order BEFORE it is shown to the human for approval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_DOWN, InvalidOperation
from enum import Enum
from typing import Optional


def D(value) -> Decimal:
    """Coerce to Decimal, fail closed on garbage."""
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as e:
        raise ValueError(f"Cannot coerce to Decimal: {value!r}") from e


class SetupGrade(str, Enum):
    A_PLUS = "A+"
    B = "B"
    C = "C"


@dataclass(frozen=True)
class RiskConfig:
    risk_per_trade_by_grade: dict = field(
        default_factory=lambda: {
            SetupGrade.A_PLUS: D("0.015"),
            SetupGrade.B: D("0.005"),
            SetupGrade.C: D("0.005"),
        }
    )
    daily_loss_tier1: Decimal = D("0.015")
    daily_loss_tier2: Decimal = D("0.030")
    portfolio_heat_cap: Decimal = D("0.06")
    max_concurrent_positions: int = 4
    max_single_order_notional: Decimal = D("2000")
    min_price: Decimal = D("5")
    min_avg_daily_volume: int = 1_000_000
    tier1_size_multiplier: Decimal = D("0.5")


@dataclass(frozen=True)
class OpenPosition:
    symbol: str
    entry: Decimal
    stop: Decimal
    shares: int

    @property
    def open_risk_dollars(self) -> Decimal:
        per_share = self.entry - self.stop
        if per_share < 0:
            per_share = D("0")
        return (per_share * D(self.shares)).quantize(D("0.01"))


@dataclass(frozen=True)
class AccountState:
    sleeve_equity: Decimal
    start_of_day_equity: Decimal
    settled_cash: Decimal
    realized_pnl_today: Decimal
    open_positions: tuple = ()


@dataclass(frozen=True)
class ProposedOrder:
    symbol: str
    grade: SetupGrade
    entry: Decimal
    stop: Decimal
    quote_age_seconds: float
    avg_daily_volume: int
    claimed_shares: Optional[int] = None


@dataclass
class Decision:
    approved: bool
    reasons: list = field(default_factory=list)
    computed_shares: Optional[int] = None
    risk_dollars: Optional[Decimal] = None
    notional: Optional[Decimal] = None
    notes: list = field(default_factory=list)

    def veto(self, reason: str) -> "Decision":
        self.approved = False
        self.reasons.append(reason)
        return self


MAX_QUOTE_AGE_SECONDS = 10.0


class RiskEngine:
    def __init__(self, config: Optional[RiskConfig] = None):
        self.cfg = config or RiskConfig()

    def validate(self, order: ProposedOrder, acct: AccountState) -> Decision:
        d = Decision(approved=True)
        try:
            self._check_direction_and_levels(order, d)
            self._check_quote_freshness(order, d)
            self._check_liquidity(order, d)
            self._check_circuit_breaker(acct, d)
            self._check_position_count(acct, d)

            shares, risk_dollars = self._compute_size(order, acct)
            d.computed_shares = shares
            d.risk_dollars = risk_dollars
            d.notional = (D(shares) * order.entry).quantize(D("0.01")) if shares else D("0")

            self._check_size_sane(shares, d)
            self._reconcile_claimed_shares(order, shares, d)
            self._check_notional_cap(d)
            self._check_settled_cash(acct, d)
            self._check_portfolio_heat(order, acct, shares, d)
        except Exception as e:  # noqa: BLE001
            d.veto(f"Internal error during validation, failing closed: {e!r}")
        return d

    def _check_direction_and_levels(self, order: ProposedOrder, d: Decision) -> None:
        if order.entry <= 0:
            d.veto(f"Entry price must be positive, got {order.entry}.")
        if order.stop <= 0:
            d.veto(f"Stop price must be positive, got {order.stop}.")
        if order.stop >= order.entry:
            d.veto(
                f"Long setup requires stop below entry "
                f"(entry={order.entry}, stop={order.stop}). Shorts are out of scope in v1."
            )

    def _check_quote_freshness(self, order: ProposedOrder, d: Decision) -> None:
        if order.quote_age_seconds is None or order.quote_age_seconds < 0:
            d.veto("Missing/invalid quote age; cannot trust price.")
        elif order.quote_age_seconds > MAX_QUOTE_AGE_SECONDS:
            d.veto(
                f"Quote is stale ({order.quote_age_seconds:.1f}s > "
                f"{MAX_QUOTE_AGE_SECONDS}s). Re-quote before proposing."
            )

    def _check_liquidity(self, order: ProposedOrder, d: Decision) -> None:
        if order.entry < self.cfg.min_price:
            d.veto(f"{order.symbol} price {order.entry} below min ${self.cfg.min_price}.")
        if order.avg_daily_volume < self.cfg.min_avg_daily_volume:
            d.veto(
                f"{order.symbol} ADV {order.avg_daily_volume:,} below floor "
                f"{self.cfg.min_avg_daily_volume:,}."
            )

    def _check_circuit_breaker(self, acct: AccountState, d: Decision) -> None:
        if acct.start_of_day_equity <= 0:
            d.veto("Start-of-day equity non-positive; cannot evaluate breaker.")
            return
        loss_frac = (-acct.realized_pnl_today) / acct.start_of_day_equity
        if loss_frac >= self.cfg.daily_loss_tier2:
            d.veto(
                f"Tier-2 daily loss breaker hit ({loss_frac:.2%} >= "
                f"{self.cfg.daily_loss_tier2:.2%}): no new long proposals today."
            )
        elif loss_frac >= self.cfg.daily_loss_tier1:
            d.notes.append(f"Tier-1 breaker active ({loss_frac:.2%}): size halved.")

    def _check_position_count(self, acct: AccountState, d: Decision) -> None:
        if len(acct.open_positions) >= self.cfg.max_concurrent_positions:
            d.veto(
                f"At max concurrent positions "
                f"({len(acct.open_positions)}/{self.cfg.max_concurrent_positions})."
            )

    def _tier1_active(self, acct: AccountState) -> bool:
        if acct.start_of_day_equity <= 0:
            return True
        loss_frac = (-acct.realized_pnl_today) / acct.start_of_day_equity
        return self.cfg.daily_loss_tier1 <= loss_frac < self.cfg.daily_loss_tier2

    def _compute_size(self, order: ProposedOrder, acct: AccountState):
        risk_frac = self.cfg.risk_per_trade_by_grade[order.grade]
        if self._tier1_active(acct):
            risk_frac = risk_frac * self.cfg.tier1_size_multiplier
        risk_dollars = (acct.sleeve_equity * risk_frac).quantize(D("0.01"))
        per_share_risk = order.entry - order.stop
        if per_share_risk <= 0:
            return 0, D("0")
        raw = risk_dollars / per_share_risk
        shares = int(raw.to_integral_value(rounding=ROUND_DOWN))
        return shares, risk_dollars

    def _check_size_sane(self, shares: int, d: Decision) -> None:
        if shares <= 0:
            d.veto("Computed position size is zero shares (risk too small / stop too wide).")

    def _reconcile_claimed_shares(self, order: ProposedOrder, shares: int, d: Decision) -> None:
        if order.claimed_shares is not None and order.claimed_shares != shares:
            d.veto(
                f"Agent-claimed shares ({order.claimed_shares}) != engine-computed "
                f"({shares}). Refusing mismatched sizing."
            )

    def _check_notional_cap(self, d: Decision) -> None:
        if d.notional is not None and d.notional > self.cfg.max_single_order_notional:
            d.veto(
                f"Order notional ${d.notional} exceeds single-order cap "
                f"${self.cfg.max_single_order_notional}."
            )

    def _check_settled_cash(self, acct: AccountState, d: Decision) -> None:
        if d.notional is not None and d.notional > acct.settled_cash:
            d.veto(
                f"Order notional ${d.notional} exceeds settled cash "
                f"${acct.settled_cash}. Cash-account settlement guard."
            )

    def _check_portfolio_heat(self, order: ProposedOrder, acct: AccountState,
                              shares: int, d: Decision) -> None:
        existing_heat = sum((p.open_risk_dollars for p in acct.open_positions), D("0"))
        new_risk = ((order.entry - order.stop) * D(shares)).quantize(D("0.01"))
        total_heat = existing_heat + new_risk
        if acct.sleeve_equity <= 0:
            d.veto("Sleeve equity non-positive; cannot evaluate heat.")
            return
        heat_frac = total_heat / acct.sleeve_equity
        if heat_frac > self.cfg.portfolio_heat_cap:
            d.veto(
                f"Portfolio heat {heat_frac:.2%} (existing ${existing_heat} + "
                f"new ${new_risk}) exceeds cap {self.cfg.portfolio_heat_cap:.2%}."
            )
        else:
            d.notes.append(f"Heat after fill: {heat_frac:.2%} / {self.cfg.portfolio_heat_cap:.2%}.")
