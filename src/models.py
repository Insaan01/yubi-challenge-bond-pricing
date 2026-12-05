from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum


class DayCountConvention(str, Enum):
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class CouponFrequency(int, Enum):
    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class StubType(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


@dataclass(frozen=True)
class CouponStep:
    effective_date: date
    rate: Decimal

    def __post_init__(self) -> None:
        if self.rate < Decimal("0"):
            raise ValueError(f"CouponStep rate cannot be negative: {self.rate}")


@dataclass(frozen=True)
class AmortizationStep:
    payment_date: date
    principal_fraction: Decimal

    def __post_init__(self) -> None:
        if not (Decimal("0") < self.principal_fraction <= Decimal("1")):
            raise ValueError(
                f"Amortization principal_fraction must be in (0, 1], got {self.principal_fraction}"
            )


@dataclass(frozen=True)
class BondSpec:
    isin: str
    face_value: Decimal
    coupon_rate: Decimal
    issue_date: date
    maturity_date: date
    frequency: CouponFrequency
    day_count: DayCountConvention
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    stub_type: StubType = StubType.SHORT_FRONT
    end_of_month: bool = False
    ex_dividend_days: int = 0
    coupon_steps: tuple[CouponStep, ...] = ()
    amortization_schedule: tuple[AmortizationStep, ...] = ()

    def __post_init__(self) -> None:
        if not self.isin or not self.isin.strip():
            raise ValueError("ISIN must be a non-empty string")
        if self.face_value <= Decimal("0"):
            raise ValueError(f"face_value must be positive, got {self.face_value}")
        if self.coupon_rate < Decimal("0"):
            raise ValueError(f"coupon_rate cannot be negative, got {self.coupon_rate}")
        if self.issue_date >= self.maturity_date:
            raise ValueError(
                f"issue_date ({self.issue_date}) must precede maturity_date ({self.maturity_date})"
            )
        if self.ex_dividend_days < 0:
            raise ValueError(f"ex_dividend_days cannot be negative: {self.ex_dividend_days}")
        if self.frequency == CouponFrequency.ZERO:
            if self.coupon_rate != Decimal("0") or self.coupon_steps:
                raise ValueError("Zero-coupon bond must have 0 coupon_rate and no coupon_steps")
        if self.coupon_steps:
            dates = [s.effective_date for s in self.coupon_steps]
            if dates != sorted(dates):
                raise ValueError("coupon_steps must be sorted by effective_date")
        if self.amortization_schedule:
            total_frac = sum((a.principal_fraction for a in self.amortization_schedule), Decimal("0"))
            if total_frac > Decimal("1"):
                raise ValueError(f"Total amortization fraction exceeds 1.0: {total_frac}")
            for a in self.amortization_schedule:
                if not (self.issue_date < a.payment_date <= self.maturity_date):
                    raise ValueError(
                        f"Amortization date {a.payment_date} outside ({self.issue_date}, {self.maturity_date}]"
                    )


@dataclass(frozen=True)
class CashFlow:
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    notional_before: Decimal
    coupon_rate: Decimal
    accrual_factor: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    is_stub: bool = False


@dataclass(frozen=True)
class PricingResult:
    isin: str
    settlement_date: date
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    ytm: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    z_spread: Decimal | None = None


@dataclass(frozen=True)
class OrderLevel:
    price: Decimal
    quantity: Decimal

    def __post_init__(self) -> None:
        if self.price <= Decimal("0") or self.quantity <= Decimal("0"):
            raise ValueError("OrderLevel price and quantity must be positive")


@dataclass(frozen=True)
class ElasticityResult:
    trade_notional: Decimal
    mid_price: Decimal
    clearing_price: Decimal
    vwap_execution_price: Decimal
    price_impact_bps: Decimal
    yield_impact_bps: Decimal
    point_price_elasticity: Decimal
    arc_price_elasticity: Decimal
    yield_elasticity: Decimal
    unfilled_notional: Decimal