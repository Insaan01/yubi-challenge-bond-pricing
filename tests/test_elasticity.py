from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from src.elasticity import analyze_isoelastic_issuance, analyze_orderbook_elasticity
from src.models import BondSpec, CouponFrequency, DayCountConvention, OrderLevel


def _sample_bond() -> BondSpec:
    return BondSpec(
        isin="IN0020260072",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0718"),
        issue_date=date(2026, 6, 15),
        maturity_date=date(2036, 6, 15),
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.THIRTY_E_360,
    )


def test_orderbook_sell_monotonic_impact_and_vwap_bounds() -> None:
    bond = _sample_bond()
    settle = date(2026, 9, 20)
    bids = (
        OrderLevel(Decimal("99.30"), Decimal("50")),
        OrderLevel(Decimal("99.10"), Decimal("75")),
        OrderLevel(Decimal("98.80"), Decimal("100")),
        OrderLevel(Decimal("98.40"), Decimal("125")),
    )

    small = analyze_orderbook_elasticity(bond, settle, bids, Decimal("40"), side="SELL")
    med = analyze_orderbook_elasticity(bond, settle, bids, Decimal("150"), side="SELL")
    large = analyze_orderbook_elasticity(bond, settle, bids, Decimal("300"), side="SELL")
    overflow = analyze_orderbook_elasticity(bond, settle, bids, Decimal("500"), side="SELL")

    # Zero slippage inside top level
    assert small.clearing_price == Decimal("99.30")
    assert small.price_impact_bps == Decimal("0")
    assert small.unfilled_notional == Decimal("0")

    # Monotonic impact as sell size grows
    assert small.price_impact_bps < med.price_impact_bps < large.price_impact_bps
    assert small.yield_impact_bps < med.yield_impact_bps < large.yield_impact_bps
    # Demand elasticity is strictly negative (higher quantity cleared requires lower price)
    assert med.arc_price_elasticity < Decimal("0")
    assert large.arc_price_elasticity < Decimal("0")
    # Yield elasticity of demand is positive (higher yield induces higher demand)
    assert large.yield_elasticity > Decimal("0")
    # VWAP strictly bounded between clearing price and top-of-book
    assert large.clearing_price < large.vwap_execution_price < large.mid_price

    # Book exhaustion tracks exact unfilled notional
    assert overflow.unfilled_notional == Decimal("150")
    assert overflow.clearing_price == Decimal("98.40")


def test_orderbook_buy_walks_asks_ascending() -> None:
    bond = _sample_bond()
    settle = date(2026, 9, 20)
    asks = (
        OrderLevel(Decimal("99.90"), Decimal("100")),
        OrderLevel(Decimal("99.50"), Decimal("50")),   # intentionally unsorted input
        OrderLevel(Decimal("99.70"), Decimal("75")),
    )
    res = analyze_orderbook_elasticity(bond, settle, asks, Decimal("150"), side="BUY")
    assert res.mid_price == Decimal("99.50")
    assert res.clearing_price == Decimal("99.90")
    assert res.mid_price < res.vwap_execution_price < res.clearing_price
    assert res.price_impact_bps > Decimal("0")
    assert res.yield_impact_bps > Decimal("0")  # buyer receives lower YTM -> positive adverse impact


def test_isoelastic_primary_issuance_uniform_vs_multiple_price() -> None:
    bond = _sample_bond()
    settle = date(2026, 9, 20)

    uni = analyze_isoelastic_issuance(
        bond, settle, Decimal("100"), Decimal("500"), Decimal("750"), Decimal("-25"), auction_type="UNIFORM"
    )
    multi = analyze_isoelastic_issuance(
        bond, settle, Decimal("100"), Decimal("500"), Decimal("750"), Decimal("-25"), auction_type="MULTIPLE_PRICE"
    )

    # Exact clearing formula: P = P0 * (Q/Q0)^(1/eps)
    expected_clear = Decimal("100") * ((Decimal("750") / Decimal("500")) ** (Decimal("1") / Decimal("-25")))
    assert abs(uni.clearing_price - expected_clear) < Decimal("1e-12")
    assert uni.clearing_price == multi.clearing_price
    assert uni.vwap_execution_price == uni.clearing_price
    # Discriminatory multiple-price auction strictly captures consumer surplus over uniform
    assert multi.vwap_execution_price > uni.vwap_execution_price

    # Unit-elastic (eps = -1.0) logarithmic integral edge case must not divide by zero
    unit = analyze_isoelastic_issuance(
        bond, settle, Decimal("100"), Decimal("500"), Decimal("600"), Decimal("-1.0"), auction_type="MULTIPLE_PRICE"
    )
    assert unit.clearing_price < unit.vwap_execution_price < Decimal("100")


def test_elasticity_rejects_invalid_inputs() -> None:
    bond = _sample_bond()
    with pytest.raises(ValueError):
        analyze_orderbook_elasticity(bond, date(2026, 9, 20), (), Decimal("100"))
    with pytest.raises(ValueError):
        analyze_isoelastic_issuance(bond, date(2026, 9, 20), Decimal("100"), Decimal("500"), Decimal("600"), Decimal("5"))