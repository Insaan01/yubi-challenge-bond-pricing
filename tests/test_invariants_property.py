from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import numpy as np
from hypothesis import given, settings, strategies as st

from src.models import (
    BondSpec,
    BusinessDayConvention,
    CouponFrequency,
    DayCountConvention,
    StubType,
)
from src.pricer_decimal import price_from_ytm, solve_ytm
from src.pricer_fast import compile_portfolio, price_batch_ytm
from src.schedule import INDIA_BOND_CALENDAR, generate_schedule


@st.composite
def valid_bond_and_settlement(draw: st.DrawFn) -> tuple[BondSpec, date]:
    issue = draw(st.dates(min_value=date(2022, 1, 1), max_value=date(2026, 1, 1)))
    tenor_days = draw(st.integers(min_value=200, max_value=3650))
    maturity = issue + timedelta(days=tenor_days)
    settle_offset = draw(st.integers(min_value=0, max_value=tenor_days - 30))
    settle = issue + timedelta(days=settle_offset)

    freq = draw(st.sampled_from(list(CouponFrequency)))
    conv = draw(st.sampled_from(list(DayCountConvention)))
    bdc = draw(st.sampled_from(list(BusinessDayConvention)))
    stub = draw(st.sampled_from(list(StubType)))
    eom = draw(st.booleans())
    face = Decimal(draw(st.sampled_from(["100", "1000"])))
    cpn = Decimal("0") if freq == CouponFrequency.ZERO else Decimal(draw(st.integers(100, 1400))) / Decimal("10000")

    bond = BondSpec(
        isin="HYP-BOND",
        face_value=face,
        coupon_rate=cpn,
        issue_date=issue,
        maturity_date=maturity,
        frequency=freq,
        day_count=conv,
        business_day_convention=bdc,
        stub_type=stub,
        end_of_month=eom,
    )
    return bond, settle


@settings(max_examples=75, deadline=None)
@given(
    data=valid_bond_and_settlement(),
    y1_bps=st.integers(min_value=-100, max_value=1200),
    delta_bps=st.integers(min_value=5, max_value=500),
)
def test_core_financial_invariants_randomized(
    data: tuple[BondSpec, date], y1_bps: int, delta_bps: int
) -> None:
    """
    Property-based verification of 6 non-negotiable fixed-income invariants across
    arbitrary term sheets, day-count conventions, stubs, and market yields:
      1. Exact Principal Conservation
      2. Dirty == Clean + Accrued Identity
      3. Strict Price-Yield Inverse Monotonicity
      4. Strict Convexity (Jensen's Inequality)
      5. Exact YTM Bijection (Round-Trip)
      6. Dual-Engine Decimal Oracle vs. Numba Float64 Parity
    """
    bond, settle = data
    y1 = Decimal(y1_bps) / Decimal("10000")
    y2 = Decimal(y1_bps + delta_bps) / Decimal("10000")
    y_mid = (y1 + y2) / Decimal("2")

    sched = generate_schedule(bond, INDIA_BOND_CALENDAR)

    # Invariant 1: Exact principal conservation
    assert sum((cf.principal_amount for cf in sched), Decimal("0")) == bond.face_value

    r1 = price_from_ytm(bond, settle, y1, schedule=sched, calendar=INDIA_BOND_CALENDAR)
    r2 = price_from_ytm(bond, settle, y2, schedule=sched, calendar=INDIA_BOND_CALENDAR)
    rm = price_from_ytm(bond, settle, y_mid, schedule=sched, calendar=INDIA_BOND_CALENDAR)

    # Invariant 2: Accounting identity Dirty == Clean + Accrued
    assert abs((r1.clean_price + r1.accrued_interest) - r1.dirty_price) < Decimal("1e-23")

    # Invariant 3: Strict inverse price-yield monotonicity
    assert r1.dirty_price > rm.dirty_price > r2.dirty_price > Decimal("0")

    # Invariant 4: Strict convexity (Jensen's inequality for positive cash flows)
    assert rm.dirty_price < (r1.dirty_price + r2.dirty_price) / Decimal("2")
    assert r1.modified_duration > Decimal("0")
    assert r1.convexity > Decimal("0")

    # Invariant 5: YTM round-trip bijection
    solved = solve_ytm(bond, settle, r1.dirty_price, schedule=sched, calendar=INDIA_BOND_CALENDAR)
    assert abs(solved - y1) < Decimal("1e-9")

    # Invariant 6: Dual-engine parity (Decimal Oracle vs. Numba LLVM)
    port = compile_portfolio([bond], settle, calendar=INDIA_BOND_CALENDAR)
    fast = price_batch_ytm(port, np.array([float(y1)], dtype=np.float64))
    assert abs(float(r1.dirty_price) - float(fast["dirty_price"][0])) < 1e-10
    assert abs(float(r1.modified_duration) - float(fast["modified_duration"][0])) < 1e-10