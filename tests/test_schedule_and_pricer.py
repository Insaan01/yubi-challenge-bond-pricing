from __future__ import annotations

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from src.curve import ZeroCurve
from src.models import (
    AmortizationStep,
    BondSpec,
    BusinessDayConvention,
    CouponFrequency,
    CouponStep,
    DayCountConvention,
    StubType,
)
from src.pricer_decimal import (
    compute_accrued_interest,
    price_from_curve,
    price_from_ytm,
    solve_ytm,
    solve_z_spread,
)
from src.pricer_fast import (
    compile_portfolio,
    price_batch_curve,
    price_batch_ytm,
    solve_batch_ytm,
)
from src.schedule import INDIA_BOND_CALENDAR, generate_schedule


@pytest.mark.parametrize(
    "conv",
    [
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
    ],
)
@pytest.mark.parametrize(
    "freq",
    [
        CouponFrequency.ANNUAL,
        CouponFrequency.SEMI_ANNUAL,
        CouponFrequency.QUARTERLY,
        CouponFrequency.MONTHLY,
    ],
)
def test_par_bond_exact_identity_on_coupon_dates(
    conv: DayCountConvention, freq: CouponFrequency
) -> None:
    """When YTM == coupon_rate on a regular coupon date, clean_price == dirty_price == face_value."""
    bond = BondSpec(
        isin="PAR-TEST",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0750"),
        issue_date=date(2026, 6, 15),
        maturity_date=date(2031, 6, 15),
        frequency=freq,
        day_count=conv,
    )
    res = price_from_ytm(bond, date(2026, 6, 15), Decimal("0.0750"))
    assert res.accrued_interest == Decimal("0")
    assert abs(res.dirty_price - Decimal("100")) < Decimal("1e-12")
    assert abs(res.clean_price - Decimal("100")) < Decimal("1e-12")


def test_zero_coupon_bond_closed_form_and_duration_identity() -> None:
    bond = BondSpec(
        isin="ZCB-TEST",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0"),
        issue_date=date(2026, 4, 1),
        maturity_date=date(2027, 4, 1),
        frequency=CouponFrequency.ZERO,
        day_count=DayCountConvention.ACT_365F,
    )
    # 182 days remaining to maturity
    settle = date(2026, 10, 1)
    ytm = Decimal("0.0680")
    res = price_from_ytm(bond, settle, ytm, compounding_freq=2)
    tau = Decimal(182) / Decimal(365)
    expected_price = Decimal("100") * ((Decimal("1") + ytm / Decimal(2)) ** (-(Decimal(2) * tau)))

    assert res.accrued_interest == Decimal("0")
    assert abs(res.dirty_price - expected_price) < Decimal("1e-12")
    # Macaulay duration of a zero-coupon bond equals exact time to maturity tau
    assert abs(res.macaulay_duration - tau) < Decimal("1e-12")


def test_analytical_greeks_match_central_finite_differences() -> None:
    bond = BondSpec(
        isin="GREEKS-TEST",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0820"),
        issue_date=date(2026, 2, 1),
        maturity_date=date(2034, 6, 15),
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        stub_type=StubType.SHORT_FRONT,
        coupon_steps=(CouponStep(date(2030, 6, 15), Decimal("0.0890")),),
        amortization_schedule=(AmortizationStep(date(2032, 6, 15), Decimal("0.30")),),
    )
    settle = date(2026, 9, 20)
    y = Decimal("0.0790")
    dy = Decimal("0.00001")  # 0.1 bps perturbation

    res = price_from_ytm(bond, settle, y, calendar=INDIA_BOND_CALENDAR)
    p_up = price_from_ytm(bond, settle, y + dy, calendar=INDIA_BOND_CALENDAR).dirty_price
    p_dn = price_from_ytm(bond, settle, y - dy, calendar=INDIA_BOND_CALENDAR).dirty_price

    fd_mod_dur = -((p_up - p_dn) / (Decimal(2) * dy)) / res.dirty_price
    fd_conv = ((p_up - Decimal(2) * res.dirty_price + p_dn) / (dy * dy)) / res.dirty_price
    fd_dv01 = -((p_up - p_dn) / (Decimal(2) * dy)) * Decimal("0.0001")

    assert abs(res.modified_duration - fd_mod_dur) < Decimal("1e-6")
    assert abs(res.convexity - fd_conv) < Decimal("1e-4")
    assert abs(res.dv01 - fd_dv01) < Decimal("1e-7")


def test_ex_dividend_window_negative_accrued_and_coupon_strip() -> None:
    bond = BondSpec(
        isin="EXDIV-TEST",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0800"),
        issue_date=date(2026, 1, 15),
        maturity_date=date(2028, 1, 15),
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        ex_dividend_days=7,
    )
    # Payment date is 2026-07-15; 2026-07-13 is inside 7-BD ex-dividend window
    acc_ex, is_ex = compute_accrued_interest(bond, date(2026, 7, 13))
    assert is_ex is True
    assert acc_ex < Decimal("0")

    res_ex = price_from_ytm(bond, date(2026, 7, 13), Decimal("0.0800"))
    # Clean price exceeds dirty price during ex-dividend window
    assert res_ex.clean_price > res_ex.dirty_price
    assert abs((res_ex.dirty_price - res_ex.accrued_interest) - res_ex.clean_price) < Decimal("1e-24")

    # Outside ex-dividend window (2026-06-15): positive accrued
    acc_cum, is_cum = compute_accrued_interest(bond, date(2026, 6, 15))
    assert is_cum is False
    assert acc_cum > Decimal("0")


@pytest.mark.parametrize("target_ytm", [Decimal("-0.0150"), Decimal("0.0000"), Decimal("0.0725"), Decimal("0.4500")])
def test_ytm_solver_negative_zero_and_distressed_yields(target_ytm: Decimal) -> None:
    bond = BondSpec(
        isin="EXTREME-YTM",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0600"),
        issue_date=date(2026, 3, 15),
        maturity_date=date(2031, 3, 15),
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settle = date(2026, 7, 1)
    res = price_from_ytm(bond, settle, target_ytm)
    solved = solve_ytm(bond, settle, res.dirty_price)
    assert abs(solved - target_ytm) < Decimal("1e-10")


def test_curve_and_z_spread_roundtrip_and_numba_parity() -> None:
    curve = ZeroCurve(
        valuation_date=date(2026, 9, 20),
        tenors=(Decimal("0.5"), Decimal("2"), Decimal("5"), Decimal("10")),
        zero_rates=(Decimal("0.065"), Decimal("0.068"), Decimal("0.071"), Decimal("0.073")),
    )
    # Verify discount factor monotonicity & positive forward rates
    assert curve.discount_factor(Decimal("0")) == Decimal("1")
    assert curve.discount_factor(Decimal("1")) > curve.discount_factor(Decimal("5")) > Decimal("0")
    assert curve.forward_rate(Decimal("2"), Decimal("5")) > Decimal("0")

    bonds = [
        BondSpec(
            isin="CURVE-1",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.075"),
            issue_date=date(2026, 6, 15),
            maturity_date=date(2036, 6, 15),
            frequency=CouponFrequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_E_360,
        ),
        BondSpec(
            isin="CURVE-2",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.085"),
            issue_date=date(2026, 1, 15),
            maturity_date=date(2029, 5, 30),
            frequency=CouponFrequency.QUARTERLY,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            stub_type=StubType.LONG_BACK,
        ),
    ]
    z_spreads = [Decimal("0.0085"), Decimal("-0.0025")]
    settle = date(2026, 9, 20)

    port = compile_portfolio(bonds, settle, calendar=INDIA_BOND_CALENDAR)
    fast_curve = price_batch_curve(port, curve, np.array([float(z) for z in z_spreads]))

    for i, b in enumerate(bonds):
        dec_c = price_from_curve(b, settle, curve, z_spread=z_spreads[i], calendar=INDIA_BOND_CALENDAR)
        solved_z = solve_z_spread(b, settle, curve, dec_c.dirty_price, calendar=INDIA_BOND_CALENDAR)
        assert abs(solved_z - z_spreads[i]) < Decimal("1e-10")
        assert abs(float(dec_c.dirty_price) - float(fast_curve["dirty_price"][i])) < 1e-11

    # Batch YTM round-trip + bit-determinism across parallel runs
    ytm_vec = np.array([0.073, 0.088], dtype=np.float64)
    out1 = price_batch_ytm(port, ytm_vec)
    out2 = price_batch_ytm(port, ytm_vec)
    assert np.array_equal(out1["dirty_price"], out2["dirty_price"])
    solved_batch = solve_batch_ytm(port, out1["dirty_price"])
    assert np.max(np.abs(solved_batch - ytm_vec)) < 1e-11


def test_adversarial_invalid_specs_and_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        BondSpec("BAD-1", Decimal("-100"), Decimal("0.05"), date(2026, 1, 1), date(2027, 1, 1), CouponFrequency.ANNUAL, DayCountConvention.ACT_365F)
    with pytest.raises(ValueError):
        BondSpec("BAD-2", Decimal("100"), Decimal("0.05"), date(2027, 1, 1), date(2026, 1, 1), CouponFrequency.ANNUAL, DayCountConvention.ACT_365F)
    with pytest.raises(ValueError):
        BondSpec("BAD-3", Decimal("100"), Decimal("0.05"), date(2026, 1, 1), date(2027, 1, 1), CouponFrequency.ZERO, DayCountConvention.ACT_365F)
    with pytest.raises(ValueError):
        BondSpec(
            "BAD-AMORT",
            Decimal("100"),
            Decimal("0.05"),
            date(2026, 1, 1),
            date(2028, 1, 1),
            CouponFrequency.ANNUAL,
            DayCountConvention.ACT_365F,
            amortization_schedule=(
                AmortizationStep(date(2027, 1, 1), Decimal("0.60")),
                AmortizationStep(date(2028, 1, 1), Decimal("0.50")),
            ),
        )

    valid = BondSpec("OK", Decimal("100"), Decimal("0.07"), date(2026, 1, 1), date(2028, 1, 1), CouponFrequency.SEMI_ANNUAL, DayCountConvention.ACT_ACT_ICMA)
    with pytest.raises(ValueError):
        price_from_ytm(valid, date(2028, 1, 1), Decimal("0.07"))  # settlement == maturity
    with pytest.raises(ValueError):
        solve_ytm(valid, date(2026, 6, 1), Decimal("-5"))          # negative target price

@pytest.mark.parametrize("conv", [DayCountConvention.THIRTY_E_360, DayCountConvention.THIRTY_360_US])
def test_thirty_360_day_before_31st_maturity_non_degenerate(conv: DayCountConvention) -> None:
    """Settling on the 30th before a 31st-of-month maturity must not collapse tau to 0."""
    bond = BondSpec(
        isin="THIRTY360-31ST",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0700"),
        issue_date=date(2025, 5, 31),
        maturity_date=date(2026, 5, 31),
        frequency=CouponFrequency.SEMI_ANNUAL,
        day_count=conv,
    )
    settle = date(2026, 5, 30)
    target_y = Decimal("0.0750")
    res = price_from_ytm(bond, settle, target_y)
    assert res.modified_duration > Decimal("0")
    solved = solve_ytm(bond, settle, res.dirty_price)
    assert abs(solved - target_y) < Decimal("1e-9")

def test_par_curve_bootstrap_reprices_par_bonds_exactly() -> None:
    """Bootstrapped zero curve must reprice every input par yield back to 1.000000."""
    from src.curve import bootstrap_from_par_yields

    tenors = (Decimal("0.5"), Decimal("1.0"), Decimal("2.0"), Decimal("5.0"))
    par_yields = (Decimal("0.0650"), Decimal("0.0675"), Decimal("0.0700"), Decimal("0.0730"))
    curve = bootstrap_from_par_yields(date(2026, 9, 20), tenors, par_yields, frequency=2)

    for t_mat, y_par in zip(tenors, par_yields):
        n = int(t_mat * 2)
        cpn = y_par / Decimal(2)
        pv = sum((cpn * curve.discount_factor(Decimal(k) / Decimal(2)) for k in range(1, n + 1)), Decimal("0"))
        pv += curve.discount_factor(t_mat)
        assert abs(pv - Decimal("1")) < Decimal("1e-12")