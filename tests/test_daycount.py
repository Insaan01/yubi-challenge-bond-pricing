from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from src.daycount import add_months, year_fraction
from src.models import DayCountConvention


def test_zero_length_span_is_zero_all_conventions() -> None:
    d = date(2026, 6, 15)
    for conv in DayCountConvention:
        assert year_fraction(d, d, conv) == Decimal("0")


def test_inverted_dates_raise_value_error() -> None:
    for conv in DayCountConvention:
        with pytest.raises(ValueError):
            year_fraction(date(2026, 6, 16), date(2026, 6, 15), conv)


def test_act_365f_and_act_360_exact_fractions() -> None:
    # 2024 is a leap year (366 days)
    d1, d2 = date(2024, 1, 1), date(2025, 1, 1)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == Decimal(366) / Decimal(365)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == Decimal(366) / Decimal(360)


def test_act_act_isda_cross_leap_year_boundary() -> None:
    # 2023 (non-leap, 365) -> 2024 (leap, 366) -> 2025 (non-leap, 365)
    d1 = date(2023, 12, 30)  # 2 days in 2023
    d2 = date(2025, 1, 2)    # 366 days in 2024 + 1 day in 2025
    expected = Decimal(2) / Decimal(365) + Decimal(1) + Decimal(1) / Decimal(365)
    got = year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA)
    assert abs(got - expected) < Decimal("1e-25")


def test_act_act_icma_regular_and_short_stub() -> None:
    # Regular semi-annual period is always exactly 0.5
    af_reg = year_fraction(
        date(2024, 2, 29),
        date(2024, 8, 31),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        ref_start=date(2024, 2, 29),
        ref_end=date(2024, 8, 31),
        eom=True,
    )
    assert af_reg == Decimal("0.5")

    # Short front stub: Feb 1 -> Jun 15 with notional ref Dec 15 -> Jun 15 (182 days)
    af_stub = year_fraction(
        date(2026, 2, 1),
        date(2026, 6, 15),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        ref_start=date(2025, 12, 15),
        ref_end=date(2026, 6, 15),
    )
    assert abs(af_stub - (Decimal(134) / Decimal(2 * 182))) < Decimal("1e-25")


def test_act_act_icma_long_front_and_long_back_stubs() -> None:
    # Long front stub spanning > 1 semi-annual period
    af_lf = year_fraction(
        date(2025, 10, 15),
        date(2026, 6, 15),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=2,
        ref_start=date(2025, 12, 15),
        ref_end=date(2026, 6, 15),
    )
    # 61 days in notional [2025-06-15, 2025-12-15] (183 days) + full period 0.5
    expected_lf = Decimal(61) / Decimal(2 * 183) + Decimal("0.5")
    assert abs(af_lf - expected_lf) < Decimal("1e-25")

    # Long back stub spanning > 1 quarterly period
    af_lb = year_fraction(
        date(2026, 1, 15),
        date(2026, 5, 30),
        DayCountConvention.ACT_ACT_ICMA,
        frequency=4,
        ref_start=date(2026, 1, 15),
        ref_end=date(2026, 4, 15),
    )
    # Full [Jan 15, Apr 15] = 0.25 + 45 days in notional [Apr 15, Jul 15] (91 days)
    expected_lb = Decimal("0.25") + Decimal(45) / Decimal(4 * 91)
    assert abs(af_lb - expected_lb) < Decimal("1e-25")


def test_thirty_360_us_and_thirty_e_360_rules() -> None:
    # 30/360 US with EOM on Feb 28 -> Feb 28 (non-leap)
    af_us = year_fraction(
        date(2025, 2, 28),
        date(2026, 2, 28),
        DayCountConvention.THIRTY_360_US,
        eom=True,
    )
    assert af_us == Decimal("1")

    # 30/360 US: Jan 30 -> Mar 31 => d1=30, d2 becomes 30 => 60/360
    assert year_fraction(date(2026, 1, 30), date(2026, 3, 31), DayCountConvention.THIRTY_360_US) == Decimal(60) / Decimal(360)
    # 30/360 US: Jan 29 -> Mar 31 => d1=29 (<30), d2 stays 31 => 62/360
    assert year_fraction(date(2026, 1, 29), date(2026, 3, 31), DayCountConvention.THIRTY_360_US) == Decimal(62) / Decimal(360)
    # 30E/360: Jan 29 -> Mar 31 => d2 always clamped to 30 => 61/360
    assert year_fraction(date(2026, 1, 29), date(2026, 3, 31), DayCountConvention.THIRTY_E_360) == Decimal(61) / Decimal(360)


def test_add_months_eom_and_leap_day() -> None:
    assert add_months(date(2024, 2, 29), 12, eom=True) == date(2025, 2, 28)
    assert add_months(date(2025, 2, 28), 6, eom=True) == date(2025, 8, 31)
    assert add_months(date(2025, 2, 28), 6, eom=False) == date(2025, 8, 28)