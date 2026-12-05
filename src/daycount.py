from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from src.models import DayCountConvention

DECIMAL_PREC = 28


def is_leap_year(year: int) -> bool:
    return calendar.isleap(year)


def is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def is_last_day_of_february(d: date) -> bool:
    return d.month == 2 and is_month_end(d)


def add_months(anchor: date, months: int, eom: bool = False) -> date:
    """Add exact integer months to anchor without external dependencies."""
    total_months = (anchor.year * 12 + (anchor.month - 1)) + months
    year, zero_month = divmod(total_months, 12)
    month = zero_month + 1
    last_day = calendar.monthrange(year, month)[1]
    day = last_day if (eom and is_month_end(anchor)) else min(anchor.day, last_day)
    return date(year, month, day)


def _icma_year_fraction(
    start: date,
    end: date,
    frequency: int,
    ref_start: date | None,
    ref_end: date | None,
    eom: bool,
) -> Decimal:
    """
    ICMA Rule 251 (ACT/ACT ICMA) day-count fraction.
    Handles regular periods, short stubs, and multi-period long stubs cleanly.
    """
    if frequency <= 0:
        return Decimal((end - start).days) / Decimal(365)

    step_months = 12 // frequency
    freq_dec = Decimal(frequency)

    if ref_start is None or ref_end is None:
        ref_start = start
        ref_end = add_months(start, step_months, eom=eom)

    if ref_start >= ref_end:
        raise ValueError(f"Invalid ICMA reference period: {ref_start} >= {ref_end}")

    # Standard regular period or short stub contained within [ref_start, ref_end]
    if start >= ref_start and end <= ref_end:
        denom = Decimal((ref_end - ref_start).days)
        return Decimal((end - start).days) / (freq_dec * denom)

    # Long front stub (start < ref_start, end <= ref_end): roll notional periods backward from ref_end
    if start < ref_start and end <= ref_end:
        total = Decimal("0")
        k = 0
        while True:
            sub_end = add_months(ref_end, -k * step_months, eom=eom)
            sub_start = add_months(ref_end, -(k + 1) * step_months, eom=eom)
            overlap_start = max(start, sub_start)
            overlap_end = min(end, sub_end)
            if overlap_end > overlap_start:
                total += Decimal((overlap_end - overlap_start).days) / (
                    freq_dec * Decimal((sub_end - sub_start).days)
                )
            if sub_start <= start:
                break
            k += 1
        return total

    # Long back stub or multi-period span (end > ref_end): roll notional periods forward from ref_start
    total = Decimal("0")
    k = 0
    while True:
        sub_start = add_months(ref_start, k * step_months, eom=eom)
        sub_end = add_months(ref_start, (k + 1) * step_months, eom=eom)
        overlap_start = max(start, sub_start)
        overlap_end = min(end, sub_end)
        if overlap_end > overlap_start:
            total += Decimal((overlap_end - overlap_start).days) / (
                freq_dec * Decimal((sub_end - sub_start).days)
            )
        if sub_end >= end:
            break
        k += 1
    return total


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    frequency: int = 2,
    ref_start: date | None = None,
    ref_end: date | None = None,
    eom: bool = False,
) -> Decimal:
    """
    Compute exact deterministic year fraction under 28-digit ROUND_HALF_EVEN Decimal arithmetic.
    """
    if start == end:
        return Decimal("0")
    if start > end:
        raise ValueError(f"start date ({start}) cannot exceed end date ({end})")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN

        if convention == DayCountConvention.ACT_365F:
            return Decimal((end - start).days) / Decimal(365)

        if convention == DayCountConvention.ACT_360:
            return Decimal((end - start).days) / Decimal(360)

        if convention == DayCountConvention.ACT_ACT_ISDA:
            total = Decimal("0")
            for yr in range(start.year, end.year + 1):
                seg_start = max(start, date(yr, 1, 1))
                seg_end = min(end, date(yr + 1, 1, 1))
                if seg_end > seg_start:
                    denom = Decimal(366 if is_leap_year(yr) else 365)
                    total += Decimal((seg_end - seg_start).days) / denom
            return total

        if convention == DayCountConvention.ACT_ACT_ICMA:
            return _icma_year_fraction(start, end, frequency, ref_start, ref_end, eom)

        if convention == DayCountConvention.THIRTY_360_US:
            d1, m1, y1 = start.day, start.month, start.year
            d2, m2, y2 = end.day, end.month, end.year
            if eom and is_last_day_of_february(start) and is_last_day_of_february(end):
                d2 = 30
            if eom and is_last_day_of_february(start):
                d1 = 30
            if d2 == 31 and d1 >= 30:
                d2 = 30
            if d1 == 31:
                d1 = 30
            days_360 = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
            return Decimal(days_360) / Decimal(360)

        if convention == DayCountConvention.THIRTY_E_360:
            d1, m1, y1 = start.day, start.month, start.year
            d2, m2, y2 = end.day, end.month, end.year
            if d1 == 31:
                d1 = 30
            if d2 == 31:
                d2 = 30
            days_360 = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
            return Decimal(days_360) / Decimal(360)

        raise ValueError(f"Unsupported DayCountConvention: {convention}")