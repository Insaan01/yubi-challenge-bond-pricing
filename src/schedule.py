from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from src.daycount import DECIMAL_PREC, add_months, year_fraction
from src.models import (
    BondSpec,
    BusinessDayConvention,
    CashFlow,
    CouponFrequency,
    StubType,
)


@dataclass(frozen=True)
class HolidayCalendar:
    """Deterministic business-day calendar (Sat/Sun + explicit holiday dates)."""
    holidays: frozenset[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        if convention == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.PRECEDING:
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        raise ValueError(f"Unsupported BusinessDayConvention: {convention}")

    def shift_business_days(self, d: date, n: int) -> date:
        """Shift date by n business days (positive or negative)."""
        step = 1 if n >= 0 else -1
        remaining = abs(n)
        cur = d
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur


# Representative Indian RBI/FIMMDA fixed-income market holidays (2025-2027)
INDIA_BOND_CALENDAR = HolidayCalendar(
    holidays=frozenset({
        date(2025, 1, 26), date(2025, 3, 14), date(2025, 4, 18), date(2025, 5, 1),
        date(2025, 8, 15), date(2025, 10, 2), date(2025, 10, 21), date(2025, 12, 25),
        date(2026, 1, 26), date(2026, 3, 4), date(2026, 4, 3), date(2026, 5, 1),
        date(2026, 8, 15), date(2026, 10, 2), date(2026, 11, 8), date(2026, 12, 25),
        date(2027, 1, 26), date(2027, 3, 22), date(2027, 3, 26), date(2027, 5, 1),
        date(2027, 8, 15), date(2027, 10, 2), date(2027, 10, 29), date(2027, 12, 25),
    })
)


def _resolve_coupon_rate(bond: BondSpec, accrual_start: date) -> Decimal:
    """Resolve active annual coupon rate for period starting on accrual_start."""
    rate = bond.coupon_rate
    for step in bond.coupon_steps:
        if step.effective_date <= accrual_start:
            rate = step.rate
        else:
            break
    return rate


def _build_unadjusted_periods(
    bond: BondSpec,
) -> list[tuple[date, date, date, date, bool]]:
    """
    Build unadjusted schedule tuples: (accrual_start, accrual_end, ref_start, ref_end, is_stub).
    Rolls from anchor date using integer multiples to prevent month-end drift.
    """
    issue = bond.issue_date
    maturity = bond.maturity_date
    step_months = 12 // bond.frequency.value

    if bond.stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
        # Roll backward from maturity
        rolled: list[date] = [maturity]
        k = 1
        while True:
            prev_dt = add_months(maturity, -k * step_months, eom=bond.end_of_month)
            if prev_dt <= issue:
                break
            rolled.append(prev_dt)
            k += 1
        rolled.reverse()  # ascending regular dates strictly > issue

        # Check exact alignment with issue date
        prev_notional = add_months(maturity, -k * step_months, eom=bond.end_of_month)
        if prev_notional == issue:
            dates = [issue] + rolled
            return [
                (dates[i], dates[i + 1], dates[i], dates[i + 1], False)
                for i in range(len(dates) - 1)
            ]

        # Stub exists at the front
        if bond.stub_type == StubType.LONG_FRONT and len(rolled) >= 2:
            # Merge front stub into first regular period
            first_end = rolled[1]
            ref_start = rolled[0]
            periods: list[tuple[date, date, date, date, bool]] = [
                (issue, first_end, ref_start, first_end, True)
            ]
            for i in range(1, len(rolled) - 1):
                periods.append((rolled[i], rolled[i + 1], rolled[i], rolled[i + 1], False))
            return periods

        # SHORT_FRONT (or single-period bond)
        first_end = rolled[0]
        periods = [(issue, first_end, prev_notional, first_end, True)]
        for i in range(len(rolled) - 1):
            periods.append((rolled[i], rolled[i + 1], rolled[i], rolled[i + 1], False))
        return periods

    # SHORT_BACK or LONG_BACK: roll forward from issue_date
    rolled = [issue]
    k = 1
    while True:
        next_dt = add_months(issue, k * step_months, eom=bond.end_of_month)
        if next_dt >= maturity:
            break
        rolled.append(next_dt)
        k += 1

    next_notional = add_months(issue, k * step_months, eom=bond.end_of_month)
    if next_notional == maturity:
        dates = rolled + [maturity]
        return [
            (dates[i], dates[i + 1], dates[i], dates[i + 1], False)
            for i in range(len(dates) - 1)
        ]

    if bond.stub_type == StubType.LONG_BACK and len(rolled) >= 2:
        periods = [
            (rolled[i], rolled[i + 1], rolled[i], rolled[i + 1], False)
            for i in range(len(rolled) - 2)
        ]
        stub_start = rolled[-2]
        stub_ref_end = rolled[-1]
        periods.append((stub_start, maturity, stub_start, stub_ref_end, True))
        return periods

    # SHORT_BACK
    periods = [
        (rolled[i], rolled[i + 1], rolled[i], rolled[i + 1], False)
        for i in range(len(rolled) - 1)
    ]
    last_start = rolled[-1]
    periods.append((last_start, maturity, last_start, next_notional, True))
    return periods


def generate_schedule(
    bond: BondSpec,
    calendar: HolidayCalendar | None = None,
) -> tuple[CashFlow, ...]:
    """
    Generate deterministic institutional cash-flow schedule supporting:
    - Zero-coupon, annual, semi-annual, quarterly, monthly frequencies
    - Front/back short & long stubs with exact ICMA reference periods
    - End-of-month rolls & business-day payment adjustments
    - Step-up / step-down coupon schedules
    - Partial principal amortization with exact principal conservation
    """
    cal = calendar or HolidayCalendar()

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN

        if bond.frequency == CouponFrequency.ZERO:
            pay_date = cal.adjust(bond.maturity_date, bond.business_day_convention)
            af = year_fraction(
                bond.issue_date,
                bond.maturity_date,
                bond.day_count,
                frequency=0,
                eom=bond.end_of_month,
            )
            return (
                CashFlow(
                    accrual_start=bond.issue_date,
                    accrual_end=bond.maturity_date,
                    payment_date=pay_date,
                    ref_start=bond.issue_date,
                    ref_end=bond.maturity_date,
                    notional_before=bond.face_value,
                    coupon_rate=Decimal("0"),
                    accrual_factor=af,
                    coupon_amount=Decimal("0"),
                    principal_amount=bond.face_value,
                    total_amount=bond.face_value,
                    is_stub=False,
                ),
            )

        raw_periods = _build_unadjusted_periods(bond)
        remaining_notional = bond.face_value
        cash_flows: list[CashFlow] = []

        for idx, (a_start, a_end, r_start, r_end, is_stub) in enumerate(raw_periods):
            is_final = idx == len(raw_periods) - 1
            pay_date = cal.adjust(a_end, bond.business_day_convention)
            active_rate = _resolve_coupon_rate(bond, a_start)

            af = year_fraction(
                a_start,
                a_end,
                bond.day_count,
                frequency=bond.frequency.value,
                ref_start=r_start,
                ref_end=r_end,
                eom=bond.end_of_month,
            )

            coupon_amt = remaining_notional * active_rate * af

            if is_final:
                principal_amt = remaining_notional
            else:
                amort_frac = sum(
                    (
                        a.principal_fraction
                        for a in bond.amortization_schedule
                        if a_start < a.payment_date <= a_end
                    ),
                    Decimal("0"),
                )
                principal_amt = min(remaining_notional, bond.face_value * amort_frac)

            total_amt = coupon_amt + principal_amt
            cash_flows.append(
                CashFlow(
                    accrual_start=a_start,
                    accrual_end=a_end,
                    payment_date=pay_date,
                    ref_start=r_start,
                    ref_end=r_end,
                    notional_before=remaining_notional,
                    coupon_rate=active_rate,
                    accrual_factor=af,
                    coupon_amount=coupon_amt,
                    principal_amount=principal_amt,
                    total_amount=total_amt,
                    is_stub=is_stub,
                )
            )
            remaining_notional -= principal_amt

        return tuple(cash_flows)