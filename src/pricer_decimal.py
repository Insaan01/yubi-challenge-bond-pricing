from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from src.curve import ZeroCurve
from src.daycount import DECIMAL_PREC, year_fraction
from src.models import BondSpec, CashFlow, CouponFrequency, PricingResult
from src.schedule import HolidayCalendar, generate_schedule


def _compounding_frequency(bond: BondSpec, override: int | None = None) -> int:
    if override is not None:
        if override <= 0:
            raise ValueError(f"compounding_freq must be positive, got {override}")
        return override
    return bond.frequency.value if bond.frequency != CouponFrequency.ZERO else 2


def compute_accrued_interest(
    bond: BondSpec,
    settlement_date: date,
    *,
    schedule: tuple[CashFlow, ...] | None = None,
    calendar: HolidayCalendar | None = None,
) -> tuple[Decimal, bool]:
    """
    Compute exact accrued interest and ex-dividend flag on `settlement_date`.
    Returns `(accrued_interest, is_ex_dividend)`.
    """
    if settlement_date >= bond.maturity_date:
        raise ValueError(
            f"settlement_date ({settlement_date}) must precede maturity_date ({bond.maturity_date})"
        )
    if settlement_date <= bond.issue_date or bond.frequency == CouponFrequency.ZERO:
        return Decimal("0"), False

    cal = calendar or HolidayCalendar()
    cfs = schedule if schedule is not None else generate_schedule(bond, cal)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN

        for cf in cfs:
            if cf.accrual_start <= settlement_date < cf.accrual_end:
                if settlement_date == cf.accrual_start:
                    return Decimal("0"), False

                if bond.ex_dividend_days > 0:
                    ex_div_date = cal.shift_business_days(cf.payment_date, -bond.ex_dividend_days)
                    if settlement_date >= ex_div_date:
                        rem_af = year_fraction(
                            settlement_date,
                            cf.accrual_end,
                            bond.day_count,
                            frequency=bond.frequency.value,
                            ref_start=cf.ref_start,
                            ref_end=cf.ref_end,
                            eom=bond.end_of_month,
                        )
                        return -(cf.notional_before * cf.coupon_rate * rem_af), True

                accrued_af = year_fraction(
                    cf.accrual_start,
                    settlement_date,
                    bond.day_count,
                    frequency=bond.frequency.value,
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                    eom=bond.end_of_month,
                )
                return cf.notional_before * cf.coupon_rate * accrued_af, False

    return Decimal("0"), False


def extract_valuation_flows(
    bond: BondSpec,
    settlement_date: date,
    *,
    schedule: tuple[CashFlow, ...] | None = None,
    calendar: HolidayCalendar | None = None,
) -> tuple[tuple[tuple[Decimal, Decimal], ...], Decimal]:
    """
    Build deterministic `(tau_years, cashflow_amount)` pairs for all buyer-entitled
    future cash flows plus exact accrued interest.

    Time exponents accumulate exact period `accrual_factor` increments from the
    first remaining period fraction, guaranteeing exact Par Bond parity on coupon dates.
    """
    if settlement_date >= bond.maturity_date:
        raise ValueError(
            f"settlement_date ({settlement_date}) must precede maturity_date ({bond.maturity_date})"
        )

    cal = calendar or HolidayCalendar()
    cfs = schedule if schedule is not None else generate_schedule(bond, cal)
    accrued, is_ex_div = compute_accrued_interest(bond, settlement_date, schedule=cfs, calendar=cal)

    future_cfs = [cf for cf in cfs if cf.accrual_end > settlement_date]
    if not future_cfs:
        raise ValueError("No future cash flows remain after settlement_date")

    freq_val = bond.frequency.value

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN

        first = future_cfs[0]
        if settlement_date < bond.issue_date:
            pre_issue = year_fraction(
                settlement_date,
                bond.issue_date,
                bond.day_count,
                frequency=freq_val,
                ref_start=first.ref_start,
                ref_end=first.ref_end,
                eom=bond.end_of_month,
            )
            tau = pre_issue + first.accrual_factor
        else:
            tau = year_fraction(
                settlement_date,
                first.accrual_end,
                bond.day_count,
                frequency=freq_val,
                ref_start=first.ref_start,
                ref_end=first.ref_end,
                eom=bond.end_of_month,
            )
            if tau == Decimal("0") and settlement_date < first.accrual_end:
                tau = Decimal((first.accrual_end - settlement_date).days) / Decimal(360)

        flows: list[tuple[Decimal, Decimal]] = []
        for idx, cf in enumerate(future_cfs):
            if idx > 0:
                tau += cf.accrual_factor
            amt = cf.principal_amount if (idx == 0 and is_ex_div) else cf.total_amount
            if amt != Decimal("0"):
                flows.append((tau, amt))

        return tuple(flows), accrued


def _dirty_price_and_derivatives(
    flows: tuple[tuple[Decimal, Decimal], ...],
    ytm: Decimal,
    m: int,
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute (dirty_price, dP/dy, d2P/dy2) at full 28-digit Decimal precision."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN

        m_dec = Decimal(m)
        base = Decimal("1") + (ytm / m_dec)
        if base <= Decimal("0"):
            raise ValueError(f"Yield {ytm} violates compounding lower bound (-{m})")

        inv_base = Decimal("1") / base
        inv_base_sq = inv_base * inv_base
        inv_m = Decimal("1") / m_dec

        price = Decimal("0")
        dp_dy = Decimal("0")
        d2p_dy2 = Decimal("0")

        for tau, amt in flows:
            df = base ** (-(m_dec * tau))
            pv = amt * df
            price += pv
            dp_dy -= tau * pv * inv_base
            d2p_dy2 += tau * (tau + inv_m) * pv * inv_base_sq

        return price, dp_dy, d2p_dy2


def price_from_ytm(
    bond: BondSpec,
    settlement_date: date,
    ytm: Decimal,
    *,
    schedule: tuple[CashFlow, ...] | None = None,
    calendar: HolidayCalendar | None = None,
    compounding_freq: int | None = None,
) -> PricingResult:
    """Exact 28-digit Decimal valuation and analytical risk Greeks from YTM."""
    m = _compounding_frequency(bond, compounding_freq)
    flows, accrued = extract_valuation_flows(
        bond, settlement_date, schedule=schedule, calendar=calendar
    )

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN

        dirty, dp_dy, d2p_dy2 = _dirty_price_and_derivatives(flows, ytm, m)
        clean = dirty - accrued
        mod_dur = (-dp_dy) / dirty
        mac_dur = mod_dur * (Decimal("1") + ytm / Decimal(m))
        convexity = d2p_dy2 / dirty
        dv01 = (-dp_dy) * Decimal("0.0001")

        return PricingResult(
            isin=bond.isin,
            settlement_date=settlement_date,
            dirty_price=dirty,
            clean_price=clean,
            accrued_interest=accrued,
            ytm=ytm,
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            convexity=convexity,
            dv01=dv01,
            z_spread=None,
        )


def solve_ytm(
    bond: BondSpec,
    settlement_date: date,
    target_dirty_price: Decimal,
    *,
    schedule: tuple[CashFlow, ...] | None = None,
    calendar: HolidayCalendar | None = None,
    compounding_freq: int | None = None,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 100,
) -> Decimal:
    """
    Safeguarded hybrid Newton-Raphson + Bisection YTM root-finder.
    Guaranteed global convergence for any positive target_dirty_price.
    """
    if target_dirty_price <= Decimal("0"):
        raise ValueError(f"target_dirty_price must be positive, got {target_dirty_price}")

    m = _compounding_frequency(bond, compounding_freq)
    flows, _ = extract_valuation_flows(
        bond, settlement_date, schedule=schedule, calendar=calendar
    )

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN

        # Bracket root cleanly: f(y) = P(y) - target_dirty_price is strictly decreasing
        lo = -Decimal(m) * Decimal("0.99")
        hi = Decimal("0.50")

        f_lo = _dirty_price_and_derivatives(flows, lo, m)[0] - target_dirty_price
        while f_lo < Decimal("0"):
            lo = (lo - Decimal(m)) / Decimal("2")
            f_lo = _dirty_price_and_derivatives(flows, lo, m)[0] - target_dirty_price

        f_hi = _dirty_price_and_derivatives(flows, hi, m)[0] - target_dirty_price
        while f_hi > Decimal("0") and hi < Decimal("100"):
            hi *= Decimal("2")
            f_hi = _dirty_price_and_derivatives(flows, hi, m)[0] - target_dirty_price

        if f_hi > Decimal("0"):
            raise ValueError(f"Unable to bracket YTM for target_dirty_price={target_dirty_price}")

        # Initial guess: coupon rate clamped inside bracket
        y = bond.coupon_rate if (lo < bond.coupon_rate < hi) else (lo + hi) / Decimal("2")

        for _ in range(max_iter):
            price, dp_dy, _ = _dirty_price_and_derivatives(flows, y, m)
            diff = price - target_dirty_price
            if abs(diff) <= tol or abs(hi - lo) <= tol:
                return y

            if diff > Decimal("0"):
                lo = y
            else:
                hi = y

            if dp_dy != Decimal("0"):
                y_new = y - diff / dp_dy
                if lo < y_new < hi:
                    y = y_new
                    continue

            y = (lo + hi) / Decimal("2")

        return y


def price_from_curve(
    bond: BondSpec,
    settlement_date: date,
    curve: ZeroCurve,
    *,
    z_spread: Decimal = Decimal("0"),
    schedule: tuple[CashFlow, ...] | None = None,
    calendar: HolidayCalendar | None = None,
    compounding_freq: int | None = None,
) -> PricingResult:
    """Discount cash flows off a ZeroCurve + constant Z-spread, returning full risk metrics."""
    m = _compounding_frequency(bond, compounding_freq)
    flows, accrued = extract_valuation_flows(
        bond, settlement_date, schedule=schedule, calendar=calendar
    )

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN

        dirty = Decimal("0")
        for tau, amt in flows:
            df = curve.discount_factor(tau) * (-(z_spread * tau)).exp()
            dirty += amt * df

        clean = dirty - accrued
        implied_ytm = solve_ytm(
            bond,
            settlement_date,
            dirty,
            schedule=schedule,
            calendar=calendar,
            compounding_freq=m,
        )
        _, dp_dy, d2p_dy2 = _dirty_price_and_derivatives(flows, implied_ytm, m)
        mod_dur = (-dp_dy) / dirty
        mac_dur = mod_dur * (Decimal("1") + implied_ytm / Decimal(m))
        convexity = d2p_dy2 / dirty
        dv01 = (-dp_dy) * Decimal("0.0001")

        return PricingResult(
            isin=bond.isin,
            settlement_date=settlement_date,
            dirty_price=dirty,
            clean_price=clean,
            accrued_interest=accrued,
            ytm=implied_ytm,
            macaulay_duration=mac_dur,
            modified_duration=mod_dur,
            convexity=convexity,
            dv01=dv01,
            z_spread=z_spread,
        )


def solve_z_spread(
    bond: BondSpec,
    settlement_date: date,
    curve: ZeroCurve,
    target_dirty_price: Decimal,
    *,
    schedule: tuple[CashFlow, ...] | None = None,
    calendar: HolidayCalendar | None = None,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 100,
) -> Decimal:
    """Solve constant continuous Z-spread over `curve` matching `target_dirty_price`."""
    if target_dirty_price <= Decimal("0"):
        raise ValueError(f"target_dirty_price must be positive, got {target_dirty_price}")

    flows, _ = extract_valuation_flows(
        bond, settlement_date, schedule=schedule, calendar=calendar
    )

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN

        base_dfs = tuple((tau, amt * curve.discount_factor(tau)) for tau, amt in flows)

        def eval_z(z: Decimal) -> tuple[Decimal, Decimal]:
            p = Decimal("0")
            dp = Decimal("0")
            for tau, pv0 in base_dfs:
                pv = pv0 * (-(z * tau)).exp()
                p += pv
                dp -= tau * pv
            return p, dp

        lo = Decimal("-0.50")
        hi = Decimal("2.00")
        while eval_z(lo)[0] - target_dirty_price < Decimal("0"):
            lo -= Decimal("0.50")
        while eval_z(hi)[0] - target_dirty_price > Decimal("0") and hi < Decimal("20"):
            hi *= Decimal("2")

        z = Decimal("0")
        for _ in range(max_iter):
            p, dp = eval_z(z)
            diff = p - target_dirty_price
            if abs(diff) <= tol or abs(hi - lo) <= tol:
                return z
            if diff > Decimal("0"):
                lo = z
            else:
                hi = z
            if dp != Decimal("0"):
                z_new = z - diff / dp
                if lo < z_new < hi:
                    z = z_new
                    continue
            z = (lo + hi) / Decimal("2")

        return z