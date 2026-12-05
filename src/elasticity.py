from __future__ import annotations

from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from src.daycount import DECIMAL_PREC
from src.models import BondSpec, CashFlow, ElasticityResult, OrderLevel
from src.pricer_decimal import compute_accrued_interest, solve_ytm
from src.schedule import HolidayCalendar


def analyze_orderbook_elasticity(
    bond: BondSpec,
    settlement_date: date,
    levels: tuple[OrderLevel, ...],
    trade_notional: Decimal,
    *,
    side: str = "SELL",
    schedule: tuple[CashFlow, ...] | None = None,
    calendar: HolidayCalendar | None = None,
) -> ElasticityResult:
    """
    Evaluate institutional block execution across a discrete RFQ/CLOB order book.

    - side="SELL": walks bid levels descending (downward-sloping demand curve)
    - side="BUY":  walks ask levels ascending (upward-sloping supply curve)

    Maps exact clean-price market clearing to YTM impact, arc/point price elasticity,
    and yield elasticity of demand.
    """
    if not levels:
        raise ValueError("Order book levels cannot be empty")
    if trade_notional <= Decimal("0"):
        raise ValueError(f"trade_notional must be positive, got {trade_notional}")
    side_upper = side.upper()
    if side_upper not in ("SELL", "BUY"):
        raise ValueError(f"side must be 'SELL' or 'BUY', got {side}")

    # Sort best price first: highest bid for SELL, lowest ask for BUY
    sorted_levels = sorted(levels, key=lambda lv: lv.price, reverse=(side_upper == "SELL"))
    accrued, _ = compute_accrued_interest(
        bond, settlement_date, schedule=schedule, calendar=calendar
    )

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN

        ref_price = sorted_levels[0].price
        ref_qty = sorted_levels[0].quantity

        remaining = trade_notional
        filled_qty = Decimal("0")
        notional_value = Decimal("0")
        clearing_price = ref_price
        clearing_idx = 0

        for idx, lv in enumerate(sorted_levels):
            if remaining <= Decimal("0"):
                break
            take = min(remaining, lv.quantity)
            notional_value += take * lv.price
            filled_qty += take
            remaining -= take
            clearing_price = lv.price
            clearing_idx = idx

        vwap = notional_value / filled_qty
        unfilled = remaining

        # Adverse price impact in bps (positive when execution moves against trader)
        if side_upper == "SELL":
            price_impact_bps = ((ref_price - clearing_price) / ref_price) * Decimal("10000")
        else:
            price_impact_bps = ((clearing_price - ref_price) / ref_price) * Decimal("10000")

        # Exact YTM mapping at reference vs clearing clean prices
        ref_dirty = ref_price + accrued
        clr_dirty = clearing_price + accrued
        ref_ytm = solve_ytm(bond, settlement_date, ref_dirty, schedule=schedule, calendar=calendar)
        clr_ytm = solve_ytm(bond, settlement_date, clr_dirty, schedule=schedule, calendar=calendar)

        if side_upper == "SELL":
            yield_impact_bps = (clr_ytm - ref_ytm) * Decimal("10000")
        else:
            yield_impact_bps = (ref_ytm - clr_ytm) * Decimal("10000")

        # Arc price elasticity using midpoint formula across cleared cumulative depth
        if clearing_price == ref_price or filled_qty == ref_qty:
            # Trade fully absorbed at top-of-book: estimate local elasticity from L0 -> L1 if available
            if len(sorted_levels) >= 2 and sorted_levels[1].price != ref_price:
                p0, q0 = ref_price, ref_qty
                p1, q1 = sorted_levels[1].price, ref_qty + sorted_levels[1].quantity
                arc_el = ((q1 - q0) / ((q1 + q0) / Decimal("2"))) / (
                    (p1 - p0) / ((p1 + p0) / Decimal("2"))
                )
                point_el = ((q1 - q0) / (p1 - p0)) * (p0 / q0)
                y1 = solve_ytm(
                    bond, settlement_date, p1 + accrued, schedule=schedule, calendar=calendar
                )
                y_mid = (ref_ytm + y1) / Decimal("2")
                yield_el = (
                    ((q1 - q0) / ((q1 + q0) / Decimal("2"))) / ((y1 - ref_ytm) / y_mid)
                    if (y1 != ref_ytm and y_mid != Decimal("0"))
                    else Decimal("0")
                )
            else:
                arc_el = Decimal("0")
                point_el = Decimal("0")
                yield_el = Decimal("0")
        else:
            q_mid = (filled_qty + ref_qty) / Decimal("2")
            p_mid = (clearing_price + ref_price) / Decimal("2")
            arc_el = ((filled_qty - ref_qty) / q_mid) / ((clearing_price - ref_price) / p_mid)

            # Local point elasticity at clearing level using adjacent level
            prev_lv = sorted_levels[clearing_idx - 1]
            dp = clearing_price - prev_lv.price
            dq = sorted_levels[clearing_idx].quantity
            point_el = (dq / dp) * (clearing_price / filled_qty) if dp != Decimal("0") else arc_el

            y_mid = (clr_ytm + ref_ytm) / Decimal("2")
            yield_el = (
                ((filled_qty - ref_qty) / q_mid) / ((clr_ytm - ref_ytm) / y_mid)
                if (clr_ytm != ref_ytm and y_mid != Decimal("0"))
                else Decimal("0")
            )

        return ElasticityResult(
            trade_notional=trade_notional,
            mid_price=ref_price,
            clearing_price=clearing_price,
            vwap_execution_price=vwap,
            price_impact_bps=price_impact_bps,
            yield_impact_bps=yield_impact_bps,
            point_price_elasticity=point_el,
            arc_price_elasticity=arc_el,
            yield_elasticity=yield_el,
            unfilled_notional=unfilled,
        )


def analyze_isoelastic_issuance(
    bond: BondSpec,
    settlement_date: date,
    reference_clean_price: Decimal,
    reference_notional: Decimal,
    target_notional: Decimal,
    price_elasticity: Decimal,
    *,
    auction_type: str = "UNIFORM",
    schedule: tuple[CashFlow, ...] | None = None,
    calendar: HolidayCalendar | None = None,
) -> ElasticityResult:
    """
    Continuous constant-elasticity demand model Q(P) = Q0 * (P / P0)^eps (eps < 0)
    for primary bond issuance / auction clearing (Uniform vs Multiple-Price).
    """
    if reference_clean_price <= Decimal("0"):
        raise ValueError("reference_clean_price must be positive")
    if reference_notional <= Decimal("0") or target_notional <= Decimal("0"):
        raise ValueError("Notionals must be positive")
    if price_elasticity >= Decimal("0"):
        raise ValueError(f"Demand price_elasticity must be strictly negative, got {price_elasticity}")

    accrued, _ = compute_accrued_interest(
        bond, settlement_date, schedule=schedule, calendar=calendar
    )

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN

        inv_eps = Decimal("1") / price_elasticity
        ratio = target_notional / reference_notional
        clearing_price = reference_clean_price * (ratio ** inv_eps)

        if auction_type.upper() == "UNIFORM" or target_notional == reference_notional:
            vwap = clearing_price
        else:
            # Exact integral of marginal demand curve P(q) = P0 * (q/Q0)^(1/eps)
            # Base anchor Q0 fills at reference_clean_price; incremental demand integrates analytically
            if target_notional > reference_notional:
                exp_plus_1 = inv_eps + Decimal("1")
                if abs(exp_plus_1) < Decimal("1e-12"):
                    inc_val = reference_clean_price * reference_notional * ratio.ln()
                else:
                    inc_val = (
                        reference_clean_price
                        * reference_notional
                        * ((ratio ** exp_plus_1) - Decimal("1"))
                        / exp_plus_1
                    )
                vwap = (reference_notional * reference_clean_price + inc_val) / target_notional
            else:
                vwap = clearing_price

        price_impact_bps = (
            (reference_clean_price - clearing_price) / reference_clean_price
        ) * Decimal("10000")

        ref_ytm = solve_ytm(
            bond, settlement_date, reference_clean_price + accrued, schedule=schedule, calendar=calendar
        )
        clr_ytm = solve_ytm(
            bond, settlement_date, clearing_price + accrued, schedule=schedule, calendar=calendar
        )
        yield_impact_bps = (clr_ytm - ref_ytm) * Decimal("10000")

        if target_notional == reference_notional:
            arc_el = price_elasticity
            yield_el = Decimal("0")
        else:
            q_mid = (target_notional + reference_notional) / Decimal("2")
            p_mid = (clearing_price + reference_clean_price) / Decimal("2")
            arc_el = (
                (target_notional - reference_notional) / q_mid
            ) / ((clearing_price - reference_clean_price) / p_mid)
            y_mid = (clr_ytm + ref_ytm) / Decimal("2")
            yield_el = (
                ((target_notional - reference_notional) / q_mid) / ((clr_ytm - ref_ytm) / y_mid)
                if (clr_ytm != ref_ytm and y_mid != Decimal("0"))
                else Decimal("0")
            )

        return ElasticityResult(
            trade_notional=target_notional,
            mid_price=reference_clean_price,
            clearing_price=clearing_price,
            vwap_execution_price=vwap,
            price_impact_bps=price_impact_bps,
            yield_impact_bps=yield_impact_bps,
            point_price_elasticity=price_elasticity,
            arc_price_elasticity=arc_el,
            yield_elasticity=yield_el,
            unfilled_notional=Decimal("0"),
        )