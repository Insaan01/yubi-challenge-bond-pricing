from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

import numpy as np
from numba import njit, prange

from src.curve import ZeroCurve
from src.models import BondSpec, CouponFrequency
from src.pricer_decimal import extract_valuation_flows
from src.schedule import HolidayCalendar, generate_schedule


@dataclass(frozen=True)
class CompiledPortfolio:
    """
    Cache-aligned Compressed Sparse Row (CSR) representation of a heterogeneous bond book.
    Separates date/calendar/convention compilation from hot-path numerical revaluation.
    """
    isins: tuple[str, ...]
    offsets: np.ndarray       # int64[N + 1], slice indices into taus/amounts
    taus: np.ndarray          # float64[M], exact year fractions per cash flow
    amounts: np.ndarray       # float64[M], exact cash-flow amounts
    accrued: np.ndarray       # float64[N], exact accrued interest per bond
    comp_freqs: np.ndarray    # int64[N], compounding frequency per bond
    coupon_rates: np.ndarray  # float64[N], initial guess seed for YTM root-finder

    @property
    def n_bonds(self) -> int:
        return len(self.isins)

    @property
    def total_cashflows(self) -> int:
        return int(self.taus.shape[0])


def compile_portfolio(
    bonds: Sequence[BondSpec],
    settlement_date: date,
    *,
    calendar: HolidayCalendar | None = None,
) -> CompiledPortfolio:
    """
    Compile BondSpecs into contiguous float64/int64 CSR buffers using the exact
    Decimal schedule & day-count oracle so conventions match 100%.
    """
    n = len(bonds)
    offsets = np.empty(n + 1, dtype=np.int64)
    accrued = np.empty(n, dtype=np.float64)
    comp_freqs = np.empty(n, dtype=np.int64)
    coupon_rates = np.empty(n, dtype=np.float64)

    all_taus: list[float] = []
    all_amounts: list[float] = []
    isins: list[str] = []

    cursor = 0
    for i, bond in enumerate(bonds):
        sched = generate_schedule(bond, calendar)
        flows, acc = extract_valuation_flows(bond, settlement_date, schedule=sched, calendar=calendar)
        offsets[i] = cursor
        for tau, amt in flows:
            all_taus.append(float(tau))
            all_amounts.append(float(amt))
        cursor += len(flows)
        accrued[i] = float(acc)
        comp_freqs[i] = bond.frequency.value if bond.frequency != CouponFrequency.ZERO else 2
        coupon_rates[i] = float(bond.coupon_rate)
        isins.append(bond.isin)

    offsets[n] = cursor
    return CompiledPortfolio(
        isins=tuple(isins),
        offsets=offsets,
        taus=np.asarray(all_taus, dtype=np.float64),
        amounts=np.asarray(all_amounts, dtype=np.float64),
        accrued=accrued,
        comp_freqs=comp_freqs,
        coupon_rates=coupon_rates,
    )


def replicate_portfolio(base: CompiledPortfolio, target_count: int) -> CompiledPortfolio:
    """Deterministically tile a compiled portfolio to `target_count` bonds for batch benchmarking."""
    if base.n_bonds == 0 or target_count <= 0:
        raise ValueError("base portfolio and target_count must be positive")
    reps = (target_count + base.n_bonds - 1) // base.n_bonds

    offsets = np.empty(target_count + 1, dtype=np.int64)
    accrued = np.empty(target_count, dtype=np.float64)
    comp_freqs = np.empty(target_count, dtype=np.int64)
    coupon_rates = np.empty(target_count, dtype=np.float64)

    # Calculate exact cashflow count for target_count
    cf_counts = np.diff(base.offsets)
    tiled_counts = np.tile(cf_counts, reps)[:target_count]
    offsets[0] = 0
    np.cumsum(tiled_counts, out=offsets[1:])
    total_cf = int(offsets[-1])

    taus = np.empty(total_cf, dtype=np.float64)
    amounts = np.empty(total_cf, dtype=np.float64)

    base_cf_len = base.total_cashflows
    full_blocks = target_count // base.n_bonds
    rem_bonds = target_count % base.n_bonds

    for b in range(full_blocks):
        s_cf = b * base_cf_len
        e_cf = s_cf + base_cf_len
        taus[s_cf:e_cf] = base.taus
        amounts[s_cf:e_cf] = base.amounts

        s_i = b * base.n_bonds
        e_i = s_i + base.n_bonds
        accrued[s_i:e_i] = base.accrued
        comp_freqs[s_i:e_i] = base.comp_freqs
        coupon_rates[s_i:e_i] = base.coupon_rates

    if rem_bonds > 0:
        s_cf = full_blocks * base_cf_len
        rem_cf = int(base.offsets[rem_bonds])
        taus[s_cf : s_cf + rem_cf] = base.taus[:rem_cf]
        amounts[s_cf : s_cf + rem_cf] = base.amounts[:rem_cf]

        s_i = full_blocks * base.n_bonds
        accrued[s_i:] = base.accrued[:rem_bonds]
        comp_freqs[s_i:] = base.comp_freqs[:rem_bonds]
        coupon_rates[s_i:] = base.coupon_rates[:rem_bonds]

    isins = tuple(f"{base.isins[i % base.n_bonds]}#{i}" for i in range(target_count))
    return CompiledPortfolio(
        isins=isins,
        offsets=offsets,
        taus=taus,
        amounts=amounts,
        accrued=accrued,
        comp_freqs=comp_freqs,
        coupon_rates=coupon_rates,
    )


@njit(parallel=True, fastmath=False, cache=True)
def _price_ytm_kernel(
    offsets: np.ndarray,
    taus: np.ndarray,
    amounts: np.ndarray,
    accrued: np.ndarray,
    comp_freqs: np.ndarray,
    ytms: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = offsets.shape[0] - 1
    dirty = np.empty(n, dtype=np.float64)
    clean = np.empty(n, dtype=np.float64)
    mac_dur = np.empty(n, dtype=np.float64)
    mod_dur = np.empty(n, dtype=np.float64)
    convexity = np.empty(n, dtype=np.float64)
    dv01 = np.empty(n, dtype=np.float64)

    for i in prange(n):
        start = offsets[i]
        end = offsets[i + 1]
        m = float(comp_freqs[i])
        y = ytms[i]
        base = 1.0 + (y / m)
        if base <= 0.0:
            dirty[i] = math.nan
            clean[i] = math.nan
            mac_dur[i] = math.nan
            mod_dur[i] = math.nan
            convexity[i] = math.nan
            dv01[i] = math.nan
            continue

        inv_base = 1.0 / base
        inv_base_sq = inv_base * inv_base
        inv_m = 1.0 / m

        p = 0.0
        dp = 0.0
        d2p = 0.0
        for j in range(start, end):
            tau = taus[j]
            amt = amounts[j]
            df = math.pow(base, -(m * tau))
            pv = amt * df
            p += pv
            dp -= tau * pv * inv_base
            d2p += tau * (tau + inv_m) * pv * inv_base_sq

        dirty[i] = p
        clean[i] = p - accrued[i]
        md = (-dp) / p
        mod_dur[i] = md
        mac_dur[i] = md * base
        convexity[i] = d2p / p
        dv01[i] = (-dp) * 1e-4

    return dirty, clean, mac_dur, mod_dur, convexity, dv01


@njit(parallel=True, fastmath=False, cache=True)
def _solve_ytm_kernel(
    offsets: np.ndarray,
    taus: np.ndarray,
    amounts: np.ndarray,
    comp_freqs: np.ndarray,
    coupon_rates: np.ndarray,
    target_dirty: np.ndarray,
    tol: float,
    max_iter: int,
) -> np.ndarray:
    n = offsets.shape[0] - 1
    out = np.empty(n, dtype=np.float64)

    for i in prange(n):
        start = offsets[i]
        end = offsets[i + 1]
        m = float(comp_freqs[i])
        target = target_dirty[i]

        if target <= 0.0 or start >= end:
            out[i] = math.nan
            continue

        lo = -0.99 * m
        hi = 0.50

        # Ensure lower bracket has P(lo) >= target
        for _ in range(30):
            base_lo = 1.0 + lo / m
            p_lo = 0.0
            for j in range(start, end):
                p_lo += amounts[j] * math.pow(base_lo, -(m * taus[j]))
            if p_lo >= target:
                break
            lo = 0.5 * (lo - m)

        # Ensure upper bracket has P(hi) <= target
        for _ in range(20):
            base_hi = 1.0 + hi / m
            p_hi = 0.0
            for j in range(start, end):
                p_hi += amounts[j] * math.pow(base_hi, -(m * taus[j]))
            if p_hi <= target:
                break
            hi *= 2.0

        y = coupon_rates[i]
        if not (lo < y < hi):
            y = 0.5 * (lo + hi)

        for _ in range(max_iter):
            base = 1.0 + y / m
            inv_base = 1.0 / base
            p = 0.0
            dp = 0.0
            for j in range(start, end):
                tau = taus[j]
                pv = amounts[j] * math.pow(base, -(m * tau))
                p += pv
                dp -= tau * pv * inv_base

            diff = p - target
            if abs(diff) <= tol or abs(hi - lo) <= tol:
                break

            if diff > 0.0:
                lo = y
            else:
                hi = y

            if dp != 0.0:
                y_new = y - diff / dp
                if lo < y_new < hi:
                    y = y_new
                    continue

            y = 0.5 * (lo + hi)

        out[i] = y

    return out


@njit(parallel=True, fastmath=False, cache=True)
def _price_curve_kernel(
    offsets: np.ndarray,
    taus: np.ndarray,
    amounts: np.ndarray,
    accrued: np.ndarray,
    curve_tenors: np.ndarray,
    curve_rates: np.ndarray,
    z_spreads: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n = offsets.shape[0] - 1
    n_pillars = curve_tenors.shape[0]
    dirty = np.empty(n, dtype=np.float64)
    clean = np.empty(n, dtype=np.float64)

    t_first = curve_tenors[0]
    r_first = curve_rates[0]
    t_last = curve_tenors[n_pillars - 1]
    r_last = curve_rates[n_pillars - 1]

    for i in prange(n):
        start = offsets[i]
        end = offsets[i + 1]
        z = z_spreads[i]
        p = 0.0

        for j in range(start, end):
            tau = taus[j]
            if tau <= 0.0:
                df = 1.0
            elif tau <= t_first:
                df = math.exp(-(r_first + z) * tau)
            elif tau >= t_last:
                df = math.exp(-(r_last + z) * tau)
            else:
                # Locate bracketing curve pillars
                lo_idx = 0
                hi_idx = n_pillars - 1
                while hi_idx - lo_idx > 1:
                    mid = (lo_idx + hi_idx) >> 1
                    if curve_tenors[mid] <= tau:
                        lo_idx = mid
                    else:
                        hi_idx = mid
                t0 = curve_tenors[lo_idx]
                t1 = curve_tenors[hi_idx]
                rt0 = curve_rates[lo_idx] * t0
                rt1 = curve_rates[hi_idx] * t1
                w = (tau - t0) / (t1 - t0)
                rt = rt0 + w * (rt1 - rt0)
                df = math.exp(-(rt + z * tau))
            p += amounts[j] * df

        dirty[i] = p
        clean[i] = p - accrued[i]

    return dirty, clean


def price_batch_ytm(
    portfolio: CompiledPortfolio,
    ytms: np.ndarray,
) -> dict[str, np.ndarray]:
    ytm_arr = np.ascontiguousarray(ytms, dtype=np.float64)
    dirty, clean, mac_dur, mod_dur, convexity, dv01 = _price_ytm_kernel(
        portfolio.offsets,
        portfolio.taus,
        portfolio.amounts,
        portfolio.accrued,
        portfolio.comp_freqs,
        ytm_arr,
    )
    return {
        "dirty_price": dirty,
        "clean_price": clean,
        "macaulay_duration": mac_dur,
        "modified_duration": mod_dur,
        "convexity": convexity,
        "dv01": dv01,
    }


def solve_batch_ytm(
    portfolio: CompiledPortfolio,
    target_dirty_prices: np.ndarray,
    *,
    tol: float = 1e-12,
    max_iter: int = 64,
) -> np.ndarray:
    target_arr = np.ascontiguousarray(target_dirty_prices, dtype=np.float64)
    return _solve_ytm_kernel(
        portfolio.offsets,
        portfolio.taus,
        portfolio.amounts,
        portfolio.comp_freqs,
        portfolio.coupon_rates,
        target_arr,
        tol,
        max_iter,
    )


def price_batch_curve(
    portfolio: CompiledPortfolio,
    curve: ZeroCurve,
    z_spreads: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    tenors, rates = curve.to_numpy()
    z_arr = (
        np.zeros(portfolio.n_bonds, dtype=np.float64)
        if z_spreads is None
        else np.ascontiguousarray(z_spreads, dtype=np.float64)
    )
    dirty, clean = _price_curve_kernel(
        portfolio.offsets,
        portfolio.taus,
        portfolio.amounts,
        portfolio.accrued,
        tenors,
        rates,
        z_arr,
    )
    return {"dirty_price": dirty, "clean_price": clean}