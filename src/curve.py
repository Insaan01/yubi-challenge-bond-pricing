from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

import numpy as np

from src.daycount import DECIMAL_PREC


@dataclass(frozen=True)
class ZeroCurve:
    """
    Deterministic continuously-compounded zero-rate curve.
    Uses log-linear discount-factor interpolation (piecewise-constant forward rates),
    guaranteeing strictly positive discount factors and zero spline oscillation.
    """
    valuation_date: date
    tenors: tuple[Decimal, ...]
    zero_rates: tuple[Decimal, ...]

    def __post_init__(self) -> None:
        if not self.tenors or len(self.tenors) != len(self.zero_rates):
            raise ValueError("tenors and zero_rates must be non-empty and equal length")
        for i, t in enumerate(self.tenors):
            if t <= Decimal("0"):
                raise ValueError(f"Curve tenor must be strictly positive, got {t}")
            if i > 0 and t <= self.tenors[i - 1]:
                raise ValueError("Curve tenors must be strictly increasing")

    def discount_factor(self, t: Decimal) -> Decimal:
        """Exact discount factor DF(t) = exp(-r(t) * t) at 28-digit Decimal precision."""
        if t < Decimal("0"):
            raise ValueError(f"Time t cannot be negative: {t}")
        if t == Decimal("0"):
            return Decimal("1")

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            ctx.rounding = ROUND_HALF_EVEN

            if t <= self.tenors[0]:
                rt = self.zero_rates[0] * t
                return (-rt).exp()

            if t >= self.tenors[-1]:
                rt = self.zero_rates[-1] * t
                return (-rt).exp()

            for i in range(len(self.tenors) - 1):
                t0, t1 = self.tenors[i], self.tenors[i + 1]
                if t0 <= t <= t1:
                    rt0 = self.zero_rates[i] * t0
                    rt1 = self.zero_rates[i + 1] * t1
                    weight = (t - t0) / (t1 - t0)
                    rt = rt0 + weight * (rt1 - rt0)
                    return (-rt).exp()

            raise RuntimeError("Unreachable interpolation state")

    def zero_rate(self, t: Decimal) -> Decimal:
        if t <= Decimal("0"):
            return self.zero_rates[0]
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            ctx.rounding = ROUND_HALF_EVEN
            df = self.discount_factor(t)
            return -(df.ln()) / t

    def forward_rate(self, t1: Decimal, t2: Decimal) -> Decimal:
        if t2 <= t1 or t1 < Decimal("0"):
            raise ValueError(f"Invalid forward window: [{t1}, {t2}]")
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PREC
            ctx.rounding = ROUND_HALF_EVEN
            df1 = self.discount_factor(t1)
            df2 = self.discount_factor(t2)
            return (df1 / df2).ln() / (t2 - t1)

    def shift_bps(self, bps: Decimal) -> ZeroCurve:
        """Return a new curve parallel-shifted by `bps` basis points."""
        shift = bps / Decimal("10000")
        return ZeroCurve(
            valuation_date=self.valuation_date,
            tenors=self.tenors,
            zero_rates=tuple(r + shift for r in self.zero_rates),
        )

    def to_numpy(self) -> tuple[np.ndarray, np.ndarray]:
        """Export curve pillars as contiguous float64 arrays for the Numba engine."""
        return (
            np.array([float(t) for t in self.tenors], dtype=np.float64),
            np.array([float(r) for r in self.zero_rates], dtype=np.float64),
        )


def bootstrap_from_par_yields(
    valuation_date: date,
    tenors: tuple[Decimal, ...],
    par_yields: tuple[Decimal, ...],
    *,
    frequency: int = 2,
) -> ZeroCurve:
    """
    Deterministically bootstrap a continuously-compounded ZeroCurve from sparse or dense
    market par yields. Solves the exact piecewise-constant forward rate over each pillar
    interval (T_{k-1}, T_k] via safeguarded Newton-Raphson so intermediate interpolated
    coupons reprice every par instrument to 1.0 exactly.
    """
    if not tenors or len(tenors) != len(par_yields):
        raise ValueError("tenors and par_yields must be non-empty and equal length")
    if frequency <= 0:
        raise ValueError(f"frequency must be positive, got {frequency}")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        ctx.rounding = ROUND_HALF_EVEN

        step = Decimal("1") / Decimal(frequency)
        known_t: list[Decimal] = []
        known_z: list[Decimal] = []

        for t_mat, par_y in zip(tenors, par_yields):
            if t_mat <= Decimal("0"):
                raise ValueError(f"Tenor must be positive, got {t_mat}")
            if known_t and t_mat <= known_t[-1]:
                raise ValueError("Tenors must be strictly increasing")

            t_prev = known_t[-1] if known_t else Decimal("0")
            df_prev = (-(known_z[-1] * t_prev)).exp() if known_t else Decimal("1")
            partial_curve = ZeroCurve(valuation_date, tuple(known_t), tuple(known_z)) if known_t else None

            n_periods = int((t_mat * Decimal(frequency)).to_integral_value(rounding=ROUND_HALF_EVEN))
            if n_periods <= 1 or t_mat <= step:
                cfs = [(t_mat, Decimal("1") + par_y * t_mat)]
            else:
                cpn = par_y / Decimal(frequency)
                cfs = [(Decimal(k) * step, cpn) for k in range(1, n_periods)]
                cfs.append((t_mat, Decimal("1") + cpn))

            pv_known = Decimal("0")
            unknown_legs: list[tuple[Decimal, Decimal]] = []
            for tk, amt in cfs:
                if partial_curve is not None and tk <= t_prev:
                    pv_known += amt * partial_curve.discount_factor(tk)
                else:
                    unknown_legs.append((tk - t_prev, amt * df_prev))

            if len(unknown_legs) == 1:
                dt, weighted_amt = unknown_legs[0]
                ratio = (Decimal("1") - pv_known) / weighted_amt
                if ratio <= Decimal("0"):
                    raise ValueError(f"Non-positive bootstrapped discount factor at tenor {t_mat}")
                fwd = -(ratio.ln()) / dt
            else:
                # Solve strictly decreasing g(f) = pv_known + sum(a_j * exp(-f * dt_j)) - 1 = 0
                def eval_g(f: Decimal) -> tuple[Decimal, Decimal]:
                    val = pv_known - Decimal("1")
                    deriv = Decimal("0")
                    for dt, a in unknown_legs:
                        term = a * (-(f * dt)).exp()
                        val += term
                        deriv -= dt * term
                    return val, deriv

                lo, hi = Decimal("-0.50"), Decimal("5.00")
                while eval_g(lo)[0] < Decimal("0"):
                    lo -= Decimal("0.50")
                while eval_g(hi)[0] > Decimal("0") and hi < Decimal("50"):
                    hi *= Decimal("2")

                fwd = par_y if (lo < par_y < hi) else (lo + hi) / Decimal("2")
                tol = Decimal("1e-22")
                for _ in range(100):
                    g, dg = eval_g(fwd)
                    if abs(g) <= tol or abs(hi - lo) <= tol:
                        break
                    if g > Decimal("0"):
                        lo = fwd
                    else:
                        hi = fwd
                    if dg != Decimal("0"):
                        cand = fwd - g / dg
                        if lo < cand < hi:
                            fwd = cand
                            continue
                    fwd = (lo + hi) / Decimal("2")

            df_mat = df_prev * (-(fwd * (t_mat - t_prev))).exp()
            if df_mat <= Decimal("0"):
                raise ValueError(f"Non-positive bootstrapped discount factor at tenor {t_mat}")

            z_rate = -(df_mat.ln()) / t_mat
            known_t.append(t_mat)
            known_z.append(z_rate)

        return ZeroCurve(
            valuation_date=valuation_date,
            tenors=tuple(known_t),
            zero_rates=tuple(known_z),
        )