from __future__ import annotations

import json
import os
import platform
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

import numba
import numpy as np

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
from src.pricer_decimal import price_from_ytm
from src.pricer_fast import (
    compile_portfolio,
    price_batch_curve,
    price_batch_ytm,
    replicate_portfolio,
    solve_batch_ytm,
)
from src.schedule import INDIA_BOND_CALENDAR


def load_sample_market(path: Path | None = None) -> tuple[date, ZeroCurve, list[BondSpec], list[Decimal], list[Decimal], dict]:
    data_path = path or (Path(__file__).resolve().parent.parent / "data" / "sample_market.json")
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    val_date = date.fromisoformat(raw["valuation_date"])

    curve = ZeroCurve(
        valuation_date=val_date,
        tenors=tuple(Decimal(t) for t in raw["zero_curve"]["tenors"]),
        zero_rates=tuple(Decimal(r) for r in raw["zero_curve"]["zero_rates"]),
    )

    bonds: list[BondSpec] = []
    ytms: list[Decimal] = []
    z_spreads: list[Decimal] = []

    for item in raw["bonds"]:
        bond = BondSpec(
            isin=item["isin"],
            face_value=Decimal(item["face_value"]),
            coupon_rate=Decimal(item["coupon_rate"]),
            issue_date=date.fromisoformat(item["issue_date"]),
            maturity_date=date.fromisoformat(item["maturity_date"]),
            frequency=CouponFrequency(item["frequency"]),
            day_count=DayCountConvention(item["day_count"]),
            business_day_convention=BusinessDayConvention(item["business_day_convention"]),
            stub_type=StubType(item["stub_type"]),
            end_of_month=bool(item["end_of_month"]),
            ex_dividend_days=int(item["ex_dividend_days"]),
            coupon_steps=tuple(
                CouponStep(date.fromisoformat(s["effective_date"]), Decimal(s["rate"]))
                for s in item.get("coupon_steps", [])
            ),
            amortization_schedule=tuple(
                AmortizationStep(date.fromisoformat(a["payment_date"]), Decimal(a["principal_fraction"]))
                for a in item.get("amortization_schedule", [])
            ),
        )
        bonds.append(bond)
        ytms.append(Decimal(item["market_ytm"]))
        z_spreads.append(Decimal(item["z_spread_bps"]) / Decimal("10000"))

    return val_date, curve, bonds, ytms, z_spreads, raw


def run_benchmarks(n_bonds: int = 100_000, n_runs: int = 15) -> dict[str, float]:
    val_date, curve, bonds, ytms, z_spreads, _ = load_sample_market()
    base_port = compile_portfolio(bonds, val_date, calendar=INDIA_BOND_CALENDAR)
    big_port = replicate_portfolio(base_port, n_bonds)

    ytm_vec = np.tile(np.array([float(y) for y in ytms], dtype=np.float64), (n_bonds // len(bonds)) + 1)[:n_bonds]
    z_vec = np.tile(np.array([float(z) for z in z_spreads], dtype=np.float64), (n_bonds // len(bonds)) + 1)[:n_bonds]

    # Warmup JIT compilation outside timed loop
    t_jit_start = time.perf_counter()
    warm_out = price_batch_ytm(big_port, ytm_vec)
    _ = solve_batch_ytm(big_port, warm_out["dirty_price"])
    _ = price_batch_curve(big_port, curve, z_vec)
    jit_warmup_ms = (time.perf_counter() - t_jit_start) * 1000.0

    # 1. Batch YTM pricing latency & throughput
    ytm_lat_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        out = price_batch_ytm(big_port, ytm_vec)
        ytm_lat_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2. Batch YTM root-finding latency & throughput
    solve_lat_ms: list[float] = []
    target_dirty = out["dirty_price"]
    for _ in range(n_runs):
        t0 = time.perf_counter()
        solved_y = solve_batch_ytm(big_port, target_dirty)
        solve_lat_ms.append((time.perf_counter() - t0) * 1000.0)

    # 3. Batch Curve + Z-Spread valuation
    curve_lat_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = price_batch_curve(big_port, curve, z_vec)
        curve_lat_ms.append((time.perf_counter() - t0) * 1000.0)

    # 4. Baseline Decimal Oracle throughput (500 pricings to extrapolate exact speedup)
    n_dec = 500
    t0 = time.perf_counter()
    for i in range(n_dec):
        idx = i % len(bonds)
        price_from_ytm(bonds[idx], val_date, ytms[idx], calendar=INDIA_BOND_CALENDAR)
    dec_elapsed = time.perf_counter() - t0
    dec_throughput = n_dec / dec_elapsed

    # 5. Parity verification: Decimal Oracle vs Numba Float64
    base_ytm_arr = np.array([float(y) for y in ytms], dtype=np.float64)
    fast_base = price_batch_ytm(base_port, base_ytm_arr)
    max_price_err = 0.0
    max_moddur_err = 0.0
    for i, bond in enumerate(bonds):
        dec_res = price_from_ytm(bond, val_date, ytms[i], calendar=INDIA_BOND_CALENDAR)
        max_price_err = max(max_price_err, abs(float(dec_res.dirty_price) - float(fast_base["dirty_price"][i])))
        max_moddur_err = max(max_moddur_err, abs(float(dec_res.modified_duration) - float(fast_base["modified_duration"][i])))

    max_ytm_rt_err = float(np.max(np.abs(solved_y - ytm_vec)))

    # 6. Bit-determinism verification across back-to-back parallel runs
    out_repeat = price_batch_ytm(big_port, ytm_vec)
    is_bit_identical = bool(np.array_equal(out["dirty_price"], out_repeat["dirty_price"]))

    p50_price = float(np.percentile(ytm_lat_ms, 50))
    p95_price = float(np.percentile(ytm_lat_ms, 95))
    p99_price = float(np.percentile(ytm_lat_ms, 99))
    tput_price = n_bonds / (p50_price / 1000.0)

    p50_solve = float(np.percentile(solve_lat_ms, 50))
    p99_solve = float(np.percentile(solve_lat_ms, 99))
    tput_solve = n_bonds / (p50_solve / 1000.0)

    p50_curve = float(np.percentile(curve_lat_ms, 50))
    tput_curve = n_bonds / (p50_curve / 1000.0)

    speedup = tput_price / dec_throughput

    print("=" * 84)
    print("BENCHMARK REPORT — YUBI HIGH-PRECISION BOND PRICING ENGINE")
    print("=" * 84)
    print(f"Environment   : Python {platform.python_version()} | NumPy {np.__version__} | Numba {numba.__version__}")
    print(f"Hardware      : {platform.processor() or platform.machine()} | Logical CPUs={os.cpu_count()} | Numba Threads={numba.get_num_threads()}")
    print(f"Workload      : {n_bonds:,} bonds ({big_port.total_cashflows:,} cash flows, avg {big_port.total_cashflows/n_bonds:.1f} CFs/bond) | {n_runs} runs")
    print(f"JIT Warmup    : {jit_warmup_ms:.1f} ms (one-time compile/cache load)")
    print("-" * 84)
    print(f"Decimal Oracle Baseline  : {dec_throughput:>12,.0f} bonds/sec  (28-digit ROUND_HALF_EVEN)")
    print(f"Numba YTM+Greeks Batch   : {tput_price:>12,.0f} bonds/sec  | p50={p50_price:6.2f}ms  p95={p95_price:6.2f}ms  p99={p99_price:6.2f}ms  ({speedup:,.1f}x speedup)")
    print(f"Numba YTM Solver Batch   : {tput_solve:>12,.0f} bonds/sec  | p50={p50_solve:6.2f}ms  p99={p99_solve:6.2f}ms")
    print(f"Numba Curve+Z-Spread     : {tput_curve:>12,.0f} bonds/sec  | p50={p50_curve:6.2f}ms")
    print("-" * 84)
    print(f"Max |Decimal - Numba| Dirty Price Error : {max_price_err:.3e}")
    print(f"Max |Decimal - Numba| ModDuration Error : {max_moddur_err:.3e}")
    print(f"Max Batch YTM Round-Trip Error          : {max_ytm_rt_err:.3e}")
    print(f"Bit-Identical Across Parallel Runs      : {is_bit_identical}")
    print("=" * 84)

    return {
        "decimal_throughput": dec_throughput,
        "numba_price_throughput": tput_price,
        "numba_solve_throughput": tput_solve,
        "numba_curve_throughput": tput_curve,
        "speedup": speedup,
        "p50_price_ms": p50_price,
        "p95_price_ms": p95_price,
        "p99_price_ms": p99_price,
        "p50_solve_ms": p50_solve,
        "p99_solve_ms": p99_solve,
        "max_price_err": max_price_err,
        "max_ytm_rt_err": max_ytm_rt_err,
        "bit_identical": float(is_bit_identical),
    }


if __name__ == "__main__":
    run_benchmarks()