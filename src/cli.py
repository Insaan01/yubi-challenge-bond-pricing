from __future__ import annotations

import argparse
import time
from decimal import Decimal
from pathlib import Path

import numpy as np

from src.benchmark import load_sample_market, run_benchmarks
from src.elasticity import analyze_isoelastic_issuance, analyze_orderbook_elasticity
from src.models import OrderLevel
from src.pricer_decimal import price_from_curve, price_from_ytm, solve_ytm, solve_z_spread
from src.pricer_fast import compile_portfolio, price_batch_ytm
from src.schedule import INDIA_BOND_CALENDAR, generate_schedule


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Yubi High-Precision Bond Pricing Engine")
    parser.add_argument("--market", type=Path, default=None, help="Path to custom market JSON snapshot")
    parser.add_argument("--n-bonds", type=int, default=100_000, help="Batch benchmark bond count")
    parser.add_argument("--skip-bench", action="store_true", help="Skip batch throughput benchmark")
    args = parser.parse_args(argv)

    t_total_start = time.perf_counter()
    val_date, curve, bonds, ytms, z_spreads, raw = load_sample_market(args.market)
    bond_by_isin = {b.isin: b for b in bonds}

    print("=" * 96)
    print(f"YUBI HIGH-PRECISION BOND PRICING ENGINE  |  Valuation Date: {val_date.isoformat()}")
    print("=" * 96)

    # 1. Exact Decimal Oracle Valuation + Curve Z-Spread + Numba Parity
    port = compile_portfolio(bonds, val_date, calendar=INDIA_BOND_CALENDAR)
    fast_res = price_batch_ytm(port, np.array([float(y) for y in ytms], dtype=np.float64))

    header = (
        f"{'ISIN':<14} {'DayCount':<13} {'Clean':>9} {'Accrued':>8} {'Dirty':>9} "
        f"{'YTM%':>7} {'ModDur':>7} {'Convx':>7} {'DV01':>8} {'Z-Sprd(bp)':>10} {'|Dec-Fast|':>11}"
    )
    print("\n[1] MULTI-CONVENTION PORTFOLIO VALUATION (28-DIGIT DECIMAL ORACLE VS NUMBA LLVM)")
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for idx, bond in enumerate(bonds):
        sched = generate_schedule(bond, INDIA_BOND_CALENDAR)
        dec_res = price_from_ytm(bond, val_date, ytms[idx], schedule=sched, calendar=INDIA_BOND_CALENDAR)
        z_bps = solve_z_spread(bond, val_date, curve, dec_res.dirty_price, schedule=sched, calendar=INDIA_BOND_CALENDAR) * Decimal("10000")
        ytm_rt = solve_ytm(bond, val_date, dec_res.dirty_price, schedule=sched, calendar=INDIA_BOND_CALENDAR)
        assert abs(ytm_rt - ytms[idx]) < Decimal("1e-10"), f"YTM round-trip invariant failed for {bond.isin}"

        c_res = price_from_curve(bond, val_date, curve, z_spread=z_bps / Decimal("10000"), schedule=sched, calendar=INDIA_BOND_CALENDAR)
        assert abs(c_res.dirty_price - dec_res.dirty_price) < Decimal("1e-9"), f"Z-spread parity failed for {bond.isin}"

        parity_err = abs(float(dec_res.dirty_price) - float(fast_res["dirty_price"][idx]))
        print(
            f"{bond.isin:<14} {bond.day_count.value:<13} "
            f"{dec_res.clean_price:>9.4f} {dec_res.accrued_interest:>8.4f} {dec_res.dirty_price:>9.4f} "
            f"{dec_res.ytm * 100:>7.3f} {dec_res.modified_duration:>7.3f} {dec_res.convexity:>7.2f} "
            f"{dec_res.dv01:>8.5f} {z_bps:>10.2f} {parity_err:>11.2e}"
        )

    # 2. Price Elasticity of Demand — Discrete Institutional RFQ Book
    if "rfq_elasticity_case" in raw:
        rfq = raw["rfq_elasticity_case"]
        rfq_bond = bond_by_isin[rfq["isin"]]
        bid_levels = tuple(OrderLevel(Decimal(lv["price"]), Decimal(lv["quantity"])) for lv in rfq["bid_levels"])
        el_book = analyze_orderbook_elasticity(
            rfq_bond,
            val_date,
            bid_levels,
            Decimal(rfq["trade_notional"]),
            side=rfq["side"],
            calendar=INDIA_BOND_CALENDAR,
        )
        print("\n[2] PRICE ELASTICITY OF DEMAND — INSTITUTIONAL RFQ BLOCK EXECUTION")
        print("-" * 96)
        print(
            f"ISIN={rfq_bond.isin} | Side={rfq['side']} | Block Notional={Decimal(rfq['trade_notional']):,.0f}\n"
            f"  Top-of-Book Clean : {el_book.mid_price:.4f} -> Clearing Clean : {el_book.clearing_price:.4f} "
            f"(VWAP: {el_book.vwap_execution_price:.4f})\n"
            f"  Market Impact     : {el_book.price_impact_bps:.2f} bps price | {el_book.yield_impact_bps:.2f} bps YTM | Unfilled: {el_book.unfilled_notional:,.0f}\n"
            f"  Demand Elasticity : Arc Price Elasticity={el_book.arc_price_elasticity:.2f} | "
            f"Local Point Elasticity={el_book.point_price_elasticity:.2f} | Yield Elasticity={el_book.yield_elasticity:.2f}"
        )

    # 3. Price Elasticity of Demand — Primary Bond Issuance Auction
    if "primary_auction_case" in raw:
        auc = raw["primary_auction_case"]
        auc_bond = bond_by_isin[auc["isin"]]
        el_uniform = analyze_isoelastic_issuance(
            auc_bond,
            val_date,
            Decimal(auc["reference_clean_price"]),
            Decimal(auc["reference_notional"]),
            Decimal(auc["target_notional"]),
            Decimal(auc["price_elasticity"]),
            auction_type="UNIFORM",
            calendar=INDIA_BOND_CALENDAR,
        )
        el_multi = analyze_isoelastic_issuance(
            auc_bond,
            val_date,
            Decimal(auc["reference_clean_price"]),
            Decimal(auc["reference_notional"]),
            Decimal(auc["target_notional"]),
            Decimal(auc["price_elasticity"]),
            auction_type="MULTIPLE_PRICE",
            calendar=INDIA_BOND_CALENDAR,
        )
        print("\n[3] PRIMARY ISSUANCE DEMAND ELASTICITY — AUCTION CLEARING (UNIFORM VS MULTIPLE-PRICE)")
        print("-" * 96)
        print(
            f"ISIN={auc_bond.isin} | Upsized Issuance: {Decimal(auc['reference_notional']):,.0f} -> {Decimal(auc['target_notional']):,.0f} "
            f"(Constant Elasticity eps={auc['price_elasticity']})\n"
            f"  Uniform Auction        : Clearing={el_uniform.clearing_price:.4f} | VWAP={el_uniform.vwap_execution_price:.4f} "
            f"| Impact={el_uniform.price_impact_bps:.2f} bps ({el_uniform.yield_impact_bps:.2f} bp YTM)\n"
            f"  Multiple-Price Auction : Clearing={el_multi.clearing_price:.4f} | VWAP={el_multi.vwap_execution_price:.4f} "
            f"| Issuer Revenue Pickup={(el_multi.vwap_execution_price - el_uniform.vwap_execution_price) * Decimal(auc['target_notional']) / Decimal('100'):,.2f}"
        )

    # 4. High-Throughput Batch Benchmark
    if not args.skip_bench:
        print()
        run_benchmarks(n_bonds=args.n_bonds, n_runs=15)

    elapsed = time.perf_counter() - t_total_start
    print(f"\nEnd-to-End Execution Complete in {elapsed:.2f}s (Target SLA: < 180.0s)")


if __name__ == "__main__":
    main()