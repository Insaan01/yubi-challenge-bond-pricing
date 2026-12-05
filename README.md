# Yubi High-Precision Bond Pricing Engine

Deterministic, dual-engine fixed-income valuation, risk analytics, and price elasticity of demand system engineered for Problem Statement 1 of the Yubi Engineering Campus Challenge.

## Architectural Execution Flow

```mermaid
flowchart LR
    A[Market JSON & Term Sheets] --> B[Schedule & Holiday Engine]
    B --> C[6 Institutional Day-Count Conventions]
    C --> D[28-Digit Decimal Settlement Oracle]
    C --> E[CSR float64 Portfolio Compiler]
    D --> F[Exact Valuation, YTM/Z-Spread & Greeks]
    D --> G[RFQ Orderbook & Auction Elasticity Engine]
    E --> H[Numba Parallel LLVM Batch Kernels]
    F -. Parity Check < 1e-13 .-> H
```

### Core Capabilities
- **6 Institutional Day-Count Conventions:** `ACT/ACT_ICMA` (ICMA Rule 251 incl. short/long front & back stubs), `ACT/ACT_ISDA`, `ACT/365F`, `ACT/360`, `30/360_US` (EOM), and `30E/360`.
- **Complex Cash-Flow Schedules:** Zero-coupon, annual, semi-annual, quarterly, monthly; front/back short & long stubs; EOM rolls; Indian RBI/FIMMDA holiday calendar (`UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`); ex-dividend windows; step-up coupons; partial principal amortization.
- **Yield Curve Engine:** Log-linear discount-factor interpolation (piecewise-constant forward rates) and deterministic par-yield curve bootstrapping.
- **Dual-Engine Valuation:**
  - **Settlement Oracle (`src/pricer_decimal.py`):** 28-digit `Decimal` (`ROUND_HALF_EVEN`) for zero IEEE-754 drift, exact YTM & continuous Z-spread root-finding, and analytical Duration, Convexity, and DV01.
  - **High-Throughput Batch Engine (`src/pricer_fast.py`):** Compiles heterogeneous schedules into cache-aligned CSR arrays and runs parallel `@njit(parallel=True, fastmath=False)` LLVM kernels at **5.26M+ bonds/sec** with bit-identical determinism and `< 1e-13` parity against the Decimal oracle.
- **Price Elasticity of Demand (`src/elasticity.py`):** Models discrete institutional RFQ/CLOB block execution (clearing price, VWAP, bps impact, arc/point price elasticity, yield elasticity) and primary issuance auctions (Uniform vs. Multiple-Price clearing).

## One-Command Execution (Docker)

Runs 100% offline on bundled sample data (`data/sample_market.json`) in ~8 seconds (well within the 3-minute SLA):

```bash
make run
```

Equivalent direct Docker command (supports `--market <path>` for out-of-sample snapshots):

```bash
docker build -t yubi-bond-engine:latest . && docker run --rm yubi-bond-engine:latest
```

## Testing & Benchmarks

```bash
make test
make bench
```

### Local Python 3.12 Execution

```bash
pip install -r requirements.txt
python -m src.cli
pytest -v
```

## Repository Layout

- `src/models.py` — Immutable validated domain models
- `src/daycount.py` — 28-digit `Decimal` day-count conventions
- `src/schedule.py` — Cash-flow schedule generator & holiday calendar
- `src/curve.py` — Log-linear zero curve & par-yield bootstrapper
- `src/pricer_decimal.py` — Exact `Decimal` pricer, YTM/Z-spread solvers, Greeks
- `src/pricer_fast.py` — CSR compiler & parallel Numba LLVM batch kernels
- `src/elasticity.py` — RFQ orderbook & primary auction price elasticity engine
- `src/benchmark.py` — Reproducible latency, throughput, parity & bit-determinism benchmarks
- `src/cli.py` — Single-command offline end-to-end runner (`--market`, `--n-bonds`)
- `tests/` — 37 automated unit, edge-case, adversarial & Hypothesis invariant tests