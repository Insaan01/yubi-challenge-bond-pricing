- **Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
- **Candidate Name:** Saksham Agarwal
- **Institution & Roll Identifier:** VIT Bhopal University | 23BAI11244
- **GitHub Repository Link:** https://github.com/Insaan01/yubi-challenge-bond-pricing

---

## 1. Problem Definition
Institutional fixed-income valuation requires two competing guarantees: audit-grade arithmetic exactness across heterogeneous term-sheet conventions, and sub-millisecond portfolio revaluation on live ticks. Standard floating-point pricers accumulate IEEE-754 drift across accrual periods and fail on irregular stubs, ex-dividend windows, or illiquid block-trade pricing. This system delivers a deterministic bond pricing, curve-bootstrapping, and demand-elasticity engine unifying 28-digit exact settlement math with high-throughput batch computation.

## 2. Solution Approach with Usecase
Execution flows in four stages from a trading desk perspective:
1. **Ingest Market Data:** Load sovereign zero curves (or bootstrap from par yields), term sheets (G-Secs, T-Bills, step-up amortizing NCDs, Eurobonds), and RFQ bid books.
2. **Generate Schedules:** Resolve holiday calendars, stubs, coupon step-ups, and principal amortization using exact day-count conventions.
3. **Price & Risk:** Compute clean/dirty prices, accrued interest, YTM, Z-spread, Macaulay/Modified Duration, Convexity, and DV01 via the Decimal oracle or parallel LLVM engine.
4. **Elasticity & Clearing:** Quantify block-trade VWAP, clearing price, bps yield impact, and arc/point elasticity across RFQ books or primary issuance auctions.

**Trade-Off:** Decoupling date/convention compilation from hot-path discounting avoids repeated calendar traversal per tick while preserving convention parity.

## 3. User Interface Design
A deterministic offline CLI (`python -m src.cli`, accepting `--market` for out-of-sample snapshots) prints multi-convention valuation tables with oracle-vs-batch parity diagnostics, RFQ block-impact analytics, primary auction comparisons (Uniform vs. Multiple-Price), and 100,000-bond telemetry.

## 4. System Architecture & Technical Approach
**Formulation:** Dirty price follows $P(y)=\sum_i CF_i(1+y/m)^{-m\tau_i}$ with exact analytical derivatives $\partial P/\partial y$ and $\partial^2 P/\partial y^2$ yielding Duration, Convexity, and DV01 without finite-difference error. Curve discounting uses log-linear discount-factor interpolation $DF(\tau)=\exp(-r(\tau)\tau)$ (piecewise-constant forwards), avoiding spline overshoot. Primary issuance elasticity models $Q(P)=Q_0(P/P_0)^{\varepsilon}$ ($\varepsilon<0$), integrating marginal demand analytically for multiple-price auctions.

**Data Structures & Runtime:** A dual-engine design pairs a 28-digit `Decimal` (`ROUND_HALF_EVEN`) oracle with a Compressed Sparse Row (CSR) Structure-of-Arrays compiler feeding `@njit(parallel=True, fastmath=False)` Numba LLVM kernels. Safeguarded hybrid Newton-Raphson + Bisection guarantees global YTM/Z-spread convergence across negative and distressed yields.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed Invariants:**
- Principal conservation ($\sum \text{Principal}_i=\text{Face}$).
- Accounting identity ($\text{Dirty}=\text{Clean}+\text{Accrued}$), including negative ex-dividend accrual.
- Par-bond identity ($P=\text{Face}$ when $y=c$ on coupon dates) and exact par-curve repricing.
- Strict inverse price-yield monotonicity and convexity (Jensen's inequality).
- YTM/Z-spread bijection ($<10^{-10}$) and Decimal-vs-Numba parity ($<10^{-12}$).
- Lock-free bit-determinism: threads write to disjoint index `i` with `fastmath=False`.

**Edge Cases:** Leap-year ISDA splits, short/long front/back ICMA stubs, EOM rolls, negative/distressed yields (`-1.5%` to `+45%`), ex-dividend strips, book exhaustion, unit-elastic auctions (`eps=-1`), and malformed specs via 37 pytest + Hypothesis property tests.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Python 3.12.10, NumPy 2.5.5, Numba 0.68.1, Intel x64 (4 logical CPUs / 4 Numba threads). **Workload:** 100,000 bonds (1,333,318 CFs, avg 13.3/bond), 15 runs post-JIT warmup (2,960 ms).

- **Decimal Oracle Baseline:** 776 bonds/sec
- **Numba YTM + Greeks:** 5,262,992 bonds/sec | p50: 19.00 ms, p95: 21.45 ms, p99: 24.71 ms (**6,782.4x speedup**)
- **Numba YTM Solver:** 995,421 bonds/sec | p50: 100.46 ms, p99: 169.07 ms
- **Numba Curve + Z-Spread:** 7,924,621 bonds/sec | p50: 12.62 ms
- **Accuracy & Determinism:** Max `|Decimal - Numba|` error `9.95e-14`; max YTM round-trip error `8.05e-16`; bit-identical parallel runs: `True`. End-to-end runtime: 8.06s.

## 7. Trade-Off Analysis & Scalability Limits
**Trade-Offs:** Pre-compiling CSR buffers incurs ~2.9s one-time JIT warmup and ~21 MB RAM (1.33M CFs) for >5M bonds/sec revaluation. Enforcing `fastmath=False` trades ~10–15% SIMD speed for IEEE-754 determinism.

**10x Bottleneck (1M bonds, 13.3M CFs):** Single-node memory bandwidth (~215 MB/sweep) and Python schedule compilation dominate. **Remediation:** Shard books by ISIN hash across stateless pods, persist memory-mapped Apache Arrow CSR snapshots at start-of-day, and port VaR scenario grids to AVX-512 Rust/C++ or GPU kernels.

## 8. AI Assistance Audit Log (Mandatory)
**Tools Used:** Gemini (architecture design, kernel scaffolding, test generation).

**Diagnosed Defect & Fix:** Initial AI-generated valuation logic passed raw `year_fraction(settlement, accrual_end)` directly as discounting time $\tau$. Under `30E/360` and `30/360_US`, settling on the 30th before a 31st-of-month maturity clamped `d2=31->30`, collapsing $\tau=0$, zeroing $\partial P/\partial y$, and breaking YTM invertibility. **Fix:** Added a guard in `extract_valuation_flows()` falling back to $\Delta\text{days}/360$ whenever $\tau=0$ with `settlement < accrual_end`, verified via regression tests.