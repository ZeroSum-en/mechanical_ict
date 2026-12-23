# ZeroSum Episode 05 — Operation Save ICT (Pre-Registered Empirical Ablation Study)

> **عملیات نجات ICT — مخزن کامل، کدهای پایتون، نتایج ۸۰ آزمون، هش‌های `SHA-256` و گزارش شفاف ممیزی**

This repository contains the complete pre-registered specification, locked configuration, reproducible Python backtest & diagnostic engines, all output CSVs, cryptographic `SHA-256` locks, and transparent deviation/audit logs for **ZeroSum Episode 05**.

---

## Executive Summary of Findings

- **Data Scope:** `11.5 years` (`2015-01-01` to `2026-06-30`, `138` complete calendar months), **20.4M+ M1 OHLC bars** across 5 liquid markets: `EURUSD`, `GBPUSD`, `USDJPY`, `XAUUSD`, `NAS100`.
- **Total Hypotheses Tested:** **80 tests** (`35` Primary Holm-Bonferroni family `T0..T6`, `10` Placebo Time shifts `+1h/+2h`, `35` Exploratory tests including `H4→M15→M5`, Order Blocks, IPDA 40/60D, SD `-2.5x`, Macro-only).
- **Primary Result (`D1 → H1 → M15`, `T0..T6`):** **`0 / 35 PASS`** (`22 FAIL`, `13 UNDERPOWERED`; `0 / 35` passed Period 1 & Period 2 stability; `0 / 35` passed 95% Monthly Block Bootstrap CI > 0 — even if Holm-Bonferroni correction is removed completely).
- **Placebo Time Test (`T4` Killzones vs `+1h` / `+2h` shifted local windows):** **`0 / 10`** statistically significant differences (all 10 paired 95% Monthly Block Bootstrap CIs cross `0.0R`).
- **Exploratory Suite:** **`0 / 35 PASS`** (`H4→M15→M5 T1`: `3,372` trades, all 5 markets negative; `Order Block`: `818` trades, all 5 markets negative).
- **Post-Hoc Cost Sensitivity (`0%` Spread & `0%` Swap):** Mean expectancy across 35 primary tests remains negative (`-0.084R`) and **`0 / 35`** have 95% CI > 0.
- **Post-Hoc Calibrated Positive Control (Metal Detector Check):** Engine cleanly detects planted synthetic edges of **`+0.17R` to `+0.40R`** on `XAUUSD` and `EURUSD` (`4/4` gates green, `p_holm <= 0.028`). Edges smaller than `~0.15–0.20R` per trade cannot be ruled out due to sample-size MDE.
- **Post-Hoc Limit-Selection Control:** The `Unfilled − Filled` gap observed in `T0` (`+0.57R` to `+0.86R`) reproduces identically on **purely random Limit orders** (`+0.58R` to `+0.84R`), confirming it is a mechanical Limit-order selection effect rather than an FVG-specific phenomenon.

> **Important Scientific Scope:** This study does **not** claim that discretionary ICT trading is "permanently disproven." It demonstrates that under this specific pre-registered mechanical operationalization (`SPEC_V3_1.md`), across 80 tests and 11.5 years of M1 data (including at 0% transaction cost), **no evidence of a sustainable statistical edge was found**.

---

## Cryptographic Verification (`SHA-256`)

Pre-registration was locked **prior to backtest execution** (`2026-12-21T12:35:27Z`):

| File | SHA-256 Hash |
| :--- | :--- |
| `pre_registration/SPEC_V3_1.md` | `c5167776d2317ca58d9c7ef984ab97198cac942e09039582c9db6ffaca29378f` |
| `pre_registration/config.yaml` | `f7eedca7b47e48732b78d85b95f207f5873f0db2e707d68abd21ae0b563c2784` |
| `code/zerosum_ep05_ict_ablation.py` | `52d57e6be11580695e885bd99981fd8156db66d148809bff871fd12dc3ef89cc` |
| `results/ep05_primary_35_results.csv` | `5c6a25c9fb8f66ad733dc86788d318d06b4873e42153ab33cbdc88340ba78d74` |

Verify locally on Windows PowerShell:
```powershell
Get-FileHash -Algorithm SHA256 pre_registration/SPEC_V3_1.md, pre_registration/config.yaml, code/zerosum_ep05_ict_ablation.py
```
Or on Linux / macOS:
```bash
sha256sum pre_registration/SPEC_V3_1.md pre_registration/config.yaml code/zerosum_ep05_ict_ablation.py
```

---

## Repository Structure

```text
├── pre_registration/
│   ├── SPEC_V3_1.md                          # Locked pre-registered study specification
│   ├── config.yaml                           # Locked parameters, Killzones & cost model
│   ├── PRE_REGISTRATION_HASH.txt             # Pre-execution SHA-256 lock
│   └── V3_1_EXECUTION_HASH.txt               # Code & primary output SHA-256 lock
├── code/
│   ├── zerosum_ep05_ict_ablation.py          # Main 80-test M1 ablation & 10,000-path MC engine
│   ├── zerosum_ep05_posthoc_diagnostics.py   # 0%/50%/100% cost sensitivity & initial diagnostics
│   ├── ep05_calibrated_positive_control.py   # Calibrated MDE positive control (XAUUSD & EURUSD)
│   ├── zerosum_ep05_ep4_bridge_and_random_limit.py  # Ep4->Ep5 step ablation & Random Limit test
│   ├── zerosum_ep05_bridge_bootstrap.py      # Monthly block bootstrap CIs for Ep4->Ep5 bridge
│   └── audit_lookahead_bias.py               # Automated lookahead & data-leakage audit
├── results/
│   ├── ep05_primary_35_results.csv           # All 35 primary hypotheses (T0..T6 x 5 markets)
│   ├── ep05_placebo_diagnostic.csv           # 10 Placebo Time (+1h/+2h) paired bootstrap results
│   ├── ep05_exploratory_results.csv          # All 35 exploratory tests
│   ├── ep05_t5_attrition.csv                 # T5 sample attrition vs T1
│   ├── ep05_summary.json                     # Machine-readable summary
│   ├── ep05_documentary_report.txt           # Full primary execution report
│   ├── ep05_posthoc_*.csv                    # Cost sensitivity, positive control, bridge & random limit CSVs
│   └── ep05_posthoc_report.txt               # Post-hoc diagnostics summary
└── audit/
    ├── DEVIATIONS_AND_POSTHOC_LOG.md         # Transparent disclosure of all spec deviations & post-hoc tests
    └── AUDIT_REPORT.md                       # Independent code & lookahead verification report
```

---

## How to Reproduce

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place your M1 OHLC `.parquet` files (`EURUSD`, `GBPUSD`, `USDJPY`, `XAUUSD`, `NAS100`) in the path configured in `pre_registration/config.yaml` (raw tick/M1 broker parquet files are excluded from Git due to file size).
3. Run the main pre-registered engine:
   ```bash
   python code/zerosum_ep05_ict_ablation.py
   ```

---

## Open Community Challenge (چالش باز ZeroSum)

If you have a **strictly mechanical, rule-based** trading strategy (whether another ICT model such as Caleb/Charter models or any other framework), submit the exact entry, stop-loss, take-profit, and filter rules in the YouTube comments. We will pre-register it with `SHA-256` and publish the full code & results transparently.
