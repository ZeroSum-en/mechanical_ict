"""
ZeroSum Episode 05 — POST-HOC DIAGNOSTICS & POSITIVE CONTROL
=============================================================
EXPLICITLY LABELED POST-HOC (Run after viewing v3.1 results; does NOT modify v3.1 outputs).

Tests 3 critical scientific checks:
  1. Cost Sensitivity (0% cost & 50% cost vs 100% cost) on exact v3.1 T0..T6 signals
  2. Direct Adverse Selection Test on T0:
       (2A) T0 Market-Close Entry vs T0 Limit-FVG Entry (same M1 engine, SL, costs)
       (2B) Filled vs Unfilled Limit Orders (counterfactual market entry at activation)
  3. Positive Control (Synthetic Edge Injection):
       Plants a known synthetic edge into the exact same M1 Limit-Order execution engine +
       Monthly Block Bootstrap + Monte Carlo benchmark to verify detector sensitivity.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import zerosum_ep05_ict_ablation as ep5

BASE_DIR = Path(__file__).resolve().parent


def simulate_market_entry(
    direction: int,
    fill_m: int,
    entry_price: float,
    sl_price: float,
    tp_price: float,
    sl_dist: float,
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    m1_close: np.ndarray,
    m1_spread: np.ndarray,
    m1_td_id: np.ndarray,
    m1_td_is_wed: np.ndarray,
    swap_r_day: float,
    wed_triple: bool,
    max_hold_m1: int = 20 * 1440,
) -> tuple[int, float]:
    n = len(m1_high)
    spread_r = m1_spread[fill_m] / sl_dist
    rr_target = abs(tp_price - entry_price) / sl_dist

    if (direction == 1 and m1_low[fill_m] <= sl_price) or (direction == -1 and m1_high[fill_m] >= sl_price):
        return fill_m, -1.0 - spread_r

    swap_r = 0.0
    prev_td = m1_td_id[fill_m]
    end_m = min(fill_m + max_hold_m1, n - 1)

    if direction == 1:
        for m in range(fill_m + 1, end_m + 1):
            ctd = m1_td_id[m]
            if ctd != prev_td:
                swap_r += swap_r_day * (3.0 if (wed_triple and m1_td_is_wed[m]) else 1.0)
                prev_td = ctd
            if m1_low[m] <= sl_price:
                return m, -1.0 - spread_r - swap_r
            if m1_high[m] >= tp_price:
                return m, rr_target - spread_r - swap_r
        return end_m, (m1_close[end_m] - entry_price) / sl_dist - spread_r - swap_r
    else:
        for m in range(fill_m + 1, end_m + 1):
            ctd = m1_td_id[m]
            if ctd != prev_td:
                swap_r += swap_r_day * (3.0 if (wed_triple and m1_td_is_wed[m]) else 1.0)
                prev_td = ctd
            if m1_high[m] >= sl_price:
                return m, -1.0 - spread_r - swap_r
            if m1_low[m] <= tp_price:
                return m, rr_target - spread_r - swap_r
        return end_m, (entry_price - m1_close[end_m]) / sl_dist - spread_r - swap_r


def run_positive_control(
    sym: str,
    bars_m15: pd.DataFrame,
    m1_open: np.ndarray,
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    m1_close: np.ndarray,
    m1_spread: np.ndarray,
    m1_td_id: np.ndarray,
    m1_td_is_wed: np.ndarray,
    m1_month_idx: np.ndarray,
    m1_period: np.ndarray,
    m1_hour_ny: np.ndarray,
    swap_r_day: float,
    wed_triple: bool,
    boot_indices: np.ndarray,
    rng: np.random.Generator,
) -> Dict[str, object]:
    """
    Plant a known synthetic edge (65% oracle-aligned direction on ~260 non-overlapping M15
    limit pullback setups) into the EXACT same M1 limit-order execution engine + 100% costs +
    Monthly Block Bootstrap + Monte Carlo benchmark.
    """
    hi = bars_m15["high"].to_numpy(dtype=np.float64)
    lo = bars_m15["low"].to_numpy(dtype=np.float64)
    cl = bars_m15["close"].to_numpy(dtype=np.float64)
    first_m1 = bars_m15["first_m1"].to_numpy(dtype=np.int64)
    last_m1 = bars_m15["last_m1"].to_numpy(dtype=np.int64)
    atr = ep5.compute_atr_shift1(hi, lo, cl, ep5.ATR_PERIOD)

    # Sample ~450 evenly spaced M15 bars across the 11.5 years (~3/month)
    valid = np.where(~np.isnan(atr) & (atr > 0.0))[0]
    valid = valid[(valid >= 50) & (valid < len(cl) - 100)]
    step = max(1, len(valid) // 450)
    cand_bars = valid[::step]

    trades: List[ep5.TradeResult] = []
    next_free_m1 = 0

    for b in cand_bars:
        sig_m1 = int(last_m1[b])
        if sig_m1 < next_free_m1 or b + 12 >= len(cl):
            continue
        # Oracle forward 48-bar (12h) price direction with 68% accuracy (known synthetic edge)
        fwd_dir = 1 if cl[b + 48] > cl[b] else -1
        direction = fwd_dir if rng.random() < 0.68 else -fwd_dir

        atr_b = float(atr[b])
        # Limit pullback 0.15 * ATR inside close
        entry_px = cl[b] - 0.15 * atr_b if direction == 1 else cl[b] + 0.15 * atr_b
        sl_dist = 1.5 * atr_b
        sp_ref = float(m1_spread[sig_m1])
        if sl_dist < max(ep5.SL_MIN_SPREAD_MULT * sp_ref, ep5.SL_MIN_ATR_MULT * atr_b):
            continue
        sl_px = entry_px - sl_dist if direction == 1 else entry_px + sl_dist
        tp_px = entry_px + 2.0 * sl_dist if direction == 1 else entry_px - 2.0 * sl_dist

        res = ep5.simulate_single_limit_order(
            direction=direction,
            active_from_m1=int(first_m1[b + 1]),
            expiry_m1=int(last_m1[min(b + ep5.ORDER_EXPIRY_BARS, len(cl) - 1)]),
            entry_price=float(entry_px),
            sl_price=float(sl_px),
            tp_price=float(tp_px),
            sl_dist=float(sl_dist),
            m1_high=m1_high,
            m1_low=m1_low,
            m1_close=m1_close,
            m1_spread=m1_spread,
            m1_td_id=m1_td_id,
            m1_td_is_wed=m1_td_is_wed,
            swap_r_day=swap_r_day,
            wed_triple=wed_triple,
            min_fill_m1=next_free_m1,
        )
        if res is not None:
            fill_m, exit_m, net_r = res
            next_free_m1 = exit_m + 1
            trades.append(
                ep5.TradeResult(
                    direction=direction,
                    signal_m1=sig_m1,
                    fill_m1=fill_m,
                    exit_m1=exit_m,
                    month_idx=int(m1_month_idx[fill_m]),
                    period=int(m1_period[fill_m]),
                    hour_ny=int(m1_hour_ny[sig_m1]),
                    sl_atr_ratio=1.5,
                    rr_target=2.0,
                    net_r=float(net_r),
                    win=1 if net_r > 0.0 else 0,
                )
            )

    pool = ep5.build_random_entry_pool(
        bars_m15, m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
        m1_hour_ny, swap_r_day, wed_triple, 1.5, 2.0, rng, max_pool_size=6000
    )
    st = ep5.summarize_trades(trades, 138, boot_indices, pool, rng)
    p_holm_worst = min(1.0, 35.0 * float(st["p_mc_raw"]))
    passed = bool(st["gate1_sample"] and st["gate2_stability"] and st["gate3_bootstrap"] and (p_holm_worst < 0.05))
    return {
        "symbol": sym,
        "n_total": st["n_total"],
        "n_p1": st["n_p1"],
        "n_p2": st["n_p2"],
        "win_rate": st["win_rate"],
        "exp_all": st["exp_all"],
        "exp_p1": st["exp_p1"],
        "exp_p2": st["exp_p2"],
        "ci_lo": st["ci_lo"],
        "ci_hi": st["ci_hi"],
        "rand_exp": st["rand_exp"],
        "p_mc_raw": st["p_mc_raw"],
        "p_holm_worst_35": p_holm_worst,
        "PASS_ALL_4_GATES": passed,
    }


def main() -> None:
    t0_wall = time.time()
    rng = np.random.default_rng(ep5.RANDOM_SEED + 999)
    n_months = 138
    boot_indices = rng.integers(0, n_months, size=(ep5.N_BOOTSTRAP, n_months))

    cost_rows: List[Dict[str, object]] = []
    adv_rows: List[Dict[str, object]] = []
    ctrl_rows: List[Dict[str, object]] = []

    for sym in ep5.SYMBOLS:
        ts_s = time.time()
        print(f"\n[{sym}] Loading M1 data for Post-Hoc Diagnostics...")
        df_m1 = ep5.load_m1_data(sym)
        ts_utc = df_m1.index
        ts_ny = ts_utc.tz_convert("America/New_York")
        ts_ny_shifted = (ts_ny + pd.Timedelta(hours=7)).tz_localize(None)

        m1_open = df_m1["open"].to_numpy(dtype=np.float64)
        m1_high = df_m1["high"].to_numpy(dtype=np.float64)
        m1_low = df_m1["low"].to_numpy(dtype=np.float64)
        m1_close = df_m1["close"].to_numpy(dtype=np.float64)

        utc_hr = ts_utc.hour.to_numpy()
        base_sp = ep5.REAL_SPREADS[sym]
        m1_spread = np.where(
            np.isin(utc_hr, list(ep5.ROLLOVER_HOURS_UTC)),
            base_sp * ep5.ROLLOVER_SPREAD_MULT,
            base_sp,
        ).astype(np.float64)

        td_dates = ts_ny_shifted.floor("D")
        m1_td_id = td_dates.asi8
        m1_td_is_wed = (td_dates.day_of_week.to_numpy() == 3)

        ny_yr = ts_ny.year.to_numpy()
        ny_mo = ts_ny.month.to_numpy()
        m1_month_idx = np.clip((ny_yr - 2015) * 12 + (ny_mo - 1), 0, n_months - 1).astype(np.int32)
        m1_period = np.where(ny_yr <= 2020, 1, 2).astype(np.int8)
        m1_hour_ny = ts_ny.hour.to_numpy(dtype=np.int8)

        m1_mo = ep5.compute_midnight_open_per_m1(ts_ny, m1_open)
        m1_kz = ep5.compute_time_window_mask(ts_utc, sym, 0, False)
        m1_kz_p1 = ep5.compute_time_window_mask(ts_utc, sym, 1, False)
        m1_kz_p2 = ep5.compute_time_window_mask(ts_utc, sym, 2, False)
        m1_macro = ep5.compute_time_window_mask(ts_utc, sym, 0, True)

        bars_d1 = ep5.build_resampled_ohlc(df_m1, ts_ny_shifted, "1D")
        bars_h1 = ep5.build_resampled_ohlc(df_m1, ts_ny_shifted, "1h")
        bars_m15 = ep5.build_resampled_ohlc(df_m1, ts_ny_shifted, "15min")

        swap_r_day, wed_triple = ep5.SWAP_TABLE[sym]

        # Exact same v3.1 candidate signals
        sigs_t0 = ep5.generate_t0_signals(bars_h1, m1_spread, m1_hour_ny)
        sigs_t1 = ep5.generate_three_layer_signals(
            bars_d1, bars_h1, bars_m15, bars_d1,
            m1_spread, m1_hour_ny, m1_mo, m1_kz, m1_kz_p1, m1_kz_p2, m1_macro,
            entry_mode="fvg",
        )

        # ------------------------------------------------------------------
        # 1. COST SENSITIVITY (0% cost, 50% cost, 100% cost)
        # ------------------------------------------------------------------
        sig_sets = [
            ("T0", sigs_t0, "fixed_2r"),
            ("T1", sigs_t1, "fixed_2r"),
            ("T2", [s for s in sigs_t1 if s.pass_ipda20], "fixed_2r"),
            ("T3", [s for s in sigs_t1 if s.pass_mo], "fixed_2r"),
            ("T4", [s for s in sigs_t1 if s.pass_kz], "fixed_2r"),
            ("T5", sigs_t1, "sd_2.0"),
            ("T6", [s for s in sigs_t1 if (s.pass_ipda20 and s.pass_mo and s.pass_kz)], "sd_2.0"),
        ]
        for tid, slist, tpmode in sig_sets:
            row = {"symbol": sym, "test_id": tid}
            for cmult, tag in [(0.0, "cost0"), (0.5, "cost50"), (1.0, "cost100")]:
                tr, _, _ = ep5.execute_signal_list(
                    slist, tpmode, m1_high, m1_low, m1_close, m1_spread * cmult,
                    m1_td_id, m1_td_is_wed, m1_month_idx, m1_period,
                    swap_r_day * cmult, wed_triple,
                )
                r_all = [t.net_r for t in tr]
                r_p1 = [t.net_r for t in tr if t.period == 1]
                r_p2 = [t.net_r for t in tr if t.period == 2]
                ci_lo, ci_hi, _ = ep5.monthly_block_bootstrap(tr, n_months, boot_indices)
                row[f"n_{tag}"] = len(tr)
                row[f"exp_{tag}"] = float(np.mean(r_all)) if r_all else np.nan
                row[f"p1_{tag}"] = float(np.mean(r_p1)) if r_p1 else np.nan
                row[f"p2_{tag}"] = float(np.mean(r_p2)) if r_p2 else np.nan
                row[f"cilo_{tag}"] = ci_lo
            cost_rows.append(row)

        # ------------------------------------------------------------------
        # 2. DIRECT ADVERSE SELECTION TEST ON T0
        # ------------------------------------------------------------------
        # 2A: T0 Market Entry at active_from_m1 (same SL behind sweep + 0.2 ATR, 1:2R, 100% cost)
        mkt_r_all = []
        next_free = 0
        for s in sigs_t0:
            if s.signal_m1 < next_free:
                continue
            ent_m = s.active_from_m1
            ent_px = float(m1_open[ent_m])
            sl_dist = (ent_px - s.sl_price) if s.direction == 1 else (s.sl_price - ent_px)
            if sl_dist < max(ep5.SL_MIN_SPREAD_MULT * float(m1_spread[ent_m]), ep5.SL_MIN_ATR_MULT * s.atr_ltf):
                continue
            tp_px = ent_px + 2.0 * sl_dist if s.direction == 1 else ent_px - 2.0 * sl_dist
            ex_m, net_r = simulate_market_entry(
                s.direction, ent_m, ent_px, s.sl_price, tp_px, sl_dist,
                m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
                swap_r_day, wed_triple,
            )
            next_free = ex_m + 1
            mkt_r_all.append(net_r)

        # 2B: Split ALL T0 signals (evaluated independently at activation) into
        #     "Would Limit Fill?" vs "Would Limit Expire Unfilled?" -> compare counterfactual market PnL!
        filled_limit_r = []
        filled_mkt_r = []
        unfilled_mkt_r = []
        for s in sigs_t0:
            tp_lim = s.entry_price + 2.0 * s.sl_dist if s.direction == 1 else s.entry_price - 2.0 * s.sl_dist
            res_lim = ep5.simulate_single_limit_order(
                s.direction, s.active_from_m1, s.expiry_m1, s.entry_price, s.sl_price, tp_lim, s.sl_dist,
                m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed, swap_r_day, wed_triple, 0
            )
            # Counterfactual market entry at active_from_m1
            ent_m = s.active_from_m1
            ent_px = float(m1_open[ent_m])
            sl_d_mkt = (ent_px - s.sl_price) if s.direction == 1 else (s.sl_price - ent_px)
            if sl_d_mkt <= 0:
                continue
            tp_mkt = ent_px + 2.0 * sl_d_mkt if s.direction == 1 else ent_px - 2.0 * sl_d_mkt
            _, net_r_mkt = simulate_market_entry(
                s.direction, ent_m, ent_px, s.sl_price, tp_mkt, sl_d_mkt,
                m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
                swap_r_day, wed_triple,
            )
            if res_lim is not None:
                filled_limit_r.append(res_lim[2])
                filled_mkt_r.append(net_r_mkt)
            else:
                unfilled_mkt_r.append(net_r_mkt)

        adv_rows.append({
            "symbol": sym,
            "t0_signals": len(sigs_t0),
            "t0_mkt_n": len(mkt_r_all),
            "t0_mkt_exp": float(np.mean(mkt_r_all)) if mkt_r_all else np.nan,
            "filled_n": len(filled_limit_r),
            "filled_limit_exp": float(np.mean(filled_limit_r)) if filled_limit_r else np.nan,
            "filled_as_mkt_exp": float(np.mean(filled_mkt_r)) if filled_mkt_r else np.nan,
            "unfilled_n": len(unfilled_mkt_r),
            "unfilled_as_mkt_exp": float(np.mean(unfilled_mkt_r)) if unfilled_mkt_r else np.nan,
            "adverse_gap_unfilled_minus_filled": (
                float(np.mean(unfilled_mkt_r)) - float(np.mean(filled_mkt_r))
                if (unfilled_mkt_r and filled_mkt_r) else np.nan
            ),
        })

        # ------------------------------------------------------------------
        # 3. POSITIVE CONTROL (on EURUSD and XAUUSD)
        # ------------------------------------------------------------------
        if sym in ("EURUSD", "XAUUSD"):
            c_res = run_positive_control(
                sym, bars_m15, m1_open, m1_high, m1_low, m1_close, m1_spread,
                m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, m1_hour_ny,
                swap_r_day, wed_triple, boot_indices, rng
            )
            ctrl_rows.append(c_res)

        print(f"[{sym}] Post-hoc diagnostics done in {time.time() - ts_s:.1f}s")

    df_cost = pd.DataFrame(cost_rows)
    df_adv = pd.DataFrame(adv_rows)
    df_ctrl = pd.DataFrame(ctrl_rows)

    df_cost.to_csv(BASE_DIR / "ep05_posthoc_cost_sensitivity.csv", index=False)
    df_adv.to_csv(BASE_DIR / "ep05_posthoc_adverse_selection.csv", index=False)
    df_ctrl.to_csv(BASE_DIR / "ep05_posthoc_positive_control.csv", index=False)

    lines = []
    lines.append("=" * 95)
    lines.append("ZEROSUM EPISODE 05 — POST-HOC DIAGNOSTICS REPORT (NOT PART OF PRE-REGISTERED v3.1)")
    lines.append("=" * 95)
    lines.append("\n--- 1. COST SENSITIVITY (0% COST vs 50% COST vs 100% COST) ---")
    cols_c = ["symbol", "test_id", "n_cost0", "exp_cost0", "cilo_cost0", "exp_cost50", "exp_cost100", "p1_cost0", "p2_cost0"]
    lines.append(df_cost[cols_c].to_string(index=False))
    n_pos_c0 = int((df_cost["exp_cost0"] > 0).sum())
    n_stab_c0 = int(((df_cost["p1_cost0"] > 0) & (df_cost["p2_cost0"] > 0)).sum())
    n_ci_c0 = int((df_cost["cilo_cost0"] > 0).sum())
    lines.append(f"\nZero-Cost Summary (35 tests): exp_cost0 > 0: {n_pos_c0}/35 | both P1&P2 > 0: {n_stab_c0}/35 | CI95_lo > 0: {n_ci_c0}/35")
    lines.append(f"Mean Expectancy: cost0={df_cost['exp_cost0'].mean():+.4f}R | cost50={df_cost['exp_cost50'].mean():+.4f}R | cost100={df_cost['exp_cost100'].mean():+.4f}R")

    lines.append("\n--- 2. DIRECT ADVERSE SELECTION TEST ON T0 (MARKET CLOSE vs LIMIT FVG; FILLED vs UNFILLED) ---")
    lines.append(df_adv.to_string(index=False))

    lines.append("\n--- 3. POSITIVE CONTROL (SYNTHETIC EDGE INJECTION INTO EXACT M1 LIMIT ENGINE) ---")
    lines.append(df_ctrl.to_string(index=False))

    rep = "\n".join(lines) + "\n"
    (BASE_DIR / "ep05_posthoc_report.txt").write_text(rep, encoding="utf-8")
    print("\n" + rep)
    print(f"Finished Post-Hoc Diagnostics in {time.time() - t0_wall:.1f}s")


if __name__ == "__main__":
    main()
