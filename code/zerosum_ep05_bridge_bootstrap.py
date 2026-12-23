"""
ZeroSum Episode 05 — POST-HOC Bridge Ablation (S0..S4) with Paired Monthly Block Bootstrap CIs
Computes:
  - Monthly Block Bootstrap 95% CI (B = 10,000) for each step S0..S4 per symbol
  - Paired Monthly Block Bootstrap 95% CI for adjacent diffs (S1-S0, S2-S1, S3-S2, S4-S3) & (S4-S0)
  - Aggregated ALL_5_POOLED row across all 5 symbols
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

import zerosum_ep05_ict_ablation as ep5
from zerosum_ep05_posthoc_diagnostics import simulate_market_entry

BASE_DIR = Path(__file__).resolve().parent


def boot_monthly(
    trades_m_r: List[Tuple[int, float]],
    n_months: int,
    boot_indices: np.ndarray,
) -> Tuple[float, float, float, np.ndarray]:
    if not trades_m_r:
        return np.nan, np.nan, np.nan, np.full(boot_indices.shape[0], np.nan)
    m_cnt = np.zeros(n_months, dtype=np.float64)
    m_sum = np.zeros(n_months, dtype=np.float64)
    for m_idx, nr in trades_m_r:
        m_cnt[m_idx] += 1.0
        m_sum[m_idx] += nr
    obs = float(m_sum.sum() / m_cnt.sum())
    tot_cnt = m_cnt[boot_indices].sum(axis=1)
    tot_sum = m_sum[boot_indices].sum(axis=1)
    valid = tot_cnt > 0
    b_means = np.full(boot_indices.shape[0], np.nan, dtype=np.float64)
    b_means[valid] = tot_sum[valid] / tot_cnt[valid]
    return obs, float(np.nanpercentile(b_means, 2.5)), float(np.nanpercentile(b_means, 97.5)), b_means


def run_s0_ep4(
    bars_h1: pd.DataFrame,
    m1_open: np.ndarray,
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    m1_close: np.ndarray,
    m1_spread: np.ndarray,
    m1_td_id: np.ndarray,
    m1_td_is_wed: np.ndarray,
    m1_month_idx: np.ndarray,
    swap_r_day: float,
    wed_triple: bool,
) -> List[Tuple[int, float]]:
    o, h, l, c = bars_h1["open"], bars_h1["high"], bars_h1["low"], bars_h1["close"]
    atr = pd.Series(
        ep5.compute_atr_shift1(h.to_numpy(), l.to_numpy(), c.to_numpy(), 14),
        index=bars_h1.index,
    )
    pool_low = l.shift(3).rolling(20).min()
    pool_high = h.shift(3).rolling(20).max()
    swept_low = (l.shift(2) < pool_low) | (l.shift(1) < pool_low)
    swept_high = (h.shift(2) > pool_high) | (h.shift(1) > pool_high)
    mid_body = (c.shift(1) - o.shift(1)).abs()
    disp_bull = (c.shift(1) > o.shift(1)) & (mid_body >= 0.7 * atr.shift(1))
    disp_bear = (c.shift(1) < o.shift(1)) & (mid_body >= 0.7 * atr.shift(1))
    bull_fvg = (l > h.shift(2)) & disp_bull & swept_low & (c > o.shift(2))
    bear_fvg = (h < l.shift(2)) & disp_bear & swept_high & (c < o.shift(2))
    sigs = np.where(bull_fvg, 1, np.where(bear_fvg, -1, 0))

    last_m1 = bars_h1["last_m1"].to_numpy(dtype=np.int64)
    atr_arr = atr.to_numpy(dtype=np.float64)
    out: List[Tuple[int, float]] = []
    nf = 0
    for pos in np.flatnonzero(sigs != 0):
        if pos < 25:
            continue
        ent_m = int(last_m1[pos]) + 1
        if ent_m <= nf or ent_m >= len(m1_open) - 5:
            continue
        a_val = float(atr_arr[pos])
        if np.isnan(a_val) or a_val <= 0:
            continue
        sl_d = 1.5 * a_val
        if sl_d <= float(m1_spread[ent_m]) * 1.5:
            continue
        d = int(sigs[pos])
        ent_px = float(m1_open[ent_m])
        sl_px = ent_px - sl_d if d == 1 else ent_px + sl_d
        tp_px = ent_px + 2.0 * sl_d if d == 1 else ent_px - 2.0 * sl_d
        xm, nr = simulate_market_entry(
            d, ent_m, ent_px, sl_px, tp_px, sl_d,
            m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
            swap_r_day, wed_triple, max_hold_m1=80 * 60,
        )
        nf = xm + 1
        out.append((int(m1_month_idx[ent_m]), float(nr)))
    return out


def main() -> None:
    t0 = time.time()
    n_months = 138
    rng = np.random.default_rng(ep5.RANDOM_SEED + 321)
    boot_indices = rng.integers(0, n_months, size=(ep5.N_BOOTSTRAP, n_months))

    steps_order = ["S0", "S1", "S2", "S3", "S4"]
    pooled_trades: Dict[str, List[Tuple[int, float]]] = {s: [] for s in steps_order}
    step_rows: List[Dict[str, object]] = []
    diff_rows: List[Dict[str, object]] = []

    for sym in ep5.SYMBOLS:
        df_m1 = ep5.load_m1_data(sym)
        ts_utc = df_m1.index
        ts_ny = ts_utc.tz_convert("America/New_York")
        ts_ny_shifted = (ts_ny + pd.Timedelta(hours=7)).tz_localize(None)

        m1_open = df_m1["open"].to_numpy(dtype=np.float64)
        m1_high = df_m1["high"].to_numpy(dtype=np.float64)
        m1_low = df_m1["low"].to_numpy(dtype=np.float64)
        m1_close = df_m1["close"].to_numpy(dtype=np.float64)

        utc_hr = ts_utc.hour.to_numpy()
        m1_spread = np.where(
            np.isin(utc_hr, list(ep5.ROLLOVER_HOURS_UTC)),
            ep5.REAL_SPREADS[sym] * 3.0,
            ep5.REAL_SPREADS[sym],
        ).astype(np.float64)

        td_dates = ts_ny_shifted.floor("D")
        m1_td_id = td_dates.asi8
        m1_td_is_wed = (td_dates.day_of_week.to_numpy() == 3)
        ny_yr, ny_mo = ts_ny.year.to_numpy(), ts_ny.month.to_numpy()
        m1_month_idx = np.clip((ny_yr - 2015) * 12 + (ny_mo - 1), 0, n_months - 1).astype(np.int32)
        m1_hour_ny = ts_ny.hour.to_numpy(dtype=np.int8)
        swap_r_day, wed_triple = ep5.SWAP_TABLE[sym]

        bars_h1 = ep5.build_resampled_ohlc(df_m1, ts_ny_shifted, "1h")
        sigs_t0 = ep5.generate_t0_signals(bars_h1, m1_spread, m1_hour_ny)

        tr: Dict[str, List[Tuple[int, float]]] = {}
        tr["S0"] = run_s0_ep4(
            bars_h1, m1_open, m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, swap_r_day, wed_triple,
        )

        # S1
        out, nf = [], 0
        for s in sigs_t0:
            if s.signal_m1 < nf:
                continue
            em = s.active_from_m1
            epx = float(m1_open[em])
            sd = 1.5 * s.atr_ltf
            spx = epx - sd if s.direction == 1 else epx + sd
            tpx = epx + 2.0 * sd if s.direction == 1 else epx - 2.0 * sd
            xm, nr = simulate_market_entry(
                s.direction, em, epx, spx, tpx, sd,
                m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
                swap_r_day, wed_triple, max_hold_m1=80 * 60,
            )
            nf = xm + 1
            out.append((int(m1_month_idx[em]), float(nr)))
        tr["S1"] = out

        # S2
        out, nf = [], 0
        for s in sigs_t0:
            if s.signal_m1 < nf:
                continue
            em = s.active_from_m1
            epx = float(m1_open[em])
            sd = (epx - s.sl_price) if s.direction == 1 else (s.sl_price - epx)
            if sd <= 0:
                continue
            tpx = epx + 2.0 * sd if s.direction == 1 else epx - 2.0 * sd
            xm, nr = simulate_market_entry(
                s.direction, em, epx, s.sl_price, tpx, sd,
                m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
                swap_r_day, wed_triple, max_hold_m1=80 * 60,
            )
            nf = xm + 1
            out.append((int(m1_month_idx[em]), float(nr)))
        tr["S2"] = out

        # S3
        out, nf = [], 0
        for s in sigs_t0:
            if s.signal_m1 < nf:
                continue
            em = s.active_from_m1
            epx = float(m1_open[em])
            sd = (epx - s.sl_price) if s.direction == 1 else (s.sl_price - epx)
            if sd < max(ep5.SL_MIN_SPREAD_MULT * float(m1_spread[em]), ep5.SL_MIN_ATR_MULT * s.atr_ltf):
                continue
            tpx = epx + 2.0 * sd if s.direction == 1 else epx - 2.0 * sd
            xm, nr = simulate_market_entry(
                s.direction, em, epx, s.sl_price, tpx, sd,
                m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
                swap_r_day, wed_triple, max_hold_m1=20 * 1440,
            )
            nf = xm + 1
            out.append((int(m1_month_idx[em]), float(nr)))
        tr["S3"] = out

        # S4
        out, nf = [], 0
        for s in sigs_t0:
            if s.signal_m1 < nf:
                continue
            tpx = s.entry_price + 2.0 * s.sl_dist if s.direction == 1 else s.entry_price - 2.0 * s.sl_dist
            res = ep5.simulate_single_limit_order(
                s.direction, s.active_from_m1, s.expiry_m1, s.entry_price, s.sl_price, tpx, s.sl_dist,
                m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed, swap_r_day, wed_triple, nf,
            )
            if res is not None:
                nf = res[1] + 1
                out.append((int(m1_month_idx[res[0]]), float(res[2])))
        tr["S4"] = out

        for st_name in steps_order:
            pooled_trades[st_name].extend(tr[st_name])

        # Bootstrap per symbol
        b_map = {}
        o_map = {}
        for st_name in steps_order:
            obs, lo, hi, bm = boot_monthly(tr[st_name], n_months, boot_indices)
            b_map[st_name] = bm
            o_map[st_name] = obs
            step_rows.append({
                "symbol": sym, "step": st_name, "n": len(tr[st_name]),
                "exp": round(obs, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
            })

        for a, b in [("S1", "S0"), ("S2", "S1"), ("S3", "S2"), ("S4", "S3"), ("S4", "S0")]:
            db = b_map[a] - b_map[b]
            d_obs = o_map[a] - o_map[b]
            d_lo = float(np.nanpercentile(db, 2.5))
            d_hi = float(np.nanpercentile(db, 97.5))
            diff_rows.append({
                "symbol": sym, "contrast": f"{a}-{b}",
                "diff_obs": round(d_obs, 4), "ci_lo": round(d_lo, 4), "ci_hi": round(d_hi, 4),
                "excludes_zero": bool((d_lo > 0.0) or (d_hi < 0.0)),
            })

    # Aggregated ALL_5_POOLED row
    b_pool = {}
    o_pool = {}
    for st_name in steps_order:
        obs, lo, hi, bm = boot_monthly(pooled_trades[st_name], n_months, boot_indices)
        b_pool[st_name] = bm
        o_pool[st_name] = obs
        step_rows.append({
            "symbol": "ALL_5_POOLED", "step": st_name, "n": len(pooled_trades[st_name]),
            "exp": round(obs, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
        })
    for a, b in [("S1", "S0"), ("S2", "S1"), ("S3", "S2"), ("S4", "S3"), ("S4", "S0")]:
        db = b_pool[a] - b_pool[b]
        d_obs = o_pool[a] - o_pool[b]
        d_lo = float(np.nanpercentile(db, 2.5))
        d_hi = float(np.nanpercentile(db, 97.5))
        diff_rows.append({
            "symbol": "ALL_5_POOLED", "contrast": f"{a}-{b}",
            "diff_obs": round(d_obs, 4), "ci_lo": round(d_lo, 4), "ci_hi": round(d_hi, 4),
            "excludes_zero": bool((d_lo > 0.0) or (d_hi < 0.0)),
        })

    df_s = pd.DataFrame(step_rows)
    df_d = pd.DataFrame(diff_rows)
    df_s.to_csv(BASE_DIR / "ep05_posthoc_bridge_step_cis.csv", index=False)
    df_d.to_csv(BASE_DIR / "ep05_posthoc_bridge_diff_cis.csv", index=False)

    print("=== STEP 95% MONTHLY BLOCK BOOTSTRAP CIs (S0..S4 + ALL_5_POOLED) ===")
    print(df_s.to_string(index=False))
    print("\n=== PAIRED DIFFERENCE 95% CIs (ADJACENT & S4-S0) ===")
    print(df_d.to_string(index=False))
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
