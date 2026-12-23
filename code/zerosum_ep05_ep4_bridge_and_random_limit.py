"""
ZeroSum Episode 05 — POST-HOC Bridge Ablation (Ep4 -> Ep5) & Random Limit Selection Test
========================================================================================
EXPLICITLY LABELED POST-HOC.

Part 1: Step-by-Step Bridge Ablation from Episode 4 (SMC_SWEEP_FVG 1H) -> Episode 5 (T0 H1):
  S0_Ep4_Exact          : Exact Ep4 signal (0.7*ATR disp, wick sweep), Market entry, Fixed 1.5*ATR SL, 80-bar max hold
  S1_Strict_Disp15_Sweep: Change ONLY signal to Ep5 strict Sweep (close inside) + Disp > 1.5*ATR (still Market + 1.5*ATR SL)
  S2_Structural_SL      : Change ONLY SL from Fixed 1.5*ATR -> Structural SL behind Sweep + 0.2*ATR (still Market)
  S3_Ep5_Swap_MaxHold   : Change ONLY hold/swap/SL_min to Ep5 rules (20-day max hold, 17:00 NY swap, SL_min floor; still Market)
  S4_Ep5_T0_Limit_FVG   : Change ONLY entry from Market -> ICT Limit on FVG edge (10-bar expiry) [= exact Ep5 T0]

Part 2: Filled vs Unfilled Decomposition on RANDOM Limit Orders (same pullback distance):
  Tests whether the Filled vs Unfilled gap seen on T0 is a general mechanical Limit-Selection
  effect (occurring equally on random entries) rather than specific to ICT FVG.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import zerosum_ep05_ict_ablation as ep5
from zerosum_ep05_posthoc_diagnostics import simulate_market_entry

BASE_DIR = Path(__file__).resolve().parent


def run_ep4_exact_on_h1(
    bars_h1: pd.DataFrame,
    m1_open: np.ndarray,
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    m1_close: np.ndarray,
    m1_spread: np.ndarray,
    m1_td_id: np.ndarray,
    m1_td_is_wed: np.ndarray,
    swap_r_day: float,
    wed_triple: bool,
) -> List[float]:
    """Reproduce Ep4 SMC_SWEEP_FVG 1H signal + Market entry + Fixed 1.5*ATR SL + 80h max hold."""
    o = bars_h1["open"]
    h = bars_h1["high"]
    l = bars_h1["low"]
    c = bars_h1["close"]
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

    res_r: List[float] = []
    next_free = 0
    for pos in np.flatnonzero(sigs != 0):
        if pos < 25:
            continue
        ent_m = int(last_m1[pos]) + 1
        if ent_m <= next_free or ent_m >= len(m1_open) - 5:
            continue
        a_val = float(atr_arr[pos])
        if np.isnan(a_val) or a_val <= 0:
            continue
        sl_dist = 1.5 * a_val
        if sl_dist <= float(m1_spread[ent_m]) * 1.5:
            continue
        d = int(sigs[pos])
        ent_px = float(m1_open[ent_m])
        sl_px = ent_px - sl_dist if d == 1 else ent_px + sl_dist
        tp_px = ent_px + 2.0 * sl_dist if d == 1 else ent_px - 2.0 * sl_dist
        ex_m, net_r = simulate_market_entry(
            d, ent_m, ent_px, sl_px, tp_px, sl_dist,
            m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
            swap_r_day, wed_triple, max_hold_m1=80 * 60,
        )
        next_free = ex_m + 1
        res_r.append(net_r)
    return res_r


def run_random_limit_selection_test(
    bars_h1: pd.DataFrame,
    m1_open: np.ndarray,
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    m1_close: np.ndarray,
    m1_spread: np.ndarray,
    m1_td_id: np.ndarray,
    m1_td_is_wed: np.ndarray,
    swap_r_day: float,
    wed_triple: bool,
    median_pullback_atr: float,
    median_sl_atr: float,
    rng: np.random.Generator,
    n_samples: int = 1000,
) -> Dict[str, float]:
    """
    Generate RANDOM limit orders on H1 with the same median pullback distance (in ATR)
    and same median SL distance (in ATR) as T0, then split into Filled vs Unfilled
    and compare counterfactual Market PnL at activation!
    """
    hi = bars_h1["high"].to_numpy(dtype=np.float64)
    lo = bars_h1["low"].to_numpy(dtype=np.float64)
    cl = bars_h1["close"].to_numpy(dtype=np.float64)
    first_m1 = bars_h1["first_m1"].to_numpy(dtype=np.int64)
    last_m1 = bars_h1["last_m1"].to_numpy(dtype=np.int64)
    atr = ep5.compute_atr_shift1(hi, lo, cl, 14)

    valid = np.where(~np.isnan(atr) & (atr > 0.0))[0]
    valid = valid[(valid >= 30) & (valid < len(cl) - 15)]
    chosen = rng.choice(valid, size=min(n_samples, len(valid)), replace=False)

    filled_lim = []
    filled_mkt = []
    unfilled_mkt = []

    for b in chosen:
        d = 1 if rng.random() < 0.5 else -1
        a_val = float(atr[b])
        act_m = int(first_m1[b + 1])
        exp_m = int(last_m1[min(b + ep5.ORDER_EXPIRY_BARS, len(cl) - 1)])
        mkt_px = float(m1_open[act_m])
        lim_px = mkt_px - median_pullback_atr * a_val if d == 1 else mkt_px + median_pullback_atr * a_val
        sl_dist_lim = median_sl_atr * a_val
        sl_px = lim_px - sl_dist_lim if d == 1 else lim_px + sl_dist_lim
        tp_lim = lim_px + 2.0 * sl_dist_lim if d == 1 else lim_px - 2.0 * sl_dist_lim

        res_lim = ep5.simulate_single_limit_order(
            d, act_m, exp_m, lim_px, sl_px, tp_lim, sl_dist_lim,
            m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
            swap_r_day, wed_triple, 0,
        )
        # Counterfactual market entry at act_m using same SL price
        sl_dist_mkt = (mkt_px - sl_px) if d == 1 else (sl_px - mkt_px)
        tp_mkt = mkt_px + 2.0 * sl_dist_mkt if d == 1 else mkt_px - 2.0 * sl_dist_mkt
        _, r_mkt = simulate_market_entry(
            d, act_m, mkt_px, sl_px, tp_mkt, sl_dist_mkt,
            m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
            swap_r_day, wed_triple,
        )
        if res_lim is not None:
            filled_lim.append(res_lim[2])
            filled_mkt.append(r_mkt)
        else:
            unfilled_mkt.append(r_mkt)

    return {
        "rand_filled_n": len(filled_lim),
        "rand_filled_limit_exp": float(np.mean(filled_lim)) if filled_lim else np.nan,
        "rand_filled_as_mkt_exp": float(np.mean(filled_mkt)) if filled_mkt else np.nan,
        "rand_unfilled_n": len(unfilled_mkt),
        "rand_unfilled_as_mkt_exp": float(np.mean(unfilled_mkt)) if unfilled_mkt else np.nan,
        "rand_gap_unfilled_minus_filled": (
            float(np.mean(unfilled_mkt)) - float(np.mean(filled_mkt))
            if (unfilled_mkt and filled_mkt) else np.nan
        ),
    }


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(ep5.RANDOM_SEED + 555)
    bridge_rows: List[Dict[str, object]] = []
    rand_lim_rows: List[Dict[str, object]] = []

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
        m1_hour_ny = ts_ny.hour.to_numpy(dtype=np.int8)
        swap_r_day, wed_triple = ep5.SWAP_TABLE[sym]

        bars_h1 = ep5.build_resampled_ohlc(df_m1, ts_ny_shifted, "1h")

        # S0: Exact Ep4 SMC_SWEEP_FVG 1H
        r_s0 = run_ep4_exact_on_h1(
            bars_h1, m1_open, m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, swap_r_day, wed_triple,
        )

        # Generate Ep5 T0 signals
        sigs_t0 = ep5.generate_t0_signals(bars_h1, m1_spread, m1_hour_ny)

        # S1: Ep5 T0 signal (strict sweep + disp 1.5*ATR), Market entry, Fixed 1.5*ATR SL, 80h hold
        r_s1 = []
        nf = 0
        for s in sigs_t0:
            if s.signal_m1 < nf:
                continue
            ent_m = s.active_from_m1
            ent_px = float(m1_open[ent_m])
            sl_d = 1.5 * s.atr_ltf
            sl_px = ent_px - sl_d if s.direction == 1 else ent_px + sl_d
            tp_px = ent_px + 2.0 * sl_d if s.direction == 1 else ent_px - 2.0 * sl_d
            xm, nr = simulate_market_entry(
                s.direction, ent_m, ent_px, sl_px, tp_px, sl_d,
                m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
                swap_r_day, wed_triple, max_hold_m1=80 * 60,
            )
            nf = xm + 1
            r_s1.append(nr)

        # S2: Same as S1 + Structural SL behind Sweep + 0.2*ATR (still Market, 80h hold)
        r_s2 = []
        nf = 0
        for s in sigs_t0:
            if s.signal_m1 < nf:
                continue
            ent_m = s.active_from_m1
            ent_px = float(m1_open[ent_m])
            sl_d = (ent_px - s.sl_price) if s.direction == 1 else (s.sl_price - ent_px)
            if sl_d <= 0:
                continue
            tp_px = ent_px + 2.0 * sl_d if s.direction == 1 else ent_px - 2.0 * sl_d
            xm, nr = simulate_market_entry(
                s.direction, ent_m, ent_px, s.sl_price, tp_px, sl_d,
                m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
                swap_r_day, wed_triple, max_hold_m1=80 * 60,
            )
            nf = xm + 1
            r_s2.append(nr)

        # S3: Same as S2 + 20-day max hold & SL_min floor (still Market)
        r_s3 = []
        nf = 0
        for s in sigs_t0:
            if s.signal_m1 < nf:
                continue
            ent_m = s.active_from_m1
            ent_px = float(m1_open[ent_m])
            sl_d = (ent_px - s.sl_price) if s.direction == 1 else (s.sl_price - ent_px)
            if sl_d < max(ep5.SL_MIN_SPREAD_MULT * float(m1_spread[ent_m]), ep5.SL_MIN_ATR_MULT * s.atr_ltf):
                continue
            tp_px = ent_px + 2.0 * sl_d if s.direction == 1 else ent_px - 2.0 * sl_d
            xm, nr = simulate_market_entry(
                s.direction, ent_m, ent_px, s.sl_price, tp_px, sl_d,
                m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
                swap_r_day, wed_triple, max_hold_m1=20 * 1440,
            )
            nf = xm + 1
            r_s3.append(nr)

        # S4: Exact Ep5 T0 (Limit on FVG edge)
        r_s4 = []
        nf = 0
        for s in sigs_t0:
            if s.signal_m1 < nf:
                continue
            tp_px = s.entry_price + 2.0 * s.sl_dist if s.direction == 1 else s.entry_price - 2.0 * s.sl_dist
            res = ep5.simulate_single_limit_order(
                s.direction, s.active_from_m1, s.expiry_m1, s.entry_price, s.sl_price, tp_px, s.sl_dist,
                m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed, swap_r_day, wed_triple, nf,
            )
            if res is not None:
                nf = res[1] + 1
                r_s4.append(res[2])

        bridge_rows.append({
            "symbol": sym,
            "S0_Ep4_N": len(r_s0), "S0_Ep4_E": round(float(np.mean(r_s0)), 4), "S0_Ep4_TotR": round(float(np.sum(r_s0)), 1),
            "S1_Disp15_N": len(r_s1), "S1_Disp15_E": round(float(np.mean(r_s1)), 4),
            "S2_StructSL_E": round(float(np.mean(r_s2)), 4),
            "S3_MaxHold20d_E": round(float(np.mean(r_s3)), 4),
            "S4_Ep5_Limit_N": len(r_s4), "S4_Ep5_Limit_E": round(float(np.mean(r_s4)), 4),
        })

        # Part 2: Random Limit Selection Test matching T0's empirical pullback & SL in ATR
        pb_atrs = [abs(float(m1_open[s.active_from_m1]) - s.entry_price) / s.atr_ltf for s in sigs_t0]
        sl_atrs = [s.sl_dist / s.atr_ltf for s in sigs_t0]
        med_pb = float(np.median(pb_atrs)) if pb_atrs else 0.5
        med_sl = float(np.median(sl_atrs)) if sl_atrs else 2.5
        rl = run_random_limit_selection_test(
            bars_h1, m1_open, m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, swap_r_day, wed_triple, med_pb, med_sl, rng,
        )
        rl["symbol"] = sym
        rl["med_pb_atr"] = round(med_pb, 3)
        rl["med_sl_atr"] = round(med_sl, 3)
        rand_lim_rows.append(rl)

    df_b = pd.DataFrame(bridge_rows)
    df_r = pd.DataFrame(rand_lim_rows)
    df_b.to_csv(BASE_DIR / "ep05_posthoc_ep4_bridge_ablation.csv", index=False)
    df_r.to_csv(BASE_DIR / "ep05_posthoc_random_limit_selection.csv", index=False)

    print("=" * 100)
    print("PART 1: STEP-BY-STEP BRIDGE ABLATION (Ep4 SMC_SWEEP_FVG 1H -> Ep5 T0 H1)")
    print("=" * 100)
    print(df_b.to_string(index=False))

    print("\n" + "=" * 100)
    print("PART 2: FILLED vs UNFILLED ON RANDOM LIMIT ORDERS (SAME PULLBACK & SL IN ATR AS T0)")
    print("=" * 100)
    cols_r = ["symbol", "med_pb_atr", "med_sl_atr", "rand_filled_n", "rand_filled_limit_exp",
              "rand_filled_as_mkt_exp", "rand_unfilled_n", "rand_unfilled_as_mkt_exp",
              "rand_gap_unfilled_minus_filled"]
    print(df_r[cols_r].to_string(index=False))
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
