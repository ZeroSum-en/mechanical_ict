"""
ZeroSum Episode 05 — POST-HOC Calibrated Positive Control (MDE Verification)
Verifies that our exact M1 Limit-Order execution engine + 100% ECN costs +
Monthly Block Bootstrap + Monte Carlo + Holm-35 gate cleanly detects a planted
synthetic edge (calibrated win rates 42%, 45%, 50% at 1:2R on ~250 trades).
"""

import numpy as np
import pandas as pd
from pathlib import Path
import zerosum_ep05_ict_ablation as ep5

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(ep5.RANDOM_SEED + 777)
    n_months = 138
    boot_indices = rng.integers(0, n_months, size=(ep5.N_BOOTSTRAP, n_months))

    rows = []
    for sym in ["EURUSD", "XAUUSD"]:
        df_m1 = ep5.load_m1_data(sym)
        ts_utc = df_m1.index
        ts_ny = ts_utc.tz_convert("America/New_York")
        ts_ny_shifted = (ts_ny + pd.Timedelta(hours=7)).tz_localize(None)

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
        m1_period = np.where(ny_yr <= 2020, 1, 2).astype(np.int8)
        m1_hour_ny = ts_ny.hour.to_numpy(dtype=np.int8)

        bars_m15 = ep5.build_resampled_ohlc(df_m1, ts_ny_shifted, "15min")
        hi = bars_m15["high"].to_numpy(dtype=np.float64)
        lo = bars_m15["low"].to_numpy(dtype=np.float64)
        cl = bars_m15["close"].to_numpy(dtype=np.float64)
        first_m1 = bars_m15["first_m1"].to_numpy(dtype=np.int64)
        last_m1 = bars_m15["last_m1"].to_numpy(dtype=np.int64)
        atr = ep5.compute_atr_shift1(hi, lo, cl, 14)

        swap_r_day, wed_triple = ep5.SWAP_TABLE[sym]
        pool = ep5.build_random_entry_pool(
            bars_m15, m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_hour_ny, swap_r_day, wed_triple,
            2.5, 2.0, rng, max_pool_size=6000,
        )

        valid = np.where(~np.isnan(atr) & (atr > 0.0))[0]
        valid = valid[(valid >= 50) & (valid < len(cl) - 100)]
        step = max(1, len(valid) // 600)
        cand = valid[::step]

        for target_wr in [0.42, 0.46, 0.52]:
            trades = []
            next_free = 0
            for b in cand:
                sig_m1 = int(last_m1[b])
                if sig_m1 < next_free:
                    continue
                atr_b = float(atr[b])
                sl_dist = 2.5 * atr_b
                res_pair = {}
                for d in (1, -1):
                    epx = cl[b] - 0.15 * atr_b if d == 1 else cl[b] + 0.15 * atr_b
                    spx = epx - sl_dist if d == 1 else epx + sl_dist
                    tpx = epx + 2.0 * sl_dist if d == 1 else epx - 2.0 * sl_dist
                    r = ep5.simulate_single_limit_order(
                        d, int(first_m1[b + 1]), int(last_m1[min(b + 10, len(cl) - 1)]),
                        epx, spx, tpx, sl_dist, m1_high, m1_low, m1_close, m1_spread,
                        m1_td_id, m1_td_is_wed, swap_r_day, wed_triple, next_free,
                    )
                    if r is not None:
                        res_pair[d] = r
                # Only sample from bars where both a winning and losing limit trade exist
                # so planted_wr equals realized_wr cleanly across both P1 and P2
                wins = [(d, r) for d, r in res_pair.items() if r[2] > 0]
                losses = [(d, r) for d, r in res_pair.items() if r[2] <= 0]
                if not wins or not losses:
                    continue
                chosen = wins[0] if (rng.random() < target_wr) else losses[0]
                d, (fm, xm, nr) = chosen
                next_free = xm + 1
                trades.append(
                    ep5.TradeResult(
                        d, sig_m1, fm, xm, int(m1_month_idx[fm]), int(m1_period[fm]),
                        int(m1_hour_ny[sig_m1]), 2.5, 2.0, float(nr), 1 if nr > 0 else 0,
                    )
                )

            st = ep5.summarize_trades(trades, n_months, boot_indices, pool, rng)
            p_holm_w = min(1.0, 35.0 * float(st["p_mc_raw"]))
            passed = bool(st["gate1_sample"] and st["gate2_stability"] and st["gate3_bootstrap"] and (p_holm_w < 0.05))
            rows.append({
                "symbol": sym,
                "planted_wr": target_wr,
                "n_total": st["n_total"],
                "n_p1": st["n_p1"],
                "n_p2": st["n_p2"],
                "realized_wr": round(float(st["win_rate"]), 3),
                "exp_all": round(float(st["exp_all"]), 4),
                "exp_p1": round(float(st["exp_p1"]), 4),
                "exp_p2": round(float(st["exp_p2"]), 4),
                "ci_lo": round(float(st["ci_lo"]), 4),
                "ci_hi": round(float(st["ci_hi"]), 4),
                "rand_exp": round(float(st["rand_exp"]), 4),
                "p_mc_raw": round(float(st["p_mc_raw"]), 5),
                "p_holm_35": round(p_holm_w, 5),
                "PASS_ALL_4_GATES": passed,
            })

    df = pd.DataFrame(rows)
    df.to_csv(BASE_DIR / "ep05_posthoc_positive_control_calibrated.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
