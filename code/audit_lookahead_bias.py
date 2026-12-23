"""AUDIT: lookahead truncation test + zero-cost engine bias test (EURUSD, XAUUSD)."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, r"D:\Video\YT\Vid5\03_sim")
import zerosum_ep05_ict_ablation as ep5


def prep(df_m1, sym):
    ts_utc = df_m1.index
    ts_ny = ts_utc.tz_convert("America/New_York")
    sh = (ts_ny + pd.Timedelta(hours=7)).tz_localize(None)
    m1_open = df_m1["open"].to_numpy(dtype=np.float64)
    utc_hr = ts_utc.hour.to_numpy()
    sp = np.where(np.isin(utc_hr, list(ep5.ROLLOVER_HOURS_UTC)), ep5.REAL_SPREADS[sym] * 3.0, ep5.REAL_SPREADS[sym]).astype(np.float64)
    hr = ts_ny.hour.to_numpy(dtype=np.int8)
    mo = ep5.compute_midnight_open_per_m1(ts_ny, m1_open)
    kz = ep5.compute_time_window_mask(ts_utc, sym, 0, False)
    k1 = ep5.compute_time_window_mask(ts_utc, sym, 1, False)
    k2 = ep5.compute_time_window_mask(ts_utc, sym, 2, False)
    mac = ep5.compute_time_window_mask(ts_utc, sym, 0, True)
    d1 = ep5.build_resampled_ohlc(df_m1, sh, "1D")
    h1 = ep5.build_resampled_ohlc(df_m1, sh, "1h")
    m15 = ep5.build_resampled_ohlc(df_m1, sh, "15min")
    t1 = ep5.generate_three_layer_signals(d1, h1, m15, d1, sp, hr, mo, kz, k1, k2, mac, "fvg")
    t0 = ep5.generate_t0_signals(h1, sp, hr)
    return t0, t1, sh, sp


def key(s):
    return (s.direction, s.signal_m1, s.active_from_m1, s.expiry_m1, round(s.entry_price, 8), round(s.sl_price, 8),
            round(s.leg_end, 8), s.pass_ipda20, s.pass_mo, s.pass_kz, s.pass_kz_p1, s.pass_kz_p2)


for sym in ["EURUSD", "XAUUSD"]:
    df = ep5.load_m1_data(sym)
    cut_ts = pd.Timestamp("2020-07-01", tz="UTC")
    cut = int(np.searchsorted(df.index.asi8, cut_ts.value))
    t0f, t1f, sh, sp = prep(df, sym)
    t0c, t1c, _, _ = prep(df.iloc[:cut], sym)
    margin = cut - 3 * 1440  # ignore signals in last 3 days before the cut (orders may still be live)
    for name, full, trunc in [("T0", t0f, t0c), ("T1", t1f, t1c)]:
        a = {key(s) for s in full if s.expiry_m1 < margin}
        b = {key(s) for s in trunc if s.expiry_m1 < margin}
        print(f"[LOOKAHEAD] {sym} {name}: full={len(a)} trunc={len(b)} only_full={len(a - b)} only_trunc={len(b - a)}")

    # Zero-cost engine bias: random market entries, symmetric 1:1 and 1:2, zero spread/swap
    ts_ny = df.index.tz_convert("America/New_York")
    td = sh.floor("D")
    m15 = ep5.build_resampled_ohlc(df, sh, "15min")
    rng = np.random.default_rng(7)
    zero = np.zeros(len(df))
    for rr in (1.0, 2.0):
        pool = ep5.build_random_entry_pool(
            m15, df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy(), zero,
            td.asi8, (td.day_of_week.to_numpy() == 3), ts_ny.hour.to_numpy(dtype=np.int8),
            0.0, False, 2.5, rr, rng, max_pool_size=6000)
        r = pool["net_r"]
        se = r.std(ddof=1) / np.sqrt(len(r))
        print(f"[ENGINE-BIAS] {sym} market RR=1:{rr:.0f} zero-cost: N={len(r)} mean={r.mean():+.4f}R  SE={se:.4f}")
    # Full-cost random market entries: mean loss should be ~ average spread/SL
    pool = ep5.build_random_entry_pool(
        m15, df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy(), sp,
        td.asi8, (td.day_of_week.to_numpy() == 3), ts_ny.hour.to_numpy(dtype=np.int8),
        0.0, False, 2.5, 2.0, rng, max_pool_size=6000)
    print(f"[ENGINE-BIAS] {sym} market RR=1:2 spread-only: mean={pool['net_r'].mean():+.4f}R")
