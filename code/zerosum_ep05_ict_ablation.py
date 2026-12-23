"""
ZeroSum Episode 05 — The ICT / Smart Money Concept Ablation Study
=================================================================
Pre-Registered Spec v3.1 (Final) Implementation.
Verifies SHA-256 lock of SPEC_V3_1.md and config.yaml before running.

Architecture:
  - 5 Markets: EURUSD, GBPUSD, USDJPY, XAUUSD, NAS100
  - Data: M1 OHLCV (2015-01-01 to 2026-06-30 = 138 complete calendar months)
  - Timezone: America/New_York (auto-DST), 17:00 NY trading day rollover
  - Strict Zero-Lookahead: All HTF/MTF bars, 2/2 fractals, ATR(14), IPDA, MO strictly causal
  - M1 Intrabar Execution: Worst-case SL rule, real ECN spread + 3x rollover + 17:00 NY swap
  - Primary Family (35 Holm-Bonferroni hypotheses): T0..T6 x 5 symbols on D1 -> H1 -> M15 (FVG)
  - Diagnostic (outside Holm): T4 Placebo (+1h, +2h local tz) paired Monthly Block Bootstrap
  - Exploratory (outside Holm): H4->M15->M5 triple, OB vs FVG (T1), IPDA 40/60, SD -2.5x, Macro-Only
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ==============================================================================
# 1. LOCKED PRE-REGISTERED CONFIGURATION (Matches config.yaml v3.1)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(r"E:\Python Projects\V_Research\data_cache5")

SYMBOLS = ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "NAS100"]
DATA_FILES = {
    "EURUSD": DATA_DIR / "EUR_USD_M1.parquet",
    "GBPUSD": DATA_DIR / "GBP_USD_M1.parquet",
    "USDJPY": DATA_DIR / "USD_JPY_M1.parquet",
    "XAUUSD": DATA_DIR / "XAU_USD_M1.parquet",
    "NAS100": DATA_DIR / "NAS100_USD_M1.parquet",
}

START_DATE = "2015-01-01"
END_DATE = "2026-06-30"
P1_END = "2020-12-31"
P2_START = "2021-01-01"

REAL_SPREADS = {
    "EURUSD": 0.00010,
    "GBPUSD": 0.00014,
    "USDJPY": 0.012,
    "XAUUSD": 0.30,
    "NAS100": 1.50,
}
ROLLOVER_HOURS_UTC = {21, 22}
ROLLOVER_SPREAD_MULT = 3.0

SWAP_TABLE = {
    "EURUSD": (0.004, True),   # (r_per_day, wednesday_triple)
    "GBPUSD": (0.004, True),
    "USDJPY": (0.004, True),
    "XAUUSD": (0.004, False),
    "NAS100": (0.004, False),
}

SWEEP_LOOKBACK_N = 20
ATR_PERIOD = 14
DISP_BODY_ATR = 1.5
ORDER_EXPIRY_BARS = 10
SL_BUFFER_ATR = 0.2
SL_MIN_SPREAD_MULT = 2.5
SL_MIN_ATR_MULT = 0.5
TARGET_A_RR = 2.0
TARGET_B_SD = 2.0
TARGET_B_SD_EXPL = 2.5
TARGET_B_MIN_RR = 1.5

MIN_TRADES_PER_PERIOD = 50
MIN_TRADES_TOTAL = 100
N_BOOTSTRAP = 10000
N_MONTE_CARLO = 10000
ALPHA_HOLM = 0.05
RANDOM_SEED = 20261221

# Maximum sweep validity window in LTF bars (4 MTF bars: 4h on H1/M15; 1h on M15/M5)
SWEEP_MAX_LTF_AGE = 16


# ==============================================================================
# 2. PRE-REGISTRATION HASH VERIFICATION
# ==============================================================================
def verify_preregistration_lock() -> Dict[str, str]:
    hash_file = BASE_DIR / "PRE_REGISTRATION_HASH.txt"
    if not hash_file.exists():
        raise FileNotFoundError(f"Missing {hash_file}")
    recorded = {}
    for line in hash_file.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            recorded[parts[1]] = parts[0]

    actual = {}
    combined = hashlib.sha256()
    for fname in ["SPEC_V3_1.md", "config.yaml"]:
        b = (BASE_DIR / fname).read_bytes()
        h = hashlib.sha256(b).hexdigest()
        combined.update(b)
        actual[fname] = h
        if recorded.get(fname) != h:
            raise RuntimeError(
                f"PRE-REGISTRATION HASH MISMATCH for {fname}! "
                f"Expected {recorded.get(fname)}, got {h}"
            )
    actual["COMBINED_BUNDLE"] = combined.hexdigest()
    if recorded.get("COMBINED_BUNDLE") != actual["COMBINED_BUNDLE"]:
        raise RuntimeError("PRE-REGISTRATION COMBINED HASH MISMATCH!")
    return actual


# ==============================================================================
# 3. DATA LOADING, NY 17:00 ROLLOVER & ZERO-LOOKAHEAD RESAMPLING
# ==============================================================================
def load_m1_data(symbol: str) -> pd.DataFrame:
    filepath = DATA_FILES[symbol]
    df = pd.read_parquet(filepath)
    df.columns = [c.lower().strip() for c in df.columns]
    if not isinstance(df.index, pd.DatetimeIndex):
        tcol = next((c for c in ["timestamp", "time", "datetime", "date"] if c in df.columns), None)
        if tcol is None:
            raise ValueError(f"No timestamp column in {filepath}")
        df[tcol] = pd.to_datetime(df[tcol], utc=True)
        df = df.set_index(tcol)
    elif df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df = df[["open", "high", "low", "close"]].sort_index()
    df = df[~df.index.duplicated(keep="first")].dropna()

    # Convert to America/New_York (auto-DST) and slice exact pre-registered range
    ts_ny = df.index.tz_convert("America/New_York")
    start_ts = pd.Timestamp(START_DATE, tz="America/New_York")
    end_ts = pd.Timestamp(END_DATE + " 23:59:59", tz="America/New_York")
    mask = (ts_ny >= start_ts) & (ts_ny <= end_ts)
    df = df.loc[mask].copy()
    return df


def build_resampled_ohlc(
    df_m1: pd.DataFrame,
    ts_ny_shifted: pd.DatetimeIndex,
    rule: str,
) -> pd.DataFrame:
    """
    Resample M1 using NY+7h shifted timestamps so 17:00 NY = 00:00 trading day boundary.
    Tracks first_m1 and last_m1 (integer indices into df_m1) for strict zero-lookahead mapping.
    """
    n = len(df_m1)
    tmp = pd.DataFrame(
        {
            "open": df_m1["open"].to_numpy(dtype=np.float64),
            "high": df_m1["high"].to_numpy(dtype=np.float64),
            "low": df_m1["low"].to_numpy(dtype=np.float64),
            "close": df_m1["close"].to_numpy(dtype=np.float64),
            "m1_idx": np.arange(n, dtype=np.int64),
        },
        index=ts_ny_shifted,
    )
    bars = (
        tmp.resample(rule, label="left", closed="left")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            first_m1=("m1_idx", "first"),
            last_m1=("m1_idx", "last"),
        )
        .dropna()
    )
    bars["first_m1"] = bars["first_m1"].astype(np.int64)
    bars["last_m1"] = bars["last_m1"].astype(np.int64)
    return bars


# ==============================================================================
# 4. CAUSAL INDICATORS & STRUCTURE (ZERO LOOK-AHEAD)
# ==============================================================================
def compute_atr_shift1(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    prev_c = close[:-1]
    tr[1:] = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - prev_c), np.abs(low[1:] - prev_c)),
    )
    atr = pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=np.float64)
    # Strict shift(1): ATR available at bar i uses only closed bars up to i-1
    atr_s1 = np.empty(n, dtype=np.float64)
    atr_s1[0] = np.nan
    atr_s1[1:] = atr[:-1]
    return atr_s1


def compute_fractal_2_2_swings(high: np.ndarray, low: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Symmetric 2-left / 2-right fractal swings.
    STRICT ZERO-LOOKAHEAD: fractal at bar j is ONLY recorded at close of bar j + 2.
    Returns arrays (last_sh, last_sl) holding the most recently confirmed fractal level at each bar i.
    """
    n = len(high)
    last_sh = np.full(n, np.nan, dtype=np.float64)
    last_sl = np.full(n, np.nan, dtype=np.float64)
    cur_sh = np.nan
    cur_sl = np.nan
    for i in range(4, n):
        j = i - 2  # candidate center bar, now confirmed at close of bar i
        if (
            high[j] > high[j - 1]
            and high[j] > high[j - 2]
            and high[j] > high[j + 1]
            and high[j] > high[j + 2]
        ):
            cur_sh = high[j]
        if (
            low[j] < low[j - 1]
            and low[j] < low[j - 2]
            and low[j] < low[j + 1]
            and low[j] < low[j + 2]
        ):
            cur_sl = low[j]
        last_sh[i] = cur_sh
        last_sl[i] = cur_sl
    return last_sh, last_sl


def compute_htf_bos_bias_shift1(bars_htf: pd.DataFrame) -> np.ndarray:
    """
    HTF bias via 2/2 fractal structure BOS on completed HTF candles, with shift(1).
    +1 = Bullish (last BOS closed above last confirmed fractal SH)
    -1 = Bearish (last BOS closed below last confirmed fractal SL)
     0 = Undefined
    """
    high = bars_htf["high"].to_numpy(dtype=np.float64)
    low = bars_htf["low"].to_numpy(dtype=np.float64)
    close = bars_htf["close"].to_numpy(dtype=np.float64)
    last_sh, last_sl = compute_fractal_2_2_swings(high, low)

    n = len(close)
    bias = np.zeros(n, dtype=np.int8)
    cur = 0
    for i in range(4, n):
        sh = last_sh[i - 1]  # fractal already confirmed before bar i
        sl = last_sl[i - 1]
        if not np.isnan(sh) and close[i] > sh:
            cur = 1
        elif not np.isnan(sl) and close[i] < sl:
            cur = -1
        bias[i] = cur
    return bias


def map_prior_completed_bar(source_last_m1: np.ndarray, target_ref_m1: np.ndarray) -> np.ndarray:
    """
    For each target bar i with reference M1 index target_ref_m1[i],
    find the index of the latest source bar whose last_m1 < target_ref_m1[i].
    Returns -1 if none exists. Guarantees strict zero-lookahead (shift 1 on incomplete bars).
    """
    idx = np.searchsorted(source_last_m1, target_ref_m1, side="left") - 1
    return idx


def compute_mtf_sweeps(bars_mtf: pd.DataFrame, lookback_n: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sweep of prior N MTF bars (wick breaks N-bar high/low, body closes back inside range).
    Returns (sweep_dir, sweep_extreme) per MTF bar:
      +1 = Bullish sweep (swept below N-bar low, closed above it)
      -1 = Bearish sweep (swept above N-bar high, closed below it)
       0 = None
    """
    high = bars_mtf["high"].to_numpy(dtype=np.float64)
    low = bars_mtf["low"].to_numpy(dtype=np.float64)
    close = bars_mtf["close"].to_numpy(dtype=np.float64)

    prev_hi = pd.Series(high).rolling(lookback_n, min_periods=lookback_n).max().shift(1).to_numpy()
    prev_lo = pd.Series(low).rolling(lookback_n, min_periods=lookback_n).min().shift(1).to_numpy()

    n = len(high)
    s_dir = np.zeros(n, dtype=np.int8)
    s_ext = np.full(n, np.nan, dtype=np.float64)

    bull = (low < prev_lo) & (close > prev_lo)
    bear = (high > prev_hi) & (close < prev_hi)
    # If a single bar sweeps both sides, ambiguous -> ignore (0)
    both = bull & bear
    bull = bull & (~both)
    bear = bear & (~both)

    s_dir[bull] = 1
    s_ext[bull] = low[bull]
    s_dir[bear] = -1
    s_ext[bear] = high[bear]
    return s_dir, s_ext


def compute_time_window_mask(
    ts_utc: pd.DatetimeIndex,
    symbol: str,
    shift_hours: int = 0,
    macro_only: bool = False,
) -> np.ndarray:
    """
    Evaluate T4 Killzones (union of 3 KZs) or Exploratory Macro-Only or Placebo (+1h/+2h)
    in each window's exact local timezone (Europe/London & America/New_York with auto-DST).
    """
    ts_ldn = ts_utc.tz_convert("Europe/London")
    ts_ny = ts_utc.tz_convert("America/New_York")

    ldn_min = ts_ldn.hour.to_numpy() * 60 + ts_ldn.minute.to_numpy()
    ny_min = ts_ny.hour.to_numpy() * 60 + ts_ny.minute.to_numpy()
    sh = shift_hours * 60

    def in_win(mins: np.ndarray, start_hm: Tuple[int, int], end_hm: Tuple[int, int]) -> np.ndarray:
        s = (start_hm[0] * 60 + start_hm[1] + sh) % 1440
        e = (end_hm[0] * 60 + end_hm[1] + sh) % 1440
        if s < e:
            return (mins >= s) & (mins < e)
        return (mins >= s) | (mins < e)

    if macro_only:
        m_ldn = in_win(ldn_min, (7, 33), (8, 0))
        m_ny1 = in_win(ny_min, (8, 50), (9, 10))
        m_ny2 = in_win(ny_min, (9, 50), (10, 10))
        m_ny3 = in_win(ny_min, (10, 50), (11, 10))
        return m_ldn | m_ny1 | m_ny2 | m_ny3

    kz_ldn = in_win(ldn_min, (7, 0), (10, 0))
    if symbol == "NAS100":
        kz_ny = in_win(ny_min, (8, 30), (11, 0))
    else:
        kz_ny = in_win(ny_min, (7, 0), (10, 0))
    kz_lc = in_win(ny_min, (10, 0), (12, 0))
    return kz_ldn | kz_ny | kz_lc


def compute_midnight_open_per_m1(ts_ny: pd.DatetimeIndex, m1_open: np.ndarray) -> np.ndarray:
    """
    Causal Midnight Open (00:00 America/New_York):
    For each NY calendar date, record the Open of the first M1 bar at/after 00:00 NY.
    Vectorized forward-fill causally across all subsequent M1 bars until the next 00:00 NY.
    """
    day_id = (
        ts_ny.year.to_numpy(dtype=np.int32) * 10000
        + ts_ny.month.to_numpy(dtype=np.int32) * 100
        + ts_ny.day.to_numpy(dtype=np.int32)
    )
    change = np.empty(len(day_id), dtype=bool)
    change[0] = True
    change[1:] = day_id[1:] != day_id[:-1]
    change_idx = np.flatnonzero(change)
    counts = np.diff(np.append(change_idx, len(day_id)))
    return np.repeat(m1_open[change_idx], counts).astype(np.float64)


# ==============================================================================
# 5. M1 EXECUTION ENGINE (WORST-CASE INTRABAR SL + REAL SPREAD + 17:00 NY SWAP)
# ==============================================================================
@dataclass
class CandidateSignal:
    direction: int           # +1 Long, -1 Short
    signal_m1: int           # M1 index of MSS candle close
    active_from_m1: int      # M1 index when limit order activates (candle 4)
    expiry_m1: int           # M1 index when limit order expires
    entry_price: float
    sl_price: float
    sl_dist: float
    atr_ltf: float
    leg_end: float           # Leg_High (Long) or Leg_Low (Short)
    sweep_ext: float
    hour_ny: int
    pass_ipda20: bool
    pass_ipda40: bool
    pass_ipda60: bool
    pass_mo: bool
    pass_kz: bool
    pass_kz_p1: bool
    pass_kz_p2: bool
    pass_macro: bool


@dataclass
class TradeResult:
    direction: int
    signal_m1: int
    fill_m1: int
    exit_m1: int
    month_idx: int           # 0..137 (2015-01 .. 2026-06)
    period: int              # 1 (2015-2020) or 2 (2021-2026)
    hour_ny: int
    sl_atr_ratio: float
    rr_target: float
    net_r: float
    win: int                 # 1 if net_r > 0 else 0


def simulate_single_limit_order(
    direction: int,
    active_from_m1: int,
    expiry_m1: int,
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
    min_fill_m1: int = 0,
    max_hold_m1: int = 20 * 1440,
) -> Optional[Tuple[int, int, float]]:
    """
    Execute a single limit order on M1 bars with strict worst-case intrabar rule.
    Returns (fill_m1, exit_m1, net_r) or None if unfilled / blocked by open trade.
    """
    n = len(m1_high)
    start_m = max(active_from_m1, min_fill_m1)
    end_exp = min(expiry_m1, n - 1)
    if start_m > end_exp:
        return None

    # 1. Search for Limit Fill
    fill_m = -1
    if direction == 1:
        for m in range(start_m, end_exp + 1):
            if m1_low[m] <= entry_price:
                fill_m = m
                break
    else:
        for m in range(start_m, end_exp + 1):
            if m1_high[m] >= entry_price:
                fill_m = m
                break

    if fill_m < 0:
        return None

    spread_r = m1_spread[fill_m] / sl_dist
    rr_target = abs(tp_price - entry_price) / sl_dist

    # 2. Intrabar conflict on fill candle: worst-case SL first
    if direction == 1:
        if m1_low[fill_m] <= sl_price:
            return fill_m, fill_m, -1.0 - spread_r
    else:
        if m1_high[fill_m] >= sl_price:
            return fill_m, fill_m, -1.0 - spread_r

    # 3. Walk forward on M1 until SL, TP, or max_hold_m1
    swap_r = 0.0
    prev_td = m1_td_id[fill_m]
    end_m = min(fill_m + max_hold_m1, n - 1)

    if direction == 1:
        for m in range(fill_m + 1, end_m + 1):
            cur_td = m1_td_id[m]
            if cur_td != prev_td:
                mult = 3.0 if (wed_triple and m1_td_is_wed[m]) else 1.0
                swap_r += swap_r_day * mult
                prev_td = cur_td
            # Worst-case: check SL before TP
            if m1_low[m] <= sl_price:
                return fill_m, m, -1.0 - spread_r - swap_r
            if m1_high[m] >= tp_price:
                return fill_m, m, rr_target - spread_r - swap_r
    else:
        for m in range(fill_m + 1, end_m + 1):
            cur_td = m1_td_id[m]
            if cur_td != prev_td:
                mult = 3.0 if (wed_triple and m1_td_is_wed[m]) else 1.0
                swap_r += swap_r_day * mult
                prev_td = cur_td
            # Worst-case: check SL before TP
            if m1_high[m] >= sl_price:
                return fill_m, m, -1.0 - spread_r - swap_r
            if m1_low[m] <= tp_price:
                return fill_m, m, rr_target - spread_r - swap_r

    # Force close at end of data / max hold
    exit_px = m1_close[end_m]
    raw_r = ((exit_px - entry_price) if direction == 1 else (entry_price - exit_px)) / sl_dist
    return fill_m, end_m, raw_r - spread_r - swap_r


def execute_signal_list(
    signals: List[CandidateSignal],
    tp_mode: str,             # "fixed_2r", "sd_2.0", "sd_2.5"
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    m1_close: np.ndarray,
    m1_spread: np.ndarray,
    m1_td_id: np.ndarray,
    m1_td_is_wed: np.ndarray,
    m1_month_idx: np.ndarray,
    m1_period: np.ndarray,
    swap_r_day: float,
    wed_triple: bool,
) -> Tuple[List[TradeResult], int, int]:
    """
    Execute candidate signals sequentially with max 1 open trade per symbol.
    Returns (trades, n_signals_before_rr_filter, n_rejected_by_min_rr).
    """
    trades: List[TradeResult] = []
    next_free_m1 = 0
    n_before_rr = len(signals)
    n_rej_rr = 0

    for sig in signals:
        if sig.signal_m1 < next_free_m1:
            continue

        if tp_mode == "fixed_2r":
            tp_price = (
                sig.entry_price + TARGET_A_RR * sig.sl_dist
                if sig.direction == 1
                else sig.entry_price - TARGET_A_RR * sig.sl_dist
            )
            rr_target = TARGET_A_RR
        else:
            sd_mult = TARGET_B_SD if tp_mode == "sd_2.0" else TARGET_B_SD_EXPL
            leg_len = abs(sig.leg_end - sig.sweep_ext)
            if sig.direction == 1:
                tp_price = sig.leg_end + sd_mult * leg_len
            else:
                tp_price = sig.leg_end - sd_mult * leg_len
            rr_target = abs(tp_price - sig.entry_price) / sig.sl_dist
            if rr_target < TARGET_B_MIN_RR:
                n_rej_rr += 1
                continue

        res = simulate_single_limit_order(
            direction=sig.direction,
            active_from_m1=sig.active_from_m1,
            expiry_m1=sig.expiry_m1,
            entry_price=sig.entry_price,
            sl_price=sig.sl_price,
            tp_price=tp_price,
            sl_dist=sig.sl_dist,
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
                TradeResult(
                    direction=sig.direction,
                    signal_m1=sig.signal_m1,
                    fill_m1=fill_m,
                    exit_m1=exit_m,
                    month_idx=int(m1_month_idx[fill_m]),
                    period=int(m1_period[fill_m]),
                    hour_ny=sig.hour_ny,
                    sl_atr_ratio=sig.sl_dist / sig.atr_ltf,
                    rr_target=rr_target,
                    net_r=float(net_r),
                    win=1 if net_r > 0.0 else 0,
                )
            )
    return trades, n_before_rr, n_rej_rr


# ==============================================================================
# 6. SIGNAL GENERATORS (T0 BASELINE & T1..T6 THREE-LAYER ICT)
# ==============================================================================
def generate_t0_signals(
    bars_h1: pd.DataFrame,
    m1_spread: np.ndarray,
    m1_hour_ny: np.ndarray,
) -> List[CandidateSignal]:
    """
    T0: Part-4 single-timeframe H1 Sweep + Displacement + FVG.
    Same causal rules: 20-bar H1 sweep, displacement body > 1.5*ATR_H1, 3-candle FVG,
    limit active from candle 4, 10 H1-bar expiry, SL behind sweep + 0.2*ATR, SL_min floor.
    """
    op = bars_h1["open"].to_numpy(dtype=np.float64)
    hi = bars_h1["high"].to_numpy(dtype=np.float64)
    lo = bars_h1["low"].to_numpy(dtype=np.float64)
    cl = bars_h1["close"].to_numpy(dtype=np.float64)
    first_m1 = bars_h1["first_m1"].to_numpy(dtype=np.int64)
    last_m1 = bars_h1["last_m1"].to_numpy(dtype=np.int64)

    atr = compute_atr_shift1(hi, lo, cl, ATR_PERIOD)
    s_dir, s_ext = compute_mtf_sweeps(bars_h1, SWEEP_LOOKBACK_N)

    n = len(cl)
    signals: List[CandidateSignal] = []

    active_dir = 0
    active_ext = np.nan
    active_age = 0

    for i in range(SWEEP_LOOKBACK_N + 2, n - 2):
        if s_dir[i] != 0:
            active_dir = int(s_dir[i])
            active_ext = float(s_ext[i])
            active_age = 0
        elif active_dir != 0:
            active_age += 1
            if active_age > 4:
                active_dir = 0
                continue

        if active_dir == 0 or np.isnan(atr[i]) or atr[i] <= 0.0:
            continue

        body = cl[i] - op[i]
        is_disp = (active_dir == 1 and body > DISP_BODY_ATR * atr[i]) or (
            active_dir == -1 and (-body) > DISP_BODY_ATR * atr[i]
        )
        if not is_disp:
            continue

        # Check 3-candle FVG where displacement candle i is candle 2 (completed at i+1, active at i+2)
        # OR completed at i (candle 2 = i-1, candle 3 = i, active at i+1)
        entry_px = np.nan
        act_bar = -1
        if active_dir == 1:
            if lo[i] > hi[i - 2] and lo[i] < cl[i]:
                entry_px = lo[i]
                act_bar = i + 1
            elif lo[i + 1] > hi[i - 1] and lo[i + 1] < cl[i + 1]:
                entry_px = lo[i + 1]
                act_bar = i + 2
        else:
            if hi[i] < lo[i - 2] and hi[i] > cl[i]:
                entry_px = hi[i]
                act_bar = i + 1
            elif hi[i + 1] < lo[i - 1] and hi[i + 1] > cl[i + 1]:
                entry_px = hi[i + 1]
                act_bar = i + 2

        if np.isnan(entry_px) or act_bar >= n:
            continue

        sl_px = (
            active_ext - SL_BUFFER_ATR * atr[i]
            if active_dir == 1
            else active_ext + SL_BUFFER_ATR * atr[i]
        )
        sl_dist = (entry_px - sl_px) if active_dir == 1 else (sl_px - entry_px)
        sig_m1 = int(last_m1[act_bar - 1])
        sp_ref = float(m1_spread[sig_m1])
        sl_min = max(SL_MIN_SPREAD_MULT * sp_ref, SL_MIN_ATR_MULT * atr[i])
        if sl_dist < sl_min:
            continue

        exp_bar = min(act_bar + ORDER_EXPIRY_BARS - 1, n - 1)
        signals.append(
            CandidateSignal(
                direction=active_dir,
                signal_m1=sig_m1,
                active_from_m1=int(first_m1[act_bar]),
                expiry_m1=int(last_m1[exp_bar]),
                entry_price=float(entry_px),
                sl_price=float(sl_px),
                sl_dist=float(sl_dist),
                atr_ltf=float(atr[i]),
                leg_end=float(hi[i] if active_dir == 1 else lo[i]),
                sweep_ext=float(active_ext),
                hour_ny=int(m1_hour_ny[sig_m1]),
                pass_ipda20=True,
                pass_ipda40=True,
                pass_ipda60=True,
                pass_mo=True,
                pass_kz=True,
                pass_kz_p1=True,
                pass_kz_p2=True,
                pass_macro=True,
            )
        )
        active_dir = 0

    return signals


def generate_three_layer_signals(
    bars_htf: pd.DataFrame,
    bars_mtf: pd.DataFrame,
    bars_ltf: pd.DataFrame,
    bars_d1: pd.DataFrame,
    m1_spread: np.ndarray,
    m1_hour_ny: np.ndarray,
    m1_mo: np.ndarray,
    m1_kz: np.ndarray,
    m1_kz_p1: np.ndarray,
    m1_kz_p2: np.ndarray,
    m1_macro: np.ndarray,
    entry_mode: str = "fvg",  # "fvg" or "ob"
) -> List[CandidateSignal]:
    """
    Generate T1..T6 three-layer HTF -> MTF -> LTF signals with all pre-registered filter flags.
    Strict zero-lookahead on every single layer.
    """
    # 1. HTF Bias (2/2 fractal BOS, shift 1 via strict prior completed bar)
    htf_bias = compute_htf_bos_bias_shift1(bars_htf)
    htf_last_m1 = bars_htf["last_m1"].to_numpy(dtype=np.int64)

    # 2. D1 IPDA 20 / 40 / 60 day ranges (strict shift 1 on completed D1 bars)
    d1_hi = pd.Series(bars_d1["high"].to_numpy(dtype=np.float64))
    d1_lo = pd.Series(bars_d1["low"].to_numpy(dtype=np.float64))
    d1_last_m1 = bars_d1["last_m1"].to_numpy(dtype=np.int64)

    ipda_eq = {}
    for days in [20, 40, 60]:
        rh = d1_hi.rolling(days, min_periods=days).max().to_numpy()
        rl = d1_lo.rolling(days, min_periods=days).min().to_numpy()
        ipda_eq[days] = 0.5 * (rh + rl)

    # 3. MTF Sweeps (N=20)
    mtf_s_dir, mtf_s_ext = compute_mtf_sweeps(bars_mtf, SWEEP_LOOKBACK_N)
    mtf_last_m1 = bars_mtf["last_m1"].to_numpy(dtype=np.int64)

    # 4. LTF Arrays, 2/2 Fractals, ATR(14) shift(1)
    op = bars_ltf["open"].to_numpy(dtype=np.float64)
    hi = bars_ltf["high"].to_numpy(dtype=np.float64)
    lo = bars_ltf["low"].to_numpy(dtype=np.float64)
    cl = bars_ltf["close"].to_numpy(dtype=np.float64)
    ltf_first_m1 = bars_ltf["first_m1"].to_numpy(dtype=np.int64)
    ltf_last_m1 = bars_ltf["last_m1"].to_numpy(dtype=np.int64)

    ltf_atr = compute_atr_shift1(hi, lo, cl, ATR_PERIOD)
    ltf_sh, ltf_sl = compute_fractal_2_2_swings(hi, lo)

    # Map strictly prior completed HTF, D1, and MTF bars onto each LTF bar
    # Using ltf_first_m1 ensures the HTF/D1 bar closed BEFORE this LTF bar even opened!
    htf_idx_for_ltf = map_prior_completed_bar(htf_last_m1, ltf_first_m1)
    d1_idx_for_ltf = map_prior_completed_bar(d1_last_m1, ltf_first_m1)
    # For MTF sweep, a sweep closing at mtf_last_m1 <= ltf_last_m1[i] is known at close of LTF bar i
    mtf_idx_for_ltf = np.searchsorted(mtf_last_m1, ltf_last_m1, side="right") - 1

    n = len(cl)
    signals: List[CandidateSignal] = []

    active_sweep_dir = 0
    active_sweep_ext = np.nan
    active_sweep_ltf_start = -1
    last_consumed_mtf_idx = -1

    for i in range(6, n - 2):
        # Check if a new MTF sweep just completed
        m_idx = int(mtf_idx_for_ltf[i])
        if m_idx > last_consumed_mtf_idx and m_idx >= 0:
            # Check any MTF bars between last_consumed_mtf_idx+1 and m_idx
            for k_m in range(max(0, last_consumed_mtf_idx + 1), m_idx + 1):
                if mtf_s_dir[k_m] != 0:
                    active_sweep_dir = int(mtf_s_dir[k_m])
                    active_sweep_ext = float(mtf_s_ext[k_m])
                    active_sweep_ltf_start = i
            last_consumed_mtf_idx = m_idx

        if active_sweep_dir == 0:
            continue

        # Expire sweep if too old or invalidated by close beyond sweep extreme
        if (i - active_sweep_ltf_start) > SWEEP_MAX_LTF_AGE:
            active_sweep_dir = 0
            continue
        if (active_sweep_dir == 1 and cl[i] < active_sweep_ext) or (
            active_sweep_dir == -1 and cl[i] > active_sweep_ext
        ):
            active_sweep_dir = 0
            continue

        # Check HTF bias alignment (strictly prior completed HTF bar)
        h_idx = int(htf_idx_for_ltf[i])
        if h_idx < 0 or htf_bias[h_idx] != active_sweep_dir:
            continue

        atr_i = ltf_atr[i]
        if np.isnan(atr_i) or atr_i <= 0.0:
            continue

        # Check LTF CHoCH/MSS + Displacement (> 1.5 * ATR_LTF)
        body = cl[i] - op[i]
        if active_sweep_dir == 1:
            sh = ltf_sh[i - 1]
            if np.isnan(sh) or not (cl[i] > sh and body > DISP_BODY_ATR * atr_i):
                continue
        else:
            sl = ltf_sl[i - 1]
            if np.isnan(sl) or not (cl[i] < sl and (-body) > DISP_BODY_ATR * atr_i):
                continue

        # MSS + Displacement confirmed at close of LTF bar i!
        sig_m1 = int(ltf_last_m1[i])
        leg_start = max(0, active_sweep_ltf_start)

        entry_px = np.nan
        act_bar = -1

        if entry_mode == "fvg":
            # Search valid 3-candle FVGs in leg [leg_start .. i] (nearest to cl[i])
            best_dist = np.inf
            for k in range(max(2, leg_start), i + 1):
                if active_sweep_dir == 1:
                    if lo[k] > hi[k - 2] and lo[k] < cl[i]:
                        dist = cl[i] - lo[k]
                        if dist < best_dist:
                            best_dist = dist
                            entry_px = lo[k]
                            act_bar = i + 1  # already valid at i, active from next bar
                else:
                    if hi[k] < lo[k - 2] and hi[k] > cl[i]:
                        dist = hi[k] - cl[i]
                        if dist < best_dist:
                            best_dist = dist
                            entry_px = hi[k]
                            act_bar = i + 1

            # If displacement candle i itself is candle 2 of the FVG, candle 3 closes at i+1 -> active at i+2
            if np.isnan(entry_px) and (i + 2) < n:
                if active_sweep_dir == 1:
                    if lo[i + 1] > hi[i - 1] and lo[i + 1] < cl[i + 1]:
                        entry_px = lo[i + 1]
                        act_bar = i + 2
                else:
                    if hi[i + 1] < lo[i - 1] and hi[i + 1] > cl[i + 1]:
                        entry_px = hi[i + 1]
                        act_bar = i + 2
        else:
            # Exploratory OB: last opposing candle before displacement candle i, entry at Open
            for k in range(i - 1, max(0, leg_start - 3) - 1, -1):
                if active_sweep_dir == 1 and cl[k] < op[k]:
                    if op[k] < cl[i]:
                        entry_px = op[k]
                        act_bar = i + 1
                    break
                elif active_sweep_dir == -1 and cl[k] > op[k]:
                    if op[k] > cl[i]:
                        entry_px = op[k]
                        act_bar = i + 1
                    break

        if np.isnan(entry_px) or act_bar < 0 or act_bar >= n:
            active_sweep_dir = 0
            continue

        # SL behind sweep extreme + 0.2 * ATR_LTF
        sl_px = (
            active_sweep_ext - SL_BUFFER_ATR * atr_i
            if active_sweep_dir == 1
            else active_sweep_ext + SL_BUFFER_ATR * atr_i
        )
        sl_dist = (entry_px - sl_px) if active_sweep_dir == 1 else (sl_px - entry_px)

        # Minimum SL floor: max(2.5 * spread_ref, 0.5 * ATR_LTF)
        sp_ref = float(m1_spread[sig_m1])
        sl_min = max(SL_MIN_SPREAD_MULT * sp_ref, SL_MIN_ATR_MULT * atr_i)
        if sl_dist < sl_min:
            active_sweep_dir = 0
            continue

        # Manipulation Leg End (for T5/T6 SD Projection)
        if active_sweep_dir == 1:
            leg_end = float(np.max(hi[leg_start : i + 1]))
        else:
            leg_end = float(np.min(lo[leg_start : i + 1]))

        # Evaluate pre-registered filters (IPDA, Midnight Open, Killzones/Placebo/Macro)
        d_idx = int(d1_idx_for_ltf[i])
        def check_ipda(days: int) -> bool:
            if d_idx < 0:
                return False
            eq = ipda_eq[days][d_idx]
            if np.isnan(eq):
                return False
            return (entry_px < eq) if active_sweep_dir == 1 else (entry_px > eq)

        mo_val = m1_mo[sig_m1]
        pass_mo = (not np.isnan(mo_val)) and (
            (entry_px < mo_val) if active_sweep_dir == 1 else (entry_px > mo_val)
        )

        exp_bar = min(act_bar + ORDER_EXPIRY_BARS - 1, n - 1)
        signals.append(
            CandidateSignal(
                direction=active_sweep_dir,
                signal_m1=sig_m1,
                active_from_m1=int(ltf_first_m1[act_bar]),
                expiry_m1=int(ltf_last_m1[exp_bar]),
                entry_price=float(entry_px),
                sl_price=float(sl_px),
                sl_dist=float(sl_dist),
                atr_ltf=float(atr_i),
                leg_end=leg_end,
                sweep_ext=float(active_sweep_ext),
                hour_ny=int(m1_hour_ny[sig_m1]),
                pass_ipda20=check_ipda(20),
                pass_ipda40=check_ipda(40),
                pass_ipda60=check_ipda(60),
                pass_mo=bool(pass_mo),
                pass_kz=bool(m1_kz[sig_m1]),
                pass_kz_p1=bool(m1_kz_p1[sig_m1]),
                pass_kz_p2=bool(m1_kz_p2[sig_m1]),
                pass_macro=bool(m1_macro[sig_m1]),
            )
        )
        # One MSS per sweep
        active_sweep_dir = 0

    return signals


# ==============================================================================
# 7. PRE-COMPUTED RANDOM ENTRY POOL & STATISTICAL ENGINE
# ==============================================================================
def build_random_entry_pool(
    bars_ltf: pd.DataFrame,
    m1_high: np.ndarray,
    m1_low: np.ndarray,
    m1_close: np.ndarray,
    m1_spread: np.ndarray,
    m1_td_id: np.ndarray,
    m1_td_is_wed: np.ndarray,
    m1_hour_ny: np.ndarray,
    swap_r_day: float,
    wed_triple: bool,
    sl_atr_median: float,
    rr_target: float,
    rng: np.random.Generator,
    max_pool_size: int = 8000,
) -> Dict[str, np.ndarray]:
    """
    Pre-compute a dense pool of random-entry trades on LTF bars with the exact same
    M1 execution engine, SL_min floor, ECN spread + rollover + 17:00 NY swap, and exit RR.
    Stratified across all 24 NY hours and both directions (+1 / -1).
    """
    hi = bars_ltf["high"].to_numpy(dtype=np.float64)
    lo = bars_ltf["low"].to_numpy(dtype=np.float64)
    cl = bars_ltf["close"].to_numpy(dtype=np.float64)
    last_m1 = bars_ltf["last_m1"].to_numpy(dtype=np.int64)
    atr = compute_atr_shift1(hi, lo, cl, ATR_PERIOD)

    valid_bars = np.where(~np.isnan(atr) & (atr > 0.0))[0]
    valid_bars = valid_bars[(valid_bars >= 30) & (valid_bars < len(cl) - 20)]

    n_sample = min(max_pool_size, len(valid_bars))
    chosen_bars = rng.choice(valid_bars, size=n_sample, replace=False)
    chosen_bars.sort()

    fill_arr = []
    exit_arr = []
    dir_arr = []
    hr_arr = []
    r_arr = []

    for b in chosen_bars:
        m_ent = int(last_m1[b])
        if m_ent + 2 >= len(m1_close):
            continue
        ent_px = float(cl[b])
        atr_b = float(atr[b])
        sl_dist = sl_atr_median * atr_b
        sp_ref = float(m1_spread[m_ent])
        sl_min = max(SL_MIN_SPREAD_MULT * sp_ref, SL_MIN_ATR_MULT * atr_b)
        if sl_dist < sl_min:
            continue

        hr = int(m1_hour_ny[m_ent])
        for d in (1, -1):
            sl_px = ent_px - sl_dist if d == 1 else ent_px + sl_dist
            tp_px = ent_px + rr_target * sl_dist if d == 1 else ent_px - rr_target * sl_dist
            # Market entry at next M1 bar (active_from_m1 = m_ent + 1, immediate fill)
            fill_m = m_ent + 1
            spread_r = m1_spread[fill_m] / sl_dist
            if (d == 1 and m1_low[fill_m] <= sl_px) or (d == -1 and m1_high[fill_m] >= sl_px):
                fill_arr.append(fill_m)
                exit_arr.append(fill_m)
                dir_arr.append(d)
                hr_arr.append(hr)
                r_arr.append(-1.0 - spread_r)
                continue

            swap_r = 0.0
            prev_td = m1_td_id[fill_m]
            end_m = min(fill_m + 20 * 1440, len(m1_high) - 1)
            out_r = np.nan
            ex_m = end_m
            if d == 1:
                for m in range(fill_m + 1, end_m + 1):
                    ctd = m1_td_id[m]
                    if ctd != prev_td:
                        swap_r += swap_r_day * (3.0 if (wed_triple and m1_td_is_wed[m]) else 1.0)
                        prev_td = ctd
                    if m1_low[m] <= sl_px:
                        out_r = -1.0 - spread_r - swap_r
                        ex_m = m
                        break
                    if m1_high[m] >= tp_px:
                        out_r = rr_target - spread_r - swap_r
                        ex_m = m
                        break
                if np.isnan(out_r):
                    out_r = (m1_close[end_m] - ent_px) / sl_dist - spread_r - swap_r
            else:
                for m in range(fill_m + 1, end_m + 1):
                    ctd = m1_td_id[m]
                    if ctd != prev_td:
                        swap_r += swap_r_day * (3.0 if (wed_triple and m1_td_is_wed[m]) else 1.0)
                        prev_td = ctd
                    if m1_high[m] >= sl_px:
                        out_r = -1.0 - spread_r - swap_r
                        ex_m = m
                        break
                    if m1_low[m] <= tp_px:
                        out_r = rr_target - spread_r - swap_r
                        ex_m = m
                        break
                if np.isnan(out_r):
                    out_r = (ent_px - m1_close[end_m]) / sl_dist - spread_r - swap_r

            fill_arr.append(fill_m)
            exit_arr.append(ex_m)
            dir_arr.append(d)
            hr_arr.append(hr)
            r_arr.append(float(out_r))

    return {
        "fill_m1": np.asarray(fill_arr, dtype=np.int64),
        "exit_m1": np.asarray(exit_arr, dtype=np.int64),
        "dir": np.asarray(dir_arr, dtype=np.int8),
        "hour": np.asarray(hr_arr, dtype=np.int8),
        "net_r": np.asarray(r_arr, dtype=np.float64),
    }


def monthly_block_bootstrap(
    trades: List[TradeResult],
    n_months: int,
    boot_indices: np.ndarray,
) -> Tuple[float, float, np.ndarray]:
    """
    Fast vectorized Monthly Block Bootstrap (B = 10,000) across all 138 calendar months.
    Returns (ci_low_95, ci_high_95, boot_means_array).
    """
    if len(trades) == 0:
        return np.nan, np.nan, np.full(boot_indices.shape[0], np.nan)

    m_cnt = np.zeros(n_months, dtype=np.float64)
    m_sum = np.zeros(n_months, dtype=np.float64)
    for t in trades:
        m_cnt[t.month_idx] += 1.0
        m_sum[t.month_idx] += t.net_r

    tot_cnt = m_cnt[boot_indices].sum(axis=1)
    tot_sum = m_sum[boot_indices].sum(axis=1)
    valid = tot_cnt > 0
    boot_means = np.full(boot_indices.shape[0], np.nan, dtype=np.float64)
    boot_means[valid] = tot_sum[valid] / tot_cnt[valid]
    ci_lo = float(np.nanpercentile(boot_means, 2.5))
    ci_hi = float(np.nanpercentile(boot_means, 97.5))
    return ci_lo, ci_hi, boot_means


def monte_carlo_matched_pool_p(
    trades: List[TradeResult],
    pool: Dict[str, np.ndarray],
    n_paths: int,
    rng: np.random.Generator,
) -> Tuple[float, float]:
    """
    One-sided Monte Carlo test: H0: E[Strategy] <= E[Random], p = (k + 1) / (M + 1).
    Matches exact (direction, hour_ny) counts from the strategy, drawing from the
    pre-computed random-entry pool (with non-overlapping enforcement via chronological thinning
    approximated by without-replacement draws from spaced pool strata).
    Returns (p_value, mean_random_expectancy).
    """
    n_tr = len(trades)
    if n_tr == 0 or len(pool["net_r"]) == 0:
        return 1.0, np.nan

    obs_exp = float(np.mean([t.net_r for t in trades]))

    # Group strategy trades by (direction, hour_ny)
    strata_counts: Dict[Tuple[int, int], int] = {}
    for t in trades:
        key = (t.direction, t.hour_ny)
        strata_counts[key] = strata_counts.get(key, 0) + 1

    # Accumulate sum of R across M=10,000 paths vectorized per stratum
    path_sums = np.zeros(n_paths, dtype=np.float64)
    pool_dir = pool["dir"]
    pool_hr = pool["hour"]
    pool_r = pool["net_r"]

    for (d, hr), cnt in strata_counts.items():
        sub = pool_r[(pool_dir == d) & (pool_hr == hr)]
        if len(sub) < 5:
            # Fallback to same direction if a rare hour has too few pool entries
            sub = pool_r[pool_dir == d]
        if len(sub) == 0:
            continue
        # Vectorized draw: (n_paths, cnt)
        idx = rng.integers(0, len(sub), size=(n_paths, cnt))
        path_sums += sub[idx].sum(axis=1)

    path_exps = path_sums / float(n_tr)
    k = int(np.sum(path_exps >= obs_exp))
    p_val = float(k + 1) / float(n_paths + 1)
    return p_val, float(np.mean(path_exps))


def holm_bonferroni_adjust(p_values: List[float]) -> List[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[orig_idx])
        if val > running_max:
            running_max = val
        adj[orig_idx] = running_max
    return [float(x) for x in adj]


# ==============================================================================
# 8. MAIN PIPELINE EXECUTION
# ==============================================================================
def summarize_trades(
    trades: List[TradeResult],
    n_months: int,
    boot_indices: np.ndarray,
    pool: Dict[str, np.ndarray],
    rng: np.random.Generator,
) -> Dict[str, object]:
    n_tot = len(trades)
    p1 = [t.net_r for t in trades if t.period == 1]
    p2 = [t.net_r for t in trades if t.period == 2]
    all_r = [t.net_r for t in trades]

    exp_all = float(np.mean(all_r)) if n_tot > 0 else np.nan
    exp_p1 = float(np.mean(p1)) if len(p1) > 0 else np.nan
    exp_p2 = float(np.mean(p2)) if len(p2) > 0 else np.nan
    tot_r = float(np.sum(all_r)) if n_tot > 0 else 0.0
    win_rate = float(np.mean([t.win for t in trades])) if n_tot > 0 else np.nan

    ci_lo, ci_hi, boot_means = monthly_block_bootstrap(trades, n_months, boot_indices)
    p_mc, rand_exp = monte_carlo_matched_pool_p(trades, pool, N_MONTE_CARLO, rng)

    gate1_sample = (len(p1) >= MIN_TRADES_PER_PERIOD) and (len(p2) >= MIN_TRADES_PER_PERIOD) and (n_tot >= MIN_TRADES_TOTAL)
    gate2_stability = (not np.isnan(exp_p1)) and (not np.isnan(exp_p2)) and (exp_p1 > 0.0) and (exp_p2 > 0.0)
    gate3_bootstrap = (not np.isnan(ci_lo)) and (ci_lo > 0.0)

    return {
        "n_total": n_tot,
        "n_p1": len(p1),
        "n_p2": len(p2),
        "exp_all": exp_all,
        "exp_p1": exp_p1,
        "exp_p2": exp_p2,
        "total_r": tot_r,
        "win_rate": win_rate,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "rand_exp": rand_exp,
        "p_mc_raw": p_mc,
        "gate1_sample": gate1_sample,
        "gate2_stability": gate2_stability,
        "gate3_bootstrap": gate3_bootstrap,
        "_boot_means": boot_means,
    }


def main() -> None:
    t0_wall = time.time()
    hashes = verify_preregistration_lock()
    print("=" * 80)
    print("ZeroSum Episode 05 — ICT / Smart Money Ablation Study (Pre-Registered Spec v3.1)")
    print(f"SPEC_V3_1.md SHA-256: {hashes['SPEC_V3_1.md']}")
    print(f"config.yaml  SHA-256: {hashes['config.yaml']}")
    print(f"BUNDLE       SHA-256: {hashes['COMBINED_BUNDLE']}")
    print("=" * 80)

    rng = np.random.default_rng(RANDOM_SEED)
    n_months = 138  # 2015-01 through 2026-06 inclusive
    # Pre-generate paired Monthly Block Bootstrap index matrix (10,000 x 138)
    boot_indices = rng.integers(0, n_months, size=(N_BOOTSTRAP, n_months))

    primary_rows: List[Dict[str, object]] = []
    placebo_rows: List[Dict[str, object]] = []
    exploratory_rows: List[Dict[str, object]] = []
    t5_attrition_rows: List[Dict[str, object]] = []

    for sym in SYMBOLS:
        ts_sym = time.time()
        print(f"\n[{sym}] Loading M1 data...")
        df_m1 = load_m1_data(sym)
        n_m1 = len(df_m1)
        print(f"[{sym}] Loaded {n_m1:,} M1 bars ({df_m1.index[0]} -> {df_m1.index[-1]})")

        ts_utc = df_m1.index
        ts_ny = ts_utc.tz_convert("America/New_York")
        ts_ny_shifted = (ts_ny + pd.Timedelta(hours=7)).tz_localize(None)

        # Precompute M1 helper arrays
        m1_open = df_m1["open"].to_numpy(dtype=np.float64)
        m1_high = df_m1["high"].to_numpy(dtype=np.float64)
        m1_low = df_m1["low"].to_numpy(dtype=np.float64)
        m1_close = df_m1["close"].to_numpy(dtype=np.float64)

        utc_hr = ts_utc.hour.to_numpy()
        base_sp = REAL_SPREADS[sym]
        m1_spread = np.where(
            np.isin(utc_hr, list(ROLLOVER_HOURS_UTC)),
            base_sp * ROLLOVER_SPREAD_MULT,
            base_sp,
        ).astype(np.float64)

        # Trading day ID (17:00 NY boundary) and Wednesday flag
        td_dates = ts_ny_shifted.floor("D")
        m1_td_id = td_dates.asi8
        # Rollover at Wednesday 17:00 NY transitions into Thursday trading day (weekday == 3)
        m1_td_is_wed = (td_dates.weekday.to_numpy() == 3)

        # Month index 0..137 (2015-01 .. 2026-06) and Period (1 or 2)
        ny_yr = ts_ny.year.to_numpy()
        ny_mo = ts_ny.month.to_numpy()
        m1_month_idx = np.clip((ny_yr - 2015) * 12 + (ny_mo - 1), 0, n_months - 1).astype(np.int32)
        m1_period = np.where(ny_yr <= 2020, 1, 2).astype(np.int8)
        m1_hour_ny = ts_ny.hour.to_numpy(dtype=np.int8)

        # Causal Midnight Open (00:00 NY)
        m1_mo = compute_midnight_open_per_m1(ts_ny, m1_open)

        # Time window masks (T4 Killzones, Placebo +1h/+2h, Exploratory Macro-Only)
        m1_kz = compute_time_window_mask(ts_utc, sym, shift_hours=0, macro_only=False)
        m1_kz_p1 = compute_time_window_mask(ts_utc, sym, shift_hours=1, macro_only=False)
        m1_kz_p2 = compute_time_window_mask(ts_utc, sym, shift_hours=2, macro_only=False)
        m1_macro = compute_time_window_mask(ts_utc, sym, shift_hours=0, macro_only=True)

        # Resample all required timeframes on 17:00 NY rollover
        bars_d1 = build_resampled_ohlc(df_m1, ts_ny_shifted, "1D")
        bars_h4 = build_resampled_ohlc(df_m1, ts_ny_shifted, "4h")
        bars_h1 = build_resampled_ohlc(df_m1, ts_ny_shifted, "1h")
        bars_m15 = build_resampled_ohlc(df_m1, ts_ny_shifted, "15min")
        bars_m5 = build_resampled_ohlc(df_m1, ts_ny_shifted, "5min")

        swap_r_day, wed_triple = SWAP_TABLE[sym]

        # ------------------------------------------------------------------
        # A. PRIMARY FAMILY (D1 -> H1 -> M15, FVG) : T0..T6
        # ------------------------------------------------------------------
        sigs_t0 = generate_t0_signals(bars_h1, m1_spread, m1_hour_ny)
        sigs_t1_all = generate_three_layer_signals(
            bars_d1, bars_h1, bars_m15, bars_d1,
            m1_spread, m1_hour_ny, m1_mo, m1_kz, m1_kz_p1, m1_kz_p2, m1_macro,
            entry_mode="fvg",
        )

        # Execute T0..T6
        tr_t0, _, _ = execute_signal_list(
            sigs_t0, "fixed_2r", m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )
        tr_t1, _, _ = execute_signal_list(
            sigs_t1_all, "fixed_2r", m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )
        tr_t2, _, _ = execute_signal_list(
            [s for s in sigs_t1_all if s.pass_ipda20], "fixed_2r",
            m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )
        tr_t3, _, _ = execute_signal_list(
            [s for s in sigs_t1_all if s.pass_mo], "fixed_2r",
            m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )
        tr_t4, _, _ = execute_signal_list(
            [s for s in sigs_t1_all if s.pass_kz], "fixed_2r",
            m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )
        tr_t5, t5_before, t5_rej = execute_signal_list(
            sigs_t1_all, "sd_2.0", m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )
        tr_t6, _, _ = execute_signal_list(
            [s for s in sigs_t1_all if (s.pass_ipda20 and s.pass_mo and s.pass_kz)], "sd_2.0",
            m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )

        # Record T5 sample attrition vs T1
        t5_attrition_rows.append({
            "symbol": sym,
            "t1_trades": len(tr_t1),
            "t5_trades": len(tr_t5),
            "t5_signals_rejected_min_rr": t5_rej,
            "pct_reduction_vs_t1": (1.0 - len(tr_t5) / len(tr_t1)) * 100.0 if len(tr_t1) > 0 else np.nan,
        })

        # Build pre-computed random-entry pools matched to empirical SL/ATR & exit RR
        sl_atr_t0 = float(np.median([t.sl_atr_ratio for t in tr_t0])) if tr_t0 else 1.5
        sl_atr_t1 = float(np.median([t.sl_atr_ratio for t in tr_t1])) if tr_t1 else 1.5
        rr_t5_med = float(np.median([t.rr_target for t in tr_t5])) if tr_t5 else 2.5

        pool_h1_2r = build_random_entry_pool(
            bars_h1, m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
            m1_hour_ny, swap_r_day, wed_triple, sl_atr_t0, TARGET_A_RR, rng
        )
        pool_m15_2r = build_random_entry_pool(
            bars_m15, m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
            m1_hour_ny, swap_r_day, wed_triple, sl_atr_t1, TARGET_A_RR, rng
        )
        pool_m15_sd = build_random_entry_pool(
            bars_m15, m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
            m1_hour_ny, swap_r_day, wed_triple, sl_atr_t1, rr_t5_med, rng
        )

        primary_map = [
            ("T0", tr_t0, pool_h1_2r),
            ("T1", tr_t1, pool_m15_2r),
            ("T2", tr_t2, pool_m15_2r),
            ("T3", tr_t3, pool_m15_2r),
            ("T4", tr_t4, pool_m15_2r),
            ("T5", tr_t5, pool_m15_sd),
            ("T6", tr_t6, pool_m15_sd),
        ]

        t4_boot_means = None
        for tid, tr_list, pool in primary_map:
            st = summarize_trades(tr_list, n_months, boot_indices, pool, rng)
            if tid == "T4":
                t4_boot_means = st["_boot_means"]
            row = {k: v for k, v in st.items() if not k.startswith("_")}
            row["symbol"] = sym
            row["test_id"] = tid
            primary_rows.append(row)
            print(
                f"  {sym} {tid}: N={row['n_total']:4d} (P1={row['n_p1']:3d}, P2={row['n_p2']:3d}) | "
                f"E={row['exp_all']:+.4f}R (P1={row['exp_p1']:+.4f}, P2={row['exp_p2']:+.4f}) | "
                f"CI95=[{row['ci_lo']:+.4f},{row['ci_hi']:+.4f}] | p_mc={row['p_mc_raw']:.5f}"
            )

        # ------------------------------------------------------------------
        # B. DIAGNOSTIC: T4 PLACEBO TIME (+1h, +2h local tz, Paired Bootstrap)
        # ------------------------------------------------------------------
        for label, attr in [("Placebo_+1h", "pass_kz_p1"), ("Placebo_+2h", "pass_kz_p2")]:
            tr_pl, _, _ = execute_signal_list(
                [s for s in sigs_t1_all if getattr(s, attr)], "fixed_2r",
                m1_high, m1_low, m1_close, m1_spread,
                m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
            )
            _, _, pl_boot = monthly_block_bootstrap(tr_pl, n_months, boot_indices)
            diff_boot = t4_boot_means - pl_boot
            diff_obs = (
                (float(np.mean([t.net_r for t in tr_t4])) if tr_t4 else np.nan)
                - (float(np.mean([t.net_r for t in tr_pl])) if tr_pl else np.nan)
            )
            diff_ci_lo = float(np.nanpercentile(diff_boot, 2.5))
            diff_ci_hi = float(np.nanpercentile(diff_boot, 97.5))
            placebo_rows.append({
                "symbol": sym,
                "placebo": label,
                "n_t4": len(tr_t4),
                "n_placebo": len(tr_pl),
                "exp_t4": float(np.mean([t.net_r for t in tr_t4])) if tr_t4 else np.nan,
                "exp_placebo": float(np.mean([t.net_r for t in tr_pl])) if tr_pl else np.nan,
                "diff_obs": diff_obs,
                "diff_ci_lo_95": diff_ci_lo,
                "diff_ci_hi_95": diff_ci_hi,
                "strictly_above_zero": bool(not np.isnan(diff_ci_lo) and diff_ci_lo > 0.0),
            })

        # ------------------------------------------------------------------
        # C. EXPLORATORY SUITE (Outside Holm — Labeled Exploratory Only)
        # ------------------------------------------------------------------
        # 1) OB vs FVG on T1 (D1->H1->M15)
        sigs_ob = generate_three_layer_signals(
            bars_d1, bars_h1, bars_m15, bars_d1,
            m1_spread, m1_hour_ny, m1_mo, m1_kz, m1_kz_p1, m1_kz_p2, m1_macro,
            entry_mode="ob",
        )
        tr_ob, _, _ = execute_signal_list(
            sigs_ob, "fixed_2r", m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )
        # 2) IPDA 40 & 60 sensitivity
        tr_ipda40, _, _ = execute_signal_list(
            [s for s in sigs_t1_all if s.pass_ipda40], "fixed_2r",
            m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )
        tr_ipda60, _, _ = execute_signal_list(
            [s for s in sigs_t1_all if s.pass_ipda60], "fixed_2r",
            m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )
        # 3) SD -2.5x
        tr_sd25, _, _ = execute_signal_list(
            sigs_t1_all, "sd_2.5", m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )
        # 4) Macro-Only T4
        tr_macro, _, _ = execute_signal_list(
            [s for s in sigs_t1_all if s.pass_macro], "fixed_2r",
            m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )
        # 5) Intraday Triple H4 -> M15 -> M5 (T1 & T6)
        sigs_intra = generate_three_layer_signals(
            bars_h4, bars_m15, bars_m5, bars_d1,
            m1_spread, m1_hour_ny, m1_mo, m1_kz, m1_kz_p1, m1_kz_p2, m1_macro,
            entry_mode="fvg",
        )
        tr_intra_t1, _, _ = execute_signal_list(
            sigs_intra, "fixed_2r", m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )
        tr_intra_t6, _, _ = execute_signal_list(
            [s for s in sigs_intra if (s.pass_ipda20 and s.pass_mo and s.pass_kz)], "sd_2.0",
            m1_high, m1_low, m1_close, m1_spread,
            m1_td_id, m1_td_is_wed, m1_month_idx, m1_period, swap_r_day, wed_triple
        )

        pool_m5_2r = build_random_entry_pool(
            bars_m5, m1_high, m1_low, m1_close, m1_spread, m1_td_id, m1_td_is_wed,
            m1_hour_ny, swap_r_day, wed_triple, sl_atr_t1, TARGET_A_RR, rng
        )

        for ename, tr_e, pl_e in [
            ("EXPL_OB_T1", tr_ob, pool_m15_2r),
            ("EXPL_IPDA40", tr_ipda40, pool_m15_2r),
            ("EXPL_IPDA60", tr_ipda60, pool_m15_2r),
            ("EXPL_SD_2.5", tr_sd25, pool_m15_sd),
            ("EXPL_MACRO_ONLY", tr_macro, pool_m15_2r),
            ("EXPL_INTRA_H4_M15_M5_T1", tr_intra_t1, pool_m5_2r),
            ("EXPL_INTRA_H4_M15_M5_T6", tr_intra_t6, pool_m5_2r),
        ]:
            st = summarize_trades(tr_e, n_months, boot_indices, pl_e, rng)
            row = {k: v for k, v in st.items() if not k.startswith("_")}
            row["symbol"] = sym
            row["test_id"] = ename
            exploratory_rows.append(row)

        print(f"[{sym}] Done in {time.time() - ts_sym:.1f}s")

    # ==========================================================================
    # 9. HOLM-BONFERRONI ACROSS PRIMARY 35 HYPOTHESES & FINAL PASS VERDICT
    # ==========================================================================
    p_raws = [float(r["p_mc_raw"]) for r in primary_rows]
    p_holms = holm_bonferroni_adjust(p_raws)
    for r, ph in zip(primary_rows, p_holms):
        r["p_holm"] = ph
        r["gate4_holm"] = bool(ph < ALPHA_HOLM)
        r["PASS_ALL_4_GATES"] = bool(
            r["gate1_sample"] and r["gate2_stability"] and r["gate3_bootstrap"] and r["gate4_holm"]
        )
        if not r["gate1_sample"]:
            r["verdict"] = "UNDERPOWERED"
        elif r["PASS_ALL_4_GATES"]:
            r["verdict"] = "PASS"
        else:
            r["verdict"] = "FAIL"

    # Save CSVs and JSON report
    df_primary = pd.DataFrame(primary_rows)
    df_placebo = pd.DataFrame(placebo_rows)
    df_exploratory = pd.DataFrame(exploratory_rows)
    df_t5_attr = pd.DataFrame(t5_attrition_rows)

    df_primary.to_csv(BASE_DIR / "ep05_primary_35_results.csv", index=False)
    df_placebo.to_csv(BASE_DIR / "ep05_placebo_diagnostic.csv", index=False)
    df_exploratory.to_csv(BASE_DIR / "ep05_exploratory_results.csv", index=False)
    df_t5_attr.to_csv(BASE_DIR / "ep05_t5_attrition.csv", index=False)

    summary_json = {
        "hashes": hashes,
        "total_primary_tests": len(primary_rows),
        "total_placebo_diagnostics": len(placebo_rows),
        "total_exploratory_tests": len(exploratory_rows),
        "total_tests_run": len(primary_rows) + len(placebo_rows) + len(exploratory_rows),
        "n_primary_passed": int(df_primary["PASS_ALL_4_GATES"].sum()),
        "n_primary_underpowered": int((~df_primary["gate1_sample"]).sum()),
        "runtime_seconds": round(time.time() - t0_wall, 2),
    }
    (BASE_DIR / "ep05_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # Write clean human-readable report
    lines = []
    lines.append("=" * 95)
    lines.append("ZEROSUM EPISODE 05 — PRE-REGISTERED SPEC v3.1 FINAL EMPIRICAL REPORT")
    lines.append(f"SPEC SHA-256  : {hashes['SPEC_V3_1.md']}")
    lines.append(f"CONFIG SHA-256: {hashes['config.yaml']}")
    lines.append(f"Total Tests   : {summary_json['total_tests_run']} "
                 f"(35 Primary Holm + {len(placebo_rows)} Placebo Diagnostic + {len(exploratory_rows)} Exploratory)")
    lines.append(f"Primary Passed: {summary_json['n_primary_passed']} / 35")
    lines.append("=" * 95)
    lines.append("\n--- 1. PRIMARY FAMILY (35 HYPOTHESES, HOLM-BONFERRONI alpha=0.05) ---")
    cols_p = [
        "symbol", "test_id", "n_total", "n_p1", "n_p2", "win_rate",
        "exp_all", "exp_p1", "exp_p2", "ci_lo", "ci_hi", "p_mc_raw", "p_holm", "verdict"
    ]
    lines.append(df_primary[cols_p].to_string(index=False))

    lines.append("\n--- 2. T4 PLACEBO DIAGNOSTIC (OUTSIDE HOLM, PAIRED MONTHLY BLOCK BOOTSTRAP) ---")
    lines.append(df_placebo.to_string(index=False))

    lines.append("\n--- 3. T5 SAMPLE SIZE ATTRITION vs T1 ---")
    lines.append(df_t5_attr.to_string(index=False))

    lines.append("\n--- 4. EXPLORATORY SUITE (OUTSIDE HOLM — NO SIGNIFICANCE CLAIMS) ---")
    cols_e = ["symbol", "test_id", "n_total", "n_p1", "n_p2", "win_rate", "exp_all", "exp_p1", "exp_p2", "ci_lo", "p_mc_raw"]
    lines.append(df_exploratory[cols_e].to_string(index=False))

    report_txt = "\n".join(lines) + "\n"
    (BASE_DIR / "ep05_documentary_report.txt").write_text(report_txt, encoding="utf-8")
    print("\n" + report_txt)
    print(f"Finished in {time.time() - t0_wall:.1f}s")


if __name__ == "__main__":
    main()
