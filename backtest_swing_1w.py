import io
import os
import pandas as pd
import numpy as np
import requests
import yfinance as yf

# ==========================================
# CONFIGURATION (Exact Same VDU Scanner Logic)
# ==========================================
NSE_EQUITY_URLS = [
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
]
SIGNAL_DAYS = 30                 # Test 30 trading days of EOD signals
HOLD_DAYS = 5                    # 1 Week = 5 trading days forward window
TOP_N_PER_DAY = 3                # Top 3 EOD picks per day
WATCHLIST_CAP = 40               # Full EOD watchlist cap per day

# Exact EOD Pre-Breakout Filters from vdu_breakout_scanner.py
MIN_PRICE = 20.0
MIN_AVG_VOL_20D = 10_000
MAX_AVG_VOL_20D = 500_000
MIN_LAST_DAY_VOL = 2_000
VDU_RATIO_MAX = 0.40
LAST_DAY_VOL_MAX = 0.45
MAX_5D_RANGE_PCT = 8.0
DMA50_MIN_DIST = -15.0
DMA50_MAX_DIST = 5.0

# Swing Risk Management Simulation (Day-by-Day Check)
STOP_LOSS_PCT = -5.0             # -5% stop-loss from entry
TARGET_10_PCT = 10.0             # +10% swing target
TARGET_15_PCT = 15.0             # +15% swing target

BATCH_SIZE = 100


def fetch_nse_symbols() -> list[str]:
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = None
    last_err = None
    for url in NSE_EQUITY_URLS:
        try:
            r = requests.get(url, headers=headers, timeout=25)
            r.raise_for_status()
            resp = r
            break
        except Exception as e:
            last_err = e
    if resp is None:
        raise RuntimeError(f"Failed to download NSE EQUITY_L.csv: {last_err}")

    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = [c.strip().upper() for c in df.columns]
    if "SERIES" in df.columns:
        df = df[df["SERIES"].str.strip() == "EQ"]
    return [f"{s.strip()}.NS" for s in df["SYMBOL"].dropna().unique()]


def extract_ticker_df(data: pd.DataFrame, sym: str, total_syms: int) -> pd.DataFrame:
    if data is None or data.empty:
        return pd.DataFrame()
    if total_syms == 1:
        return data
    if isinstance(data.columns, pd.MultiIndex):
        if sym in data.columns.get_level_values(0):
            return data[sym]
        return pd.DataFrame()
    return data


def simulate_swing_trade(fwd_df: pd.DataFrame, entry_price: float, target_pct: float, sl_pct: float) -> tuple[str, float]:
    """
    Day-by-day realistic swing simulation over HOLD_DAYS (1 week).
    Conservative tie-breaker: if both SL and Target hit on the same candle, assumes SL hit first.
    """
    target_px = entry_price * (1.0 + target_pct / 100.0)
    sl_px = entry_price * (1.0 + sl_pct / 100.0)

    for _, row in fwd_df.iterrows():
        low = float(row["Low"])
        high = float(row["High"])
        if low <= sl_px:
            return "SL_HIT", sl_pct
        if high >= target_px:
            return "TARGET_HIT", target_pct

    # Neither hit within 5 trading days -> exit at Day 5 Close
    final_close = float(fwd_df["Close"].iloc[-1])
    pnl = round(((final_close - entry_price) / entry_price) * 100.0, 2)
    return ("TIME_EXIT_WIN" if pnl > 0 else "TIME_EXIT_LOSS"), pnl


def run_1week_backtest():
    symbols = fetch_nse_symbols()
    print(f"Backtesting {len(symbols)} NSE EQ stocks over {SIGNAL_DAYS} signal days (1-Week / {HOLD_DAYS}-day forward window)...")

    daily_signals = {}

    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        try:
            data = yf.download(
                batch,
                period="6mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception:
            continue

        for sym in batch:
            try:
                df = extract_ticker_df(data, sym, len(batch))
                df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
                if len(df) < 55 + SIGNAL_DAYS + HOLD_DAYS:
                    continue

                df["Vol20"] = df["Volume"].rolling(20).mean()
                df["Vol5"] = df["Volume"].rolling(5).mean()
                df["DMA50"] = df["Close"].rolling(50).mean()
                df["High5D"] = df["High"].rolling(5).max()
                df["Low5D"] = df["Low"].rolling(5).min()

                # Stop HOLD_DAYS before the end so every signal has a full 5-day forward window
                end_idx = len(df) - HOLD_DAYS
                start_idx = end_idx - SIGNAL_DAYS

                for idx in range(start_idx, end_idx):
                    sig = df.iloc[idx]  # EOD Signal Day (Day 0)
                    dt_str = df.index[idx].strftime("%Y-%m-%d")

                    close = float(sig["Close"])
                    vol20 = float(sig["Vol20"])
                    last_vol = float(sig["Volume"])

                    if close < MIN_PRICE or not (MIN_AVG_VOL_20D <= vol20 <= MAX_AVG_VOL_20D):
                        continue
                    if last_vol < MIN_LAST_DAY_VOL:
                        continue

                    vdu_ratio = float(sig["Vol5"]) / vol20
                    last_vol_ratio = last_vol / vol20
                    if vdu_ratio > VDU_RATIO_MAX or last_vol_ratio > LAST_DAY_VOL_MAX:
                        continue

                    high_5d = float(sig["High5D"])
                    low_5d = float(sig["Low5D"])
                    range_5d_pct = ((high_5d - low_5d) / close) * 100.0
                    if range_5d_pct > MAX_5D_RANGE_PCT:
                        continue

                    dma_50 = float(sig["DMA50"])
                    dma_dist = ((close - dma_50) / dma_50) * 100.0
                    if not (DMA50_MIN_DIST <= dma_dist <= DMA50_MAX_DIST):
                        continue

                    score = round((1.0 - vdu_ratio) * 60.0 + (1.0 - range_5d_pct / MAX_5D_RANGE_PCT) * 40.0, 2)

                    # Forward 1-Week Window: Day +1 to Day +5
                    fwd = df.iloc[idx + 1 : idx + 1 + HOLD_DAYS]
                    if len(fwd) < HOLD_DAYS:
                        continue

                    # Track A: Enter at Next Day Open (Day +1 Open)
                    entry_open = float(fwd["Open"].iloc[0])
                    if entry_open <= 0:
                        continue

                    max_high_5d = float(fwd["High"].max())
                    min_low_5d = float(fwd["Low"].min())
                    day5_close = float(fwd["Close"].iloc[-1])

                    max_gain_pct = round(((max_high_5d - entry_open) / entry_open) * 100.0, 2)
                    max_dd_pct = round(((min_low_5d - entry_open) / entry_open) * 100.0, 2)
                    day5_ret_pct = round(((day5_close - entry_open) / entry_open) * 100.0, 2)

                    peak_day = int(np.argmax(fwd["High"].values)) + 1

                    # Realistic SL/Target simulations from Day +1 Open
                    st10, pnl10 = simulate_swing_trade(fwd, entry_open, TARGET_10_PCT, STOP_LOSS_PCT)
                    st15, pnl15 = simulate_swing_trade(fwd, entry_open, TARGET_15_PCT, STOP_LOSS_PCT)

                    # Track B: Breakout Triggered Anytime Within Days 1..5
                    triggered_in_week = False
                    trigger_day = None
                    trigger_max_gain = None
                    trigger_day5_ret = None

                    for d_i in range(len(fwd)):
                        bar = fwd.iloc[d_i]
                        prev_c = float(df.iloc[idx + d_i]["Close"])
                        open_gap = ((float(bar["Open"]) - prev_c) / prev_c) * 100.0
                        if (
                            float(bar["High"]) > high_5d
                            and float(bar["Volume"]) >= 1.5 * vol20
                            and open_gap <= 3.0
                        ):
                            triggered_in_week = True
                            trigger_day = d_i + 1
                            brk_entry = max(float(bar["Open"]), high_5d * 1.01)
                            rem_fwd = fwd.iloc[d_i:]
                            trigger_max_gain = round(((float(rem_fwd["High"].max()) - brk_entry) / brk_entry) * 100.0, 2)
                            trigger_day5_ret = round(((day5_close - brk_entry) / brk_entry) * 100.0, 2)
                            break

                    daily_signals.setdefault(dt_str, []).append({
                        "signal_date": dt_str,
                        "symbol": sym.replace(".NS", ""),
                        "score": score,
                        "eod_close": round(close, 2),
                        "breakout_level": round(high_5d, 2),
                        "next_open_entry": round(entry_open, 2),
                        "max_gain_1w_pct": max_gain_pct,
                        "max_dd_1w_pct": max_dd_pct,
                        "day5_close_ret_pct": day5_ret_pct,
                        "peak_day": peak_day,
                        "sim_10pct_status": st10,
                        "sim_10pct_pnl": pnl10,
                        "sim_15pct_status": st15,
                        "sim_15pct_pnl": pnl15,
                        "triggered_in_week": triggered_in_week,
                        "trigger_day": trigger_day,
                        "trigger_max_gain_pct": trigger_max_gain,
                        "trigger_day5_ret_pct": trigger_day5_ret,
                    })
            except Exception:
                continue

    top3_rows = []
    all40_rows = []

    for dt, rows in sorted(daily_signals.items()):
        rows.sort(key=lambda x: x["score"], reverse=True)
        wl = rows[:WATCHLIST_CAP]
        all40_rows.extend(wl)
        top3_rows.extend(wl[:TOP_N_PER_DAY])

    def print_report(title: str, rows: list[dict], csv_name: str):
        df_r = pd.DataFrame(rows)
        print(f"\n================ {title} ================")
        if df_r.empty:
            print("No signals found.")
            return

        n = len(df_r)
        print(f"Total EOD Signals ({SIGNAL_DAYS} days): {n}")
        print(f"  Positive at Day-5 Close (> 0%)  : {(df_r['day5_close_ret_pct'] > 0).sum():4d} ({(df_r['day5_close_ret_pct'] > 0).mean()*100:5.1f}%)")
        print(f"  Negative at Day-5 Close (<= 0%) : {(df_r['day5_close_ret_pct'] <= 0).sum():4d} ({(df_r['day5_close_ret_pct'] <= 0).mean()*100:5.1f}%)")
        print(f"  Hit >=  5% High within 1 Week   : {(df_r['max_gain_1w_pct'] >= 5).sum():4d} ({(df_r['max_gain_1w_pct'] >= 5).mean()*100:5.1f}%)")
        print(f"  Hit >= 10% High within 1 Week   : {(df_r['max_gain_1w_pct'] >= 10).sum():4d} ({(df_r['max_gain_1w_pct'] >= 10).mean()*100:5.1f}%)")
        print(f"  Hit >= 15% High within 1 Week   : {(df_r['max_gain_1w_pct'] >= 15).sum():4d} ({(df_r['max_gain_1w_pct'] >= 15).mean()*100:5.1f}%)")
        print(f"  Hit >= 20% High within 1 Week   : {(df_r['max_gain_1w_pct'] >= 20).sum():4d} ({(df_r['max_gain_1w_pct'] >= 20).mean()*100:5.1f}%)")
        print(f"  Avg Max 1-Week Gain (from Open) : +{df_r['max_gain_1w_pct'].mean():.2f}%")
        print(f"  Avg Max 1-Week Drawdown         : {df_r['max_dd_1w_pct'].mean():.2f}%")
        print(f"  Avg Day-5 Closing Return        : {df_r['day5_close_ret_pct'].mean():+.2f}%")

        # Realistic SL/Target Simulation
        t10_hits = (df_r["sim_10pct_status"] == "TARGET_HIT").sum()
        t10_sl = (df_r["sim_10pct_status"] == "SL_HIT").sum()
        t10_win = (df_r["sim_10pct_pnl"] > 0).sum()
        print(f"\n  [Swing Sim: +10% Target / -5% SL over 5 Days]")
        print(f"    Target Hit (+10%): {t10_hits:3d} ({t10_hits/n*100:5.1f}%) | SL Hit (-5%): {t10_sl:3d} ({t10_sl/n*100:5.1f}%)")
        print(f"    Overall Positive Trades: {t10_win}/{n} ({t10_win/n*100:5.1f}%) | Avg Net P&L/Trade: {df_r['sim_10pct_pnl'].mean():+.2f}%")

        # Track B: Breakout-Confirmed within the week
        trig = df_r[df_r["triggered_in_week"] == True]
        if not trig.empty:
            tn = len(trig)
            print(f"\n  [Breakout Confirmed Within Days 1-5 -> Held to Day 5]")
            print(f"    Triggered Stocks         : {tn} ({tn/n*100:5.1f}% of watchlist)")
            print(f"    Positive at Day-5 Close  : {(trig['trigger_day5_ret_pct'] > 0).sum():3d} ({(trig['trigger_day5_ret_pct'] > 0).mean()*100:5.1f}%)")
            print(f"    Hit >= 10% From Breakout : {(trig['trigger_max_gain_pct'] >= 10).sum():3d} ({(trig['trigger_max_gain_pct'] >= 10).mean()*100:5.1f}%)")
            print(f"    Avg Max Gain From Entry  : +{trig['trigger_max_gain_pct'].mean():.2f}%")
            print(f"    Avg Day-5 Return         : {trig['trigger_day5_ret_pct'].mean():+.2f}%")

        df_r.to_csv(csv_name, index=False)
        print(f"  Saved detailed CSV -> {csv_name}")

    print_report("1-WEEK SWING: EOD TOP 3 PER DAY", top3_rows, "swing_1w_top3.csv")
    print_report("1-WEEK SWING: FULL EOD WATCHLIST (UP TO 40/DAY)", all40_rows, "swing_1w_all40.csv")


if __name__ == "__main__":
    run_1week_backtest()
