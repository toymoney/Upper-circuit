import io
import pandas as pd
import numpy as np
import requests
import yfinance as yf

NSE_EQUITY_CSV = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
LOOKBACK_DAYS = 30
MIN_PRICE = 20.0
MIN_AVG_VOL = 10_000
MAX_AVG_VOL = 500_000
BATCH_SIZE = 100
TOP_N_PER_DAY = 3


def fetch_nse_symbols() -> list[str]:
    resp = requests.get(NSE_EQUITY_CSV, headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = [c.strip().upper() for c in df.columns]
    if "SERIES" in df.columns:
        df = df[df["SERIES"].str.strip() == "EQ"]
    return [f"{s.strip()}.NS" for s in df["SYMBOL"].dropna().unique()]


def run_backtest():
    symbols = fetch_nse_symbols()
    print(f"Backtesting {len(symbols)} NSE EQ stocks over the last {LOOKBACK_DAYS} trading days...")

    # Store alerts by date so we can enforce Top 3 / day cap
    vdu_daily = {}
    big3_daily = {}

    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        try:
            data = yf.download(
                batch, period="6mo", interval="1d", group_by="ticker",
                auto_adjust=True, threads=True, progress=False
            )
        except Exception:
            continue

        for sym in batch:
            try:
                df = data[sym] if len(batch) > 1 else data
                df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
                if len(df) < 65:
                    continue

                df["PrevClose"] = df["Close"].shift(1)
                df["RetPct"] = (df["Close"] - df["PrevClose"]) / df["PrevClose"] * 100
                df["Vol20"] = df["Volume"].rolling(20).mean()
                df["Vol5"] = df["Volume"].rolling(5).mean()
                df["DMA50"] = df["Close"].rolling(50).mean()
                df["EMA10"] = df["Close"].ewm(span=10, adjust=False).mean()
                df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
                df["High5D"] = df["High"].rolling(5).max()
                df["Low5D"] = df["Low"].rolling(5).min()
                df["High52W"] = df["High"].rolling(250, min_periods=60).max()

                start_idx = len(df) - LOOKBACK_DAYS
                for idx in range(start_idx, len(df)):
                    prev = df.iloc[idx - 1]   # Day -1 (EOD scan)
                    curr = df.iloc[idx]       # Day 0  (Next-day live session)
                    dt_str = df.index[idx].strftime("%Y-%m-%d")

                    close = float(prev["Close"])
                    vol20 = float(prev["Vol20"])
                    if close < MIN_PRICE or not (MIN_AVG_VOL <= vol20 <= MAX_AVG_VOL):
                        continue
                    if float(prev["Volume"]) < 2000:
                        continue

                    breakout_lvl = float(prev["High5D"])
                    # Next-day confirmation: broke 5D high + intraday high >= +3% + day vol >= 1.5x avg
                    day_high_pct = (float(curr["High"]) - close) / close * 100
                    day_close_pct = (float(curr["Close"]) - close) / close * 100
                    day_vol_mult = float(curr["Volume"]) / vol20
                    confirmed = (
                        float(curr["High"]) > breakout_lvl
                        and day_high_pct >= 3.0
                        and day_vol_mult >= 1.5
                    )

                    # --- STRATEGY 1: Current vdu_breakout_scanner.py ---
                    vdu_ratio = float(prev["Vol5"]) / vol20
                    last_vol_ratio = float(prev["Volume"]) / vol20
                    range_5d_pct = (float(prev["High5D"]) - float(prev["Low5D"])) / close * 100
                    dma_dist = (close - float(prev["DMA50"])) / float(prev["DMA50"]) * 100

                    if (
                        vdu_ratio <= 0.40
                        and last_vol_ratio <= 0.45
                        and range_5d_pct <= 8.0
                        and -15.0 <= dma_dist <= 5.0
                    ):
                        score = (1 - vdu_ratio) * 60 + (1 - range_5d_pct / 8.0) * 40
                        vdu_daily.setdefault(dt_str, []).append({
                            "date": dt_str, "symbol": sym.replace(".NS", ""),
                            "score": score, "vol_mult": day_vol_mult,
                            "confirmed": confirmed,
                            "high_pct": round(day_high_pct, 2),
                            "close_pct": round(day_close_pct, 2),
                        })

                    # --- STRATEGY 2: Upgraded Big-3 (Beaten Down + MA Pinch + Pocket Pivot) ---
                    dist_52w = (close - float(prev["High52W"])) / float(prev["High52W"]) * 100
                    ma_pinch = abs(float(prev["EMA10"]) - float(prev["EMA20"])) / close * 100
                    prior_5 = df.iloc[idx - 5 : idx]
                    prior_10_down = df.iloc[idx - 15 : idx - 5]
                    max_down_vol = prior_10_down.loc[prior_10_down["RetPct"] < 0, "Volume"].max()
                    max_down_vol = 0 if pd.isna(max_down_vol) else max_down_vol
                    pocket_pivot = bool(((prior_5["RetPct"] > 0) & (prior_5["Volume"] > max_down_vol)).any())

                    if dist_52w <= -25.0 and ma_pinch < 3.0 and pocket_pivot:
                        score = (3.0 - ma_pinch) * 20 + abs(dist_52w)
                        big3_daily.setdefault(dt_str, []).append({
                            "date": dt_str, "symbol": sym.replace(".NS", ""),
                            "score": score, "vol_mult": day_vol_mult,
                            "confirmed": confirmed,
                            "high_pct": round(day_high_pct, 2),
                            "close_pct": round(day_close_pct, 2),
                        })
            except Exception:
                continue

    def summarize(name: str, daily_dict: dict):
        all_watchlist = []
        confirmed_alerts = []
        for dt, rows in sorted(daily_dict.items()):
            # Keep top 40 EOD watchlist per day
            rows.sort(key=lambda x: x["score"], reverse=True)
            wl = rows[:40]
            all_watchlist.extend(wl)
            # Live confirmed alerts (capped at Top 3 per day by volume multiple)
            conf = [r for r in wl if r["confirmed"]]
            conf.sort(key=lambda x: x["vol_mult"], reverse=True)
            confirmed_alerts.extend(conf[:TOP_N_PER_DAY])

        df_wl = pd.DataFrame(all_watchlist)
        df_al = pd.DataFrame(confirmed_alerts)
        print(f"\n================ {name} ================")
        print(f"Total EOD Watchlist Stocks (30 days): {len(df_wl)}")
        if df_al.empty:
            print("Total Confirmed Live Alerts (Top 3/day): 0")
            return

        n = len(df_al)
        print(f"Total Confirmed Live Alerts (Top 3/day): {n}")
        print(f"  Hit >=  5% Intraday High : {(df_al['high_pct'] >= 5).sum():3d} ({(df_al['high_pct'] >= 5).mean()*100:5.1f}%)")
        print(f"  Hit >=  8% Intraday High : {(df_al['high_pct'] >= 8).sum():3d} ({(df_al['high_pct'] >= 8).mean()*100:5.1f}%)")
        print(f"  Hit >= 10% Intraday High : {(df_al['high_pct'] >= 10).sum():3d} ({(df_al['high_pct'] >= 10).mean()*100:5.1f}%)")
        print(f"  Hit >= 15% Intraday High : {(df_al['high_pct'] >= 15).sum():3d} ({(df_al['high_pct'] >= 15).mean()*100:5.1f}%)")
        print(f"  Closed Green (> 0%)      : {(df_al['close_pct'] > 0).sum():3d} ({(df_al['close_pct'] > 0).mean()*100:5.1f}%)")
        print(f"  Avg Intraday High Gain   : +{df_al['high_pct'].mean():.2f}%")
        print(f"  Avg Closing Gain         : {df_al['close_pct'].mean():+.2f}%")
        df_al.to_csv(f"{name.lower().replace(' ', '_')}_alerts.csv", index=False)

    summarize("CURRENT VDU SCANNER", vdu_daily)
    summarize("UPGRADED BIG3 SCANNER", big3_daily)


if __name__ == "__main__":
    run_backtest()
