import io
import pandas as pd
import numpy as np
import requests
import yfinance as yf

NSE_EQUITY_CSV = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
LOOKBACK_DAYS = 30
MIN_MOVE_PCT = 8.0       # Captures 8%, 10%, 15%, 20% movers
MIN_PRICE = 20.0
MIN_AVG_VOL = 10_000
BATCH_SIZE = 100


def fetch_nse_symbols() -> list[str]:
    resp = requests.get(NSE_EQUITY_CSV, headers={"User-Agent": "Mozilla/5.0"}, timeout=25)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = [c.strip().upper() for c in df.columns]
    if "SERIES" in df.columns:
        df = df[df["SERIES"].str.strip() == "EQ"]
    return [f"{s.strip()}.NS" for s in df["SYMBOL"].dropna().unique()]


def run_30d_discovery():
    symbols = fetch_nse_symbols()
    print(f"Scanning {len(symbols)} NSE EQ stocks for all >= {MIN_MOVE_PCT}% moves in last {LOOKBACK_DAYS} trading days...")

    events = []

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
                if len(df) < 60:
                    continue

                df["PrevClose"] = df["Close"].shift(1)
                df["RetPct"] = (df["Close"] - df["PrevClose"]) / df["PrevClose"] * 100
                df["Vol20"] = df["Volume"].rolling(20).mean()
                df["Vol5"] = df["Volume"].rolling(5).mean()
                df["TR"] = np.maximum(
                    df["High"] - df["Low"],
                    np.maximum(abs(df["High"] - df["PrevClose"]), abs(df["Low"] - df["PrevClose"]))
                )
                df["ATR5"] = df["TR"].rolling(5).mean()
                df["ATR20"] = df["TR"].rolling(20).mean()
                df["EMA10"] = df["Close"].ewm(span=10, adjust=False).mean()
                df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
                df["High52W"] = df["High"].rolling(250, min_periods=60).max()

                # Inspect only the last 30 trading days for >= 8% explosion days
                recent = df.iloc[-LOOKBACK_DAYS:]
                for idx_pos in range(len(recent)):
                    row = recent.iloc[idx_pos]
                    if row["RetPct"] < MIN_MOVE_PCT:
                        continue

                    # Locate Day -1 (the day BEFORE the explosion)
                    full_idx = df.index.get_loc(recent.index[idx_pos])
                    if full_idx < 25:
                        continue
                    prev = df.iloc[full_idx - 1]

                    if prev["Close"] < MIN_PRICE or prev["Vol20"] < MIN_AVG_VOL:
                        continue

                    # Compute Pre-Ignition Institutional Metrics on Day -1 to Day -10
                    vdu_ratio = prev["Vol5"] / prev["Vol20"]
                    atr_ratio = prev["ATR5"] / prev["ATR20"] if prev["ATR20"] > 0 else 1.0
                    hl_span = prev["High"] - prev["Low"]
                    clv = (prev["Close"] - prev["Low"]) / hl_span if hl_span > 0 else 0.5
                    ma_pinch = abs(prev["EMA10"] - prev["EMA20"]) / prev["Close"] * 100
                    dist_52w = (prev["Close"] - prev["High52W"]) / prev["High52W"] * 100

                    # Pocket Pivot in prior 5 days
                    prior_5 = df.iloc[full_idx - 5 : full_idx]
                    prior_10_down = df.iloc[full_idx - 15 : full_idx - 5]
                    max_down_vol = prior_10_down.loc[prior_10_down["RetPct"] < 0, "Volume"].max()
                    max_down_vol = 0 if pd.isna(max_down_vol) else max_down_vol
                    pocket_pivot = bool(((prior_5["RetPct"] > 0) & (prior_5["Volume"] > max_down_vol)).any())

                    events.append({
                        "date": recent.index[idx_pos].strftime("%Y-%m-%d"),
                        "symbol": sym.replace(".NS", ""),
                        "move_pct": round(float(row["RetPct"]), 2),
                        "vdu_lt_55": vdu_ratio < 0.55,
                        "atr_squeeze_lt_80": atr_ratio < 0.80,
                        "clv_gt_65": clv > 0.65,
                        "ma_pinch_lt_3pct": ma_pinch < 3.0,
                        "pocket_pivot_5d": pocket_pivot,
                        "beaten_down_25pct": dist_52w <= -25.0,
                        "near_52w_high_15pct": dist_52w >= -15.0,
                    })
            except Exception:
                continue

    res = pd.DataFrame(events)
    if res.empty:
        print("No events found.")
        return

    print(f"\n=== FOUND {len(res)} EXPLOSION DAYS (>= {MIN_MOVE_PCT}%) IN LAST 30 TRADING DAYS ===")
    for thresh in [8, 10, 15, 19]:
        sub = res[res["move_pct"] >= thresh]
        if sub.empty:
            continue
        print(f"\n--- Moves >= {thresh}% (n = {len(sub)}) ---")
        for col in [
            "vdu_lt_55", "atr_squeeze_lt_80", "clv_gt_65",
            "ma_pinch_lt_3pct", "pocket_pivot_5d",
            "beaten_down_25pct", "near_52w_high_15pct"
        ]:
            pct = sub[col].mean() * 100
            print(f"  {col:22s}: {pct:5.1f}%")

    # Save full table so you can inspect every single mover
    res.sort_values(["date", "move_pct"], ascending=[False, False]).to_csv("movers_30d_analysis.csv", index=False)
    print("\nSaved full breakdown to movers_30d_analysis.csv")


if __name__ == "__main__":
    run_30d_discovery()
