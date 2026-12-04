import argparse
import io
import json
import os
import sys
from datetime import datetime
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# CONFIGURATION (Solex / NDL Criteria)
# ==========================================
NSE_EQUITY_CSV = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
UPSTOX_QUOTE_URL = "https://api.upstox.com/v2/market-quote/quotes"
WATCHLIST_FILE = "watchlist.json"
TOP_N = 3

# EOD Pre-Breakout Filters
MIN_PRICE = 20.0                 # Skip penny stocks
MIN_AVG_VOL_20D = 10_000         # Minimum liquidity floor
MAX_AVG_VOL_20D = 500_000        # Focus on tighter-float small/mid caps
VDU_RATIO_MAX = 0.40             # 5-day avg vol < 40% of 20-day avg vol
LAST_DAY_VOL_MAX = 0.45          # Yesterday's vol < 45% of 20-day avg vol
MAX_5D_RANGE_PCT = 8.0           # Tight 5-day price coil (< 8% high-low range)
DMA50_MIN_DIST = -8.0            # Within -8% below 50-DMA ...
DMA50_MAX_DIST = 5.0             # ... to +5% above 50-DMA

# Morning Confirmation Filters (9:20 - 9:45 AM IST)
MIN_MORNING_VOL_MULT = 1.5       # Morning vol >= 1.5x FULL-DAY 20-day avg vol
MIN_MORNING_GAIN_PCT = 3.0       # Up at least 3% from previous close
BATCH_SIZE = 100


def send_telegram(message: str):
    """Sends alert to Telegram if secrets are configured; always prints to console."""
    print("\n" + message + "\n")
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("Note: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set. Printed to console only.")
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        r = requests.post(url, json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}, timeout=15)
        if r.status_code != 200:
            print(f"Telegram API error {r.status_code}: {r.text}")
    except Exception as e:
        print(f"Telegram error: {e}")


def fetch_nse_symbols() -> dict[str, str]:
    """Downloads all active NSE EQ symbols and maps 'SYMBOL.NS' -> 'ISIN'."""
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(NSE_EQUITY_CSV, headers=headers, timeout=25)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = [c.strip().upper() for c in df.columns]

    if "SERIES" in df.columns:
        df = df[df["SERIES"].str.strip() == "EQ"]

    isin_col = "ISIN NUMBER" if "ISIN NUMBER" in df.columns else None
    symbol_map = {}
    for _, row in df.iterrows():
        sym = str(row["SYMBOL"]).strip()
        if not sym or sym == "nan":
            continue
        isin = str(row[isin_col]).strip() if isin_col else ""
        symbol_map[f"{sym}.NS"] = isin
    return symbol_map


def fetch_upstox_live(watchlist: list[dict]) -> dict[str, dict]:
    """Optional: fetches real-time LTP & volume from Upstox v2 if token is provided."""
    token = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
    if not token:
        return {}

    keys = [f"NSE_EQ|{s['isin']}" for s in watchlist if s.get("isin")]
    if not keys:
        return {}

    headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
    try:
        resp = requests.get(UPSTOX_QUOTE_URL, headers=headers, params={"instrument_key": ",".join(keys)}, timeout=15)
        if resp.status_code != 200:
            print(f"Upstox API returned {resp.status_code} (token may be expired). Falling back to yfinance.")
            return {}
        raw = resp.json().get("data", {})
        result = {}
        for _, quote in raw.items():
            sym = quote.get("symbol")
            if sym:
                result[f"{sym}.NS"] = {
                    "price": float(quote.get("last_price", 0)),
                    "volume": int(quote.get("volume", 0)),
                }
        print(f"Loaded live quotes from Upstox for {len(result)} stocks.")
        return result
    except Exception as e:
        print(f"Upstox error ({e}). Falling back to yfinance.")
        return {}


def scan_symbols_eod(symbol_map: dict[str, str], symbols: list[str]) -> list[dict]:
    """Core EOD VDU + tight coil scanner used by both Real EOD and Fresh Demo."""
    candidates = []

    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        try:
            data = yf.download(
                batch,
                period="4mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception as e:
            print(f"Batch {i} failed: {e}")
            continue

        for sym in batch:
            try:
                df = data[sym] if len(batch) > 1 else data
                df = df.dropna(subset=["Close", "Volume"])
                if len(df) < 55:
                    continue

                close = float(df["Close"].iloc[-1])
                if close < MIN_PRICE:
                    continue

                vol_20d = float(df["Volume"].iloc[-20:].mean())
                if not (MIN_AVG_VOL_20D <= vol_20d <= MAX_AVG_VOL_20D):
                    continue

                vol_5d = float(df["Volume"].iloc[-5:].mean())
                last_vol = float(df["Volume"].iloc[-1])
                vdu_ratio = vol_5d / vol_20d
                last_vol_ratio = last_vol / vol_20d

                if vdu_ratio > VDU_RATIO_MAX or last_vol_ratio > LAST_DAY_VOL_MAX:
                    continue

                high_5d = float(df["High"].iloc[-5:].max())
                low_5d = float(df["Low"].iloc[-5:].min())
                range_5d_pct = ((high_5d - low_5d) / close) * 100
                if range_5d_pct > MAX_5D_RANGE_PCT:
                    continue

                dma_50 = float(df["Close"].iloc[-50:].mean())
                dma_dist_pct = ((close - dma_50) / dma_50) * 100
                if not (DMA50_MIN_DIST <= dma_dist_pct <= DMA50_MAX_DIST):
                    continue

                last_date = df.index[-1].strftime("%Y-%m-%d")
                score = round((1 - vdu_ratio) * 60 + (1 - range_5d_pct / MAX_5D_RANGE_PCT) * 40, 2)

                candidates.append({
                    "symbol": sym.replace(".NS", ""),
                    "yf_symbol": sym,
                    "isin": symbol_map.get(sym, ""),
                    "last_date": last_date,
                    "prev_close": round(close, 2),
                    "breakout_level": round(high_5d, 2),
                    "dma_50": round(dma_50, 2),
                    "avg_vol_20d": int(vol_20d),
                    "vdu_ratio_pct": round(vdu_ratio * 100, 1),
                    "range_5d_pct": round(range_5d_pct, 2),
                    "score": score,
                })
            except Exception:
                continue

    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates


def run_eod_scan():
    """REAL After-market scan: scans ALL NSE EQ stocks for fresh VDU + tight coil."""
    print(f"[{datetime.now()}] Starting FULL EOD VDU Scan across all NSE EQ stocks...")
    symbol_map = fetch_nse_symbols()
    symbols = list(symbol_map.keys())
    print(f"Loaded {len(symbols)} NSE EQ symbols.")

    candidates = scan_symbols_eod(symbol_map, symbols)
    watchlist = candidates[:40]

    with open(WATCHLIST_FILE, "w") as f:
        json.dump({"updated_at": datetime.now().isoformat(), "stocks": watchlist}, f, indent=2)

    if not watchlist:
        send_telegram("📉 *EOD VDU Scan:* No NSE stocks matched the strict VDU + coil criteria.")
        return

    lines = [f"🔍 *FRESH EOD WATCHLIST (Top {TOP_N} of {len(watchlist)})*"]
    lines.append("_Strict VDU + Tight 5D Coil near 50-DMA_\n")
    for idx, s in enumerate(watchlist[:TOP_N], 1):
        lines.append(
            f"{idx}. *{s['symbol']}* | Close: ₹{s['prev_close']} (Data: {s['last_date']})\n"
            f"   Breakout > ₹{s['breakout_level']} | 5D Vol: {s['vdu_ratio_pct']}% of 20D avg | 5D Range: {s['range_5d_pct']}%"
        )
    send_telegram("\n".join(lines))


def run_morning_confirmation():
    """REAL Morning scan (9:20-9:45 AM IST): confirms live volume explosion + breakout."""
    if not os.path.exists(WATCHLIST_FILE):
        print("watchlist.json not found. Run --mode eod first.")
        sys.exit(0)

    with open(WATCHLIST_FILE, "r") as f:
        watchlist = json.load(f).get("stocks", [])

    if not watchlist:
        print("Watchlist is empty.")
        return

    upstox_quotes = fetch_upstox_live(watchlist)
    yf_symbols = [s["yf_symbol"] for s in watchlist]
    meta_map = {s["yf_symbol"]: s for s in watchlist}

    yf_data = None
    if not upstox_quotes:
        yf_data = yf.download(
            yf_symbols,
            period="1d",
            interval="5m",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )

    confirmed = []
    for sym in yf_symbols:
        try:
            meta = meta_map[sym]
            if sym in upstox_quotes:
                live_price = upstox_quotes[sym]["price"]
                morning_vol = upstox_quotes[sym]["volume"]
            else:
                df = yf_data[sym] if len(yf_symbols) > 1 else yf_data
                df = df.dropna(subset=["Close", "Volume"])
                if df.empty:
                    continue
                live_price = float(df["Close"].iloc[-1])
                morning_vol = int(df["Volume"].sum())

            if live_price <= 0:
                continue

            gain_pct = ((live_price - meta["prev_close"]) / meta["prev_close"]) * 100
            vol_mult = morning_vol / meta["avg_vol_20d"]

            if (
                live_price > meta["breakout_level"]
                and gain_pct >= MIN_MORNING_GAIN_PCT
                and vol_mult >= MIN_MORNING_VOL_MULT
            ):
                confirmed.append({
                    **meta,
                    "live_price": round(live_price, 2),
                    "gain_pct": round(gain_pct, 2),
                    "morning_vol": morning_vol,
                    "vol_mult": round(vol_mult, 2),
                })
        except Exception:
            continue

    confirmed.sort(key=lambda x: x["vol_mult"], reverse=True)
    top_3 = confirmed[:TOP_N]

    if not top_3:
        print("Morning Confirmation: No watchlist stocks triggered breakout + volume surge yet.")
        return

    source_tag = "Upstox Live" if upstox_quotes else "yfinance 5m"
    lines = [f"🚀 *MORNING BREAKOUT CONFIRMED (Top {len(top_3)})*"]
    lines.append(f"_VDU Watchlist + Live Volume Explosion ({source_tag})_\n")
    for idx, s in enumerate(top_3, 1):
        lines.append(
            f"{idx}. *{s['symbol']}* | ₹{s['live_price']} (+{s['gain_pct']}%)\n"
            f"   Vol: {s['morning_vol']:,} (*{s['vol_mult']}x* full-day 20D avg) | Broke > ₹{s['breakout_level']}"
        )
    send_telegram("\n".join(lines))


def run_demo():
    """FRESH Demo Mode: scans 250 real NSE stocks, shows fresh EOD matches + simulated morning confirmation."""
    print("Running FRESH DEMO mode (scanning 250 NSE EQ stocks)...")
    symbol_map = fetch_nse_symbols()
    sample_symbols = list(symbol_map.keys())[:250]

    candidates = scan_symbols_eod(symbol_map, sample_symbols)
    top_3 = candidates[:TOP_N]

    if not top_3:
        send_telegram("🧪 *FRESH DEMO:* Scanned 250 NSE stocks — 0 matched strict VDU criteria. Run `--mode eod` for all 2,000+ stocks.")
        return

    # 1. Show Fresh EOD Watchlist
    lines = [f"🧪 *FRESH DEMO — EOD WATCHLIST (Top {len(top_3)} from 250 NSE stocks)*\n"]
    for idx, s in enumerate(top_3, 1):
        lines.append(
            f"{idx}. *{s['symbol']}* | Close: ₹{s['prev_close']} (Data: {s['last_date']})\n"
            f"   Breakout > ₹{s['breakout_level']} | 5D Vol: {s['vdu_ratio_pct']}% of 20D avg"
        )

    # 2. Show Simulated Morning Confirmation on those exact fresh stocks
    lines.append("\n🚀 *DEMO — HOW MORNING CONFIRMATION WILL LOOK (9:20–9:45 AM)*")
    lines.append("_If any of the above break out with >=1.5x full-day vol:_\n")
    s0 = top_3[0]
    sim_price = round(s0["breakout_level"] * 1.045, 2)
    sim_vol = int(s0["avg_vol_20d"] * 2.1)
    lines.append(
        f"1. *{s0['symbol']}* | ₹{sim_price} (+4.5% simulated)\n"
        f"   Vol: {sim_vol:,} (*2.1x* full-day 20D avg) | Broke > ₹{s0['breakout_level']}"
    )
    send_telegram("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["eod", "morning", "demo"], required=True)
    args = parser.parse_args()

    if args.mode == "eod":
        run_eod_scan()
    elif args.mode == "morning":
        run_morning_confirmation()
    else:
        run_demo()
