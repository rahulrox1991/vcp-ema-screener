import os
import io
import requests
import numpy as np
import pandas as pd
import yfinance as yf


def get_nifty500_tickers():
    url = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    return [f"{sym.strip()}.NS" for sym in df["Symbol"].dropna()]


def evaluate_stock(ticker, df):
    if df is None or len(df) < 200:
        return None
    df = df.copy()
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()
    df["Vol_SMA20"] = df["Volume"].rolling(window=20).mean()

    hl = df["High"] - df["Low"]
    hc = np.abs(df["High"] - df["Close"].shift())
    lc = np.abs(df["Low"] - df["Close"].shift())
    df["ATR14"] = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(window=14).mean()

    latest = df.iloc[-1]

    # 1. Stage-2 Bullish Alignment
    trend_ok = (latest["EMA20"] > latest["EMA50"]) and (latest["Close"] > latest["EMA200"])

    # 2. Envelope Zone: -1% below 50 EMA up to +2% above 20 EMA
    in_zone = (latest["EMA50"] * 0.99) <= latest["Close"] <= (latest["EMA20"] * 1.02)

    # 3. Relaxed VCP Contraction & Volume Dry-Up
    daily_range = latest["High"] - latest["Low"]
    vcp_tight = daily_range < (latest["ATR14"] * 0.90)
    vol_dryup = latest["Volume"] < (latest["Vol_SMA20"] * 0.80)

    if not (trend_ok and in_zone and vcp_tight and vol_dryup):
        return None

    # Optional Bonus: Multi-Week Contraction (last 5d range < 60% of prior 15d range)
    last_5 = df.iloc[-5:]
    prior_15 = df.iloc[-20:-5]
    range_5d = (last_5["High"].max() - last_5["Low"].min()) / last_5["Close"].iloc[-1]
    range_15d = (prior_15["High"].max() - prior_15["Low"].min()) / prior_15["Close"].iloc[-1]
    multi_week_vcp = bool(range_5d < (range_15d * 0.60))

    close_val = float(latest["Close"])
    ema20_val = float(latest["EMA20"])
    ema50_val = float(latest["EMA50"])

    return {
        "Ticker": ticker.replace(".NS", ""),
        "Close": round(close_val, 2),
        "EMA20": round(ema20_val, 2),
        "EMA50": round(ema50_val, 2),
        "Dist_20EMA_%": round(((close_val - ema20_val) / ema20_val) * 100, 2),
        "Range_ATR_%": round((float(daily_range) / float(latest["ATR14"])) * 100),
        "Vol_Avg_%": round((float(latest["Volume"]) / float(latest["Vol_SMA20"])) * 100),
        "Multi_Week_VCP": multi_week_vcp,
    }


def format_telegram_cards(res_df):
    lines = [f"📊 *Nifty 500 EMA + VCP Scan ({len(res_df)} matches)*\n"]
    for _, row in res_df.iterrows():
        star = "⭐ " if row["Multi_Week_VCP"] else "• "
        dist_sign = "+" if row["Dist_20EMA_%"] > 0 else ""
        lines.append(
            f"{star}*{row['Ticker']}* — ₹{row['Close']}\n"
            f"   20E: ₹{row['EMA20']} ({dist_sign}{row['Dist_20EMA_%']}%) | 50E: ₹{row['EMA50']}\n"
            f"   Range: {row['Range_ATR_%']}% ATR | Vol: {row['Vol_Avg_%']}% avg"
        )
    return "\n".join(lines)


def main():
    tickers = get_nifty500_tickers()
    print(f"Scanning {len(tickers)} Nifty 500 stocks...")
    data = yf.download(tickers, period="1y", group_by="ticker", auto_adjust=True, threads=True, progress=False)

    results = []
    for ticker in tickers:
        try:
            df = data[ticker].dropna()
            res = evaluate_stock(ticker, df)
            if res:
                results.append(res)
        except Exception:
            continue

    if not results:
        msg = "No Nifty 500 stocks matched the EMA + VCP criteria today."
        print(msg)
    else:
        res_df = pd.DataFrame(results).sort_values(
            by=["Multi_Week_VCP", "Vol_Avg_%"], ascending=[False, True]
        )
        print(res_df.to_string(index=False))
        msg = format_telegram_cards(res_df)

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if token and chat_id:
        # Split into chunks if > 4000 chars so Telegram never truncates long lists
        for i in range(0, len(msg), 3900):
            requests.post(
                f"https://api.telegram.org/bot{token}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": msg[i : i + 3900],
                    "parse_mode": "Markdown",
                },
            )


if __name__ == "__main__":
    main()
