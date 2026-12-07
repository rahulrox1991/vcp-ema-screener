#!/usr/bin/env python3
"""Screen Nifty 500 stocks for EMA pullbacks and contraction."""

from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request
from io import BytesIO
from typing import Any
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import yfinance as yf

NIFTY_500_URL = "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv"
BATCH_SIZE = 40
OUTPUT_COLUMNS = [
    "Ticker",
    "Date",
    "Close",
    "EMA20",
    "EMA50",
    "EMA200",
    "ATR14",
    "Range",
    "Volume",
    "VolumeSMA20",
    "multi_week_vcp",
]


def fetch_tickers() -> list[str]:
    request = urllib.request.Request(
        NIFTY_500_URL,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; Nifty500Screener/1.0)",
            "Accept": "text/csv,*/*",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            constituents = pd.read_csv(BytesIO(response.read()))
    except (urllib.error.URLError, TimeoutError, pd.errors.ParserError) as exc:
        raise RuntimeError(f"Unable to fetch Nifty 500 constituents: {exc}") from exc

    symbol_column = next(
        (column for column in constituents.columns if column.strip().lower() == "symbol"),
        None,
    )
    if symbol_column is None:
        raise RuntimeError("Nifty 500 CSV does not contain a Symbol column")

    symbols = constituents[symbol_column].dropna().astype(str).str.strip()
    tickers = [f"{symbol}.NS" for symbol in symbols if symbol]
    tickers = list(dict.fromkeys(tickers))
    if not tickers:
        raise RuntimeError("Nifty 500 CSV did not contain any ticker symbols")
    return tickers


def _ticker_frame(
    download: pd.DataFrame, ticker: str, batch: list[str]
) -> pd.DataFrame | None:
    if download.empty:
        return None
    if not isinstance(download.columns, pd.MultiIndex):
        return download if len(batch) == 1 else None

    for level in range(download.columns.nlevels):
        if ticker in download.columns.get_level_values(level):
            ticker_data = download.xs(ticker, axis=1, level=level, drop_level=True)
            if isinstance(ticker_data, pd.Series):
                ticker_data = ticker_data.to_frame()
            return ticker_data
    return None


def download_history(tickers: list[str]) -> tuple[dict[str, pd.DataFrame], list[str]]:
    histories: dict[str, pd.DataFrame] = {}
    failed: list[str] = []

    for start in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[start : start + BATCH_SIZE]
        try:
            downloaded = yf.download(
                batch,
                period="1y",
                interval="1d",
                auto_adjust=True,
                actions=False,
                group_by="ticker",
                progress=False,
                threads=True,
                timeout=30,
            )
        except Exception as exc:
            print(
                f"WARNING: download failed for batch starting {batch[0]}: {exc}",
                file=sys.stderr,
            )
            failed.extend(batch)
            continue

        for ticker in batch:
            frame = _ticker_frame(downloaded, ticker, batch)
            if frame is None or frame.empty:
                failed.append(ticker)
                continue
            frame = frame.rename(columns=lambda column: str(column).title())
            required = {"High", "Low", "Close", "Volume"}
            if not required.issubset(frame.columns):
                failed.append(ticker)
                continue
            histories[ticker] = frame.sort_index()

    return histories, failed


def _multi_week_vcp(frame: pd.DataFrame) -> bool:
    if len(frame) < 20:
        return False
    recent = frame.iloc[-5:]
    prior = frame.iloc[-20:-5]
    recent_range_pct = (recent["High"].max() - recent["Low"].min()) / recent["Low"].min()
    prior_range_pct = (prior["High"].max() - prior["Low"].min()) / prior["Low"].min()
    return bool(
        np.isfinite(recent_range_pct)
        and np.isfinite(prior_range_pct)
        and recent_range_pct < 0.60 * prior_range_pct
    )


def screen_ticker(ticker: str, history: pd.DataFrame) -> dict[str, Any] | None:
    frame = history.copy()
    for column in ("High", "Low", "Close", "Volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["High", "Low", "Close", "Volume"])
    if len(frame) < 200:
        return None

    frame["EMA20"] = frame["Close"].ewm(span=20, adjust=False).mean()
    frame["EMA50"] = frame["Close"].ewm(span=50, adjust=False).mean()
    frame["EMA200"] = frame["Close"].ewm(span=200, adjust=False).mean()
    previous_close = frame["Close"].shift(1)
    true_range = pd.concat(
        [
            frame["High"] - frame["Low"],
            (frame["High"] - previous_close).abs(),
            (frame["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    frame["ATR14"] = true_range.rolling(14).mean()
    frame["VolumeSMA20"] = frame["Volume"].rolling(20).mean()

    today = frame.iloc[-1]
    if not (
        today["EMA20"] > today["EMA50"]
        and today["Close"] > today["EMA200"]
        and today["Close"] > today["EMA50"]
        and today["Close"] < today["EMA20"]
        and today["High"] - today["Low"] < 0.75 * today["ATR14"]
        and today["Volume"] < 0.65 * today["VolumeSMA20"]
    ):
        return None

    return {
        "Ticker": ticker,
        "Date": frame.index[-1].strftime("%Y-%m-%d"),
        "Close": today["Close"],
        "EMA20": today["EMA20"],
        "EMA50": today["EMA50"],
        "EMA200": today["EMA200"],
        "ATR14": today["ATR14"],
        "Range": today["High"] - today["Low"],
        "Volume": today["Volume"],
        "VolumeSMA20": today["VolumeSMA20"],
        "multi_week_vcp": _multi_week_vcp(frame),
    }


def format_results(results: pd.DataFrame) -> str:
    if results.empty:
        return "No stocks matched the screening criteria."
    display = results.copy()
    for column in (
        "Close",
        "EMA20",
        "EMA50",
        "EMA200",
        "ATR14",
        "Range",
    ):
        display[column] = display[column].map(lambda value: f"{value:.2f}")
    for column in ("Volume", "VolumeSMA20"):
        display[column] = display[column].map(lambda value: f"{value:,.0f}")
    return display[OUTPUT_COLUMNS].to_string(index=False)


def send_telegram(message: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token and not chat_id:
        return
    if not token or not chat_id:
        print(
            "WARNING: Telegram notification skipped; both TELEGRAM_BOT_TOKEN and "
            "TELEGRAM_CHAT_ID are required.",
            file=sys.stderr,
        )
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    lines = message.splitlines()
    chunks: list[str] = []
    current = ""
    for line in lines:
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) > 4000 and current:
            chunks.append(current)
            current = line
        else:
            current = candidate
    if current:
        chunks.append(current)

    for chunk in chunks:
        request = urllib.request.Request(
            url,
            data=urlencode({"chat_id": chat_id, "text": chunk}).encode(),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                response.read()
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Telegram notification failed: {exc}") from exc


def main() -> int:
    print("Fetching the latest Nifty 500 constituents...")
    tickers = fetch_tickers()
    print(f"Downloading 1 year of daily data for {len(tickers)} tickers...")
    histories, failed = download_history(tickers)
    if failed:
        print(f"WARNING: market data unavailable for {len(failed)} ticker(s).", file=sys.stderr)
    if not histories:
        raise RuntimeError("No market data could be downloaded; cannot run the screener")

    matches = [
        result
        for ticker, history in histories.items()
        if (result := screen_ticker(ticker, history)) is not None
    ]
    results = pd.DataFrame(matches, columns=OUTPUT_COLUMNS)
    if not results.empty:
        results = results.sort_values(
            ["multi_week_vcp", "Ticker"],
            ascending=[False, True],
            kind="stable",
        ).reset_index(drop=True)

    table = format_results(results)
    print(f"\nNifty 500 screener results ({len(results)} matches):")
    print(table)
    send_telegram(f"Nifty 500 screener results ({len(results)} matches):\n{table}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
