# vcp-ema-screener

A daily Nifty 500 pullback and volatility-contraction screener.

## Run locally

```bash
python -m pip install -r requirements.txt
python screener.py
```

The script fetches the latest Nifty 500 constituents from NSE Indices and downloads
one year of daily market data with yfinance. Results match the EMA, ATR, price
range, and volume conditions and are sorted with `multi_week_vcp` matches first.
The optional Telegram notification is enabled by setting both
`TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.

GitHub Actions runs the scan Monday through Friday at 10:30 UTC (4:00 PM IST);
the same workflow can also be started manually.
