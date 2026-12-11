import yfinance as yf
import numpy as np
import pandas as pd


def fetch_nse_data(
    tickers: list[str], start: str, end: str, use_log: bool = True
) -> pd.DataFrame:
    # 1. Fetch daily adjusted close prices for all NSE tickers at once
    raw = yf.download(tickers, start=start, end=end, progress=False)
    df = raw["Close"].dropna()

    # 2. Convert raw prices to natural log prices if requested
    if use_log:
        df = np.log(df)

    return df


# Quick test block
if __name__ == "__main__":
    bank_tickers = ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "KOTAKBANK.NS"]
    prices = fetch_nse_data(bank_tickers, "2021-01-01", "2026-12-01", use_log=True)
    print(prices.tail(3))
