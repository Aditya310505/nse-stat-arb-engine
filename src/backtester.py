import pandas as pd
import numpy as np


def run_pairs_backtest(
    test_df: pd.DataFrame,
    stock_y: str,
    stock_x: str,
    beta: float,
    window: int = 20,
    entry_z: float = 2.0,
    stop_z: float = 3.5,
    cost_per_trade: float = 0.0006,
) -> pd.DataFrame:
    df = test_df[[stock_y, stock_x]].copy()

    # 1. Construct the Spread & Rolling Z-Score (Strictly past rolling window)
    df["spread"] = df[stock_y] - (beta * df[stock_x])
    rolling_mean = df["spread"].rolling(window=window).mean()
    rolling_std = df["spread"].rolling(window=window).std()
    df["z_score"] = (df["spread"] - rolling_mean) / rolling_std

    # 2. Vectorized Signal Generation (+1 Long Spread, -1 Short Spread, 0 Flat)
    df["signal"] = np.where(
        df["z_score"] < -entry_z, 1, np.where(df["z_score"] > entry_z, -1, 0)
    )

    # Emergency Stop-Loss: Exit immediately if spread diverges beyond +-3.5 sigma
    df["signal"] = np.where(df["z_score"].abs() > stop_z, 0, df["signal"])

    # 3. CRITICAL: Shift signal by 1 day to eliminate look-ahead bias
    df["position"] = df["signal"].shift(1).fillna(0)

    # 4. Compute Log Returns & Capital-Normalized Spread Return
    ret_y = df[stock_y].diff().fillna(0)
    ret_x = df[stock_x].diff().fillna(0)
    df["gross_ret"] = df["position"] * (ret_y - beta * ret_x) / (1 + abs(beta))

    # 5. Deduct Realistic NSE Friction (STT + Stamp Duty + Brokerage + Slippage)
    trades = df["position"].diff().abs().fillna(0)
    df["tx_cost"] = trades * cost_per_trade
    df["net_ret"] = df["gross_ret"] - df["tx_cost"]

    return df


if __name__ == "__main__":
    from data_loader import fetch_nse_data
    from cointegration import find_cointegrated_pairs

    bank_tickers = ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "KOTAKBANK.NS"]
    prices = fetch_nse_data(bank_tickers, "2021-01-01", "2026-12-01", use_log=True)

    train_prices = prices.loc[:"2023-12-31"]
    pairs_summary = find_cointegrated_pairs(train_prices)

    best_pair = pairs_summary.iloc[0]
    test_prices = prices.loc["2024-01-01":]

    bt_results = run_pairs_backtest(
        test_df=test_prices,
        stock_y=best_pair["Stock_Y"],
        stock_x=best_pair["Stock_X"],
        beta=best_pair["Hedge_Ratio_Beta"],
    )
    print(
        f"Backtested Pair: {best_pair['Stock_Y']} vs {best_pair['Stock_X']} (Beta: {best_pair['Hedge_Ratio_Beta']})"
    )
    print(bt_results[["spread", "z_score", "position", "net_ret"]].tail(5))
