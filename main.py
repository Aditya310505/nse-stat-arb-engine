from src.data_loader import fetch_nse_data
from src.cointegration import find_cointegrated_pairs
from src.backtester import run_pairs_backtest
from src.metrics import calculate_metrics, plot_backtest_results


def main():
    # 1. Load Log Prices for Liquid NIFTY Bank Stocks
    tickers = ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "KOTAKBANK.NS"]
    prices = fetch_nse_data(tickers, start="2021-01-01", end="2026-12-01", use_log=True)

    # 2. Discover Best Cointegrated Pair on In-Sample Window (2021-2023)
    train_prices = prices.loc[:"2023-12-31"]
    pairs_summary = find_cointegrated_pairs(train_prices)
    print("\n=== In-Sample Cointegration Scan (2021-2023) ===")
    print(pairs_summary.to_string(index=False))

    best = pairs_summary.iloc[0]
    pair_label = (
        f"{best['Stock_Y']} vs {best['Stock_X']} (Beta: {best['Hedge_Ratio_Beta']})"
    )

    # 3. Run Vectorized Backtest on Out-of-Sample Window (2024-2026)
    test_prices = prices.loc["2024-01-01":]
    bt_df = run_pairs_backtest(
        test_df=test_prices,
        stock_y=best["Stock_Y"],
        stock_x=best["Stock_X"],
        beta=best["Hedge_Ratio_Beta"],
    )

    # 4. Print Institutional Metrics & Save Equity Curve Chart
    perf = calculate_metrics(bt_df["net_ret"])
    print(f"\n=== Out-of-Sample Performance: {pair_label} ===")
    for metric, value in perf.items():
        print(f"{metric:<22}: {value}")

    plot_backtest_results(bt_df, pair_name=pair_label, save_path="equity_curve.png")


if __name__ == "__main__":
    main()
