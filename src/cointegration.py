import pandas as pd
from itertools import combinations
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


def find_cointegrated_pairs(
    train_df: pd.DataFrame, p_threshold: float = 0.05
) -> pd.DataFrame:
    results = []
    tickers = train_df.columns.tolist()

    # Loop over every unique pair of stocks (e.g., 4 stocks = 6 unique pairs)
    for stock_y, stock_x in combinations(tickers, 2):
        # 1. Run Engle-Granger Cointegration Test
        score, pvalue, _ = coint(train_df[stock_y], train_df[stock_x])

        # 2. Calculate Hedge Ratio (Beta) via OLS Regression: Y = alpha + beta * X
        X_with_const = sm.add_constant(train_df[stock_x])
        model = sm.OLS(train_df[stock_y], X_with_const).fit()
        hedge_ratio = model.params[stock_x]

        results.append(
            {
                "Stock_Y": stock_y,
                "Stock_X": stock_x,
                "P_Value": round(pvalue, 4),
                "Hedge_Ratio_Beta": round(hedge_ratio, 4),
                "Cointegrated": pvalue < p_threshold,
            }
        )

    return pd.DataFrame(results).sort_values("P_Value")


if __name__ == "__main__":
    from data_loader import fetch_nse_data

    bank_tickers = ["HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "KOTAKBANK.NS"]
    prices = fetch_nse_data(bank_tickers, "2021-01-01", "2026-12-01", use_log=True)

    train_prices = prices.loc[:"2023-12-31"]
    pairs_summary = find_cointegrated_pairs(train_prices)
    print(pairs_summary.to_string(index=False))
