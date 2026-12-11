# NSE Statistical Arbitrage & Algorithmic Backtesting Engine

A vectorized pairs-trading research and backtesting pipeline built in Python for liquid NIFTY Bank equities, featuring Engle-Granger cointegration testing, strict walk-forward validation, and realistic NSE transaction cost modeling.

## Out-of-Sample Performance (2024–2026)
![Out-of-Sample Equity Curve](equity_curve.png)

### Project Structure
* `src/data_loader.py` — Fetches and aligns daily natural log prices for NIFTY Bank stocks.
* `src/cointegration.py` — Runs pairwise Engle-Granger tests and OLS hedge ratio estimation on in-sample data (2021–2023).
* `src/backtester.py` — Executes loop-free Z-score mean-reversion signals with 1-bar signal lagging and NSE STT/slippage costs.
* `src/metrics.py` — Computes Sharpe Ratio, Sortino Ratio, Maximum Drawdown, and generates gross-vs-net equity charts.

## How to Run
```bash
pip install -r requirements.txt
python main.py
