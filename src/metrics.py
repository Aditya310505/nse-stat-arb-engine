import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def calculate_metrics(returns: pd.Series, trading_days: int = 252) -> dict:
    """Computes institutional risk-adjusted performance metrics."""
    # Annualized Return & Volatility
    ann_return = returns.mean() * trading_days
    ann_vol = returns.std() * np.sqrt(trading_days)

    # Sharpe Ratio (assuming 0% excess risk-free baseline for long-short market-neutral spread)
    sharpe = (ann_return / ann_vol) if ann_vol != 0 else 0.0

    # Sortino Ratio (penalizes only downside volatility)
    downside_returns = returns[returns < 0]
    downside_vol = downside_returns.std() * np.sqrt(trading_days)
    sortino = (ann_return / downside_vol) if downside_vol != 0 else 0.0

    # Cumulative Equity Curve & Maximum Drawdown (MDD)
    cum_curve = np.exp(returns.cumsum())
    running_max = cum_curve.cummax()
    drawdown = (cum_curve - running_max) / running_max
    max_drawdown = drawdown.min()

    return {
        "Annualized_Return": f"{ann_return:.2%}",
        "Annualized_Volatility": f"{ann_vol:.2%}",
        "Sharpe_Ratio": round(sharpe, 2),
        "Sortino_Ratio": round(sortino, 2),
        "Max_Drawdown": f"{max_drawdown:.2%}",
        "Total_Trades": int((returns != 0).sum()),
    }


def plot_backtest_results(
    bt_df: pd.DataFrame, pair_name: str, save_path: str = "equity_curve.png"
):
    """Generates a 2-panel institutional tear-sheet (Z-Score Signals + Gross vs Net Equity)."""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [1, 1.3]}
    )

    # Top Panel: Rolling Z-Score & Entry/Exit Thresholds
    ax1.plot(
        bt_df.index,
        bt_df["z_score"],
        label="Spread Z-Score",
        color="#1f77b4",
        linewidth=1.2,
    )
    ax1.axhline(
        2.0, color="red", linestyle="--", alpha=0.7, label="Short Entry (+2.0σ)"
    )
    ax1.axhline(
        -2.0, color="green", linestyle="--", alpha=0.7, label="Long Entry (-2.0σ)"
    )
    ax1.axhline(0.0, color="black", linestyle="-", alpha=0.4)
    ax1.set_title(
        f"Out-of-Sample Statistical Arbitrage: {pair_name}",
        fontsize=13,
        fontweight="bold",
    )
    ax1.set_ylabel("Z-Score (σ)")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    # Bottom Panel: Gross vs. Net Cumulative Returns (After NSE Friction)
    gross_curve = np.exp(bt_df["gross_ret"].cumsum())
    net_curve = np.exp(bt_df["net_ret"].cumsum())

    ax2.plot(
        bt_df.index,
        gross_curve,
        label="Gross Equity (Pre-Cost)",
        color="gray",
        linestyle="--",
        alpha=0.8,
    )
    ax2.plot(
        bt_df.index,
        net_curve,
        label="Net Equity (After NSE STT & Slippage)",
        color="#2ca02c",
        linewidth=2,
    )
    ax2.set_ylabel("Cumulative Growth (1.0 = Base)")
    ax2.set_xlabel("Date")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Chart saved successfully to {save_path}")
    plt.show()
