# MATH 467
# Final Project: Nonlinear Programming
# Name: Zeqin (Kevin) Wang
# Email: kwang846@usc.edu

"""Runs the nonlinear model:  python run.py   -> results/ and figures/

Loads the data, solves the model with the KKT algorithm in non-linear.py, checks the answer
against the KKT conditions and cvxpy, traces the efficient frontier, backtests, and saves everything.
"""
# Import modules, using a non-interactive matplotlib backend so figures save straight to files
import importlib
import json
from pathlib import Path

import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data

# Load the algorithm from non-linear.py (the dash in the name means a normal import statement can't be used)
model = importlib.import_module("non-linear")

# Set the experiment settings: 10 stocks (same seed as the MLP part), a 15% yearly volatility threshold, 252 trading days per year
N_STOCKS = 10
STOCK_SEED = 1
SIGMA = 0.15
DAYS = 252

HERE = Path(__file__).parent


def buy_and_hold(x, test_returns):
    # Grow $1 split by the weights x over the test period, with no rebalancing
    growth = (1 + test_returns.to_numpy()).cumprod(axis=0)
    value = (growth * x).sum(axis=1)

    # Summarize the test by the total return and the worst drop from a previous peak
    peak = np.maximum.accumulate(np.concatenate([[1.0], value]))[1:]
    return value, {"total_return": value[-1] - 1, "max_drawdown": (value / peak - 1).min()}


def main():
    # Load daily returns and split them into the estimation period (first 80%) and the test period (last 20%)
    returns = data.get_returns(N_STOCKS, STOCK_SEED)
    tickers = list(returns.columns)
    split = int(len(returns) * 0.80)
    train, test = returns.iloc[:split], returns.iloc[split:]

    # Estimate the yearly expected returns m and the yearly covariance matrix Q
    m = train.mean().to_numpy() * DAYS
    Q = train.cov().to_numpy() * DAYS

    # Solve the model and print the portfolio
    portfolio = model.MaxReturnPortfolio(Q, m, SIGMA)
    x, vol, ret = portfolio.maximizer()
    print(f"Optimal portfolio: return {ret:.2%}, volatility {vol:.2%}")
    for ticker, weight in zip(tickers, x):
        if weight > 1e-9:
            print(f"  {ticker}: {weight:.2%}")

    # Solve the same problem with cvxpy as an independent check
    x_cvx = cp.Variable(N_STOCKS)
    constraints = [cp.sum(x_cvx) == 1, cp.quad_form(x_cvx, cp.psd_wrap(Q)) <= SIGMA**2, x_cvx >= 0]
    cp.Problem(cp.Minimize(-m @ x_cvx), constraints).solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    diff_cvxpy = np.abs(x - x_cvx.value).max()
    print(f"Largest difference from cvxpy: {diff_cvxpy:.1e}")
    assert diff_cvxpy < 1e-5

    # Trace the efficient frontier by solving for volatility thresholds from 10% up to the volatility of the best stock (skip infeasible thresholds)
    best = np.argmax(m)
    frontier = []
    for threshold in np.linspace(0.10, np.sqrt(Q[best, best]), 100):
        try:
            _, frontier_vol, frontier_ret = model.MaxReturnPortfolio(Q, m, threshold).maximizer()
            frontier.append((frontier_vol, frontier_ret))
        except ValueError:
            pass
    frontier = np.array(frontier)

    # Backtest our portfolio and the equal-weight portfolio over the test period
    x_equal = np.ones(N_STOCKS) / N_STOCKS
    ours_value, ours_test = buy_and_hold(x, test)
    equal_value, equal_test = buy_and_hold(x_equal, test)

    # Save per-stock statistics (Isabel's LP reads this file, so keep its name and columns)
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    pd.DataFrame({"exp_return": m, "volatility": np.sqrt(np.diag(Q))}, index=tickers).to_csv(results / "asset_stats.csv", float_format="%.6f")

    # Save the weights, the in-sample statistics, and everything the report needs
    pd.DataFrame({"Our portfolio": x, "Equal-weight": x_equal}, index=tickers).to_csv(results / "weights.csv", float_format="%.6f")
    pd.DataFrame({"exp_return": [ret, m @ x_equal], "volatility": [vol, np.sqrt(x_equal @ Q @ x_equal)]},
                 index=["Our portfolio", "Equal-weight"]).to_csv(results / "portfolio_stats.csv", float_format="%.6f")
    summary = {
        "tickers": tickers, "sigma": SIGMA, "return": ret, "volatility": vol,
        "train_period": [str(train.index[0].date()), str(train.index[-1].date())],
        "test_period": [str(test.index[0].date()), str(test.index[-1].date())],
        "multipliers": {"lam": portfolio.lam, "mu": portfolio.mu.tolist()}, "max_diff_vs_cvxpy": diff_cvxpy,
        "backtest": {"Our portfolio": ours_test, "Equal-weight": equal_test},
    }
    with open(results / "results.json", "w") as file:
        json.dump(summary, file, indent=2, default=float)

    # Plot the efficient frontier with the stocks, the volatility threshold, our portfolio and the equal-weight portfolio
    figures = HERE / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(frontier[:, 0] * 100, frontier[:, 1] * 100, color="#257de0", lw=2.2, label="Efficient frontier")
    ax.scatter(np.sqrt(np.diag(Q)) * 100, m * 100, color="#c2c2c2", edgecolor="#666666", label="Individual stocks")
    for ticker, sd, mean in zip(tickers, np.sqrt(np.diag(Q)), m):
        ax.annotate(ticker, (sd * 100, mean * 100), xytext=(4, 3), textcoords="offset points", fontsize=8)
    ax.axvline(SIGMA * 100, color="#f47230", ls=":", label=f"Volatility threshold ({SIGMA:.0%})")
    ax.scatter(vol * 100, ret * 100, s=90, marker="D", color="#f47230", zorder=3, label="Our portfolio")
    ax.scatter(np.sqrt(x_equal @ Q @ x_equal) * 100, m @ x_equal * 100, s=70, marker="s", color="#8a8a8a", zorder=3, label="Equal-weight")
    ax.set(xlabel="Yearly volatility (%)", ylabel="Yearly expected return (%)", title="Efficient frontier (estimated on Jan 2015 to Aug 2019)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    fig.savefig(figures / "fig1_efficient_frontier.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Plot the optimal weights
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.bar(tickers, x * 100, color="#f47230")
    ax.set(ylabel="Weight (%)", title=f"Optimal weights (volatility threshold {SIGMA:.0%})")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(figures / "fig2_optimal_weights.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Plot the value of $1 in each portfolio over the test period
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(test.index, ours_value, color="#f47230", lw=2, label="Our portfolio")
    ax.plot(test.index, equal_value, color="#8a8a8a", ls="--", label="Equal-weight")
    ax.axhline(1, color="#c2c2c2", lw=0.8)
    ax.set(ylabel="Value of $1 (buy-and-hold)", title="Test period (last 20% of days)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.autofmt_xdate()
    fig.savefig(figures / "fig3_backtest.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
