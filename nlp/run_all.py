# MATH 467
# Final Project: Nonlinear Programming
# Name: Zeqin (Kevin) Wang
# Email: kwang846@usc.edu

"""Main program:  python run_all.py   -> results/ and figures/

Model (Chong & Zak notation):  minimize f(x) = -m'x  subject to  h(x) = 1'x - 1 = 0,  x'Qx - sigma^2 <= 0,  -x <= 0
Data:   same S&P 500 stocks as the MLP part; first 80% of days to estimate m and Q, last 20% to test.
"""
# Import modules, using a non-interactive matplotlib backend so figures save straight to files
import json
from pathlib import Path

import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data
import solvers

# Set the experiment settings: 10 stocks, a 15% yearly risk cap, and 252 trading days per year
N_STOCKS = 10
STOCK_SEED = 1
SIGMA = 0.15
DAYS = 252

# Create the output folders
HERE = Path(__file__).parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


# ---------------------------------------------------------------- 1. data
# Load daily returns and split them into the estimation period (first 80%) and the test period (last 20%)
returns = data.get_returns(N_STOCKS, STOCK_SEED)
tickers = list(returns.columns)
split = int(len(returns) * 0.80)
train, test = returns.iloc[:split], returns.iloc[split:]

# Estimate the yearly expected returns m and the yearly covariance matrix Q
m = train.mean().to_numpy() * DAYS
Q = train.cov().to_numpy() * DAYS


def stats(x):
    # Calculate a portfolio's expected yearly return and volatility
    return m @ x, np.sqrt(x @ Q @ x)


# ---------------------------------------------------------------- 2. solve
# Solve the model with the hand-written KKT method (lam = Lagrange multiplier, mu = KKT multipliers)
x, lam, mu, guesses = solvers.find_kkt_point(Q, m, SIGMA)
ret, vol = stats(x)
print(f"Optimal portfolio: return {ret:.2%}, volatility {vol:.2%}, guesses checked {guesses}")
for t, x_i in zip(tickers, x):
    if x_i > 1e-9:
        print(f"  {t}: {x_i:.2%}")

# Check feasibility and every KKT condition (Thm 21.1) at the answer
kkt = solvers.check_kkt_conditions(Q, m, SIGMA, x, lam, mu)
print("Largest KKT violation:", max(kkt.values()))

# Solve the same problem with cvxpy as an independent check, and compare the weights
x_cvx = cp.Variable(N_STOCKS)
problem = cp.Problem(cp.Minimize(-m @ x_cvx), [cp.sum(x_cvx) == 1, cp.quad_form(x_cvx, cp.psd_wrap(Q)) <= SIGMA**2, x_cvx >= 0])
problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
diff_cvxpy = float(np.abs(x - x_cvx.value).max())
print(f"Largest difference from cvxpy: {diff_cvxpy:.1e}")

# Stop if the KKT conditions fail or the answer disagrees with cvxpy beyond cvxpy's own accuracy (~1e-6)
assert max(kkt.values()) < 1e-10 and diff_cvxpy < 1e-5


# ---------------------------------------------------------------- 3. efficient frontier
# Solve the model for risk caps from 10% up to the volatility of the highest-return stock (beyond that, the answer is that stock alone), skipping caps too low to be feasible
frontier_caps, frontier_x = [], []
best = np.argmax(m)
for cap in np.linspace(0.10, np.sqrt(Q[best, best]), 200):
    try:
        frontier_x.append(solvers.find_kkt_point(Q, m, cap)[0])
        frontier_caps.append(cap)
    except ValueError:
        pass
frontier_x = np.array(frontier_x)
frontier = np.array([stats(fx) for fx in frontier_x])


# ---------------------------------------------------------------- 4. backtest
def grow(weights):
    # Grow $1 split by the weights over the test period with no rebalancing (buy-and-hold)
    return ((1 + test.to_numpy()).cumprod(axis=0) * weights).sum(axis=1)


def test_stats(value):
    # Summarize a test-period value curve by total return, yearly volatility and worst drop from a peak
    daily = np.diff(np.concatenate([[1.0], value])) / np.concatenate([[1.0], value[:-1]])
    peak = np.maximum.accumulate(np.concatenate([[1.0], value]))[1:]
    return {"total_return": value[-1] - 1,
            "volatility": daily.std(ddof=1) * np.sqrt(DAYS),
            "max_drawdown": (value / peak - 1).min()}


# Compare our portfolio with simply splitting the money equally
x_equal = np.ones(N_STOCKS) / N_STOCKS
curves = {"Our portfolio": grow(x), "Equal-weight": grow(x_equal)}
backtest = {name: test_stats(v) for name, v in curves.items()}


# ---------------------------------------------------------------- 5. save results
# Save per-stock statistics (Isabel's LP reads this file, so keep the name and columns)
asset = pd.DataFrame({"exp_return": m, "volatility": np.sqrt(np.diag(Q))}, index=tickers)
asset.to_csv(RESULTS / "asset_stats.csv", float_format="%.6f")

# Save the weights and the in-sample statistics of our portfolio and the equal-weight portfolio
pd.DataFrame({"Our portfolio": x, "Equal-weight": x_equal}, index=tickers).to_csv(RESULTS / "weights.csv", float_format="%.6f")
summary = pd.DataFrame({name: dict(zip(["exp_return", "volatility"], stats(p)))
                        for name, p in [("Our portfolio", x), ("Equal-weight", x_equal)]}).T
summary.to_csv(RESULTS / "portfolio_stats.csv", float_format="%.6f")

# Save everything else as JSON for the report
out = {
    "tickers": tickers, "sigma": SIGMA,
    "train_period": [str(train.index[0].date()), str(train.index[-1].date())],
    "test_period": [str(test.index[0].date()), str(test.index[-1].date())],
    "return": ret, "volatility": vol, "guesses_checked": guesses,
    "multipliers": {"lam": lam, "mu": mu.tolist()},
    "kkt": kkt, "max_diff_vs_cvxpy": diff_cvxpy,
    "min_volatility": float(frontier[0, 1]), "backtest": backtest,
}
json.dump(out, open(RESULTS / "results.json", "w"), indent=2, default=float)


# ---------------------------------------------------------------- 6. figures
# Set a clean, shared figure style
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "legend.frameon": False, "font.size": 10,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"


def save(fig, name):
    # Save a figure at high resolution and close it
    fig.savefig(FIGURES / name, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# Plot the efficient frontier with the individual stocks, the risk cap, our portfolio and the equal-weight portfolio
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.plot(frontier[:, 1] * 100, frontier[:, 0] * 100, color=BLUE, lw=2.2, label="Efficient frontier")
ax.scatter(asset.volatility * 100, asset.exp_return * 100, s=40, color="#c2c2c2", edgecolor="#666666", zorder=3, label="Individual stocks")
for t, row in asset.iterrows():
    ax.annotate(t, (row.volatility * 100, row.exp_return * 100), xytext=(4, 3), textcoords="offset points", fontsize=8, color="#666666")
ax.axvline(SIGMA * 100, color=ORANGE, ls=":", lw=1.4, label=f"Risk cap ({SIGMA:.0%})")
ax.scatter(vol * 100, ret * 100, s=90, marker="D", color=ORANGE, edgecolor="white", zorder=4, label="Our portfolio")
ax.scatter(stats(x_equal)[1] * 100, stats(x_equal)[0] * 100, s=70, marker="s", color=GREY, edgecolor="white", zorder=4, label="Equal-weight")
ax.set_xlabel("Yearly volatility (%)")
ax.set_ylabel("Yearly expected return (%)")
ax.set_title("Efficient frontier (estimated on Jan 2015 to Aug 2019)")
ax.legend(fontsize=8, loc="lower right")
save(fig, "fig1_efficient_frontier.png")

# Plot the optimal weights
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.bar(tickers, x * 100, color=ORANGE)
ax.set_ylabel("Weight (%)")
ax.set_title(f"Optimal weights (risk cap {SIGMA:.0%})")
save(fig, "fig2_optimal_weights.png")

# Plot the value of $1 in our portfolio and the equal-weight portfolio over the test period
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ax.plot(test.index, curves["Our portfolio"], color=ORANGE, lw=2, label="Our portfolio")
ax.plot(test.index, curves["Equal-weight"], color=GREY, lw=1.6, ls="--", label="Equal-weight")
ax.axhline(1, color="#c2c2c2", lw=0.8)
ax.set_ylabel("Value of $1 (buy-and-hold)")
ax.set_title("Test period (last 20% of days)")
ax.legend(fontsize=8, loc="upper left")
fig.autofmt_xdate()
save(fig, "fig3_backtest.png")

# Plot how the optimal weights change as the risk cap is loosened, marking the cap we chose
fig, ax = plt.subplots(figsize=(7.2, 4.0))
held = [i for i in range(N_STOCKS) if frontier_x[:, i].max() > 1e-4]
colors = plt.cm.tab10(np.arange(len(held)))
ax.stackplot(np.array(frontier_caps) * 100, *[frontier_x[:, i] * 100 for i in held],
             labels=[tickers[i] for i in held], colors=colors, edgecolor="white", linewidth=0.5)
ax.axvline(SIGMA * 100, color="black", ls=":", lw=1.2)
ax.set_xlabel("Risk cap sigma (% yearly volatility)")
ax.set_ylabel("Weight (%)")
ax.set_ylim(0, 100)
ax.set_title("How the optimal portfolio changes with the risk cap")
ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1))
save(fig, "fig4_frontier_composition.png")
print("Done: results/ and figures/ updated")
