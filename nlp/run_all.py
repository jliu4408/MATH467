# MATH 467
# Final Project: Nonlinear Programming
# Name: Zeqin (Kevin) Wang
# Email: kwang846@usc.edu

"""Single entry point:  python run_all.py   -> figures/, results/ (all reproducible).

Problem (P): min 1/2 w'Qw  s.t. 1'w = 1, m'w >= R, w >= 0   (long-only Markowitz)
Data: same S&P 500 (POB) prices / same 10-stock selection rule as MLP part.
Estimation window: first 80% of days (= MLP train+validation); test: last 20%.
"""
# Import modules, using a non-interactive matplotlib backend so figures save straight to files
import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

# Import the hand-written solvers and the reference solvers used to check them
import data
import solvers as S
import refsolvers as RS

# Create the output folders for figures and results
warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
FIG, RES = HERE / "figures", HERE / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

# Set the experiment settings, placing the target return halfway between the min-variance return and the best single stock
STOCK_SEED, N_STOCKS, DAYS, RF = 1, 10, 252, 0.0
TARGET_FRACTION = 0.5

# Set the plot colors and shared figure style
BLUE, ORANGE, AQUA, MAGENTA, GREY = "#257de0", "#f47230", "#00b894", "#ee7fac", "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 220, "font.size": 10,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})

# ------------------------------------------------------------ data & inputs
# Load the daily returns and split them into the estimation window (first 80%) and the test window (last 20%)
ret = data.get_returns(N_STOCKS, STOCK_SEED)
tick = list(ret.columns)
n_est = int(len(ret) * 0.80)
est, test = ret.iloc[:n_est], ret.iloc[n_est:]

# Estimate the annualised covariance matrix Q and mean returns m from the estimation window
Q = est.cov().values * DAYS
m = est.mean().values * DAYS
n = len(m)
ann = lambda w: (m @ w, np.sqrt(w @ Q @ w))


def solve_hand(R):
    # Solve (P) for target return R with the hand-written KKT active-set method, keeping only the weights
    return S.kkt_active_set(Q, m, R)[0]

# ----------------------------------------------- key portfolios (hand solver)
# Find the min-variance portfolio by making the return constraint impossible to bind, then set the target return
w_mv = solve_hand(-1e3)
R_mv = m @ w_mv
R_tgt = R_mv + TARGET_FRACTION * (m.max() - R_mv)
w_tgt = solve_hand(R_tgt)


def neg_sharpe(R):
    # Score a target return by the (negative) Sharpe ratio of its optimal portfolio
    r, s = ann(solve_hand(R))
    return -(r - RF) / s

# Find the max-Sharpe portfolio with a 1-D search over the target return along the frontier, and build the equal-weight benchmark
res = minimize_scalar(neg_sharpe, bounds=(R_mv, m.max() - 1e-6), method="bounded",
                      options=dict(xatol=1e-9))
w_ms = solve_hand(res.x)
w_ew = np.ones(n) / n

# ------------------------------------------------------- validation vs refs
# Solve the same target-return problem with cvxpy and SLSQP
w_cvx, w_slsqp = RS.ref_cvxpy(Q, m, R_tgt), RS.ref_slsqp(Q, m, R_tgt)

# Solve max-Sharpe independently in cvxpy via the standard convex reformulation (min y'Qy s.t. m'y = 1, y >= 0, then rescale)
y = RS.cp.Variable(n)
pr = RS.cp.Problem(RS.cp.Minimize(RS.cp.quad_form(y, RS.cp.psd_wrap(Q))), [m @ y == 1, y >= 0])
pr.solve(solver=RS.cp.CLARABEL)
w_ms_ref = y.value / y.value.sum()

# Solve the equality-only (shorting allowed) version by Lagrange, and compute every KKT residual of the hand-written answer
w_eq, lam_eq = S.lagrange_equality(Q, m, R_tgt)
kkt = S.kkt_residual(Q, m, R_tgt, w_tgt)

# Collect how closely the hand-written solutions match the reference solvers
f = lambda w: 0.5 * w @ Q @ w
validation = {
    "target_return_R": R_tgt,
    "max|w_hand - w_cvxpy|": float(abs(w_tgt - w_cvx).max()),
    "max|w_hand - w_slsqp|": float(abs(w_tgt - w_slsqp).max()),
    "obj_hand": f(w_tgt), "obj_cvxpy": f(w_cvx), "obj_slsqp": f(w_slsqp),
    "max|w_maxSharpe_hand - w_maxSharpe_cvxpy|": float(abs(w_ms - w_ms_ref).max()),
    "sum_w": float(w_tgt.sum()), "min_w": float(w_tgt.min()),
    "kkt": {k: (v.tolist() if isinstance(v, np.ndarray) else float(v)) for k, v in kkt.items()},
    "lagrange_equality_only_min_w (shorts allowed)": float(w_eq.min()),
}

# Stop the run if the answer disagrees with cvxpy or breaks feasibility/dual feasibility
assert validation["max|w_hand - w_cvxpy|"] < 1e-6 and abs(w_tgt.sum() - 1) < 1e-12
assert w_tgt.min() >= -1e-12 and kkt["dual_eta"] < 1e-10 and kkt["dual_nu"] == 0

# ----------------------------------------------------------- efficient frontier
# Trace the long-only efficient frontier by solving (P) over a grid of target returns
Rs = np.linspace(R_mv, m.max() - 1e-4, 70)
W_front = np.array([solve_hand(R) for R in Rs])
front = np.array([ann(w)[::-1] for w in W_front])

# Trace the frontier with shorting allowed (equality-only Lagrange) for contrast
Rl = np.linspace(R_mv, m.max() * 1.6, 70)
front_short = np.array([ann(S.lagrange_equality(Q, m, R)[0])[::-1] for R in Rl])

# ----------------------------------------------------------------- backtest
def buy_hold(w, rets):
    # Grow $1 split by the weights over the test window with no rebalancing
    return (1 + rets.values).cumprod(axis=0) @ w

# Run the buy-and-hold backtest for every portfolio
curves = {"Target-return (R=%.0f%%)" % (100 * R_tgt): buy_hold(w_tgt, test),
          "Min-variance": buy_hold(w_mv, test),
          "Max-Sharpe": buy_hold(w_ms, test), "Equal-weight": buy_hold(w_ew, test)}


def oos_stats(v):
    # Turn a value curve back into daily returns, and find the worst peak-to-trough drop
    r = np.diff(np.concatenate([[1.0], v])) / np.concatenate([[1.0], v[:-1]])
    mdd = (v / np.maximum.accumulate(np.concatenate([[1.0], v]))[1:] - 1).min()

    # Summarize the test performance as total/annualized return, volatility, Sharpe and max drawdown
    return dict(total_return=v[-1] - 1, ann_return=r.mean() * DAYS,
                ann_vol=r.std(ddof=1) * np.sqrt(DAYS),
                sharpe=(r.mean() * DAYS - RF) / (r.std(ddof=1) * np.sqrt(DAYS)),
                max_drawdown=mdd)

# Compute the test statistics for every portfolio
oos = {k: oos_stats(v) for k, v in curves.items()}

# --------------------------------------------------------------------- tables
# Save the weights, in-sample statistics and per-stock statistics as CSV tables
ports = {"Min-variance": w_mv, "Target-return": w_tgt, "Max-Sharpe": w_ms, "Equal-weight": w_ew}
W = pd.DataFrame(ports, index=tick)
stats = pd.DataFrame({k: dict(zip(["exp_return", "volatility"], ann(w))) for k, w in ports.items()}).T
stats["sharpe"] = (stats.exp_return - RF) / stats.volatility
W.to_csv(RES / "weights.csv", float_format="%.6f")
stats.to_csv(RES / "portfolio_stats.csv", float_format="%.6f")
asset = pd.DataFrame({"exp_return": m, "volatility": np.sqrt(np.diag(Q))}, index=tick)
asset.to_csv(RES / "asset_stats.csv", float_format="%.6f")

# Save the full summary (windows, multipliers, validation, test results) as JSON and print it
out = dict(tickers=tick, est_window=[str(est.index[0].date()), str(est.index[-1].date())],
           test_window=[str(test.index[0].date()), str(test.index[-1].date())],
           n_est_days=len(est), n_test_days=len(test), rf=RF, R_minvar=R_mv, R_target=R_tgt,
           multipliers=dict(lam=kkt["lam"], nu=kkt["nu"], eta=kkt["eta"].tolist()),
           validation=validation, out_of_sample=oos)
json.dump(out, open(RES / "results.json", "w"), indent=2, default=float)
print(W.round(4)); print(stats.round(4)); print(asset.round(4))
print(json.dumps(out, indent=1, default=float))

# =================================================================== figures
def finish(fig, name):
    # Save the figure on a white background and close it
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# Plot the efficient frontier with and without shorting, the individual stocks, and the four portfolios
fig, ax = plt.subplots(figsize=(7.2, 4.8))
ax.plot(front_short[:, 0] * 100, front_short[:, 1] * 100, "--", color=GREY, lw=1.5,
        label="Frontier if short-selling were allowed")
ax.plot(front[:, 0] * 100, front[:, 1] * 100, color=BLUE, lw=2.2,
        label="Long-only efficient frontier")
ax.scatter(asset.volatility * 100, asset.exp_return * 100, s=40, color="#c2c2c2",
           edgecolor=INK2, zorder=3, label="Individual stocks")
for t, r in asset.iterrows():
    ax.annotate(t, (r.volatility * 100, r.exp_return * 100), xytext=(4, 3),
                textcoords="offset points", fontsize=8, color=INK2)
for lab, w, c, mk in [("Min-variance", w_mv, AQUA, "o"), ("Target-return", w_tgt, ORANGE, "D"),
                      ("Max-Sharpe", w_ms, MAGENTA, "*"), ("Equal-weight", w_ew, GREY, "s")]:
    r, s = ann(w)
    ax.scatter(s * 100, r * 100, s=150 if mk == "*" else 70, marker=mk, color=c,
               edgecolor="white", linewidth=1.5, zorder=4, label=lab)
ax.set_xlabel("Annualised volatility (%)"); ax.set_ylabel("Annualised expected return (%)")
ax.set_title("Efficient frontier (estimated on Jan 2015 to Aug 2019)")
ax.set_xlim(left=10); ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
finish(fig, "fig1_efficient_frontier.png")

# Plot the optimal weights of the three optimized portfolios side by side
fig, ax = plt.subplots(figsize=(7.2, 4.0)); x = np.arange(n); bw = 0.27
for i, (lab, c) in enumerate([("Min-variance", AQUA), ("Target-return", ORANGE), ("Max-Sharpe", MAGENTA)]):
    ax.bar(x + (i - 1) * bw, ports[lab] * 100, bw * 0.92, color=c, label=lab)
ax.set_xticks(x); ax.set_xticklabels(tick); ax.set_ylabel("Portfolio weight (%)")
ax.set_xlabel("Ticker"); ax.set_title("Optimal weights (long-only, fully invested)")
ax.legend(fontsize=8); ax.axhline(0, color="#c2c2c2", lw=0.8)
finish(fig, "fig2_optimal_weights.png")

# Plot the value of $1 in each portfolio over the test window
fig, ax = plt.subplots(figsize=(7.2, 4.2)); dates = test.index
for (lab, v), c in zip(curves.items(), [ORANGE, AQUA, MAGENTA, GREY]):
    ax.plot(dates, v, color=c, lw=2.0 if "Target" in lab else 1.6, label=lab,
            ls="--" if lab == "Equal-weight" else "-")
ax.axhline(1, color="#c2c2c2", lw=0.8)
ax.set_ylabel("Value of $1 invested (buy-and-hold)"); ax.set_xlabel("Date")
ax.set_title("Out-of-sample test window (last 20% of days)"); ax.legend(fontsize=8, loc="upper left")
fig.autofmt_xdate(); finish(fig, "fig3_backtest.png")

# Plot how the optimal weights shift across the frontier as the target return rises, marking the chosen R
fig, ax = plt.subplots(figsize=(7.2, 4.2))
cols = [BLUE, ORANGE, AQUA, MAGENTA, "#008a17", "#6a4ce2", "#ec4647", "#f2a600", "#8a8a8a", "#191919"]
active = [i for i in range(n) if W_front[:, i].max() > 1e-4]
ax.stackplot(Rs * 100, *[W_front[:, i] * 100 for i in active], colors=[cols[i] for i in active],
             labels=[tick[i] for i in active], edgecolor="white", linewidth=0.6)
ax.axvline(R_tgt * 100, color=INK, ls=":", lw=1.2); ax.text(R_tgt * 100, 103, " chosen R", fontsize=8)
ax.set_xlim(Rs[0] * 100, Rs[-1] * 100); ax.set_ylim(0, 108)
ax.set_xlabel("Target return R (% per year)"); ax.set_ylabel("Weight (%)")
ax.set_title("How the optimal portfolio changes with the target return")
ax.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.01, 1))
finish(fig, "fig4_frontier_composition.png")
print("done")
