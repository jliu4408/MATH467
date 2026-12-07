# MATH 467
# Final Project: Nonlinear Programming
# Name: Zeqin (Kevin) Wang
# Email: kwang846@usc.edu

"""Runtime benchmark:  python benchmark_runtime.py   -> results/runtime.json, figures/fig5_runtime_scaling.png

1. Times our KKT solver and cvxpy on the 10-stock problem (median of 20 runs).
2. Re-solves with 4 to 16 stocks to show how the runtime grows with the number of stocks.
"""
# Import modules for timing, saving results and plotting
import importlib
import json
import platform
import subprocess
import sys
import time
from itertools import combinations
from math import comb
from pathlib import Path

import cvxpy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import data

# Load our model from non-linear.py (the dash in the name means a normal import statement can't be used)
model = importlib.import_module("non-linear")

HERE = Path(__file__).parent
REPEATS = 20


def build_problem(n_stocks):
    # Estimate m and Q on the first 80% of days, the same way as run.py
    returns = data.get_returns(n_stocks, 1)
    train = returns.iloc[:int(len(returns) * 0.80)]
    return train.mean().to_numpy() * 252, train.cov().to_numpy() * 252


def solve_cvxpy(Q, m, sigma):
    # Solve the same model with cvxpy, the off-the-shelf solver we compare against
    x = cp.Variable(len(m))
    cp.Problem(cp.Minimize(-m @ x), [cp.sum(x) == 1, cp.quad_form(x, cp.psd_wrap(Q)) <= sigma**2, x >= 0]).solve(solver=cp.CLARABEL)
    return x.value


def middle_threshold(Q, m):
    # Pick a volatility threshold halfway between the lowest possible volatility and that of the highest-return stock, so the threshold is always active
    x = cp.Variable(len(m))
    cp.Problem(cp.Minimize(cp.quad_form(x, cp.psd_wrap(Q))), [cp.sum(x) == 1, x >= 0]).solve(solver=cp.CLARABEL)
    lowest = np.sqrt(x.value @ Q @ x.value)
    best = np.argmax(m)
    return 0.5 * (lowest + np.sqrt(Q[best, best]))


def cases_checked(n, held):
    # Count the cases maximizer() tries before reaching the held set: every smaller set, then the same-size sets before it
    k = len(held)
    smaller = sum(comb(n, j) for j in range(2, k))
    return smaller + list(combinations(range(n), k)).index(tuple(held)) + 1


def median_ms(fn, repeats=REPEATS):
    # Run a function several times and keep the median time in milliseconds
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return 1000 * float(np.median(times))


# ---------------------------------------------------------------- 1. the 10-stock problem
# Time our solver and cvxpy on the actual project problem (15% volatility threshold)
SIGMA = 0.15
m, Q = build_problem(10)
portfolio = model.MaxReturnPortfolio(Q, m, SIGMA)
x, _, _ = portfolio.maximizer()
held = [int(i) for i in np.where(x > 1e-9)[0]]
guesses = cases_checked(10, held)
ours_ms = median_ms(lambda: model.MaxReturnPortfolio(Q, m, SIGMA).maximizer())
cvxpy_ms = median_ms(lambda: solve_cvxpy(Q, m, SIGMA))

# Time a single guess (one closed-form Lagrange solve) to check that total time = guesses x time per guess
per_guess_ms = median_ms(lambda: portfolio.solve_condition(held), repeats=500)

# Check x is a regular point (Def. 21.2): Dh(x) = 1, Dg_1(x) = 2Qx, and Dg_{i+1}(x) = -e_i for each active x_i = 0 are linearly independent
active = [np.ones(10), 2 * Q @ x] + [-np.eye(10)[i] for i in range(10) if x[i] <= 1e-9]
regular = bool(np.linalg.matrix_rank(np.array(active)) == len(active))

# Time the whole run.py program
start = time.perf_counter()
subprocess.run([sys.executable, str(HERE / "run.py")], capture_output=True, check=True, cwd=HERE)
pipeline_s = time.perf_counter() - start


# ---------------------------------------------------------------- 2. scaling with the number of stocks
# For each number of stocks, time our solver and cvxpy at a volatility threshold that is active, and record how many guesses were needed
scaling = []
for n in [4, 6, 8, 10, 12, 14, 16]:
    m_n, Q_n = build_problem(n)
    threshold = middle_threshold(Q_n, m_n)
    portfolio_n = model.MaxReturnPortfolio(Q_n, m_n, threshold)
    x_n, _, _ = portfolio_n.maximizer()
    guesses_n = cases_checked(n, [int(i) for i in np.where(x_n > 1e-9)[0]])
    reps = 5 if n >= 14 else REPEATS
    scaling.append({
        "n": n, "guesses": guesses_n, "worst_case_guesses": 2**n - n - 1,
        "stocks_held": int((x_n > 1e-9).sum()),
        "ours_ms": median_ms(lambda: model.MaxReturnPortfolio(Q_n, m_n, threshold).maximizer(), reps),
        "cvxpy_ms": median_ms(lambda: solve_cvxpy(Q_n, m_n, threshold), reps),
        "max_diff_vs_cvxpy": float(np.abs(x_n - solve_cvxpy(Q_n, m_n, threshold)).max()),
    })
    print(scaling[-1])

# Estimate how much the runtime multiplies per added stock with a straight-line fit on the log scale
slope = np.polyfit([s["n"] for s in scaling], np.log([s["ours_ms"] for s in scaling]), 1)[0]


# ---------------------------------------------------------------- 3. save
# Save all timings along with the machine they were measured on
cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
out = {
    "machine": {"cpu": cpu or platform.processor(), "python": platform.python_version()},
    "repeats": REPEATS, "sigma": SIGMA,
    "ours_ms": ours_ms, "cvxpy_ms": cvxpy_ms, "per_guess_ms": per_guess_ms,
    "guesses_checked": guesses, "worst_case_guesses": 2**10 - 10 - 1, "stocks_held": len(held),
    "regular_point": regular, "n_active_constraints": len(active),
    "min_eig_Q": float(np.linalg.eigvalsh(Q)[0]), "pipeline_seconds": pipeline_s,
    "scaling": scaling, "growth_per_stock": float(np.exp(slope)),
}
json.dump(out, open(HERE / "results" / "runtime.json", "w"), indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "scaling"}, indent=1))

# Plot runtime against the number of stocks on a log scale for both solvers
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e7e7e7", "legend.frameon": False, "font.size": 10})
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ns = [s["n"] for s in scaling]
ax.semilogy(ns, [s["ours_ms"] for s in scaling], "o-", color="#257de0", lw=2, label="Our KKT solver")
ax.semilogy(ns, [s["cvxpy_ms"] for s in scaling], "s--", color="#8a8a8a", lw=1.6, label="cvxpy")
ax.axvline(10, color="#c2c2c2", ls=":", lw=1.2)
ax.set_xlabel("Number of stocks")
ax.set_ylabel("Median solve time (ms, log scale)")
ax.set_title("Runtime vs number of stocks", loc="left", fontweight="bold")
ax.legend(fontsize=8, loc="upper left")
fig.savefig(HERE / "figures" / "fig5_runtime_scaling.png", dpi=220, bbox_inches="tight", facecolor="white")
