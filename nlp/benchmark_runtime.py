# MATH 467
# Final Project: Nonlinear Programming
# Name: Zeqin (Kevin) Wang
# Email: kwang846@usc.edu

"""Runtime benchmark for the KKT active-set method:  python benchmark_runtime.py

1. Times every solver on the 10-stock problem (median of repeated runs) and counts
   how many KKT guesses the active-set method checks before stopping.
2. Re-runs the method with more and more stocks to show how the runtime grows,
   compared with cvxpy, and checks regularity of the solution (needed by Thm 21.1).
Writes results/runtime.json and figures/fig5_runtime_scaling.png.
"""
# Import modules for timing, saving results and plotting
import json, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Import the data loader, the hand-written solvers and the reference solvers
import data
import solvers as S
import refsolvers as RS

HERE = Path(__file__).parent
REPEATS = 20
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"


def build_problem(n_stocks):
    # Estimate Q and m on the first 80% of days and set the target return halfway up the frontier, same as run_all.py
    ret = data.get_returns(n_stocks, 1)
    est = ret.iloc[:int(len(ret) * 0.80)]
    Q, m = est.cov().values * 252, est.mean().values * 252
    R_mv = m @ S.kkt_active_set(Q, m, -1e3)[0]
    return Q, m, R_mv + 0.5 * (m.max() - R_mv)


def median_time(fn, repeats=REPEATS):
    # Run the function several times and keep the median wall-clock time in milliseconds
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times))


def count_guesses(Q, m, R):
    # Count the linear systems the active-set method solves by wrapping solve_on_support with a counter
    original, calls = S.solve_on_support, [0]

    def counted(*args):
        calls[0] += 1
        return original(*args)
    S.solve_on_support = counted
    try:
        w = S.kkt_active_set(Q, m, R)[0]
    finally:
        S.solve_on_support = original
    return calls[0], w


def is_regular(m, w, tol=1e-9):
    # Check Def. 21.2: gradients of the active constraints (budget, return if binding, w_i >= 0 at zero) are linearly independent
    n = len(m)
    grads = [np.ones(n), m] + [np.eye(n)[i] for i in range(n) if w[i] <= tol]
    G = np.array(grads)
    return bool(np.linalg.matrix_rank(G) == len(grads)), len(grads)

# ------------------------------------------------ 1. the 10-stock problem
# Time each solver on the actual project problem
Q, m, R = build_problem(10)
n = len(m)
t10 = {
    "Lagrange (equality only)": median_time(lambda: S.lagrange_equality(Q, m, R)),
    "KKT active-set (hand-written)": median_time(lambda: S.kkt_active_set(Q, m, R)),
    "cvxpy / Clarabel": median_time(lambda: RS.ref_cvxpy(Q, m, R)),
    "scipy SLSQP": median_time(lambda: RS.ref_slsqp(Q, m, R)),
}

# Count the guesses checked, compare with the worst case 2(2^n - 1), and check regularity at the solution
guesses, w_star = count_guesses(Q, m, R)
regular, n_active = is_regular(m, w_star)
support = int((w_star > 1e-9).sum())

# Time a single KKT guess (one linear solve on the support) to explain the total
S_star = list(np.where(w_star > 1e-9)[0])
t_guess = median_time(lambda: S.solve_on_support(Q, m, R, S_star, True), repeats=200)

# Time the full run_all.py pipeline (all solves, 70-point frontier, max-Sharpe search, backtest, figures)
t0 = time.perf_counter()
subprocess.run([sys.executable, str(HERE / "run_all.py")], capture_output=True, check=True, cwd=HERE)
t_pipeline = time.perf_counter() - t0

# ------------------------------------------------ 2. scaling with the number of stocks
# For each portfolio size, time the active-set method and cvxpy, and record the guesses checked
sizes = [4, 6, 8, 10, 12, 14, 16]
scaling = []
for k in sizes:
    Qk, mk, Rk = build_problem(k)
    g, wk = count_guesses(Qk, mk, Rk)
    rep = 5 if k >= 14 else REPEATS
    scaling.append(dict(
        n=k, guesses=g, worst_case_guesses=2 * (2 ** k - 1), support=int((wk > 1e-9).sum()),
        kkt_ms=median_time(lambda: S.kkt_active_set(Qk, mk, Rk), rep),
        cvxpy_ms=median_time(lambda: RS.ref_cvxpy(Qk, mk, Rk), rep),
        max_diff_vs_cvxpy=float(abs(wk - RS.ref_cvxpy(Qk, mk, Rk)).max()),
    ))
    print(scaling[-1])

# Estimate the growth factor per extra stock from a log-linear fit of runtime vs n
slope = np.polyfit([s["n"] for s in scaling], np.log([s["kkt_ms"] for s in scaling]), 1)[0]

# Save everything, including the machine it ran on
cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
out = dict(machine=dict(cpu=cpu or platform.processor(), python=platform.python_version(), numpy=np.__version__),
           repeats=REPEATS, n=n, target_R=R, median_ms=t10, guesses_checked=guesses,
           worst_case_guesses=2 * (2 ** n - 1), support_size=support, ms_per_guess=t_guess,
           regular_point=regular, n_active_constraints=n_active, min_eig_Q=float(np.linalg.eigvalsh(Q)[0]),
           pipeline_seconds=t_pipeline,
           scaling=scaling, growth_factor_per_stock=float(np.exp(slope)))
json.dump(out, open(HERE / "results" / "runtime.json", "w"), indent=2)
print(json.dumps({k: v for k, v in out.items() if k != "scaling"}, indent=1))

# Plot runtime vs number of stocks on a log scale for both methods
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.grid": True, "grid.color": "#e7e7e7", "legend.frameon": False})
fig, ax = plt.subplots(figsize=(7.2, 4.0))
ns = [s["n"] for s in scaling]
ax.semilogy(ns, [s["kkt_ms"] for s in scaling], "o-", color=BLUE, lw=2, label="KKT active-set (hand-written)")
ax.semilogy(ns, [s["cvxpy_ms"] for s in scaling], "s--", color=GREY, lw=1.6, label="cvxpy / Clarabel")
ax.axvline(10, color="#c2c2c2", ls=":", lw=1.2)
ax.text(10.1, ax.get_ylim()[1] * 0.6, " our problem (n = 10)", fontsize=8, color="#666666")
ax.set_xlabel("Number of stocks n"); ax.set_ylabel("Median solve time (ms, log scale)")
ax.set_title("Runtime vs portfolio size", loc="left", fontweight="bold")
ax.legend(fontsize=8, loc="upper left")
fig.savefig(HERE / "figures" / "fig5_runtime_scaling.png", dpi=220, bbox_inches="tight", facecolor="white")
