"""MATH 467: compare fixed-step and Armijo projected gradient descent."""
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RISK_AVERSION = [5.0, 10.0, 20.0]
TOL = 1e-7
MAX_ITER = 10000


def objective(x, m, Q, risk):
    # Minimize risk minus expected return.
    return 0.5 * risk * (x @ Q @ x) - m @ x


def gradient(x, m, Q, risk):
    return risk * Q @ x - m


def project(x):
    # Euclidean projection onto sum(w) = 1 and w >= 0.
    # Find the threshold theta such that sum(max(x_i - theta, 0)) = 1.
    u = np.sort(x)[::-1]
    totals = np.cumsum(u) - 1
    j = np.arange(1, len(x) + 1)
    k = np.where(u - totals / j > 0)[0][-1]
    theta = totals[k] / (k + 1)
    return np.maximum(x - theta, 0)


def projected_gradient(m, Q, risk, method, step, tol=TOL, max_iter=MAX_ITER):
    # All methods start with the same equal-weight portfolio.
    x = np.ones(len(m)) / len(m)
    # L bounds the change in the gradient. Use a common stopping test.
    L = risk * np.linalg.eigvalsh(Q)[-1]
    ref_step = 1 / L if L > 0 else 1.0
    c, rho = 1e-4, 0.5
    history = []
    evaluations = 1
    value = objective(x, m, Q, risk)
    accepted_step = 0.0
    start = perf_counter()

    for k in range(max_iter + 1):
        g = gradient(x, m, Q, risk)
        # Ordinary gradient need not vanish at a constrained optimum.
        residual = np.linalg.norm(x - project(x - ref_step * g)) / ref_step
        history.append({"iteration": k, "objective": value,
                        "residual": residual, "step": accepted_step,
                        "function_evaluations": evaluations})
        if residual <= tol or k == max_iter:
            break

        alpha = step
        while True:
            # Projection keeps every trial portfolio feasible.
            candidate = project(x - alpha * g)
            d = candidate - x
            new_value = objective(candidate, m, Q, risk)
            evaluations += 1

            # Use the actual projected displacement in the Armijo condition.
            if method == "fixed" or new_value <= value + c * (g @ d):
                break
            alpha *= rho
            if alpha < 1e-15:
                raise RuntimeError("Armijo step became too small")

        x, value = candidate, new_value
        accepted_step = alpha

    elapsed = perf_counter() - start
    return x, pd.DataFrame(history), elapsed


def buy_and_hold(x, test):
    # Same buy-and-hold convention as nlp/run.py: no rebalancing.
    value = ((1 + test.to_numpy()).cumprod(axis=0) * x).sum(axis=1)
    peak = np.maximum.accumulate(np.r_[1.0, value])[1:]
    return value, value[-1] - 1, (value / peak - 1).min()


def main():
    # Reuse the group's data loader; do not modify teammates' files.
    sys.path.insert(0, str(HERE.parent))
    from data import get_returns

    returns = get_returns(n_stocks=10, stock_seed=1)
    split = int(0.80 * len(returns))
    train, test = returns.iloc[:split], returns.iloc[split:]
    m = train.mean().to_numpy() * 252
    Q = train.cov().to_numpy() * 252
    tickers = returns.columns
    equal = np.ones(len(m)) / len(m)
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    summaries, histories, weights = [], [], []

    for risk in RISK_AVERSION:
        L = risk * np.linalg.eigvalsh(Q)[-1]
        # Compare with both a conservative and a standard fixed step.
        methods = [("Fixed (0.1/L)", "fixed", 0.1 / L),
                   ("Fixed (1/L)", "fixed", 1 / L),
                   ("Armijo", "armijo", 1.0)]
        fig, ax = plt.subplots()
        fig_value, ax_value = plt.subplots()
        ax_value.plot(test.index, buy_and_hold(equal, test)[0],
                      "--", label="Equal weight")

        for label, method, step in methods:
            x, history, elapsed = projected_gradient(m, Q, risk, method, step)
            last = history.iloc[-1]
            value, total, drawdown = buy_and_hold(x, test)
            assert np.isclose(x.sum(), 1) and np.all(x >= -1e-12)
            summaries.append({"risk_aversion": risk, "method": label,
                              "initial_step": step, "iterations": int(last.iteration),
                              "function_evaluations": int(last.function_evaluations),
                              "runtime_seconds": elapsed,
                              "converged": last.residual <= TOL,
                              "objective": last.objective, "residual": last.residual,
                              "expected_return": m @ x,
                              "volatility": np.sqrt(max(x @ Q @ x, 0)),
                              "test_return": total, "max_drawdown": drawdown})
            histories.append(history.assign(risk_aversion=risk, method=label))
            weights.append(pd.DataFrame({"risk_aversion": risk, "method": label,
                                         "ticker": tickers, "weight": x}))
            ax.semilogy(history.iteration, history.residual.clip(lower=1e-16),
                        label=label)
            ax_value.plot(test.index, value, label=label)

        # Equal weight is a portfolio benchmark, not an optimization method.
        _, total, drawdown = buy_and_hold(equal, test)
        summaries.append({"risk_aversion": risk, "method": "Equal weight",
                          "objective": objective(equal, m, Q, risk),
                          "expected_return": m @ equal,
                          "volatility": np.sqrt(equal @ Q @ equal),
                          "test_return": total, "max_drawdown": drawdown})
        weights.append(pd.DataFrame({"risk_aversion": risk, "method": "Equal weight",
                                     "ticker": tickers, "weight": equal}))
        ax.axhline(TOL, color="gray", linestyle=":", label="Tolerance")
        ax.set(xlabel="Iteration", ylabel="Projected gradient residual",
               title=f"Convergence (risk aversion = {risk:g})")
        ax.legend()
        fig.savefig(output / f"convergence_{risk:g}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
        ax_value.set(xlabel="Date", ylabel="Value of $1", title=f"Test period (risk = {risk:g})")
        ax_value.legend()
        fig_value.autofmt_xdate()
        fig_value.savefig(output / f"backtest_{risk:g}.png", dpi=180, bbox_inches="tight")
        plt.close(fig_value)

    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "summary.csv", index=False, na_rep="")
    pd.concat(histories, ignore_index=True).to_csv(output / "history.csv", index=False)
    pd.concat(weights, ignore_index=True).to_csv(output / "weights.csv", index=False)
    print(summary.to_string(index=False))
    print(f"\nResults saved in {output}")


if __name__ == "__main__":
    main()
