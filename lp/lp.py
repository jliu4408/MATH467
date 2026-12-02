"""MATH 467: maximize estimated return subject to a risk cap (linear program)."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

# Go up from the lp folder to find the sibling nlp folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "nlp" / "results" / "asset_stats.csv"
RISK_CAPS = [0.17, 0.20, 0.24]


def solve_lp(returns, vols, cap):
    """Return (weights, est_return) maximizing returns @ w s.t. vols @ w <= cap."""
    n = len(returns)
    result = linprog(
        c=-np.asarray(returns),      # linprog minimizes, so negate to maximize
        A_ub=[vols], b_ub=[cap],     # weighted-average volatility <= cap
        A_eq=[np.ones(n)], b_eq=[1], # weights sum to 1
        bounds=(0, None),            # weights >= 0
        method="highs-ds",           # dual simplex (the old "simplex" option was removed)
    )
    if not result.success:
        raise ValueError(f"No solution for cap {cap}: {result.message}")
    return result.x, -result.fun


def small_test():
    """Two stocks where the answer is known: A (10%, vol 10%), B (20%, vol 30%).
    With a 20% cap: 0.10 + 0.20*wB = 0.20 -> wB = 0.5, return = 0.15."""
    w, r = solve_lp([0.10, 0.20], [0.10, 0.30], 0.20)
    assert np.allclose(w, [0.5, 0.5]) and np.isclose(r, 0.15)
    print("Two-stock test passed: weights", np.round(w, 4), "return", round(r, 4))


def main():
    small_test()

    # First column holds the tickers; the rest are exp_return and volatility
    stats = pd.read_csv(CSV_PATH, index_col=0)
    returns = stats["exp_return"].to_numpy()
    vols = stats["volatility"].to_numpy()

    for cap in RISK_CAPS:
        w, r = solve_lp(returns, vols, cap)
        print(f"\nRisk cap {cap:.0%}: estimated return = {r:.4%}, "
              f"risk used = {vols @ w:.4%}")
        for ticker, weight in zip(stats.index, w):
            if weight > 1e-9:  # skip stocks with zero weight
                print(f"  {ticker}: {weight:.4f}")


if __name__ == "__main__":
    main()
