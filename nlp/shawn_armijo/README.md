# MATH 467 — Projected gradient with Armijo backtracking

This is an independent experiment using the same 10 stocks, stock seed 1,
chronological 80/20 split, and annualization (252 days) as `nlp/run.py`.
It imports the existing `nlp/data.py` and does not change other sections.

## Problem

Minimize `f(x) = (risk / 2) * x.T @ Q @ x - m.T @ x`, subject to
`sum(x) = 1` and `x >= 0`. Here `m` and `Q` are estimated annual returns
and covariance from the training period only. The risk-aversion parameter
is positive. This is a convex quadratic because Q is positive semidefinite.

This is a mean-variance tradeoff, **not** the group's original hard 15%
volatility constraint. Do not interpret its portfolios as guaranteed to
satisfy that cap. The risk-aversion values 5, 10, 20 are experimental choices,
not estimates of any investor's preferences.

## Algorithms

Both methods use `g = risk * Q @ x - m`, starting from equal weights.
The next iterate is `y = project(x - alpha * g)`. Projection is onto the
long-only, fully invested simplex; clipping and normalizing alone would
not generally be its Euclidean projection.

- Fixed step: alpha = 0.1/L or 1/L, where L is the largest eigenvalue of
  `risk * Q`. These are conservative and standard smooth-convex baselines.
- Armijo: start alpha = 1 at every iteration, halve alpha until
  `f(y) <= f(x) + 0.0001 * g.T @ (y - x)`.
- Common stopping condition: `norm(x - project(x - t*g)) / t <= 1e-7`,
  where `t = 1/L`. This residual is zero at a constrained optimum.
  Maximum 10,000 iterations; the summary flags nonconvergence.

The objective and projected-gradient residual should converge to the same
optimal values for a given risk aversion. Armijo may save iterations, but
extra objective evaluations can offset that advantage. Runtime is a single
measurement and may vary between runs. Similar optimized weights should yield
similar portfolio performance; the main comparison is solver efficiency.

## Run from the repository root

```bash
python -m pip install -r nlp/requirements.txt
python nlp/shawn_armijo/test_armijo.py
python nlp/shawn_armijo/armijo_experiment.py
```

The real experiment uses the existing data cache or downloads the dataset
through `nlp/data.py`. The unit tests require only NumPy, pandas and matplotlib
and do not download any data.

## Outputs

All generated files are saved under `nlp/shawn_armijo/results/`:

- `summary.csv`: convergence status, iterations, objective evaluations,
  runtime, objective, residual, annual expected return and volatility,
  out-of-sample buy-and-hold total return and maximum drawdown.
- `history.csv`: per-iteration objective, residual, accepted step and
  cumulative objective evaluations.
- `weights.csv`: allocation by ticker, method and risk aversion.
- `convergence_5.png`, `convergence_10.png`, `convergence_20.png`.
- `backtest_5.png`, `backtest_10.png`, `backtest_20.png`.

Equal weight is included as a portfolio benchmark (no solver statistics).
For each risk value, the backtest grows $1 without rebalancing, using only
held-out data for evaluation. The first test covers a known interior optimum,
and the second covers an optimum on the boundary of the simplex. Armijo is
also tested with a deliberately excessive initial step to exercise backtracking.
