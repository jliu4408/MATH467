# NLP part: maximum return under a volatility threshold

Nonlinear programming section of the MATH 467 portfolio project.
Project assumptions: one buy-and-hold decision, fractional shares, no fees, no borrowing or shorting.
Theorem numbers refer to Chong and Zak, *An Introduction to Optimization*, Chapters 20–22.

## 1. The problem

In the textbook's form (minimize f subject to h(x) = 0 and g(x) <= 0):

```
minimize    f(x) = -m'x                       (i.e. maximize the expected yearly return m'x)
subject to  h(x) = 1'x - 1 = 0                (all money invested)
            g_1(x) = x'Qx - sigma^2 <= 0      (volatility threshold, sigma = 15% yearly)
            g_{i+1}(x) = -x_i <= 0            (no shorting, i = 1, ..., 10)
```

| Symbol | Meaning |
|---|---|
| `x` | fraction of money in each of the 10 stocks (what we solve for) |
| `m` | each stock's average yearly return (e.g. VRSN 31.8%, ED 10.9%) |
| `Q` | 10x10 covariance matrix: diagonal = each stock's variance, off-diagonal = how pairs move together |
| `sigma` | volatility threshold: the most yearly volatility allowed (15%) |
| `lam` (λ) | Lagrange multiplier of h (budget) |
| `mu` (μ) | KKT multipliers of g: `mu_1` for the volatility threshold, `mu_2 ... mu_11` for no shorting |

**Why it's nonlinear:** the risk `x'Qx` has products `x_i x_j`. Those cross terms capture diversification (stocks that don't move together cancel out some risk), which the LP model's linear risk measure can't see.

**Why it's convex:** `f` is linear, `Q` is positive semidefinite so `g_1` is convex (Prop. 22.1), and the other constraints are linear, so the feasible set is convex. So **any KKT point is a global minimizer** (Thm 22.9), and every local minimizer is global (Thm 22.6).

## 2. KKT conditions (Thm 21.1)

At a regular point (Def. 21.2), a minimizer `x` has multipliers `lam` and `mu` with:

1. `mu >= 0`
2. `Df(x) + lam Dh(x) + mu' Dg(x) = 0'`, which here is `-m + lam*1 + 2*mu_1*Qx - (mu_2, ..., mu_11) = 0`
3. `mu' g(x) = 0`, i.e. `mu_1 (x'Qx - sigma^2) = 0` and `mu_{i+1} x_i = 0`

plus feasibility (`h(x) = 0`, `g(x) <= 0`). `mu_1` is the price of risk: how much extra return one more unit of allowed variance would buy. `mu_{i+1} > 0` means stock i is held at zero because buying it would lower the return.

## 3. Algorithm (`non-linear.py`)

The KKT conditions are only hard because we don't know the active set J(x) (which inequality constraints hold with equality, i.e. which stocks get zero weight). So we guess and check (`MaxReturnPortfolio.maximizer`):

1. **Volatility threshold inactive?** If the best stock alone is within the threshold, put everything in it (`mu_1 = 0`). Done.
2. **Otherwise, guess which stocks to hold** (smallest sets first). Set `x_i = 0` for the others and treat the volatility threshold as an equality. Lagrange's theorem (Thm 20.3) then has a closed-form answer (`solve_condition`): start from the min-variance mix of the held stocks and tilt toward the higher-return ones until the variance reaches `sigma^2`.
3. **Check the guess:** `x >= 0` (feasibility) and `mu >= 0` (KKT condition 1), with `mu_2, ..., mu_11` computed from KKT condition 2. If both pass, all KKT conditions hold, so by convexity this is the global minimizer. Stop.

The program also checks the answer against cvxpy.

**Files:** `non-linear.py` holds only the algorithm, as the class `MaxReturnPortfolio(cov, mean, max_vol)` (that is, Q, m and sigma) with methods `maximizer()` (the search above; returns the weights, volatility and return), `solve_condition(held)` (one case), `p_returns()` and `p_vol()`. `run.py` loads the data, calls the algorithm, checks it against cvxpy, traces the frontier, backtests, and saves `results/` and `figures/`. `data.py` loads the prices.

## 4. Data (same as the MLP part)

* Portfolio Optimization Book dataset `SP500_stocks_2015to2020` (daily S&P 500 prices). Cached as `data/SP500_stocks_2015to2020.csv`, which is downloaded automatically if missing and isn't committed.
* Same stock-selection rule as `MLP/mlp.py` with seed 1: ED, HUM, SLG, AES, VZ, IVZ, BMY, PNR, VRSN, CVX.
* `m` and `Q` are estimated on the first 80% of days (2015-01-06 to 2019-08-01) and converted to yearly values with 252 days. The last 20% (2019-08-02 to 2020-09-22) is the test set.

## 5. How to run

```bash
cd nlp
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py                # solve, check, frontier, backtest -> results/ and figures/  (~1 s)
python benchmark_runtime.py  # runtime study -> results/runtime.json, figures/fig5  (~1 min)
python build_docx.py         # rebuild NLP_report_addon.docx
```

Change `SIGMA` at the top of `run.py` to try another volatility threshold. Note: `lp/lp.py` reads `results/asset_stats.csv`, so keep that file's name and columns.

## 6. Results (sigma = 15%)

| Portfolio | Expected return | Volatility | Weights |
|---|---|---|---|
| **Ours** | **23.5%** | **15.0%** | VRSN 52.6%, ED 28.7%, HUM 16.1%, VZ 2.6% |
| Equal-weight | 8.6% | 13.4% | 10% each |

Our solution matches cvxpy to ~1e-6 (cvxpy's own accuracy). `mu_1 > 0`, so the volatility threshold is active.

**Compared with the LP** (`lp/lp.py`): the LP's 20%-cap portfolio has a true volatility of 14.9% and returns 22.1%. At about the same true risk, our model gets 23.5%, because it accounts for how stocks move together.

![frontier](figures/fig1_efficient_frontier.png)

![weights](figures/fig2_optimal_weights.png)

![backtest](figures/fig3_backtest.png)

Test period (buy-and-hold, includes the March 2020 crash): ours +0.5% total with a -31.5% worst drop, equal-weight -1.8% with -40.4%.

**Runtime:** about 2 ms per solve (182 of 1,013 possible guesses), about the same as cvxpy. Worst case is O(2^n n^3), so this method is for small portfolios only. See `figures/fig5_runtime_scaling.png`.

## 7. Caveats

* One stock selection (seed 1), so test results are a single draw.
* Expected returns are historical averages, which are noisy; that's why the model leans heavily on VRSN.
* `temp/projected_gradient.py` is an old iterative solver for the earlier min-variance version, kept for reference only.
