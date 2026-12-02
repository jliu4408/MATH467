# NLP part: minimum-variance (Markowitz) portfolio

Nonlinear programming section of the MATH 467 portfolio project. Project assumptions: one fixed buy-and-hold decision, fractional shares, no fees, no borrowing/shorting. Textbook references are to Chong and Zak, *An Introduction to Optimization* (5th ed.).

## 1. The problem in plain language

We pick 10 stocks. Stocks move together, so the risk of a portfolio is not the sum of the stocks' risks. Instead of the linear "maximize return" model, we **minimize the portfolio's risk (variance) while demanding a minimum return**.

```
minimize    (1/2) w' Q w                (portfolio variance, a quadratic = nonlinear function)
subject to  1' w = 1                    (all capital is invested)
            m' w >= R                   (expected return at least the target)
            w >= 0                      (no shorting, no borrowing)
```

| Symbol | Meaning |
|---|---|
| `w` (10 numbers) | fraction of money in each stock (the decision variable) |
| `Q` (10x10) | annualized covariance matrix of daily returns (diagonal = variances, off-diagonal = how stocks move together) |
| `m` | annualized mean return of each stock |
| `R` | target return (we use 21.9%/yr; the frontier uses all feasible R) |
| `1` | vector of ones, so `1'w` = sum of weights |

**Why nonlinear:** `w'Qw` has products `w_i w_j`. Because of the off-diagonal terms (correlations), diversification lowers risk, which a linear model cannot capture.

## 2. Theory

* **Lagrange (Ch. 20, Thm 20.3; Sec. 20.6 for quadratic objective with linear equality constraints).** With equality constraints only, `Qw + A'lambda = 0, Aw = b` is one linear system. We use it as a baseline; it allows shorting and returns a negative weight (-11.3%), so inequality constraints matter.
* **KKT (Ch. 21, Thm 21.1).** Lagrangian `L = 1/2 w'Qw + lam(1'w-1) + nu(R - m'w) - eta'w`. At a solution:
  1. stationarity `Qw + lam*1 - nu*m - eta = 0`
  2. feasibility `1'w=1, m'w>=R, w>=0`
  3. dual feasibility `nu>=0, eta>=0`
  4. complementary slackness `nu(R-m'w)=0, eta_i w_i=0`
* **Convexity (Ch. 22).** `Q` is positive semidefinite (Prop. 22.1) so the objective is convex, and the constraints are linear, so the problem is convex. Then **a KKT point is a global minimizer** (Thm 22.9) and local = global (Thm 22.6). Our check of KKT therefore *proves* optimality, no second-order test needed.
* Interpretation: `nu` is the **shadow price of return** = extra variance-units needed per extra unit of target return (here 0.081). `eta_i > 0` for a stock means its weight is held at 0 because the constraint binds.
* Max-Sharpe (rf = 0) is `max m'w / sqrt(w'Qw)` over the same set; it is the point on the frontier with the best return/risk ratio (found by a 1-D search over `R`).

## 3. Algorithms (all in `solvers.py`)

1. **Lagrange equality solve** (`lagrange_equality`): solve the 12x12 Lagrange linear system `Qw + A'lambda = 0, Aw = b`. No inequality handling, so it is only a baseline that shows shorting appears without `w >= 0`.
2. **KKT active-set method** (`kkt_active_set`), the main method. The KKT conditions are hard only because we don't know *which* inequalities are active (which stocks get weight 0, and whether the return target binds). So we guess:
   * Pick a support `S` (the stocks we hold) and whether `m'w = R` is active.
   * With the guess fixed, set `w_i = 0` off `S` and the KKT conditions become **linear equations**: the same Lagrange system as method 1, restricted to `S` (`solve_on_support`).
   * Compute `eta = Qw + lam*1 - nu*m` from stationarity, then **check the signs**: `w_S >= 0`, `m'w >= R`, `nu >= 0`, `eta >= 0`. If they all hold, the guess was right: we have a KKT point.
   * Try supports from size 1 up to 10 (at most 2 x 1023 small linear solves, a fraction of a millisecond each).
   * Because `Q` is positive definite, the problem is strictly convex, so the KKT point found is **the unique global minimizer** (Thm 22.9). No step sizes, no iterations, no tolerance tuning: the answer is exact up to rounding.
3. **KKT checker** (`kkt_residual`): given any `w`, recovers `lam, nu, eta` and reports every KKT residual. Used to verify the answer.

Enumerating supports is only practical for a small number of stocks (2^n guesses); for hundreds of stocks one would use an iterative method instead (e.g. projected gradient, Ch. 23, outside the assigned chapters).

**Runtime** (`benchmark_runtime.py` -> `results/runtime.json`, `figures/fig5_runtime_scaling.png`): on the 10-stock problem the KKT method checks 384 of the 2,046 possible guesses and takes ~5.8 ms (median of 20 runs), vs ~1.5 ms for cvxpy and ~0.5 ms for SLSQP. Worst case is O(2^n n^3); measured runtime grows ~1.9x per added stock (n = 4 to 16).

**Reference solvers** (`refsolvers.py`, validation only): cvxpy with Clarabel and `scipy.optimize` SLSQP.

## 4. Data (same as the MLP part)

* Portfolio Optimization Book dataset `SP500_stocks_2015to2020` (daily prices, 1440 days, 2015-01-05 to 2020-09-22), `github.com/dppalomar/pob`. Cached as `data/SP500_stocks_2015to2020.csv` (downloaded and converted automatically the first time if missing).
* Same selection rule as `MLP/mlp.py`: stocks with complete prices over the first 60% of days, 10 chosen with `np.random.default_rng(1)` (`ED, HUM, SLG, AES, VZ, IVZ, BMY, PNR, VRSN, CVX`).
* Daily simple returns (`pct_change`). `Q` and `m` are estimated on the **first 80%** of days (2015-01-06 to 2019-08-01, = MLP train + validation) and annualized with 252 days; the **last 20%** (2019-08-02 to 2020-09-22) is the test set, as in the MLP part. Risk-free rate = 0 (Sharpe = return / volatility).

## 5. How to run

```bash
cd nlp
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py          # solves, validates, writes figures/ and results/ (~2 s)
python benchmark_runtime.py  # timing + scaling study (~1 min)
python build_docx.py       # rebuilds NLP_report_addon.docx from results/
```
Change `STOCK_SEED`, `N_STOCKS`, `TARGET_FRACTION` at the top of `run_all.py` to try other stock selections / targets. Files: `data.py` (loading), `solvers.py` (hand-written methods), `refsolvers.py` (cvxpy/SLSQP), `run_all.py` (everything), `results/` (CSV + `results.json`).

## 6. Results

**Validation (target R = 21.9%).** Hand-written weights vs cvxpy: max difference 1.5e-12; vs SLSQP: 3.5e-8; max-Sharpe weights vs cvxpy: 1.4e-8. Weights sum to 1, all >= 0. KKT residuals: stationarity 1e-17, `nu = 0.081 >= 0`, all `eta_i >= 0`, complementary slackness 5e-18.

| Portfolio | Exp. return | Volatility | Sharpe | Weights |
|---|---|---|---|---|
| Min-variance | 12.0% | 11.6% | 1.04 | ED 36.5, VZ 18.5, VRSN 11.6, HUM 8.8, CVX 8.3, BMY 7.1, PNR 4.7, SLG 4.1, IVZ 0.5 |
| **Target return (R=21.9%)** | **21.9%** | **14.0%** | **1.56** | VRSN 45.8, ED 31.2, HUM 15.3, VZ 7.6 |
| Max-Sharpe | 22.8% | 14.6% | 1.57 | VRSN 49.7, ED 29.8, HUM 15.8, VZ 4.7 |
| Equal-weight | 8.6% | 13.4% | 0.64 | 10% each |

![frontier](figures/fig1_efficient_frontier.png)
Efficient frontier: the long-only frontier (blue) is below the one where shorting is allowed (dashed). The equal-weight portfolio is far inside the frontier (inefficient).

![weights](figures/fig2_optimal_weights.png)

![composition](figures/fig4_frontier_composition.png)
As the target return rises, the optimizer moves from a diversified low-risk mix (ED, VZ) into the high-return stock VRSN until it holds only VRSN at the maximum return.

![backtest](figures/fig3_backtest.png)

Out-of-sample (buy-and-hold on the test window, which includes the March 2020 crash):

| Portfolio | Total return | Ann. vol | Sharpe | Max drawdown |
|---|---|---|---|---|
| Min-variance | -0.2% | 29.5% | 0.14 | -32.1% |
| Target return | 0.9% | 32.0% | 0.18 | -30.6% |
| Max-Sharpe | 0.7% | 32.6% | 0.18 | -31.1% |
| Equal-weight | -1.8% | 33.7% | 0.12 | -40.4% |

**Takeaways:** (1) the in-sample trade-off is mild: going from min-variance to a 21.9% target costs only 2.4 points of volatility; (2) out of sample the high forecast returns did not materialize (a known weakness: mean returns are very noisy, so the optimizer concentrates in a few stocks), but the optimized portfolios still beat equal weight in Sharpe and drawdown; (3) unlike the MLP, no tuning is needed and the solution is a certified global optimum.

## 7. Caveats

* Only 10 stocks from one random seed, so out-of-sample results are one draw; results differ for other seeds.
* Expected returns are historical means (no forecasting); risk-free rate is 0; annualization uses 252 days.
* Out-of-sample numbers are not comparable one-to-one with Jasmine's "average return" metric.
* `temp/projected_gradient.py` is an earlier iterative solver kept for reference only (not used by `run_all.py`).
* `NLP_report_addon.docx` mirrors the formatting of the MLP section of the group report (Times New Roman, plain headings).
