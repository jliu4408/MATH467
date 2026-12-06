"""TEMPORARY / NOT PART OF THE SUBMISSION: projected gradient method for (P), kept for later review.

    (P)  minimize (1/2) w'Qw  s.t.  1'w = 1,  m'w >= R,  w >= 0

NOTE: this solves the EARLIER min-variance version of the model, not the current max-return model.
Removed from the main pipeline because the KKT active-set method already gives the exact answer and stays within the assigned Lagrange/KKT/convexity
material (projected gradient is Chong & Zak Ch. 23, outside chapters 20-22).

Run from the nlp/ folder:  .venv/bin/python temp/projected_gradient.py
It solves the target-return problem by projected gradient (with and without Nesterov
momentum), compares to the KKT answer, and saves temp/fig_pg_convergence.png.
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data


def project_simplex(v):
    """Euclidean projection onto {w >= 0, sum w = 1} (sort-based, O(n log n))."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    k = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - css / k > 0)[0][-1]
    return np.maximum(v - css[rho] / (rho + 1), 0.0)


def pg_auglag(Q, m, R, rho=50.0, outer=400, inner=20000, w0=None, accel=True, inner_tol=1e-8):
    """Projected gradient on the simplex + augmented Lagrangian for m'w >= R.

    Inner problem (fixed nu >= 0):
        min_{w in simplex} F(w) = 1/2 w'Qw + (1/(2rho)) [max(0, nu+rho(R-m'w))^2 - nu^2]
        grad F = Qw - max(0, nu+rho(R-m'w)) m
    Step:       w <- P_simplex(w - grad F(w) / L),  L = lambda_max(Q) + rho ||m||^2
    Multiplier: nu <- max(0, nu + rho (R - m'w))"""
    n = len(m)
    L = np.linalg.eigvalsh(Q)[-1] + rho * (m @ m)
    w = np.ones(n) / n if w0 is None else w0.copy()
    nu = 0.0
    hist = dict(obj=[], dw=[], w=[])
    for _ in range(outer):
        y, t = w.copy(), 1.0
        for _ in range(inner):
            mult = max(0.0, nu + rho * (R - m @ y))
            w_new = project_simplex(y - (Q @ y - mult * m) / L)
            if accel:
                t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
                y = w_new + ((t - 1) / t_new) * (w_new - w)
                t = t_new
            else:
                y = w_new
            step = np.linalg.norm(w_new - w)
            w = w_new
            hist["obj"].append(0.5 * w @ Q @ w); hist["dw"].append(step); hist["w"].append(w)
            if step < inner_tol:
                break
        nu_new = max(0.0, nu + rho * (R - m @ w))
        done = abs(nu_new - nu) < 1e-12 and hist["dw"][-1] < 1e-11
        nu = nu_new
        if done:
            break
    return w, nu, {k: np.array(v) for k, v in hist.items()}


if __name__ == "__main__":
    ret = data.get_returns(10, 1)
    est = ret.iloc[:int(len(ret) * 0.80)]
    Q, m = est.cov().values * 252, est.mean().values * 252
    import cvxpy as cp
    def min_var(R):
        x = cp.Variable(len(m))
        cp.Problem(cp.Minimize(cp.quad_form(x, cp.psd_wrap(Q))), [cp.sum(x) == 1, m @ x >= R, x >= 0]).solve()
        return x.value
    R_mv = m @ min_var(-1e3)
    R = R_mv + 0.5 * (m.max() - R_mv)
    w_star = min_var(R)
    f_star = 0.5 * w_star @ Q @ w_star

    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
    for accel, lab, c in [(False, "Projected gradient", "#257de0"), (True, "Projected gradient + momentum", "#f47230")]:
        w, nu, h = pg_auglag(Q, m, R, accel=accel)
        print(f"{lab}: {len(h['obj'])} iterations, max|w - w_KKT| = {abs(w - w_star).max():.2e}, nu = {nu:.4f}")
        k = np.arange(1, len(h["obj"]) + 1)
        axs[0].semilogy(k, np.maximum(np.linalg.norm(h["w"] - w_star, axis=1), 1e-17), color=c, label=lab)
        axs[1].semilogy(k, np.maximum(abs(h["obj"] - f_star), 1e-17), color=c, label=lab)
    axs[0].set_title("Distance to optimum ||w_k - w*||"); axs[1].set_title("Objective gap |f(w_k) - f*|")
    axs[0].legend(fontsize=8)
    for a in axs: a.set_xlabel("Gradient iteration k (all outer loops)")
    fig.savefig(Path(__file__).parent / "fig_pg_convergence.png", dpi=150, bbox_inches="tight")
