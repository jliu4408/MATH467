# MATH 467
# Final Project: Nonlinear Programming
# Name: Zeqin (Kevin) Wang
# Email: kwang846@usc.edu

"""Reference solvers used only to validate the hand-written ones (not part of the method)."""
# Import cvxpy and scipy as independent off-the-shelf solvers to compare against
import numpy as np
import cvxpy as cp
from scipy.optimize import minimize


def ref_cvxpy(Q, m, R):
    # Write problem (P) directly in cvxpy and solve it with Clarabel at tight tolerances
    n = len(m)
    w = cp.Variable(n)
    prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(w, cp.psd_wrap(Q))),
                      [cp.sum(w) == 1, m @ w >= R, w >= 0])
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-12, tol_gap_rel=1e-12,
               tol_feas=1e-12)
    return w.value


def ref_slsqp(Q, m, R, w0=None):
    # Start from the equal-weight portfolio unless a starting point is given
    n = len(m)
    w0 = np.ones(n) / n if w0 is None else w0

    # Solve (P) with SLSQP, passing the budget/return constraints and the no-shorting bounds
    cons = [dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones(n)),
            dict(type="ineq", fun=lambda w: m @ w - R, jac=lambda w: m)]
    r = minimize(lambda w: 0.5 * w @ Q @ w, w0, jac=lambda w: Q @ w,
                 bounds=[(0, None)] * n, constraints=cons, method="SLSQP",
                 options=dict(ftol=1e-15, maxiter=1000))
    return r.x
