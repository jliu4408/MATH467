# MATH 467
# Final Project: Nonlinear Programming
# Name: Zeqin (Kevin) Wang
# Email: kwang846@usc.edu

"""Hand-written solvers for the long-only Markowitz problem

    (P)  minimize   (1/2) w' Q w
         subject to 1' w = 1,   m' w >= R,   w >= 0

Q = annualised covariance matrix, m = annualised mean returns, R = target return.
Notation follows Chong & Zak, An Introduction to Optimization (5th ed.):
Lagrange condition (Thm 20.3), KKT (Thm 21.1), convex sufficiency (Thm 22.9).
"""
from itertools import combinations

# Import numpy for the linear algebra
import numpy as np


def lagrange_equality(Q, m, R):
    """Method 1: min 1/2 w'Qw s.t. 1'w = 1, m'w = R (shorting allowed), Sec. 20.6."""
    # Stack both equality constraints into A w = b, with A = [1'; m'] and b = [1; R]
    n = len(m)
    A = np.vstack([np.ones(n), m])

    # Solve the Lagrange condition Qw + A'lambda = 0, Aw = b as one linear system
    K = np.block([[Q, A.T], [A, np.zeros((2, 2))]])
    sol = np.linalg.solve(K, np.concatenate([np.zeros(n), [1.0, R]]))
    return sol[:n], sol[n:]


def solve_on_support(Q, m, R, S, return_active):
    """Solve the KKT equations assuming only the stocks in S are held (w_i = 0 elsewhere)."""
    # Build the equality constraints on the support, adding m_S'w_S = R only if the return constraint is assumed to bind
    k = len(S)
    if return_active:
        A, b = np.vstack([np.ones(k), m[S]]), [1.0, R]
    else:
        A, b = np.ones((1, k)), [1.0]

    # Solve the Lagrange condition restricted to the support (same system as Method 1, but on a face of the simplex)
    r = A.shape[0]
    K = np.block([[Q[np.ix_(S, S)], A.T], [A, np.zeros((r, r))]])
    sol = np.linalg.solve(K, np.concatenate([np.zeros(k), b]))

    # Spread the support weights back into a full-length vector, and read off lambda and nu (nu = 0 if inactive)
    w = np.zeros(len(m))
    w[list(S)] = sol[:k]
    lam = sol[k]
    nu = -sol[k + 1] if return_active else 0.0
    return w, lam, nu


def kkt_active_set(Q, m, R, tol=1e-10):
    """Method 2: find the KKT point of (P) by guessing which constraints are active.

    For each guess (support S, return constraint active or not) the KKT conditions
    become a linear system. The guess is right when the solution also satisfies the
    sign conditions (w_S >= 0, nu >= 0, eta >= 0) and feasibility. Q is positive
    definite, so (P) is strictly convex and the KKT point found is the unique global
    minimizer (Thm 22.9)."""
    n = len(m)

    # For each support size and each subset of stocks, try both cases for the return constraint
    for k in range(1, n + 1):
        for S in combinations(range(n), k):
            for return_active in (False, True):

                # Skip guesses whose KKT system has no unique solution (e.g., one stock with two equality constraints)
                try:
                    w, lam, nu = solve_on_support(Q, m, R, list(S), return_active)
                except np.linalg.LinAlgError:
                    continue

                # Compute the multipliers of w >= 0 from stationarity: eta = Qw + lam*1 - nu*m
                eta = Q @ w + lam - nu * m

                # Check primal feasibility (weights >= 0, target return met) and dual feasibility (nu >= 0, eta >= 0)
                if (w.min() >= -tol and m @ w >= R - tol
                        and nu >= -tol and eta.min() >= -tol):
                    return w, lam, nu, eta

    # If no guess satisfies KKT, then the target return is infeasible
    raise ValueError("no KKT point found: target return R is not achievable")


def kkt_residual(Q, m, R, w, tol_active=1e-9):
    """Recover the multipliers of a candidate solution and report every KKT residual for (P).

    Lagrangian: L = 1/2 w'Qw + lam(1'w - 1) + nu(R - m'w) - eta'w,  nu >= 0, eta >= 0."""
    # Find the support (where eta_i must be 0) and whether the return constraint binds
    grad = Q @ w
    S = w > tol_active
    ret_active = abs(m @ w - R) < 1e-7

    # Solve stationarity on the support, grad_S + lam*1 - nu*m_S = 0, for lam/nu by least squares
    cols = [np.ones(S.sum())] + ([-m[S]] if ret_active else [])
    G = np.column_stack(cols)
    x, *_ = np.linalg.lstsq(G, -grad[S], rcond=None)
    lam = x[0]
    nu = x[1] if ret_active else 0.0
    eta = grad + lam - nu * m

    # Collect the stationarity, primal feasibility, dual feasibility and complementary slackness residuals
    return dict(
        lam=lam, nu=nu, eta=eta,
        stationarity_support=np.abs((grad + lam - nu * m)[S]).max(),
        primal_budget=abs(w.sum() - 1), primal_return=max(R - m @ w, 0),
        primal_nonneg=max(-w.min(), 0),
        dual_nu=max(-nu, 0), dual_eta=max(-eta.min(), 0),
        comp_slack=max(abs(nu * (R - m @ w)), np.abs(eta * w).max()),
        eta_min_off_support=eta[~S].min() if (~S).any() else np.inf,
    )
