# MATH 467
# Final Project: Nonlinear Programming
# Name: Zeqin (Kevin) Wang
# Email: kwang846@usc.edu

"""Hand-written KKT solver for the portfolio problem, in the notation of Chong & Zak (Ch. 20-22)

    minimize    f(x) = -m'x                     (maximize the expected return m'x)
    subject to  h(x) = 1'x - 1 = 0              (all money invested)
                g_1(x) = x'Qx - sigma^2 <= 0    (risk cap)
                g_{i+1}(x) = -x_i <= 0          (no shorting, i = 1, ..., n)

x = portfolio weights, m = expected yearly returns, Q = yearly covariance matrix, sigma = risk cap.
lam is the Lagrange multiplier of h, and mu = (mu_1, ..., mu_{n+1}) are the KKT multipliers of g.

KKT conditions (Thm 21.1):
    1. mu >= 0
    2. Df(x) + lam Dh(x) + mu' Dg(x) = 0',  i.e.  -m + lam*1 + 2*mu_1*Qx - (mu_2, ..., mu_{n+1}) = 0
    3. mu' g(x) = 0
Because the problem is convex, any x satisfying these is a global minimizer (Thm 22.9).

In the code, mu[0] is mu_1 (risk cap) and mu[1:] are mu_2, ..., mu_{n+1} (one per stock).
"""
from itertools import combinations

import numpy as np


def solve_lagrange_condition(Q, m, sigma, held):
    """Solve the Lagrange condition (Thm 20.3) when the active constraints are guessed to be: the risk cap,
    and x_i = 0 for every stock not in `held`. Returns (x, lam, mu_1), or None if there is no valid solution."""
    # Keep only the rows/columns of the stocks we are guessing to hold
    Q_S, m_S, ones = Q[np.ix_(held, held)], m[held], np.ones(len(held))

    # Compute the three numbers that describe the held stocks (all come from Q^-1)
    a = np.linalg.solve(Q_S, m_S)
    b = np.linalg.solve(Q_S, ones)
    A, B, C = m_S @ a, ones @ a, ones @ b

    # Check if the risk cap is achievable with these stocks (the min-variance mix of them has variance 1/C)
    if sigma**2 * C <= 1 or A - B**2 / C <= 0:
        return None

    # Calculate how far to tilt from the min-variance mix toward higher returns so the variance lands exactly on sigma^2
    t = np.sqrt((A - B**2 / C) / (C * (sigma**2 * C - 1)))

    # Build x: the min-variance mix of the held stocks (b/C) plus the return tilt (a - (B/C) b), scaled so the risk cap is met
    x = np.zeros(len(m))
    x[held] = b / C + (a - (B / C) * b) / (t * C)

    # Recover the Lagrange multiplier lam (budget) and the KKT multiplier mu_1 (risk cap)
    lam = B / C - t
    mu_1 = t * C / 2
    return x, lam, mu_1


def find_kkt_point(Q, m, sigma, tol=1e-10):
    """Find the point satisfying the KKT conditions by guessing the active set J(x) and checking the guess.
    Returns (x, lam, mu, guesses), where mu = (mu_1, ..., mu_{n+1}) as a length n+1 array."""
    n = len(m)

    # If the single best stock is already within the risk cap, then putting all the money in it is optimal (risk cap inactive, mu_1 = 0)
    best = np.argmax(m)
    if Q[best, best] <= sigma**2:
        x = np.zeros(n)
        x[best] = 1.0
        mu = np.concatenate([[0.0], m[best] - m])
        return x, m[best], mu, 1

    # Otherwise the risk cap is active, so for each set of stocks to hold (smallest sets first), solve the Lagrange condition for that guess
    guesses = 0
    for k in range(2, n + 1):
        for held in combinations(range(n), k):
            guesses += 1
            result = solve_lagrange_condition(Q, m, sigma, list(held))
            if result is None:
                continue
            x, lam, mu_1 = result

            # Compute the no-shorting multipliers mu_2, ..., mu_{n+1} from KKT condition 2
            mu_rest = lam + 2 * mu_1 * (Q @ x) - m
            mu = np.concatenate([[mu_1], mu_rest])

            # Accept the guess if x is feasible (x >= 0) and KKT condition 1 holds (mu >= 0)
            if x.min() >= -tol and mu.min() >= -tol:
                return x, lam, mu, guesses

    # If no guess works, then the cap is below the lowest achievable risk
    raise ValueError(f"No portfolio has volatility <= {sigma:.1%}")


def check_kkt_conditions(Q, m, sigma, x, lam, mu):
    """Measure how far x is from satisfying feasibility and each KKT condition of Thm 21.1 (all should be ~0)."""
    # Evaluate the constraints h(x) and g(x) at x
    h = x.sum() - 1
    g = np.concatenate([[x @ Q @ x - sigma**2], -x])

    # Evaluate the gradient of the Lagrangian, Df(x) + lam Dh(x) + mu' Dg(x)
    grad = -m + lam + 2 * mu[0] * (Q @ x) - mu[1:]

    # Calculate each violation: feasibility, then KKT conditions 1, 2 and 3
    return {
        "feasibility: h(x) = 0": float(abs(h)),
        "feasibility: g(x) <= 0": float(max(g.max(), 0)),
        "KKT 1: mu >= 0": float(max(-mu.min(), 0)),
        "KKT 2: gradient of Lagrangian = 0": float(np.abs(grad).max()),
        "KKT 3: mu'g(x) = 0": float(np.abs(mu * g).max()),
    }
