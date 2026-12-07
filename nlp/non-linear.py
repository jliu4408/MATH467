# MATH 467
# Final Project: Nonlinear Programming
# Name: Zeqin (Kevin) Wang
# Email: kwang846@usc.edu

"""Maximize expected return subject to a volatility threshold (Chong & Zak notation)

    minimize    f(x) = -m'x
    subject to  h(x) = 1'x - 1 = 0
                g_1(x) = x'Qx - sigma^2 <= 0
                g_{i+1}(x) = -x_i <= 0

x = weights, m = mean, Q = cov, sigma = max_vol, lam = lambda, mu = KKT multipliers
"""
# Import combinations to try each set of stocks
from itertools import combinations

import numpy as np


class MaxReturnPortfolio:
    def __init__(self, cov, mean, max_vol):
        self.cov = np.asarray(cov)
        self.mean = np.asarray(mean)
        self.max_vol = max_vol
        self.n = len(self.mean)

        self.x = np.zeros(self.n)
        self.lam = None
        self.mu = None

    # Find x that maximizes portfolio return under a volatility threshold
    def maximizer(self):
        # If the best stock alone is below the volatility threshold, put everything in it
        best = np.argmax(self.mean)
        if self.cov[best, best] <= self.max_vol**2:
            self.x[best] = 1
            self.lam = self.mean[best]
            self.mu = np.concatenate([[0], self.lam - self.mean])
            return self.x, self.p_vol(), self.p_returns()

        # Otherwise, try each combination of stock holdings (from smallest to largest set)
        for k in range(2, self.n + 1):
            for held in combinations(range(self.n), k):
                soln = self.solve_condition(list(held))
                if soln is None:
                    continue

                # Calculate the multipliers mu from the KKT conditions
                x, lam, mu_1 = soln
                mu = np.concatenate([[mu_1], lam + 2 * mu_1 * (self.cov @ x) - self.mean])

                # Return the first combination with x >= 0 and mu >= 0
                if x.min() >= -1e-10 and mu.min() >= -1e-10:
                    self.x, self.lam, self.mu = x, lam, mu
                    return self.x, self.p_vol(), self.p_returns()

        # Raise ValueError if there is no such x (volatility threshold too low)
        raise ValueError(f"No portfolio has volatility <= {self.max_vol:.1%}")

    # Calculate the portfolio's expected return → m'x
    def p_returns(self):
        return self.mean @ self.x

    # Calculate the portfolio's volatility → sqrt(x'Qx)
    def p_vol(self):
        return np.sqrt(self.x @ self.cov @ self.x)

    # Solve the Lagrange condition for one set of held stocks, with the volatility threshold active
    def solve_condition(self, held):
        # Keep only the held stocks
        cov_S = self.cov[np.ix_(held, held)]
        mean_S = self.mean[held]
        ones = np.ones(len(held))

        # Calculate the numbers the closed-form solution needs
        a = np.linalg.solve(cov_S, mean_S)
        b = np.linalg.solve(cov_S, ones)
        A, B, C = mean_S @ a, ones @ a, ones @ b

        # Check if the volatility threshold is reachable with these stocks, returning None if not
        if self.max_vol**2 * C <= 1 or A - B**2 / C <= 0:
            return None

        # Calculate the weights (x) whose volatility equals the threshold
        t = np.sqrt((A - B**2 / C) / (C * (self.max_vol**2 * C - 1)))
        x = np.zeros(self.n)
        x[held] = b / C + (a - (B / C) * b) / (t * C)

        # Calculate the multipliers of the budget (lambda) and the volatility threshold (mu_1)
        lam = B / C - t
        mu_1 = t * C / 2
        return x, lam, mu_1
