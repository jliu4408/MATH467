"""Small deterministic tests with known answers; no stock download needed."""
import numpy as np
from armijo_experiment import project, projected_gradient, objective


def main():
    # Projection onto the long-only, fully invested simplex.
    assert np.allclose(project(np.array([0.8, 0.7, -0.5])), [0.55, 0.45, 0])
    assert np.allclose(project(np.array([0.3, 0.7])), [0.3, 0.7])

    # With Q = I and risk = 1, the exact optimum is [0.6, 0.4].
    m = np.array([0.2, 0.0])
    Q = np.eye(2)
    # Also test a boundary optimum (one asset receives zero weight).
    cases = [(m, np.array([0.6, 0.4])),
             (np.array([2.0, 0.0]), np.array([1.0, 0.0]))]
    for m, expected in cases:
        for method, step in [("fixed", 0.1), ("fixed", 1.0), ("armijo", 4.0)]:
            x, history, _ = projected_gradient(m, Q, 1.0, method, step)
            assert np.allclose(x, expected, atol=1e-6)
            assert np.isclose(x.sum(), 1) and np.all(x >= 0)
            assert history.residual.iloc[-1] <= 1e-7
            assert np.all(np.diff(history.objective) <= 1e-12)
            assert np.isclose(history.objective.iloc[-1], objective(expected, m, Q, 1.0))
            if method == "armijo" and expected[1] > 0:
                assert history.function_evaluations.iloc[-1] > history.iteration.iloc[-1] + 1
            print(f"{method:6s} step={step:g}: {x}, iterations={len(history)-1}")
    print("All tests passed.")


if __name__ == "__main__":
    main()
