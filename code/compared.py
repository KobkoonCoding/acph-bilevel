"""The compared methods: MAID as in its paper and as in the public code of its first author, HOAG, and DFO-LS with dynamic accuracy.
All use the inner solvers of solvers.py with warm starts. Every method returns the history and the status, as acph()."""
import os
import sys
import numpy as np
from solvers import Budget, Precision, cg, lower


def _finish(P, history, theta, status):
    history.append(dict(theta=theta, work=P.count.total))
    return history, status


def maid(P, budget, eps0=0.1, rho=0.5, rho_up=10 / 9, nu=0.5, nu_up=1.25, eta=0.5, lam=0.25, max_backtracking=10, seed=0):
    """Method of adaptive inexact descent, Algorithms 3.1 and 3.2 of Salehi, Mukherjee, Roberts and Ehrhardt (2025).
    The Lipschitz constants of the inverse Hessian and of J are estimated by random perturbations and |J| by one power step, as in Section 4 there.
    The evaluations for the two Lipschitz constants are not counted. The first step sqrt(d)/|z| and the factors are from Section 4 there;
    eta, lam and max_backtracking are not given there."""
    rng = np.random.default_rng(seed)
    P.count.__init__()
    theta, eps, delta, beta = P.theta0.copy(), eps0, eps0, None
    x, q = P.x0.copy(), np.zeros_like(P.x0)
    lip_inverse = lip_J = 0.0
    history = []

    def inexact_gradient(x, gx, q, res, eps, delta):
        nonlocal lip_inverse, lip_J
        while True:
            new, gx = lower(P, x, theta, eps, budget, gx)
            if new is not x:
                x, res = new, None
            gg = P.grad_g(x)
            q, res = cg(P, x, theta, gg, q, delta, budget, res)
            z = -P.jact(x, theta, q)
            saved = (P.count.grad, P.count.hess, P.count.jac)
            u = gg + rng.standard_normal(gg.shape) * np.linalg.norm(gg) / np.sqrt(gg.size)
            w, _ = cg(P, x, theta, u, q, max(delta, 1e-8))
            lip_inverse = max(lip_inverse, np.linalg.norm(q - w) / np.linalg.norm(gg - u))
            xp = x + rng.standard_normal(x.shape) * eps / np.sqrt(x.size)
            lip_J = max(lip_J, np.linalg.norm(P.jact(xp, theta, q) + z) / (np.linalg.norm(q) * np.linalg.norm(xp - x)))
            norm_J = P.jacobian_bound(x, theta, 0.0)
            P.count.grad, P.count.hess, P.count.jac = saved
            if not hasattr(P, "jacobian_norm"):
                P.count.jac += 2
            size = np.linalg.norm(gg)
            c = P.Lg * norm_J / P.mu + lip_inverse * size * norm_J + lip_J * size / P.mu
            omega = c * eps + norm_J / P.mu * delta + lip_J * P.Lg / P.mu * eps**2
            if omega <= (1 - eta) * np.linalg.norm(z):
                return x, gx, q, res, z, eps, delta
            eps, delta = nu * eps, nu * delta

    gx = res = None
    try:
        while True:
            steps = max_backtracking
            while True:
                x, gx, q, res, z, eps, delta = inexact_gradient(x, gx, q, res, eps, delta)
                nz2 = z @ z
                if beta is None:
                    beta = np.sqrt(theta.size) / np.sqrt(nz2)
                low = P.g(x) - np.linalg.norm(P.grad_g(x)) * eps - (0 if P.convex_g else P.Lg / 2 * eps**2)
                success, xt = False, x
                for i in range(steps):
                    alpha = beta * rho**i
                    trial = theta - alpha * z
                    xt, gt = lower(P, xt, trial, eps, budget)
                    up = P.g(xt) + np.linalg.norm(P.grad_g(xt)) * eps + P.Lg / 2 * eps**2
                    if up - low + lam * alpha * nz2 <= 0:
                        success = True
                        break
                if success:
                    break
                eps, delta, steps = nu * eps, nu * delta, steps + 1
            history.append(dict(theta=theta, work=P.count.total))
            theta, x, gx, res = trial, xt, gt, None
            eps, delta, beta = nu_up * eps, nu_up * delta, rho_up * alpha
    except Budget:
        return _finish(P, history, theta, "budget")
    except Precision:
        return _finish(P, history, theta, "precision")


def maid_public_code(P, budget, bb_start=True, nonmonotone=True, eta_ref=0.85, rho=0.5, rho_bar=1.2, nu=0.5, nu_bar=1.1, lam=0.1, max_bt=20,
                eps0_factor=0.02, alpha0_rel=0.01, eps_min=1e-14, alpha_min=1e-12, alpha_max=1e12):
    """MAID as in the public code of its first author: DeepInverse pull request 1318, https://github.com/deepinv/deepinv/pull/1318,
    commit 6969fdf, file deepinv/optim/bilevel/maid.py. Written again here with the inner solvers and warm starts of all methods.

    - The test omega <= (1 - eta) |z| for the hypergradient is off (class MAIDConfig, field check_descent_direction = False).
    - bb_start: long Barzilai-Borwein step as the start of the backtracking (method _bb_step, bb_form = "long").
    - nonmonotone: reference value of Zhang and Hager, or the monotone test (method run, variables ref, psi and psi_mon).
      Both switches are off in MAIDConfig and on in the function accelerated_maid_config of the same file, which is the setting used here.
    - Added here: projection of the trial points onto the box, because a Barzilai-Borwein step can lead far outside, where one lower-level solution
      costs thousands of evaluations. In the box the test is the one of the code.
    - The numbers are the default values of MAIDConfig. The first accuracies are 0.02 |grad_x h(x_0, theta_0)| / mu, the first step has the length
      0.01 max(|theta_0|, 1) (file batched.py, functions auto_initial_accuracy and auto_initial_step). g is convex (g_convex = True)."""
    P.count.__init__()
    theta, x, q = P.theta0.copy(), P.x0.copy(), np.zeros_like(P.x0)
    norm, history, gx, res = np.linalg.norm, [], None, None
    floor = eps_min * np.sqrt(x.size)

    def bounds(x, eps):
        """Lower bound at the accuracy eps, and g(x) with the norm of its gradient for the upper bound."""
        value, size = P.g(x), norm(P.grad_g(x))
        return value - size * eps - 0.5 * P.Lg * eps**2, value, size

    try:
        gx = P.grad_h(x, theta)
        eps = min(max(eps0_factor * norm(gx) / P.mu, 1e-14 * np.sqrt(x.size)), np.sqrt(x.size))
        delta, alpha, old, Q, C = eps * P.mu, None, None, 1.0, None
        while True:
            start, failures = alpha, 0
            while True:
                new, gx = lower(P, x, theta, eps, budget, gx)
                if new is not x:
                    x, res = new, None
                q, res = cg(P, x, theta, P.grad_g(x), q, delta, budget, res)
                z = -P.jact(x, theta, q)
                nz2 = z @ z
                if alpha is None:
                    alpha = start = alpha0_rel * max(norm(theta), 1.0) / np.sqrt(nz2)
                if bb_start and old is not None and failures == 0:
                    s, y = theta - old[0], z - old[1]
                    if s @ y > 0:
                        start = min(max((s @ s) / (s @ y), alpha_min), alpha_max)
                low, _, _ = bounds(x, eps)
                reference = C if nonmonotone and C is not None else low
                step, success = start, False
                for _ in range(max_bt + failures):
                    trial = np.clip(theta - step * z, P.lo, P.hi)
                    xt, gt = lower(P, x, trial, eps, budget)
                    _, value, size = bounds(xt, eps)
                    up = value + size * nu_bar * eps + 0.5 * P.Lg * (nu_bar * eps) ** 2 - (0.5 * P.Lg * eps**2 if P.convex_g else 0.0)
                    if up + lam * np.sum((trial - theta) ** 2) / step <= max(reference, low):
                        success = True
                        break
                    step *= rho
                if success:
                    break
                failures, eps, delta, start = failures + 1, nu * eps, nu * delta, alpha
                if eps <= floor:
                    raise Precision
            history.append(dict(theta=theta, work=P.count.total))
            if nonmonotone:
                new_low, _, _ = bounds(xt, eps)
                C = reference if C is None else C
                C, Q = (eta_ref * Q * C + new_low) / (eta_ref * Q + 1.0), eta_ref * Q + 1.0
            old, alpha = (theta, z), rho_bar * step
            theta, x, gx, res = trial, xt, gt, None
            eps, delta = nu_bar * eps, nu_bar * delta
    except Budget:
        return _finish(P, history, theta, "budget")
    except Precision:
        return _finish(P, history, theta, "precision")


def hoag(P, budget, eps0=0.1, decrease=0.9, M=1.0, shrink=0.5, grow=1.05):
    """Hyperparameter optimization with approximate gradient of Pedregosa (2016) with the exponentially decreasing tolerances 0.1 * 0.9^(k-1),
    k >= 1, the step size test (3) of that paper and the first step 1/|p_1|. The bound C in the test is |grad g(x_k)|."""
    P.count.__init__()
    theta, eps = P.theta0.copy(), eps0
    x, q = P.x0.copy(), np.zeros_like(P.x0)
    lip, old_value, old_theta, old_eps, history = None, np.inf, None, None, []
    try:
        while True:
            x, _ = lower(P, x, theta, eps, budget)
            q, _ = cg(P, x, theta, P.grad_g(x), q, eps, budget)
            z, value = -P.jact(x, theta, q), P.g(x)
            history.append(dict(theta=theta, work=P.count.total))
            if lip is None:
                lip = np.linalg.norm(z)
            else:
                step, C = np.linalg.norm(theta - old_theta), np.linalg.norm(P.grad_g(x))
                good = value <= old_value + C * eps + old_eps * (C + M) * step - lip * step * step
                lip = lip / grow if good else lip / shrink
            old_theta, old_value, old_eps = theta, value, eps
            theta, eps = np.clip(theta - z / lip, P.lo, P.hi), max(eps * decrease, 1e-12)
    except Budget:
        return _finish(P, history, theta, "budget")
    except Precision:
        return _finish(P, history, theta, "precision")


class _Stop(BaseException):
    pass


def dfo_ls(P, budget):
    """DFO-LS with dynamic accuracy, public code of Ehrhardt and Roberts (2021), called as in their wrapper. fetch_dfols.py prepares the code.
    The environment variable DFOLS_SRC is the path of its folder src. The history has the best point so far."""
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.environ.get("DFOLS_SRC", os.path.join(here, "..", "external", "inexact_dfo_bilevel_learning", "src")))
    from solvers_dfo.dfols import solve
    P.count.__init__()
    history, m, best = [], P.m, [np.inf]

    def residuals(params, tol=None, saved_info=None):
        if P.count.total >= budget:
            raise _Stop
        theta = np.asarray(params, float)
        start, before = P.x0 if saved_info is None else saved_info, P.count.total
        x, _ = lower(P, start, theta, max(tol, 1e-15**0.5) * np.sqrt(2 * m), budget)
        r = np.linalg.norm((x - P.xs.ravel()).reshape(m, -1), axis=1) / np.sqrt(2 * m)
        value = float(r @ r)
        if value < best[0]:
            best[0] = value
            history.append(dict(theta=theta.copy(), work=P.count.total))
        return r, (x, P.count.total - before)

    try:
        solve(residuals, P.theta0.copy(), bounds=(P.lo, P.hi), dynamic_accuracy=True, maxfun=10**5, rhoend=1e-8,
              user_params={"restarts.use_restarts": False, "noise.quit_on_noise_level": False, "slow.max_slow_iters": 10**5},
              scaling_within_bounds=True, move_x0_away_from_bounds=False, objfun_has_noise=False)
        status = "finished"
    except (_Stop, Budget):
        status = "budget"
    except Precision:
        status = "precision"
    return _finish(P, history, history[-1]["theta"], status)
