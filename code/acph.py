"""Adjoint-corrected inexact proximal hypergradient method (ACPH), Algorithm 1 of the paper, for r = indicator function of the box [lo, hi].

corrected=False gives the variant without the correction: the values are g(x) with their first-order error bound, everything else is equal.
This variant does not need K q, and H q is charged only at accepted points."""
from dataclasses import dataclass
import numpy as np
from solvers import Budget, Precision, cg, lower

norm = np.linalg.norm
TINY = 1e-300


@dataclass(frozen=True)
class Params:
    xi: float = 0.05            # accuracy of the values, b <= xi alpha G^2
    lam: float = 0.05           # decrease in the line search
    cbar: float = 0.6           # level c at the start of an iteration, halved after a rejection
    nu: float = 0.5             # factors for the accuracy in a refinement
    nu_min: float = 0.01
    rho: float = 0.5            # factors for the step size
    rho_up: float = 10 / 9
    beta_min: float = 1e-8      # bounds of the step size
    alpha_max: float = 1e8
    memory: int = 10            # number of old pairs and refinements that are used
    predict: float = 2.0        # bound of the predicted change, as a multiple of the largest old difference quotient
    alpha_test: float = 1.0     # step of the stopping test
    eps0: float = 0.1           # accuracies of the first pair
    sigma_min: float = 1e-6     # safeguards
    sigma_max: float = 1e6
    M_max: float = 1e6
    e_max: float = 1e6
    quotient_max: float = 1e6
    corrected: bool = True


def _accuracy(delta, M, target):
    """The positive solution t of delta t + M t^2 / 2 = target."""
    return 2 * target / (delta + np.sqrt(delta * delta + 2 * M * target))


class ACPH:
    def __init__(self, P, params=Params(), budget=np.inf):
        self.P, self.prm, self.budget = P, params, budget
        self.pairs, self.quotients = [], []         # (theta_j, x_j, q_j, z_j) of old iterations, quotients for M_k

    def prox(self, theta):
        return np.clip(theta, self.P.lo, self.P.hi)

    def value(self, x, gx, q, res, theta):
        """Error bounds eps and delta of a pair, its value l and the certified error bound b of the value."""
        P = self.P
        eps, delta, size = norm(gx) / P.mu, norm(res), norm(P.grad_g(x))
        S = dict(x=x, gx=gx, q=q, res=res, eps=eps, delta=delta)
        if self.prm.corrected:
            M = P.Lg + P.omega_value(theta, q)
            S.update(l=P.g(x) - q @ gx, b=delta * eps + 0.5 * M * eps**2, first=delta, M=M)
        else:
            S.update(l=P.g(x), b=size * eps + 0.5 * P.Lg * eps**2, first=size, M=P.Lg)
        return S

    def hypergradient(self, S, theta, sigma=None):
        """Adds the inexact hypergradient z and the estimate e = sigma (delta + M_k eps) of its error."""
        P, prm = self.P, self.prm
        S["z"] = -P.jact(S["x"], theta, S["q"])
        if sigma is None:
            if self.pairs:
                points = self.pairs + [(theta, S["x"])]
                sigma = max(norm(b[1] - a[1]) / norm(b[0] - a[0]) for a, b in zip(points, points[1:]))
            else:
                sigma = norm(S["z"]) / max(norm(P.grad_g(S["x"])), TINY)
            sigma = min(max(sigma, prm.sigma_min), prm.sigma_max)
        S["sigma"], S["Mk"] = sigma, min(max([P.Lg] + self.quotients), max(P.Lg, prm.M_max))
        S["e"] = sigma * (S["delta"] + S["Mk"] * S["eps"])
        return S

    def refine(self, S, theta, eps, delta):
        """Improve x until its error bound is at most eps, then q until its residual is at most delta."""
        P, x, gx, q, res = self.P, S["x"], S["gx"], S["q"], S["res"]
        if norm(gx) > P.mu * eps:
            old_x, old_res = x, res
            x, gx = lower(P, x, theta, eps, self.budget, gx)
            res = P.grad_g(x) - P.hess(x, theta, q)
            if x is not old_x:
                self.quotients = (self.quotients + [norm(res - old_res) / norm(x - old_x)])[-self.prm.memory:]
        q, res = cg(P, x, theta, P.grad_g(x), q, delta, self.budget, res)
        return self.hypergradient(self.value(x, gx, q, res, theta), theta, S["sigma"])

    def combination(self, S, theta, trial):
        """Least-squares coefficients of trial - theta with respect to the old steps, the pairs of points and the lengths of the steps."""
        points = self.pairs + [(theta, S["x"], S["q"], S["z"])]
        steps = np.array([b[0] - a[0] for a, b in zip(points, points[1:])])
        length = norm(steps, axis=1)
        return np.linalg.lstsq((steps / length[:, None]).T, trial - theta, rcond=1e-3)[0] / length, points, length

    def predicted_pair(self, S, theta, trial):
        """Pair for the trial point from the least-squares combination of the old steps."""
        if not self.pairs:
            return S["x"], S["q"]
        coef, points, length = self.combination(S, theta, trial)
        pair = []
        for i, start in ((1, S["x"]), (2, S["q"])):
            changes = [b[i] - a[i] for a, b in zip(points, points[1:])]
            change = sum(c * u for c, u in zip(coef, changes))
            quotient = min(max(norm(u) / n for u, n in zip(changes, length)), self.prm.quotient_max)
            if norm(change) > self.prm.predict * quotient * norm(trial - theta):
                return S["x"], S["q"]
            pair.append(start + change)
        return tuple(pair)

    def trial_point(self, S, theta, trial, limit, B):
        """Solve at the trial point until the test l + b <= limit is decided. Returns the pair with its values and the decision."""
        P, prm = self.P, self.prm
        x, q = self.predicted_pair(S, theta, trial)
        x, gx = lower(P, x, trial, np.inf, self.budget)
        first, M, factor = S["first"], S["M"], 1.0
        target = max(B, 0.5 * (limit - (P.g(x) - (q @ gx if prm.corrected else 0.0))))
        while True:
            eps = min(_accuracy(first, M, target), factor * norm(gx) / P.mu)
            x, gx = lower(P, x, trial, eps, self.budget, gx)
            T = self.value(x, gx, q, P.grad_g(x) - P.hess(x, trial, q), trial)
            if not prm.corrected:
                P.count.hess -= 1
            if T["l"] + T["b"] <= limit:
                return T, True
            if T["b"] <= B or T["l"] - T["b"] > limit:
                return T, False
            target, first, M, factor = max(B, 0.5 * (limit - T["l"])), T["first"], T["M"], 0.5

    def spectral_step(self, S, theta, old, k, alpha):
        """The two spectral steps in turn, shortened by the model test. The values correct the curvature if their certified bounds are small enough."""
        s, y = theta - old["theta"], S["z"] - old["z"]
        ss, sy = s @ s, s @ y
        t = 6 * (old["l"] - S["l"]) + 3 * ((old["z"] + S["z"]) @ s)
        if sy + t > 0 and 6 * (old["b"] + S["b"]) <= 0.5 * (sy + t):
            y, sy = y + (t / ss) * s, sy + t
        if sy > 0:
            alpha = sy / (y @ y) if k % 2 else ss / sy
        return self.shortened(S, theta, min(max(alpha, self.prm.beta_min), self.prm.alpha_max))

    def shortened(self, S, theta, alpha):
        """Halve the step while the acceptance test fails for the model with the hypergradient that the old pairs predict. No evaluation is needed."""
        prm = self.prm
        while alpha * prm.rho >= prm.beta_min:
            trial = self.prox(theta - alpha * S["z"])
            d = trial - theta
            coef, points, _ = self.combination(S, theta, trial)
            change = sum(c * (b[3] - a[3]) for c, a, b in zip(coef, points, points[1:]))
            if S["z"] @ d + 0.5 * (change @ d) <= -prm.lam * (d @ d) / alpha:
                break
            alpha *= prm.rho
        return alpha

    def certified(self, S, theta, tol):
        """Worst-case bound of the error of z, compared with tol / 2."""
        P = self.P
        (omega_h, omega_j), kappa = P.omegas(theta, S["q"]), P.jacobian_bound(S["x"], theta, S["eps"])
        return kappa / P.mu * (S["delta"] + (P.Lg + omega_h) * S["eps"]) + omega_j * S["eps"] <= tol / 2

    def iterate(self, tol, history):
        P, prm = self.P, self.prm
        theta = P.theta0.copy()
        history.append(dict(theta=theta))
        x, gx = lower(P, P.x0.copy(), theta, prm.eps0, self.budget)
        q, res = cg(P, x, theta, P.grad_g(x), np.zeros_like(x), prm.eps0, self.budget)
        S, old, k = self.hypergradient(self.value(x, gx, q, res, theta), theta), None, 0
        V, alpha = S["l"] + S["b"], min(max(np.sqrt(theta.size) / max(norm(S["z"]), TINY), prm.beta_min), prm.alpha_max)
        while True:
            alpha, abar, c, choose, trials = max(alpha, prm.beta_min), S["e"], prm.cbar, old is not None, 0
            while True:
                trial = self.prox(theta - alpha * S["z"])
                G = norm(trial - theta) / alpha
                small = norm(self.prox(theta - prm.alpha_test * S["z"]) - theta) / prm.alpha_test <= tol / 2
                if small and self.certified(S, theta, tol):
                    history[-1]["work"] = P.count.total
                    return "converged"
                level = min(c * G, prm.e_max)
                if small or S["e"] > level:
                    abar = min(max(level / (2 * S["e"]), prm.nu_min), prm.nu) * min(abar, S["e"])
                    S = self.refine(S, theta, abar / (2 * S["sigma"] * S["Mk"]), abar / (2 * S["sigma"]))
                elif choose:
                    choose, alpha = False, self.spectral_step(S, theta, old, k, alpha)
                else:
                    trials += 1
                    T, accepted = self.trial_point(S, theta, trial, V - prm.lam * alpha * G * G, prm.xi * alpha * G * G)
                    if accepted:
                        break
                    alpha, c = alpha * prm.rho, c / 2
            history[-1].update(work=P.count.total, G=G, alpha=alpha, eps_trial=T["eps"], trials=trials, V=T["l"] + T["b"])
            if not prm.corrected:
                P.count.hess += 1
            old = dict(theta=theta, z=S["z"], l=S["l"], b=S["b"])
            self.pairs = (self.pairs + [(theta, S["x"], S["q"], S["z"])])[-prm.memory:]
            V, theta, alpha, k = T["l"] + T["b"], trial, min(prm.rho_up * alpha, prm.alpha_max), k + 1
            history.append(dict(theta=theta))
            S = self.hypergradient(T, theta)


def acph(P, budget=np.inf, tol=0.0, params=Params()):
    """Returns the history and the status. An entry has theta_k and the work after the line search that leaves theta_k."""
    P.count.__init__()
    history = []
    try:
        status = ACPH(P, params, budget).iterate(tol, history)
    except Budget:
        status = "budget"
    except Precision:
        status = "precision"
    history[-1].setdefault("work", P.count.total)
    return history, status
