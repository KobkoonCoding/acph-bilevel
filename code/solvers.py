"""Inner solvers with warm starts: inexact Newton method for the lower-level problem and conjugate gradients.
A solver raises Budget when the budget of evaluations is used up."""
import numpy as np

NEWTON_FORCING = 0.1    # relative residual of the Newton systems
GRADIENT_BLOCK = 30     # accelerated gradient steps after the first failed Newton step, doubled after each further one


class Budget(Exception):
    """The budget of evaluations is used up."""


class Precision(Exception):
    """The required residual cannot be reached in double precision."""


def lower(P, x, theta, eps, budget=np.inf, g0=None):
    """Improve x until |grad_x h(x, theta)| <= mu eps. Returns x and the gradient. g0 is the gradient at x, if it is known."""
    if g0 is not None and np.linalg.norm(g0) <= P.mu * eps:
        return x, g0
    if P.count.total >= budget:
        raise Budget
    grad = P.grad_h(x, theta) if g0 is None else g0
    size, block = np.linalg.norm(grad), GRADIENT_BLOCK
    while size > P.mu * eps:
        step, _ = cg(P, x, theta, -grad, np.zeros_like(x), max(NEWTON_FORCING * size, 0.5 * P.mu * eps), budget, res=-grad)
        if P.count.total >= budget:
            raise Budget
        new = P.grad_h(x + step, theta)
        if np.linalg.norm(new) <= 0.5 * size:
            x, grad, size = x + step, new, np.linalg.norm(new)
            continue
        xf, gf = accelerated(P, x, theta, eps, block, budget, grad)
        if np.linalg.norm(gf) >= size and size < 1e-11 * (1 + np.linalg.norm(x)):
            raise Precision
        block *= 2
        if np.linalg.norm(gf) < size:
            x, grad, size = xf, gf, np.linalg.norm(gf)
    return x, grad


def accelerated(P, x, theta, eps, steps, budget, g0):
    """At most `steps` steps of the accelerated gradient method with constant momentum. g0 is the gradient at x."""
    L = P.lip(theta)
    k = np.sqrt(L / P.mu)
    momentum = (k - 1) / (k + 1)
    y, old, it = x, x, 0
    while True:
        if P.count.total >= budget:
            raise Budget
        grad = P.grad_h(y, theta) if it else g0
        if np.linalg.norm(grad) <= P.mu * eps or it == steps:
            return y, grad
        new = y - grad / L
        y, old, it = new + momentum * (new - old), new, it + 1


def cg(P, x, theta, rhs, q, delta, budget=np.inf, res=None):
    """Improve q until |rhs - H(x, theta) q| <= delta. Returns q and the residual. res is the residual at q, if it is known."""
    r = rhs - P.hess(x, theta, q) if res is None else res
    p, rr = r, r @ r
    while np.sqrt(rr) > delta:
        if P.count.total >= budget:
            raise Budget
        Hp = P.hess(x, theta, p)
        step = rr / (p @ Hp)
        q, r = q + step * p, r - step * Hp
        new = r @ r
        p, rr = r + (new / rr) * p, new
    return q, r
