"""Test problems  min_theta g(xhat(theta)) over a box,  xhat(theta) = argmin_x h(x, theta).

Every gradient of h, every product with its Hessian H and every product with the transposed Jacobian J^T is one evaluation.
A problem offers: theta0, x0, lo, hi, mu, Lg, g, grad_g, grad_h, hess, jact, lip (upper bound of the largest eigenvalue of H),
omegas(theta, q) = (omega_H, omega_J), omega_value(theta, q) for the bound of the corrected value, and jacobian_bound."""
import os
from dataclasses import dataclass
import numpy as np
from scipy import fft as sfft
from solvers import cg, lower

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.environ.get("IMAGES", os.path.join(HERE, "..", "data", "images"))
C3 = 1.5 / 1.25**2.5                                # gamma^2 times the largest third derivative of sqrt(t^2 + gamma^2)
C_PHI = {"tv": 5.0 / 3.0, "filters": 1.5}           # constant of the sharper bound, for vectors and for numbers


@dataclass
class Counter:
    grad: int = 0
    hess: int = 0
    jac: int = 0

    @property
    def total(self):
        return self.grad + self.hess + self.jac


class QuadraticExample:
    """h = <x, Hx>/2 - <x, B theta + y>, g = |x - x*|^2/2, n = 200, d = 50.
    H has eigenvalues in [1, 100], the Hessian of f = g(xhat) has eigenvalues in [0.01, 1], and x* is not attained."""

    def __init__(self, seed, n=200, d=50, cond_h=100.0, cond_f=100.0):
        rng = np.random.default_rng(seed)

        def orthonormal(a, b):
            return np.linalg.qr(rng.standard_normal((a, b)))[0]

        Q = orthonormal(n, n)
        self.H = (Q * np.geomspace(1.0, cond_h, n)) @ Q.T
        self.S = (orthonormal(n, d) * np.geomspace(cond_f**-0.5, 1.0, d)) @ orthonormal(d, d).T     # derivative of xhat
        self.J = -self.H @ self.S
        self.y = rng.standard_normal(n)
        self.xhat0, self.xs = np.linalg.solve(self.H, self.y), 2 * rng.standard_normal(n)
        self.mu, self.L, self.Lg, self.convex_g = 1.0, float(cond_h), 1.0, True
        self.jacobian_norm = np.linalg.norm(self.J, 2)
        self.theta0, self.x0 = np.zeros(d), np.zeros(n)
        self.lo, self.hi = np.full(d, -np.inf), np.full(d, np.inf)
        self.count = Counter()

    def lip(self, theta):
        return self.L

    def grad_h(self, x, theta):
        self.count.grad += 1
        return self.H @ x + self.J @ theta - self.y

    def hess(self, x, theta, v):
        self.count.hess += 1
        return self.H @ v

    def jact(self, x, theta, q):
        self.count.jac += 1
        return self.J.T @ q

    def g(self, x):
        return 0.5 * float(np.sum((x - self.xs) ** 2))

    def grad_g(self, x):
        return x - self.xs

    def omegas(self, theta, q):
        return 0.0, 0.0

    def omega_value(self, theta, q):
        return 0.0

    def jacobian_bound(self, x, theta, eps):
        return self.jacobian_norm

    def exact_gradient(self, theta):
        return self.S.T @ (self.xhat0 + self.S @ theta - self.xs)


def gaussian_blur(N, std):
    """Transfer function of the periodic Gaussian blur with standard deviation std (in pixels) on N x N images."""
    t = np.minimum(np.arange(N), N - np.arange(N))
    k = np.exp(-(t**2) / (2 * std * std))
    k = k / k.sum()
    return sfft.rfft2(np.outer(k, k)).real


def _weights(v):
    return v[:, None, None, None, None]


class ImageModel:
    """h = |Ax - y|^2/2 + ridge |x|^2/2 + sum_j e^{u_j} sum_i sqrt(|(K_j x)_i|^2 + gamma_j^2) for m stacked images, g = |x - x*|^2/(2m).

    regularizer = "tv": one group of forward differences in both directions, theta = (u, log gamma).
    regularizer = "filters": the 48 nonconstant 7 x 7 filters of the discrete cosine transform with periodic boundary, theta = u.
    A is the identity, or the periodic Gaussian blur with standard deviation `blur`."""

    def __init__(self, clean, data, regularizer, theta0, box, gamma=None, blur=0.0, ridge=0.0):
        self.xs, self.y, self.reg = clean, data, regularizer
        self.m, self.N, self.shape = clean.shape[0], clean.shape[1], clean.shape
        self.mu, self.Lg, self.convex_g = 1.0, 1.0 / self.m, True
        self.x0, self.count, self.gamma, self._Kq = data.copy().ravel(), Counter(), gamma, None
        self.data_term = None
        if blur > 0:
            hat = gaussian_blur(self.N, blur)
            self.data_term = hat**2 + ridge
            self.mu = float(self.data_term.min())
            self.Aty = sfft.irfft2(sfft.rfft2(data) * hat, s=self.shape[1:]).ravel()
        if regularizer == "tv":
            self.p, self.normK2, self.normKj2, d = 1, 8.0, np.array([8.0]), 2
        else:
            D, N = sfft.dct(np.eye(7), axis=0, norm="ortho"), self.N
            filters = np.zeros((48, N, N))
            for r, (i, j) in enumerate([(i, j) for i in range(7) for j in range(7)][1:]):
                filters[r, :7, :7] = np.outer(D[i], D[j]) / 7.0
            self.fh, self.p, d = sfft.rfft2(filters), 48, 48
            power = np.abs(self.fh) ** 2
            self.normK2, self.normKj2 = float(power.sum(0).max()) * (1 + 1e-12), power.max((1, 2)) * (1 + 1e-12)
        self.learn_gamma = regularizer == "tv"
        self.theta0, self.lo, self.hi = np.full(d, float(theta0)), np.full(d, box[0]), np.full(d, box[1])

    def K(self, x):
        """All K_j x, shape (p, components, m, N, N)."""
        x = x.reshape(self.shape)
        if self.reg == "tv":
            out = np.zeros((1, 2) + self.shape)
            out[0, 0, :, :-1] = x[:, 1:] - x[:, :-1]
            out[0, 1, :, :, :-1] = x[:, :, 1:] - x[:, :, :-1]
            return out
        X = sfft.rfft2(x)
        return sfft.irfft2(X[None] * self.fh[:, None], s=(self.N, self.N))[:, None]

    def Kt(self, z):
        if self.reg == "tv":
            a, b = z[0, 0], z[0, 1]
            out = np.zeros(self.shape)
            out[:, 1:] += a[:, :-1]
            out[:, :-1] -= a[:, :-1]
            out[:, :, 1:] += b[:, :, :-1]
            out[:, :, :-1] -= b[:, :, :-1]
            return out.ravel()
        Z = sfft.rfft2(z[:, 0])
        return sfft.irfft2((Z * self.fh.conj()[:, None]).sum(0), s=(self.N, self.N)).ravel()

    def params(self, theta):
        """Weights and smoothing parameters."""
        if self.learn_gamma:
            return np.exp(theta[:self.p]), np.exp(theta[self.p:])
        return np.exp(theta), np.full(self.p, self.gamma)

    def lip(self, theta):
        w, gam = self.params(theta)
        return (1.0 if self.data_term is None else float(self.data_term.max())) + self.normK2 * float((w / gam).max())

    def _data(self, x):
        return sfft.irfft2(sfft.rfft2(x.reshape(self.shape)) * self.data_term, s=self.shape[1:]).ravel()

    def grad_h(self, x, theta):
        self.count.grad += 1
        w, gam = self.params(theta)
        z = self.K(x)
        s = np.sqrt((z**2).sum(1, keepdims=True) + _weights(gam) ** 2)
        d = x - self.y.ravel() if self.data_term is None else self._data(x) - self.Aty
        return d + self.Kt(_weights(w) * z / s)

    def hess(self, x, theta, v):
        self.count.hess += 1
        w, gam = self.params(theta)
        z, kv = self.K(x), self.K(v)
        s = np.sqrt((z**2).sum(1, keepdims=True) + _weights(gam) ** 2)
        d = v if self.data_term is None else self._data(v)
        return d + self.Kt(_weights(w) * (kv / s - z * (z * kv).sum(1, keepdims=True) / s**3))

    def _fields(self, x, theta):
        """The derivatives of the regularizer terms with respect to log w_j (and log gamma_j) before K_j^T is applied."""
        w, gam = self.params(theta)
        z = self.K(x)
        s = np.sqrt((z**2).sum(1, keepdims=True) + _weights(gam) ** 2)
        first = _weights(w) * z / s
        return [first, -_weights(w) * _weights(gam) ** 2 * z / s**3] if self.learn_gamma else [first]

    def jact(self, x, theta, q):
        self.count.jac += 1
        fields = self._fields(x, theta)
        kq = self.K(q)
        return np.concatenate([(a * kq).sum((1, 2, 3, 4)) for a in fields])

    def g(self, x):
        return 0.5 * float(np.sum((x - self.xs.ravel()) ** 2)) / self.m

    def grad_g(self, x):
        return (x - self.xs.ravel()) / self.m

    def _magnitudes(self, q):
        """|(K_j q)_i|. One evaluation is charged for K q when q is new."""
        if self._Kq is None or self._Kq[0] is not q:
            self.count.jac += 1
            self._Kq = (q, np.sqrt((self.K(q) ** 2).sum(1)))
        return self._Kq[1]

    def omegas(self, theta, q):
        w, gam = self.params(theta)
        size = self._magnitudes(q)
        omega_h = self.normK2 * float((w * C3 / gam**2 * size.max((1, 2, 3))).max())
        norms = np.sqrt((size**2).sum((1, 2, 3)))
        per = (w / gam) ** 2 * self.normKj2 * norms**2
        return omega_h, float(np.sqrt(per.sum() * (2 if self.learn_gamma else 1)))

    def omega_value(self, theta, q):
        """The minimum of omega_H and the sharper number for the Taylor remainder in the corrected value."""
        _, gam = self.params(theta)
        return min(self.omegas(theta, q)[0], 0.5 * self.mu * C_PHI[self.reg] * float((self._magnitudes(q).max((1, 2, 3)) / gam).max()))

    def jacobian_bound(self, x, theta, eps):
        """Upper bound of |J(xhat)|: the norm of J(x) from its Gram matrix and a Lipschitz term. Two evaluations are charged."""
        self.count.jac += 2
        columns = []
        for a in self._fields(x, theta):
            if self.reg == "tv":
                columns.append(self.Kt(a))
            else:
                Z = sfft.irfft2(sfft.rfft2(a[:, 0]) * self.fh.conj()[:, None], s=(self.N, self.N))
                columns.extend(Z.reshape(self.p, -1))
        C = np.array(columns)
        w, gam = self.params(theta)
        lip = np.sqrt((2 if self.learn_gamma else 1) * np.sum((w / gam * self.normKj2) ** 2))
        return float(np.sqrt(max(np.linalg.eigvalsh(C @ C.T)[-1], 0.0))) + lip * eps + 1e-12


def certified_value(P, theta, x, q, tol, budget=60000):
    """f(theta) with a certified error of at most tol, without counting the evaluations. Returns the value and the pair (x, q)."""
    saved, P.count = P.count, Counter()
    try:
        eps_req = delta_req = 1e-2
        for _ in range(40):
            x, gx = lower(P, x, theta, eps_req, budget=budget)
            q, res = cg(P, x, theta, P.grad_g(x), q, delta_req, budget)
            eps, delta = np.linalg.norm(gx) / P.mu, np.linalg.norm(res)
            M = P.Lg + P.omega_value(theta, q)
            bound = delta * eps + 0.5 * M * eps**2
            if bound <= tol:
                return P.g(x) - q @ gx, x, q
            eps_req = min(0.3 * eps, np.sqrt(tol / M))
            delta_req = min(delta_req, tol / (2 * eps_req))
        raise RuntimeError("the value was not computed to the tolerance %g" % tol)
    finally:
        P.count = saved


def load_images(files, N):
    """Images in grayscale, resized to N x N, values in [0, 1]. The files are in the folder IMAGES, see image_checksums.txt."""
    from PIL import Image
    out = []
    for name in files:
        im = Image.open(os.path.join(IMAGES, name)).convert("L").resize((N, N), Image.LANCZOS)
        out.append(np.asarray(im, float) / 255.0)
    return np.array(out)


IMAGE_SETTINGS = {
    "tv": dict(sigma=0.1, model=dict(regularizer="tv", theta0=-4.0, box=(-9.0, 1.0))),
    "deblurring": dict(sigma=0.02, model=dict(regularizer="filters", gamma=0.03, theta0=-5.0, box=(-15.0, 1.0), blur=1.0, ridge=0.01)),
}


def image_problem(name, files, N, seed):
    """Denoising with total variation ("tv") or deblurring with 48 filters ("deblurring")."""
    s = IMAGE_SETTINGS[name]
    clean = load_images(files, N)
    blur = s["model"].get("blur", 0.0)
    exact = sfft.irfft2(sfft.rfft2(clean) * gaussian_blur(N, blur), s=clean.shape[1:]) if blur else clean
    data = exact + s["sigma"] * np.random.default_rng(seed).standard_normal(clean.shape)
    return ImageModel(clean, data, **s["model"])


def make(p):
    """Problem from its description: dict(name="example", seed=...) or dict(name=..., files=[...], N=..., seed=...)."""
    return QuadraticExample(p["seed"]) if p["name"] == "example" else image_problem(p["name"], p["files"], p["N"], p["seed"])
