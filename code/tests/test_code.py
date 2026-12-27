"""Tests of the problems, the method and the stored results. They need no download."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from acph import Params, acph
from compared import hoag, maid, maid_public_code
from problems import ImageModel, QuadraticExample, certified_value, make
from solvers import cg, lower

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"


def small_problem(name):
    if name == "example":
        return QuadraticExample(0)
    rng = np.random.default_rng(0)
    clean = rng.random((2, 16, 16))
    data = clean + 0.05 * rng.standard_normal(clean.shape)
    if name == "tv":
        return ImageModel(clean, data, "tv", theta0=-4.0, box=(-9.0, 1.0))
    return ImageModel(clean, data, "filters", theta0=-5.0, box=(-15.0, 1.0), gamma=0.03, blur=1.0, ridge=0.01)


@pytest.fixture(params=["example", "tv", "deblurring"])
def problem(request):
    return small_problem(request.param)


def test_derivatives_agree_with_differences(problem):
    P, rng, t = problem, np.random.default_rng(1), 1e-5
    theta = P.theta0 + 0.1
    x, v, q = (rng.standard_normal(P.x0.size) for _ in range(3))
    x, u = P.x0 + 0.05 * x, rng.standard_normal(theta.size)
    H = (P.grad_h(x + t * v, theta) - P.grad_h(x - t * v, theta)) / (2 * t)
    J = (P.grad_h(x, theta + t * u) - P.grad_h(x, theta - t * u)) @ q / (2 * t)
    np.testing.assert_allclose(H, P.hess(x, theta, v), rtol=1e-6, atol=1e-6)
    assert abs(J - P.jact(x, theta, q) @ u) <= 1e-6 * (1 + abs(J))


@pytest.mark.parametrize("name", ["tv", "deblurring"])
def test_bound_of_the_taylor_remainder(name):
    P, rng = small_problem(name), np.random.default_rng(2)
    for _ in range(5):
        theta = np.clip(P.theta0 + rng.uniform(-1, 2, P.theta0.size), P.lo, P.hi)
        xhat, _ = lower(P, P.x0, theta, 1e-9)
        q = rng.standard_normal(xhat.size) * np.exp(rng.uniform(-3, 3, xhat.size))
        for size in (1e-2, 1e-1, 1.0):
            v = rng.standard_normal(xhat.size)
            x = xhat + size * v / np.linalg.norm(v)
            gradient = P.grad_h(x, theta)
            remainder = q @ (-gradient - P.hess(x, theta, xhat - x))
            assert abs(remainder) <= 0.5 * P.omega_value(theta, q) * (np.linalg.norm(gradient) / P.mu) ** 2


@pytest.mark.parametrize("corrected", [True, False])
def test_accepted_steps_are_certified(problem, corrected):
    """F(theta_{k+1}) <= V_{k+1} <= V_k - lambda alpha G^2 for every accepted step."""
    P, prm = problem, Params(corrected=corrected)
    history, _ = acph(P, 1000, params=prm)
    x, q, V = P.x0, np.zeros_like(P.x0), np.inf
    for h, following in zip(history, history[1:]):
        F, x, q = certified_value(P, following["theta"], x, q, 1e-10)
        assert F <= h["V"] + 1e-9
        assert h["V"] <= V - prm.lam * h["alpha"] * h["G"] ** 2 + 1e-9
        V = h["V"]


def test_stopping_test(problem):
    """The exact gradient mapping with step 1 at the returned point is at most tol."""
    P, tol = problem, 1e-2
    history, status = acph(P, 30000, tol)
    theta = history[-1]["theta"]
    x, _ = lower(P, P.x0, theta, 1e-9)
    q, _ = cg(P, x, theta, P.grad_g(x), np.zeros_like(x), 1e-9)
    G = np.linalg.norm(np.clip(theta + P.jact(x, theta, q), P.lo, P.hi) - theta)
    assert status == "converged"
    assert G <= tol


@pytest.mark.parametrize("name, method", [("ACPH", acph), ("MAID", maid), ("MAID, public code", maid_public_code), ("HOAG", hoag)])
def test_stored_run_is_repeated(name, method):
    """The first iterates of a stored run need the same work. Later iterates depend on rounding errors."""
    with open(RESULTS / "runs.jsonl") as f:
        runs = [json.loads(line) for line in f if '"name": "example"' in line]
    stored = next(r for r in runs if r["problem"]["seed"] == 5001 and r["method"] == name)
    history, _ = method(make(stored["problem"]), 2000)
    n = min(len(history) - 1, 15)
    assert n >= 3
    assert [h["work"] for h in history[:n]] == [h["work"] for h in stored["history"][:n]]


@pytest.mark.parametrize("folder", ["", "first_run"])
def test_tables_are_made_from_the_stored_results(folder, tmp_path):
    subprocess.run([sys.executable, ROOT / "code" / "make_outputs.py", "--results", RESULTS / folder, "--out", tmp_path], check=True)
    for name in ("tab_work.tex", "tab_ablation.tex", "tab_psnr.tex", "work.csv", "numbers.tex"):
        assert (tmp_path / name).read_text() == (RESULTS / folder / "paper" / name).read_text()
