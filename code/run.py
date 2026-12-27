"""Run all methods on all problems and store the results.
usage: python code/run.py FOLDER [--workers W] [--quick]

FOLDER/runs.jsonl    one line per run: problem, method, and for every iterate the work and the value of F (example: the norm of the exact gradient)
FOLDER/psnr.json     peak signal-to-noise ratio of the test images with the learned hyperparameters
FOLDER/restored.npz  the test image kodim25.png with the hyperparameters of ACPH from the first training set
Finished runs in runs.jsonl are not repeated. --quick makes a small test of the whole program. Use one thread per process (OMP_NUM_THREADS=1)."""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from acph import Params, acph
from compared import dfo_ls, hoag, maid, maid_public_code
from problems import certified_value, image_problem, make
from solvers import lower

SEEDS = range(5001, 5021)
NAMES = [n + ".bmp" for n in ("baboon", "barbara", "bridge", "coastguard", "comic", "face", "flowers", "foreman", "man", "monarch")]
TRAINING = [(NAMES[:5], 21), (NAMES[5:], 22), (NAMES[:5], 23), (NAMES[5:], 24), (NAMES[::2], 25)]      # files and seed of the noise
SIZE = {"tv": 96, "deblurring": 64}
BUDGET = {"example": 15000, "tv": 6000, "deblurring": 3000}
VALUE_ERROR = 1e-7                                      # certified error of the stored values of F
TEST_IMAGES, TEST_SIZE, TEST_SEED = ("pepper.bmp", "ppt3.bmp", "zebra.bmp", "kodim25.png"), 256, 87
METHODS = {
    "ACPH": acph,
    "ACPH, uncorrected": lambda P, budget: acph(P, budget, params=Params(corrected=False)),
    "MAID": maid,
    "MAID, public code": maid_public_code,
    "HOAG": hoag,
    "DFO-LS": dfo_ls,
}
COMMON = ("ACPH", "ACPH, uncorrected", "MAID", "MAID, public code", "HOAG")
USED = {"example": COMMON, "tv": COMMON + ("DFO-LS",), "deblurring": COMMON}


def tasks(quick):
    images = [dict(name=n, files=files, N=SIZE[n], seed=s) for n in ("deblurring", "tv") for files, s in TRAINING]
    example = [dict(name="example", seed=s) for s in SEEDS]
    budget = BUDGET
    if quick:
        images, example = [dict(p, N=16) for p in images if p["seed"] < 23], [dict(name="example", seed=s) for s in (0, 1)]
        budget = {"example": 3000, "tv": 600, "deblurring": 300}
    out = [(p, "reference", 2 * budget[p["name"]]) for p in images]     # longer runs of ACPH, used only for the smallest value of F
    return out + [(p, m, budget[p["name"]]) for p in images + example for m in USED[p["name"]]]


def solve(task):
    """One run with the values at all iterates (only at the last one for the reference)."""
    p, method, budget = task
    P, start = make(p), time.time()
    history, status = METHODS["ACPH" if method == "reference" else method](P, budget)
    seconds, x, q, rows = time.time() - start, P.x0, np.zeros_like(P.x0), []
    for k, h in enumerate(history):
        theta = h["theta"]
        row = {key: float(v) for key, v in h.items() if key != "theta"}
        if p["name"] == "example":
            row["gradient"] = float(np.linalg.norm(P.exact_gradient(theta)))
        elif method != "reference" or k == len(history) - 1:
            row["F"], x, q = certified_value(P, theta, x, q, VALUE_ERROR)
            row["feasible"] = bool((theta >= P.lo - 1e-12).all() and (theta <= P.hi + 1e-12).all())
        rows.append(row)
    return dict(problem=p, method=method, budget=budget, status=status, seconds=seconds, theta=history[-1]["theta"].tolist(), history=rows)


def restore(job):
    """Restore one test image with learned hyperparameters."""
    name, method, seed, theta, i, N = job
    P = image_problem(name, [TEST_IMAGES[i]], N, TEST_SEED + i)
    x, _ = lower(P, P.x0, np.array(theta), 1e-4)
    x, clean, data = x.reshape(N, N), P.xs[0], P.y[0]
    psnr = lambda u: float(10 * np.log10(1.0 / np.mean((u - clean) ** 2)))
    keep = TEST_IMAGES[i] == "kodim25.png" and method == "ACPH" and seed == TRAINING[0][1]
    return dict(problem=name, method=method, seed=seed, image=TEST_IMAGES[i], psnr=psnr(x), psnr_data=psnr(data)), (clean, data, x) if keep else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--quick", action="store_true")
    a = parser.parse_args()
    os.makedirs(a.folder, exist_ok=True)
    path = os.path.join(a.folder, "runs.jsonl")
    key = lambda p, m, b: json.dumps([p, m, b], sort_keys=True)
    runs = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
    done = {key(r["problem"], r["method"], r["budget"]) for r in runs}
    todo = [t for t in tasks(a.quick) if key(*t) not in done]
    print(len(todo), "runs,", len(done), "finished before", flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        with open(path, "a") as f:
            for i, future in enumerate(as_completed([pool.submit(solve, t) for t in todo])):
                r = future.result()
                f.write(json.dumps(r) + "\n")
                f.flush()
                runs.append(r)
                print(i + 1, r["problem"]["name"], r["problem"]["seed"], r["method"], r["status"], "%.0f s" % r["seconds"], flush=True)
        jobs = [(r["problem"]["name"], r["method"], r["problem"]["seed"], r["theta"], i, 32 if a.quick else TEST_SIZE)
                for r in runs if r["problem"]["name"] != "example" and r["method"] not in ("reference", "ACPH, uncorrected") for i in range(len(TEST_IMAGES))]
        rows, arrays = [], {}
        for row, images in pool.map(restore, jobs):
            rows.append(row)
            if images:
                arrays.update({"%s_%s" % (row["problem"], n): u for n, u in zip(("clean", "data", "restored"), images)})
    with open(os.path.join(a.folder, "psnr.json"), "w") as f:
        json.dump(rows, f)
    np.savez_compressed(os.path.join(a.folder, "restored.npz"), **arrays)
    print(len(rows), "test images restored", flush=True)


if __name__ == "__main__":
    main()
