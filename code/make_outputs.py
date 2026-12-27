"""Tables (.tex) and figures (.pdf) from the stored results.
usage: python code/make_outputs.py [--results results] [--out results/paper]

tab_work.tex      evaluations until the tolerance is reached and kept, geometric means over the instances
tab_ablation.tex  ACPH with and without the correction
tab_psnr.tex      mean peak signal-to-noise ratio of the test images
fig_example.pdf, fig_tv.pdf, fig_deblurring.pdf, fig_accuracy.pdf, fig_restored.pdf
work.csv          the numbers of all single runs behind the tables;  numbers.json  the numbers of the tables
numbers.tex       the numbers of the text as LaTeX commands"""
import argparse
import csv
import json
import os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TOLERANCES = (1e-1, 1e-2, 1e-3)
PROBLEMS = (("example", "Quadratic example"), ("tv", "TV denoising"), ("deblurring", "Deblurring"))
TABLE_METHODS = ("ACPH", "MAID", "MAID, public code", "HOAG", "DFO-LS")
WITHOUT = "ACPH, uncorrected"
STYLE = {"ACPH": ("#257de0", "-", "o"), "HOAG": ("#f47230", "--", "s"), "MAID": ("#00b894", "-.", "^"), "DFO-LS": ("#f2a600", (0, (1, 1)), "D"),
         "MAID, public code": ("#ee7fac", (0, (4, 1.2, 1, 1.2, 1, 1.2)), "v"), WITHOUT: ("#666666", (0, (5, 1.5)), "x")}
WIDTH = 6.3     # inches


def load(folder):
    """Runs with a list `value` (relative gap, or norm of the exact gradient in the example) and a list `work`, one entry per iterate."""
    with open(os.path.join(folder, "runs.jsonl")) as f:
        runs = [json.loads(line) for line in f]
    best = defaultdict(lambda: np.inf)
    for r in runs:
        for h in r["history"]:
            if h.get("feasible"):
                i = (r["problem"]["name"], r["problem"]["seed"])
                best[i] = min(best[i], h["F"])
    out = []
    for r in runs:
        if r["method"] == "reference":
            continue
        name, seed = r["problem"]["name"], r["problem"]["seed"]
        value = [h["gradient"] if name == "example" else h["F"] / best[name, seed] - 1 if h["feasible"] else np.inf for h in r["history"]]
        out.append(dict(r, name=name, seed=seed, value=np.array(value), work=np.array([h["work"] for h in r["history"]])))
    return out


def reached(run, tol):
    """First work from which on the value stays at or below the tolerance; infinite if there is none."""
    bad = np.flatnonzero(~(run["value"] <= tol))
    i = bad[-1] + 1 if len(bad) else 0
    return max(float(run["work"][i]), 1.0) if i < len(run["work"]) else np.inf


def work_table(runs):
    """{(problem, method): {seed: [work for each tolerance]}} and the budgets."""
    table, budget = defaultdict(dict), {}
    for r in runs:
        table[r["name"], r["method"]][r["seed"]] = [reached(r, t) for t in TOLERANCES]
        budget[r["name"]] = r["budget"]
    return table, budget


def cell(table, budget, name, method, j):
    """Geometric mean of the work; an instance on which the tolerance is not reached counts with the budget. Also the number of such instances."""
    w = np.array([v[j] for v in table[name, method].values()])
    missing = ~np.isfinite(w)
    return dict(work=float(np.exp(np.mean(np.log(np.where(missing, budget[name], w))))), missing=int(missing.sum()), instances=len(w))


def tex_cell(c, bold=False):
    if c is None:
        return ""
    if c["missing"] == c["instances"]:
        return "--"
    text = "%.0f" % c["work"]
    return ("$>$" if c["missing"] else "") + ("\\textbf{%s}" % text if bold else text)


def tex_tolerances():
    return " & ".join(" & ".join("$10^{%d}$" % round(np.log10(t)) for t in TOLERANCES) for _ in PROBLEMS)


HEAD = "\\begin{tabular}{@{}l%s@{}}\\toprule\n"
GROUPS = " & ".join("\\multicolumn{%d}{c}{%s}" % (len(TOLERANCES), title) for _, title in PROBLEMS)
RULES = "".join("\\cmidrule(%s){%d-%d}" % ("l" if i == len(PROBLEMS) - 1 else "lr", 2 + 3 * i, 4 + 3 * i) for i in range(len(PROBLEMS)))


def write_work(folder, table, budget, instances):
    cells = {}
    for name, _ in PROBLEMS:
        for m in TABLE_METHODS + (WITHOUT,):
            if (name, m) in table:
                for j, t in enumerate(TOLERANCES):
                    cells[name, m, j] = cell(table, budget, name, m, j)
    first = {}
    for name, _ in PROBLEMS:
        for j in range(len(TOLERANCES)):
            full = {m: cells[name, m, j] for m in TABLE_METHODS if (name, m, j) in cells}
            first[name, j] = min(full, key=lambda m: (full[m]["missing"] > 0, full[m]["work"]))
    lines = [HEAD % ("rrr" * len(PROBLEMS)), " & " + GROUPS + "\\\\ " + RULES + "\n", "tolerance & " + tex_tolerances() + "\\\\ \\midrule\n"]
    for m in TABLE_METHODS:
        row = [tex_cell(cells.get((name, m, j)), first[name, j] == m) for name, _ in PROBLEMS for j in range(len(TOLERANCES))]
        lines.append(m + " & " + " & ".join(row) + "\\\\\n")
    caption = ("Evaluations until the tolerance is reached and kept, geometric means over %d instances of the quadratic example and %d training sets of each image problem. "
               "The tolerance is for $\\norm{\\nabla F(\\theta_k)}$ in the example and for the relative gap $(F(\\theta_k)-F_{\\rm best})/F_{\\rm best}$ in the image problems. "
               "The sign $>$ means that some instances do not reach the tolerance within the budget and are counted with the budget, a dash that no instance reaches it. "
               "The smallest number is printed in bold. DFO-LS is used only for the problem with two hyperparameters." % instances)
    write_tex(folder, "tab_work.tex", caption, "tab:work", lines)
    return cells, first


def write_tex(folder, name, caption, label, lines):
    with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as f:
        f.write("\\begin{table}[!htbp]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\\setlength{\\belowcaptionskip}{6pt}\n\\caption{%s}\\label{%s}\n" % (caption, label))
        f.write("".join(lines) + "\\bottomrule\\end{tabular}\n\\end{table}\n")


def write_ablation(folder, cells):
    index = [(name, j) for name, _ in PROBLEMS for j in range(len(TOLERANCES))]
    mean = {m: float(np.exp(np.mean([np.log(cells[name, m, j]["work"]) for name, j in index]))) for m in ("ACPH", WITHOUT)}
    lines = [HEAD % ("rrr" * len(PROBLEMS) + "r"), " & " + GROUPS + " & \\\\ " + RULES + "\n", "tolerance & " + tex_tolerances() + " & mean\\\\ \\midrule\n"]
    for m, title in (("ACPH", "with correction"), (WITHOUT, "without correction")):
        lines.append(title + " & " + " & ".join(tex_cell(cells[name, m, j]) for name, j in index) + " & %.0f\\\\\n" % mean[m])
    ratio = [cells[name, "ACPH", j]["work"] / cells[name, WITHOUT, j]["work"] for name, j in index]
    lines.append("ratio & " + " & ".join("%.2f" % r for r in ratio) + " & %.2f\\\\\n" % (mean["ACPH"] / mean[WITHOUT]))
    write_tex(folder, "tab_ablation.tex", "ACPH with and without the correction of the values, all other parts of the method equal. Evaluations as in \\cref{tab:work}, last column: geometric mean over the nine columns.",
              "tab:ablation", lines)
    return mean, dict(zip(["%s %g" % (n, TOLERANCES[j]) for n, j in index], ratio))


def write_psnr(results, folder):
    with open(os.path.join(results, "psnr.json")) as f:
        rows = json.load(f)
    names, mean = PROBLEMS[1:], {}
    for name, _ in names:
        mean["data", name] = float(np.mean(list({(r["image"]): r["psnr_data"] for r in rows if r["problem"] == name}.values())))
        for m in TABLE_METHODS:
            v = [r["psnr"] for r in rows if r["problem"] == name and r["method"] == m]
            if v:
                mean[m, name] = float(np.mean(v))
    lines = [HEAD % "rr", " & " + " & ".join(t for _, t in names) + "\\\\ \\midrule\n"]
    for m in ("data",) + TABLE_METHODS:
        if any((m, n) in mean for n, _ in names):
            lines.append(("data $y$" if m == "data" else m) + " & " + " & ".join("%.2f" % mean[m, n] if (m, n) in mean else "" for n, _ in names) + "\\\\\n")
    write_tex(folder, "tab_psnr.tex", "Mean peak signal-to-noise ratio in dB of the four test images with $256\\times256$ pixels, for the hyperparameters that the methods have learned at the end of the budget; mean over the five training sets.",
              "tab:psnr", lines)
    return {"%s %s" % k: v for k, v in mean.items()}


def new_axes(ncol, height):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6,
                         "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666", "xtick.labelcolor": "#191919", "ytick.labelcolor": "#191919",
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, ncol, figsize=(WIDTH if ncol > 1 else 0.72 * WIDTH, height), squeeze=False)
    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(True, which="major", color="#e4e4e4", lw=0.5)
        a.set_axisbelow(True)
    return fig, ax[0]


def median_curve(runs, grid):
    """Median over the instances of the value at the last iterate whose work is at most W, for all W in the grid."""
    rows = []
    for r in runs:
        i = np.searchsorted(r["work"], grid, side="right")
        rows.append(np.where(i > 0, r["value"][np.maximum(i - 1, 0)], r["value"][0]))
    return np.median(np.array(rows), axis=0)


def figure_curves(folder, runs, name, ylabel, floor):
    fig, (a,) = new_axes(1, 3.0)
    budget = max(r["budget"] for r in runs if r["name"] == name)
    grid = np.geomspace({"example": 200, "tv": 20, "deblurring": 15}[name], budget, 300)
    for m, (color, dash, marker) in STYLE.items():
        mine = [r for r in runs if r["name"] == name and r["method"] == m]
        if mine:
            a.plot(grid, np.maximum(median_curve(mine, grid), floor), color=color, ls=dash, marker=marker, ms=4.5, mfc="white", mew=1.0, markevery=(20, 40),
                   lw=2.0 if m == "ACPH" else 1.4, label=m, zorder=3 if m == "ACPH" else 2)
    for t in TOLERANCES:
        a.axhline(t, color="#9c9c9c", lw=0.6, ls=":", zorder=1)
    a.set(xscale="log", yscale="log", xlabel="work $W$ (evaluations)", ylabel=ylabel, xlim=(grid[0], budget))
    a.legend(frameon=False, fontsize=8, handlelength=3.0, loc="lower left")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(folder, "fig_%s.pdf" % name))
    plt.close(fig)


def figure_accuracy(folder, runs):
    """Example: error bound at the accepted trial points and work of one iteration against the norm G of the inexact gradient mapping."""
    fig, (a, b) = new_axes(2, 2.7)
    edges, result = 10.0 ** np.arange(1, -6.5, -0.5), {}
    for m in ("ACPH", WITHOUT):
        color, dash, marker = STYLE[m]
        G, eps, work = [], [], []
        for r in runs:
            if r["name"] == "example" and r["method"] == m:
                h = [e for e in r["history"] if "G" in e]
                for old, new in zip(h, h[1:]):
                    G.append(new["G"]), eps.append(new["eps_trial"]), work.append(new["work"] - old["work"])
        G, eps, work = np.array(G), np.array(eps), np.array(work)
        a.scatter(G, eps, s=5, color=color, alpha=0.35, lw=0, rasterized=True, label=m)
        inside = [(G <= hi) & (G > lo) for hi, lo in zip(edges, edges[1:])]
        mid = np.sqrt(edges[:-1] * edges[1:])
        use = [i for i, k in enumerate(inside) if k.sum() >= 10]
        a.plot(mid[use], [np.median(eps[inside[i]]) for i in use], color=color, ls=dash, lw=1.6, marker=marker, ms=4.5, mfc="white", mew=1.0)
        b.plot(mid[use], [np.median(work[inside[i]]) for i in use], color=color, ls=dash, lw=1.8, marker=marker, ms=4.5, mfc="white", mew=1.0, label=m)
        fit = (G < 1) & (G > 1e-5) & (eps > 0)
        result[m] = dict(steps=int(fit.sum()), slope=float(np.polyfit(np.log(G[fit]), np.log(eps[fit]), 1)[0]),
                         work={"%.1e" % mid[i]: float(np.median(work[inside[i]])) for i in use})
    a.set(xscale="log", yscale="log", xlabel="norm $G$ of the inexact gradient mapping", ylabel=r"error bound $\varepsilon^+$ at the accepted point", xlim=(10, 1e-6))
    b.set(xscale="log", xlabel="norm $G$ of the inexact gradient mapping", ylabel="median work of one iteration", xlim=(10, 1e-6))
    b.set_ylim(0, 1.35 * max(max(v["work"].values()) for v in result.values()))
    b.legend(frameon=False, fontsize=8, handlelength=3.0, loc="upper left")
    fig.tight_layout(pad=0.4, w_pad=1.5)
    fig.savefig(os.path.join(folder, "fig_accuracy.pdf"), dpi=300)
    plt.close(fig)
    return result


def figure_restored(results, folder):
    """The test image kodim25.png with the hyperparameters of ACPH from the first training set. Needs restored.npz."""
    if not os.path.exists(os.path.join(results, "restored.npz")):
        return
    images = np.load(os.path.join(results, "restored.npz"))
    fig, ax = plt.subplots(2, 3, figsize=(WIDTH, 4.5))
    for row, (name, title) in zip(ax, PROBLEMS[1:]):
        clean = images[name + "_clean"]
        for a, part, label in zip(row, ("clean", "data", "restored"), ("ground truth", "data", "restored")):
            u = images[name + "_" + part]
            a.imshow(np.clip(u, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            a.set_xticks([]), a.set_yticks([])
            a.set_title(label if part == "clean" else "%s, %.2f dB" % (label, 10 * np.log10(1.0 / np.mean((u - clean) ** 2))), fontsize=9, pad=3)
        row[0].set_ylabel(title, fontsize=9)
    fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.8)
    fig.savefig(os.path.join(folder, "fig_restored.pdf"), dpi=300)
    plt.close(fig)


SHORT = {"example": "Ex", "tv": "Tv", "deblurring": "De", "ACPH": "Acph", WITHOUT: "Unc", "MAID": "Maid", "MAID, public code": "Pub", "HOAG": "Hoag", "DFO-LS": "Dfo", "data": "Data"}
DIGIT = ("One", "Two", "Three")


def write_numbers(folder, table, cells, mean, ratio, psnr, accuracy):
    """LaTeX commands for the numbers in the text, for example \\WorkTvHoagTwo for TV denoising, HOAG, tolerance 1e-2."""
    out = {}
    for (name, m, j), c in cells.items():
        out["Work" + SHORT[name] + SHORT[m] + DIGIT[j]] = "%.0f" % c["work"]
        out["Reached" + SHORT[name] + SHORT[m] + DIGIT[j]] = "%d" % (c["instances"] - c["missing"])
    gain = lambda keys: 100 * (1 - np.exp(np.mean([np.log(ratio[k]) for k in keys])))
    out["SaveAll"] = "%.0f" % gain(ratio)
    for name, _ in PROBLEMS:
        out["Save" + SHORT[name]] = "%.0f" % gain([k for k in ratio if k.startswith(name)])
        others = [m for m in TABLE_METHODS[1:] if (name, m) in table]
        for j, d in enumerate(DIGIT):
            best = {s: min(table[name, m][s][j] for m in others) for s in table[name, "ACPH"]}
            out["First" + SHORT[name] + d] = "%d" % sum(v[j] <= best[s] and np.isfinite(v[j]) for s, v in table[name, "ACPH"].items())
    out["MeanAcph"], out["MeanUnc"] = "%.0f" % mean["ACPH"], "%.0f" % mean[WITHOUT]
    for m in ("ACPH", WITHOUT):
        work = list(accuracy[m]["work"].values())
        out["Slope" + SHORT[m]], out["Steps" + SHORT[m]] = "%.2f" % accuracy[m]["slope"], "%d" % accuracy[m]["steps"]
        out["IterFirst" + SHORT[m]], out["IterLast" + SHORT[m]], out["IterMin" + SHORT[m]], out["IterMax" + SHORT[m]] = ("%.0f" % v for v in (work[0], work[-1], min(work), max(work)))
    for name, _ in PROBLEMS[1:]:
        v = [x for k, x in psnr.items() if k.endswith(" " + name) and not k.startswith("data")]
        out["PsnrMin" + SHORT[name]], out["PsnrMax" + SHORT[name]], out["PsnrData" + SHORT[name]] = "%.2f" % min(v), "%.2f" % max(v), "%.2f" % psnr["data " + name]
        out["PsnrAcph" + SHORT[name]] = "%.2f" % psnr["ACPH " + name]
    with open(os.path.join(folder, "numbers.tex"), "w", newline="\n") as f:
        f.write("% written by make_outputs.py\n" + "".join("\\newcommand{\\%s}{%s}\n" % kv for kv in sorted(out.items())))


def main(results, folder):
    os.makedirs(folder, exist_ok=True)
    runs = load(results)
    table, budget = work_table(runs)
    instances = (len(table["example", "ACPH"]), len(table["tv", "ACPH"]))
    cells, first = write_work(folder, table, budget, instances)
    mean, ratio = write_ablation(folder, cells)
    psnr = write_psnr(results, folder)
    figure_curves(folder, runs, "example", r"$\Vert\nabla F(\theta_k)\Vert$", 1e-8)
    figure_curves(folder, runs, "tv", r"$(F(\theta_k)-F_{\mathrm{best}})/F_{\mathrm{best}}$", 1e-7)
    figure_curves(folder, runs, "deblurring", r"$(F(\theta_k)-F_{\mathrm{best}})/F_{\mathrm{best}}$", 1e-7)
    accuracy = figure_accuracy(folder, runs)
    figure_restored(results, folder)
    write_numbers(folder, table, cells, mean, ratio, psnr, accuracy)
    with open(os.path.join(folder, "work.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["problem", "method", "seed"] + ["work until %g" % t for t in TOLERANCES])
        for (name, m), rows in sorted(table.items()):
            for seed, v in sorted(rows.items()):
                w.writerow([name, m, seed] + ["%.0f" % x if np.isfinite(x) else "" for x in v])
    numbers = dict(cells=[dict(problem=n, method=m, tolerance=TOLERANCES[j], first=first[n, j] == m, **c) for (n, m, j), c in cells.items()],
                   mean=mean, ratio=ratio, psnr=psnr, accuracy=accuracy)
    with open(os.path.join(folder, "numbers.json"), "w") as f:
        json.dump(numbers, f, indent=1)


if __name__ == "__main__":
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    parser = argparse.ArgumentParser(description="Tables and figures from the stored results.")
    parser.add_argument("--results", default=os.path.join(root, "results"), help="folder with runs.jsonl and psnr.json")
    parser.add_argument("--out", default=os.path.join(root, "results", "paper"), help="folder of the tables and figures")
    a = parser.parse_args()
    main(a.results, a.out)
