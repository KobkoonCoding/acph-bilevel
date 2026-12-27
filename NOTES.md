# Notes on the experiments

## Content

| File or folder | Content |
|---|---|
| `code/acph.py` | The method (Algorithm 1) and the variant without the correction. `Params` has all parameters. |
| `code/compared.py` | MAID, MAID as in its public code, HOAG, and the call of DFO-LS. The arguments of the functions are the parameters. |
| `code/problems.py`, `code/solvers.py` | The test problems with the counter of evaluations, and the inner solvers. |
| `code/run.py` | The final run: problems, seeds, training sets and budgets. |
| `code/make_outputs.py` | The tables, the figures and the numbers of the text. |
| `code/fetch_dfols.py` | Downloads the public code of DFO-LS and prepares it. |
| `code/image_checksums.txt` | Names and SHA-256 sums of the images. |
| `results/runs.jsonl` | One line for each run: problem, method, budget, learned hyperparameters, and for each iterate the work and the value of F (in the example the norm of the exact gradient). |
| `results/psnr.json` | Peak signal-to-noise ratios of the test images. |
| `results/paper/` | Tables, figures and numbers, made by `code/make_outputs.py`. `work.csv` has the work of every single run. |
| `results/first_run/` | The same files for the first final run, see below. |

## Tables and figures of the paper

`python code/make_outputs.py` writes them from the stored results.

| Paper | File in `results/paper/` |
|---|---|
| Table 1 (parameters) | written by hand from `code/acph.py` and `code/compared.py` |
| Table 2 (work) | `tab_work.tex` |
| Table 3 (test images) | `tab_psnr.tex` |
| Table 4 (effect of the correction) | `tab_ablation.tex` |
| Figures 1, 2, 3 | `fig_example.pdf`, `fig_tv.pdf`, `fig_deblurring.pdf` |
| Figure 4 (restored images) | `results/paper/fig_restored.pdf` |
| Figure 5 | `fig_accuracy.pdf` |
| Numbers in the text | `numbers.tex` |

## Images

| Images | Source |
|---|---|
| 10 training images and the test images pepper, ppt3 and zebra | test set of R. Zeyde, M. Elad and M. Protter (known as Set14), https://sites.google.com/site/romanzeyde/research-interests |
| test image `kodim25.png` | folder `kodak_dataset` of https://github.com/lindonroberts/inexact_dfo_bilevel_learning |

The files are expected in `data/images`, or in the folder of the environment variable `IMAGES`. The bmp files of the set were used, their checksums are in `code/image_checksums.txt`. The program converts the images to grayscale and resizes them.
The images of the two sets are not in this package. Figure 4 shows the image `kodim25.png`. The Kodak images were released by the Eastman Kodak Company for unrestricted research use. The arrays of the figure are in `results/restored.npz`.

## Computing the results again

```bash
python code/fetch_dfols.py
export OMP_NUM_THREADS=1
python code/run.py new_results --workers 8
python code/make_outputs.py --results new_results --out new_results/paper
```

In the Windows PowerShell, the second line is `$env:OMP_NUM_THREADS = "1"`. The run took 28 minutes with 30 processes on a server under Linux. `--quick` makes a small test of the whole program. Finished runs in `new_results/runs.jsonl` are not repeated. With other versions of the libraries the work can change slightly, because the later iterates depend on rounding errors.

## Settings

- **ACPH.** The parameters were chosen on other problems: the quadratic example with the seeds 0 to 19 and 4001 to 4020, and images 1 to 20 of the Kodak data set.
- **MAID.** The factors 0.5, 10/9, 0.5, 1.25, the first accuracies 0.1 and the first step sqrt(d)/|z| are values of its paper. eta = 0.5, lambda = 0.25 and 10 backtracking steps are not given there and are our choice.
- **MAID, public code.** Pull request 1318 of the DeepInverse library, commit 6969fdf, https://github.com/deepinv/deepinv/pull/1318, with the options of its function `accelerated_maid_config`. We wrote it again with the inner solvers of this package and added the projection of the trial points onto the box.
- **HOAG.** Tolerances 0.1 * 0.9^(k-1), and the step size test (3) of its paper with M = 1 and the factors 0.5 and 1.05.
- **DFO-LS.** The public code with the settings of its authors.
- **Budgets.** 15000 evaluations for the example, 6000 for total variation and 3000 for deblurring.
- **Counting.** One evaluation is a gradient of h, a product with its Hessian or a product with the transposed Jacobian. ACPH also pays one evaluation for Kq whenever q is new. MAID pays two evaluations for the norm of the Jacobian in each error bound of the image problems. The work of an iterate contains the line search that leaves it for ACPH and MAID, but not for HOAG.
- **Reached.** A tolerance is reached when the value stays at or below it until the end of the run. A geometric mean contains the budget for a run that does not reach the tolerance.

## Two final runs
There were two runs on data that had not been used before. The paper reports the second one. The code in this package is the version of the second run.

**First run** (seeds 4001 to 4020, Kodak images 11 to 20 for training and 21 to 24 for tests, results in `results/first_run`). Evaluations, geometric means; `>`: some sets do not reach the tolerance and count with the budget, `-`: no set reaches it.

| | example 1e-1, 1e-2, 1e-3 | total variation | deblurring |
|---|---|---|---|
| ACPH | 1451, 2263, 3059 | 95, 224, 737 | 60, 143, >983 |
| ACPH without the correction | 2292, 4537, 6947 | 100, 213, 888 | 63, 174, 1037 |
| MAID | 7919, -, - | 386, 822, - | 118, 333, >2961 |
| MAID, public code | 5160, 10298, >14101 | 1521, 1858, 4128 | 396, 599, >2368 |
| HOAG | >12655, -, - | 109, 208, >3822 | 92, 474, >2533 |
| DFO-LS | | 478, 1284, >5348 | |

On the second training set (images 16 to 20) one iteration of ACPH used 1035 evaluations in the total variation problem, and one iteration used the last 2315 evaluations of the budget in the deblurring problem. Both times the first trial point was very far away.

**Change after the first run.** The first step of an iteration is now tested with a model before the trial point is computed (method `shortened` in `acph.py`, the paragraph on the first step size in the paper). The rule has no parameter. It was chosen among three candidates on the data of the first run and on older data. Nothing else was changed.

**Second run** (seeds 5001 to 5020, ten images of Set14 for training, results in `results`).

| | example 1e-1, 1e-2, 1e-3 | total variation | deblurring |
|---|---|---|---|
| ACPH | 1264, 2029, 2631 | 87, 118, 222 | 74, 160, 737 |
| ACPH without the correction | 2389, 4594, 7080 | 89, 118, 219 | 74, 161, 962 |
| MAID | 7862, -, - | 166, 418, >2169 | 132, 393, >3000 |
| MAID, public code | 5320, >10595, >14590 | 1511, 1565, >3825 | 429, 652, >2175 |
| HOAG | >12287, -, - | 64, 94, 334 | 155, 669, >2843 |
| DFO-LS | | 40, 949, 1653 | |
