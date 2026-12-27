# ACPH for bilevel learning

Python code for the numerical experiments of the paper

> K. Janngam and S. Suantai, *A line search with adjoint-corrected inexact values for bilevel learning: convergence and total lower-level work*, 2026.

ACPH is an inexact proximal gradient method for bilevel problems of the form

$$\min_\theta \ g(\hat x(\theta)) + r(\theta), \qquad \hat x(\theta) = \arg\min_x \ h(x,\theta).$$

The lower-level problem is solved inexactly. The line search uses function values with an adjoint correction and a computable error bound, and the accuracy of the gradients is controlled by an estimate that is measured during the iteration.

## Usage

The code needs Python 3.13.

```bash
pip install -r requirements.txt
python code/make_outputs.py
```

The second command makes the tables and figures of Section 6 from the stored results in a few seconds and writes them into `results/paper`. To run the experiments again, put the images into `data/images` (see `NOTES.md`) and choose a new folder for the results:

```bash
python code/fetch_dfols.py
export OMP_NUM_THREADS=1
python code/run.py new_results --workers 8
python code/make_outputs.py --results new_results --out new_results/paper
```

The tests are run with `python -m pytest code/tests`. They need no download.

## Files

- `code/acph.py`: ACPH and the variant without the correction
- `code/compared.py`: MAID, MAID as in its public code, HOAG and the call of DFO-LS
- `code/problems.py`, `code/solvers.py`: the quadratic example, denoising and deblurring, and the inner solvers
- `code/run.py`, `code/make_outputs.py`: the experiments, and the tables and figures
- `results/`: stored results, tables and figures
- `NOTES.md`: settings, images, format of the files and the results of both final runs

## Data and external code

The images and the [DFO-LS code](https://github.com/lindonroberts/inexact_dfo_bilevel_learning) of M. J. Ehrhardt and L. Roberts (GPL-3.0) are not part of this repository. `code/image_checksums.txt` lists the images, and `code/fetch_dfols.py` downloads the DFO-LS code.

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{janngam2026acphbilevel,
  author = {Janngam, Kobkoon and Suantai, Suthep},
  title  = {A line search with adjoint-corrected inexact values for bilevel learning: convergence and total lower-level work},
  year   = {2026},
  note   = {Manuscript}
}
```

The code is archived at https://doi.org/10.5281/zenodo.25634010.

## License

MIT, see `LICENSE`.
