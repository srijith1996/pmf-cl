# PMF-CL: Pareto-Minimal-Forgetting Continual Learner

Code for the paper

> **PMF-CL: Pareto-Minimal-Forgetting Continual Learner for Conflicting Tasks**
> Srijith Nair, Atilla Eryilmaz, Jia Liu.
> arXiv:2605.19145, 2026. [[paper]](https://arxiv.org/abs/2605.19145)

This repository contains the PMF-CL learners for linear regression and
multi-class logistic regression, and the scripts that produce the paper's
experiments. Baselines (SGD, ER, DER, SI, Online EWC) come from the
[Mammoth](https://github.com/aimagelab/mammoth) continual-learning framework,
which is installed as a pinned dependency.

## Repository layout

```
pmfcl/
  pmf_cl.py               PMF-CL for linear regression (PmfCl)
  pmf_cl_logistic.py      PMF-CL for multi-class logistic regression (PmfClLogistic)
  memory_accounting.py    Retained continual-learning state accounting used in all experiments
  _mammoth.py             Makes the installed Mammoth importable; re-exports its baselines
experiments/
  linear_regression/
    baseline_comparison.py         Shared data, training and evaluation code (+ a single-seed diagnostic)
    baseline_comparison_robust.py  10-seed comparison of PMF-CL with SGD, ER, DER, SI and the offline oracle
    conflict_ablation.py           Task-conflict ablation (varying between-task parameter variance)
    dimension_ablation.py          Feature-dimension ablation (d = 10 ... 200)
  classification/
    seq_mnist_comparison.py        Sequential MNIST with a linear softmax classifier
tests/                             Unit tests for the PMF-CL updates, memory accounting and experiment helpers
```

## Installation

Python 3.10 was used for the paper. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # pinned versions, including Mammoth at commit ea967c3
pip install -e .                  # makes the `pmfcl` package importable
```

`requirements-dev.txt` adds `pytest`. Note that the package called `mammoth` on
PyPI is an unrelated project; Mammoth must be installed from git as in
`requirements.txt`.

All experiments run on the CPU. The torch build pinned in `requirements.txt`
is the default CUDA build; a CPU-only build of the same version gives the same
results.

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Reproducing the experiments

Run every script from the repository root. Each one writes its cached
statistics (`*.pkl`), tables and plots under `results/` (pass `--output-dir`
to change this). Cached statistics are reused on the next run; pass `--force`
to recompute them.

| Experiment | Command | Approx. CPU time | Output |
|---|---|---|---|
| Linear regression, PMF-CL vs. baselines (10 seeds) | `python experiments/linear_regression/baseline_comparison_robust.py` | a few minutes | `results/linear_regression/baseline_comparison/` |
| Linear regression, task-conflict ablation | `python experiments/linear_regression/conflict_ablation.py` | ~10 minutes | `results/linear_regression/conflict_ablation/` |
| Linear regression, dimension ablation | `python experiments/linear_regression/dimension_ablation.py` | ~5 minutes | `results/linear_regression/dimension_ablation/` |
| Sequential MNIST, PMF-CL vs. SGD, ER, DER, SI | `python experiments/classification/seq_mnist_comparison.py` | longer (see below) | `results/classification/seq_mnist_comparison/` |
| Sequential MNIST, PMF-CL vs. Online EWC | `python experiments/classification/seq_mnist_comparison.py --ewc-comparison-source results/classification/seq_mnist_comparison/seq_mnist_baseline_stats_corrected.pkl --output-dir results/classification/seq_mnist_ewc` | longer | `results/classification/seq_mnist_ewc/` |

The Sequential MNIST script downloads MNIST to `data/` (change with
`--data-root`). For a quick check, `--seeds 1 --max-train-per-task 500
--max-test-per-task 200` runs in a few minutes. The Online EWC comparison reuses
the PMF-CL records from the main Sequential MNIST run, so run that first.

All scripts use seeds 42-51 by default. `python <script> --help` lists the
remaining options (seeds, sizes, learning rates, buffer sizes, epochs).

### Memory accounting

Memory plots report the *retained continual-learning state* after each task:
the replay buffer (and logits) for ER/DER, the checkpoint and importance
weights for SI, the Fisher estimate and checkpoint for Online EWC, and the
compact SVD statistics (before rank saturation) or the symmetric `A` matrix
(after saturation) for PMF-CL. The predictor itself is excluded for every
method. See `pmfcl/memory_accounting.py` for the exact conventions.

## Using PMF-CL in Mammoth

`PmfCl` and `PmfClLogistic` subclass Mammoth's `ContinualModel`, so they can
be constructed like any Mammoth model:

```python
from pmfcl import PmfCl
model = PmfCl(backbone, loss, args, transform, dataset=dataset)
```

The experiment scripts show the full set of arguments each model expects.

## Citation

If you use this code, please cite:

```bibtex
@misc{nair2026pmfcl,
  title         = {PMF-CL: Pareto-Minimal-Forgetting Continual Learner for Conflicting Tasks},
  author        = {Srijith Nair and Atilla Eryilmaz and Jia Liu},
  year          = {2026},
  eprint        = {2605.19145},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2605.19145}
}
```

## Acknowledgements

The baseline methods and the `ContinualModel` interface come from
[Mammoth](https://github.com/aimagelab/mammoth) (MIT License). If you use the
baselines, please also cite Mammoth as described in its README.

## License

MIT. See [LICENSE](LICENSE).
