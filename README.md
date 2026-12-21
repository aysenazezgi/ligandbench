# ligandbench

Code, data splits, and results for the paper:

> **Hyperparameter Tuning Alters Model Rankings in a Ligand-Only PDBbind Benchmark: A Controlled Study**
> Ergin, A., Altılar, [other authors]. *Scientific Reports* (under review).

This repository contains everything needed to reproduce the ligand-only benchmark of classical machine learning algorithms for protein–ligand binding affinity prediction, including scaffold-disjoint splits, nested cross-validation, hyperparameter search configurations, and statistical analyses.

## Overview

We benchmark classical ML algorithms on ligand-only features derived from PDBbind and study how hyperparameter tuning changes the ranking of models. Key components:

- Scaffold-disjoint train/test splits based on Bemis–Murcko scaffolds
- Nested cross-validation with fixed seeds
- Identical hyperparameter search budgets across models
- Statistical significance testing of ranking differences

## Data availability

PDBbind cannot be redistributed. To reproduce the results:

1. Obtain **PDBbind v2020** (http://www.pdbbind.org.cn) under its license terms (free registration required).
2. Place the downloaded files in `data/pdbbind/` (see [Data setup](#data-setup)).

This repository provides everything else: split definitions (complex IDs only), preprocessing and training scripts, hyperparameter search configs, and result files.

## Repository structure

```
ligandbench/
├── data/
│   ├── splits/          # scaffold-disjoint split definitions (PDB IDs)
│   └── pdbbind/         # (not included) place PDBbind v2020 here
├── configs/             # hyperparameter search spaces and run configs
├── src/                 # preprocessing, featurization, training, evaluation
├── results/             # raw and aggregated results used in the paper
├── notebooks/           # analysis and figure generation
├── requirements.txt
├── LICENSE
└── README.md
```

> Update the tree above to match the actual folder names in the repo.

## Installation

```bash
git clone https://github.com/aysenazezgi/ligandbench.git
cd ligandbench
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Software versions used in the paper (Python, RDKit, scikit-learn, etc.) are pinned in `requirements.txt` and listed in the paper's Appendix.

## Data setup

```bash
# after downloading PDBbind v2020
mkdir -p data/pdbbind
# copy the index files and ligand structures into data/pdbbind/
```

## Reproducing the results

```bash
# 1. Preprocess ligands and compute features
python src/preprocess.py --config configs/preprocess.yaml

# 2. Generate (or verify) scaffold-disjoint splits
python src/make_splits.py --seed 42

# 3. Run nested CV with hyperparameter search
python src/run_benchmark.py --config configs/benchmark.yaml

# 4. Statistical analysis and figures
python src/analyze.py
```

> Replace the script names and arguments above with the real ones from `src/`.

Runs were executed on [TRUBA / hardware details]. Expected runtime: [X hours].

## Results

Aggregated results used for the tables and figures in the paper are in `results/`. Notebooks in `notebooks/` regenerate all figures.

## Citation

If you use this code or the splits, please cite:

```bibtex
@article{ergin2026ligandbench,
  title   = {Hyperparameter Tuning Alters Model Rankings in a Ligand-Only PDBbind Benchmark: A Controlled Study},
  author  = {Ergin, A. and Altılar and [other authors]},
  journal = {Scientific Reports},
  year    = {2026},
  note    = {Under review}
}
```

## License

Code is released under the [MIT License](LICENSE) (change if you prefer another license). PDBbind data is subject to its own license and is not included.

## Contact

Questions or issues: open a GitHub issue or contact ergina@mef.edu.tr.
