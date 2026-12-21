[README (1).md](https://github.com/user-attachments/files/36665131/README.1.md)
# LigandBench

Code and experimental results for **Hyperparameter Tuning Alters Model Rankings in a Ligand-Only PDBbind Benchmark: A Controlled Study**, by Ayşenaz Ezgi Ergin and Deniz Turgay Altılar (manuscript under review).

## Overview

This study investigates how hyperparameter tuning affects the performance and ranking of classical machine-learning regressors for ligand-only protein–ligand binding affinity prediction. It compares random, Bemis–Murcko scaffold-disjoint and canonical-SMILES-disjoint evaluation protocols. Model-specific search grids are used rather than identical search budgets.

## Installation

```bash
git clone https://github.com/aysenazezgi/ligandbench.git
cd ligandbench
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The requirements file lists direct dependencies. Its RDKit pin corresponds to the inspected feature dimensionality; exact historical package versions have not been independently verified.

## Data availability and feature generation

The benchmark is derived from PDBbind v2020. Obtain the source data through [PDBbind](https://www.pdbbind.org.cn/) under the applicable license terms. Prepare a CSV containing ligand SMILES and experimental pKd values for the Kd-only subset, preserving the original record order. The feature builder expects this prepared CSV, not the original PDBbind archive.

The inspected FS4 archive contains 16,258 records and 384 raw features, consistent with 217 RDKit descriptors and 167 MACCS bits. The descriptor count depends on the RDKit version. The builder excludes invalid molecules and pKd values outside [-2, 14].

From the directory containing `build_fs4.py`, run:

```bash
python build_fs4.py --csv protein_ligand_data_19k.csv --smiles-col ligand_smiles --target-col pKd --out fs4.npz
```

Adjust the input path and column names to match your prepared CSV. The supplied builder writes `X`, `y`, and `scaffold`. The ligand-disjoint protocol additionally requires a `canonical` array of canonical SMILES aligned with the retained rows. The original inspected archive includes this array; the older builder does not generate it. Consequently, that builder alone is insufficient to reproduce ligand-disjoint runs.

## Running experiments

Run the following examples from the directory containing `nested_cv.py` and the feature archive (adjust paths as needed):

```bash
python nested_cv.py --data fs4.npz --model xgb --split random --seed 13 --mode nested --outdir results
python nested_cv.py --data fs4.npz --model xgb --split scaffold --seed 13 --mode nested --outdir results
python nested_cv.py --data fs4.npz --model xgb --split ligand --seed 13 --mode nested --outdir results
```

The final command requires the `canonical` array described above. Supported models: `svm`, `rf`, `xgb`, `ridge`, `lasso`, `knn`, `dt`, `mlp`, `cb`.

The experiment driver supports `nested`, `fixed`, `asymmetric`, and `wide` modes. The wide mode expands search grids for selected models. The default inner cross-validation uses three folds and R² scoring. Group-aware inner folds are used for group-disjoint protocols. Winsorization, median imputation, constant-column removal and standardization are fitted within the training pipeline, avoiding preprocessing leakage into validation folds. Binary features are exempt from winsorization.

Each invocation produces a result JSON for one model, split, seed and tuning mode. Use the original experiment seeds and configurations when reproducing manuscript aggregates. Experiments were conducted on the TRUBA HPC infrastructure.

## Citation

```bibtex
@unpublished{ergin2026ligandbench,
  author = {Ergin, Ayşenaz Ezgi and Altılar, Deniz Turgay},
  title = {Hyperparameter Tuning Alters Model Rankings in a Ligand-Only PDBbind Benchmark: A Controlled Study},
  year = {2026},
  note = {Manuscript under review}
}
```

## License and contact

PDBbind-derived data remain subject to applicable PDBbind license terms. Consult the repository's license file, if present, for code licensing.

For questions, open a GitHub issue or contact ergina@mef.edu.tr.
