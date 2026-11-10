#!/usr/bin/env python3
"""
Nested cross-validation for the ligand-descriptor binding affinity benchmark.

One invocation = one (model, split, seed) cell -> one JSON file in --outdir.
Designed to be launched as a SLURM array job (see run_truba.sh).

Fixes two protocol issues relative to the fixed-hyperparameter version:
  1. All preprocessing (winsorize -> scrub -> standardize) lives INSIDE the
     sklearn Pipeline, so it is re-fitted within every inner fold. No leakage
     into inner model selection.
  2. Under the scaffold protocol the INNER folds are also scaffold-disjoint
     (GroupKFold on Bemis-Murcko scaffolds). Tuning for random generalization
     and reporting scaffold generalization would defeat the purpose.

Expected input: a .npz produced by build_fs4.py (or your own pipeline) with
    X          float32 [n_samples, n_features]   raw, unscrubbed descriptors
    y          float32 [n_samples]               pKd
    scaffold   <U str  [n_samples]               canonical Bemis-Murcko SMILES

Usage:
    python nested_cv.py --data fs4.npz --model svm --split scaffold --seed 13
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    explained_variance_score,
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Preprocessing transformers (stateful, fit on training data only)
# ----------------------------------------------------------------------------


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip continuous columns to their [lower, upper] training-fold quantiles.

    Binary columns (fingerprint bits, MACCS keys) are detected on the training
    fold and passed through untouched. This matters: a bit active in fewer
    than 1% of training molecules has a 99th percentile of 0, so clipping
    would set every 1 to 0 and destroy the column. On a 2048-bit Morgan
    fingerprint with realistic, heavy-tailed bit densities that silently
    removes the majority of the representation.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        finite = np.where(np.isfinite(X), X, np.nan)
        with np.errstate(invalid="ignore"):
            uniq_binary = np.all((finite == 0) | (finite == 1) | np.isnan(finite), axis=0)
            self.lo_ = np.nanquantile(X, self.lower, axis=0)
            self.hi_ = np.nanquantile(X, self.upper, axis=0)
        self.binary_ = uniq_binary
        # binary columns: clip to their own full range, i.e. no-op
        self.lo_ = np.where(self.binary_, -np.inf, self.lo_)
        self.hi_ = np.where(self.binary_, np.inf, self.hi_)
        self.lo_ = np.nan_to_num(self.lo_, nan=0.0, posinf=np.inf, neginf=-np.inf)
        self.hi_ = np.nan_to_num(self.hi_, nan=0.0, posinf=np.inf, neginf=-np.inf)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.clip(X, self.lo_, self.hi_)

    @property
    def n_binary_(self) -> int:
        return int(self.binary_.sum())


class ColumnScrubber(BaseEstimator, TransformerMixin):
    """Drop columns that are constant or non-finite on the training fold.

    This is what reduces 380 raw RDKit+MACCS columns to ~336, and 2261
    Morgan+RDKit columns to ~1103. Because it is fitted per fold the retained
    count varies slightly between folds -- that is expected and is reported.
    """

    def __init__(self, tol: float = 1e-12):
        self.tol = tol

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        finite = np.isfinite(X).all(axis=0)
        with np.errstate(invalid="ignore"):
            varying = np.nanstd(X, axis=0) > self.tol
        self.keep_ = finite & varying
        if not self.keep_.any():
            raise ValueError("ColumnScrubber removed every column.")
        return self

    def transform(self, X):
        return np.asarray(X, dtype=np.float64)[:, self.keep_]

    @property
    def n_kept_(self) -> int:
        return int(self.keep_.sum())


# ----------------------------------------------------------------------------
# Model zoo: estimator + inner-loop search grid
# ----------------------------------------------------------------------------


# Hyperparameters used by the original fixed-hyperparameter protocol, so the
# "fixed" and "asymmetric" ablation arms reproduce it exactly.
FIXED_SETTINGS = {
    "svm": {"model__C": [1.0], "model__epsilon": [0.1], "model__gamma": ["scale"]},
    "rf": {"model__n_estimators": [100], "model__max_depth": [15],
           "model__max_features": [1.0], "model__min_samples_leaf": [1]},
    "xgb": {"model__n_estimators": [100], "model__max_depth": [6],
            "model__learning_rate": [0.1], "model__subsample": [1.0],
            "model__colsample_bytree": [1.0]},
    "cb": {"model__iterations": [100], "model__depth": [6],
           "model__learning_rate": [0.1]},
    "knn": {"model__n_neighbors": [5], "model__weights": ["uniform"]},
    "dt": {"model__max_depth": [10], "model__min_samples_leaf": [1]},
    "mlp": {"model__hidden_layer_sizes": [(256, 128, 64)], "model__alpha": [1e-4]},
    # Ridge/Lasso were already tuned in the original protocol
}


# Grid kenarina yapisan parametreler icin genisletilmis araliklar.
# Yalnizca mode="wide" kolunda kullanilir; 'nested' kolu degismez, boylece
# ana tablolar ve FS5/FS6 ile tutarlilik korunur.
WIDE_GRIDS = {
    "svm": {  # C alt ucta (20/20), epsilon ust ucta (18/20)
        "model__C": [0.1, 0.3, 1.0, 10.0, 100.0],
        "model__epsilon": [0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
        "model__gamma": ["scale", 0.01, 0.001],
    },
    "cb": {  # depth ve iterations ust ucta (20/20)
        "model__iterations": [300, 600, 1000],
        "model__depth": [4, 6, 8, 10],
        "model__learning_rate": [0.05, 0.1],
    },
    "xgb": {  # learning rate alt ucta (20/20)
        "model__n_estimators": [300, 600, 1000],
        "model__max_depth": [4, 6, 8],
        "model__learning_rate": [0.02, 0.05, 0.1],
        "model__subsample": [0.8],
        "model__colsample_bytree": [0.8],
    },
    "dt": {  # max_depth alt ucta (20/20)
        "model__max_depth": [3, 5, 10, 15, None],
        "model__min_samples_leaf": [1, 5, 20, 50],
    },
    "mlp": {  # learning rate ve mimari ucta
        "model__hidden_layer_sizes": [(512, 256, 128), (256, 128, 64), (128, 64)],
        "model__alpha": [1e-4, 1e-3, 1e-2],
        "model__learning_rate_init": [3e-3, 1e-3, 3e-4],
    },
    "knn": {  # k=41 bazi seed'lerde secildi; ustten genislet
        "model__n_neighbors": [3, 5, 11, 21, 41, 81],
        "model__weights": ["uniform", "distance"],
    },
}


def make_model(name: str, seed: int, mode: str = "nested"):
    """Return (pipeline, param_grid).

    mode:
      nested      -- every model tuned over its full grid (the new protocol)
      wide        -- as nested, but with widened grids for the models whose
                     selected value sat at a grid boundary (sensitivity check)
      fixed       -- every model pinned to the original fixed settings
      asymmetric  -- only Ridge/Lasso tuned, everything else pinned
                     (reproduces the original protocol of the paper)

    The three arms share data, splits, folds and preprocessing, so the
    per-seed difference between them isolates the effect of tuning alone.
    """
    name = name.lower()

    if name == "svm":
        from sklearn.svm import SVR

        est = SVR(kernel="rbf", gamma="scale", cache_size=1000)
        grid = {
            "model__C": [1.0, 10.0, 100.0],
            "model__epsilon": [0.05, 0.1, 0.2, 0.3, 0.5],
            "model__gamma": ["scale", 0.01, 0.001],
        }

    elif name == "rf":
        from sklearn.ensemble import RandomForestRegressor

        est = RandomForestRegressor(random_state=seed, n_jobs=1)
        grid = {
            "model__n_estimators": [300],
            "model__max_depth": [15, 25, None],
            "model__max_features": [1.0, "sqrt"],
            "model__min_samples_leaf": [1, 5],
        }

    elif name == "xgb":
        from xgboost import XGBRegressor

        est = XGBRegressor(
            random_state=seed,
            n_jobs=1,
            verbosity=0,
            tree_method="hist",
            objective="reg:squarederror",
        )
        grid = {
            "model__n_estimators": [300, 600],
            "model__max_depth": [4, 6, 8],
            "model__learning_rate": [0.05, 0.1],
            "model__subsample": [0.8],
            "model__colsample_bytree": [0.8],
        }

    elif name == "ridge":
        # Kept so the transparent baseline goes through the identical protocol.
        est = Ridge(random_state=seed)
        grid = {"model__alpha": list(np.logspace(-2, 4, 13))}

    elif name == "lasso":
        from sklearn.linear_model import Lasso

        est = Lasso(random_state=seed, max_iter=20000)
        grid = {"model__alpha": list(np.logspace(-4, 1, 11))}

    elif name == "knn":
        from sklearn.neighbors import KNeighborsRegressor

        est = KNeighborsRegressor(metric="euclidean", n_jobs=1)
        grid = {
            "model__n_neighbors": [3, 5, 11, 21, 41],
            "model__weights": ["uniform", "distance"],
        }

    elif name == "dt":
        from sklearn.tree import DecisionTreeRegressor

        est = DecisionTreeRegressor(random_state=seed)
        grid = {
            "model__max_depth": [5, 10, 15, None],
            "model__min_samples_leaf": [1, 5, 20],
        }

    elif name == "mlp":
        from sklearn.neural_network import MLPRegressor

        # early_stopping KAPALI. Acik oldugunda scikit-learn egitim verisinden
        # RASTGELE bir dogrulama parcasi ayirir; bu parca scaffold-duyarli
        # degildir, yani MLP'nin model secimi digerleri kadar grup-duyarli
        # olmazdi. Bunun yerine sabit bir iterasyon butcesi kullaniyoruz ve
        # ogrenme oranini aramaya dahil ediyoruz (hakem notu).
        est = MLPRegressor(
            activation="relu",
            solver="adam",
            max_iter=500,
            early_stopping=False,
            n_iter_no_change=20,
            tol=1e-4,
            random_state=seed,
        )
        grid = {
            "model__hidden_layer_sizes": [(256, 128, 64), (128, 64)],
            "model__alpha": [1e-4, 1e-3, 1e-2],
            "model__learning_rate_init": [1e-3, 3e-4],
        }

    elif name == "cb":
        from catboost import CatBoostRegressor

        est = CatBoostRegressor(
            random_seed=seed, verbose=0, thread_count=1, allow_writing_files=False
        )
        grid = {
            "model__iterations": [300, 600],
            "model__depth": [4, 6, 8],
            "model__learning_rate": [0.05, 0.1],
        }

    else:
        raise ValueError(f"Unknown model: {name}")

    if mode == "wide" and name in WIDE_GRIDS:
        grid = WIDE_GRIDS[name]

    if mode == "fixed" or (mode == "asymmetric" and name not in ("ridge", "lasso")):
        if name in FIXED_SETTINGS:
            grid = FIXED_SETTINGS[name]
        else:  # ridge/lasso under mode="fixed": pin to a single default
            grid = {"model__alpha": [1.0]}

    pipe = Pipeline(
        [
            ("winsor", Winsorizer(0.01, 0.99)),
            # A few RDKit descriptors (partial-charge / BCUT2D family) return
            # NaN on a handful of ligands. Without imputation the scrubber
            # would drop the whole column because of those few molecules.
            # Median is fitted on the training fold only.
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scrub", ColumnScrubber()),
            ("scale", StandardScaler()),
            ("model", est),
        ]
    )
    return pipe, grid


# ----------------------------------------------------------------------------
# Outer splits
# ----------------------------------------------------------------------------


def stratified_random_split(y, seed, test_frac=0.2, n_bins=10):
    """80/20 split stratified on deciles of the pKd distribution."""
    rng = np.random.default_rng(seed)
    edges = np.quantile(y, np.linspace(0, 1, n_bins + 1)[1:-1])
    bins = np.digitize(y, edges)
    test_idx = []
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        rng.shuffle(idx)
        test_idx.append(idx[: int(round(test_frac * len(idx)))])
    test_idx = np.concatenate(test_idx)
    mask = np.zeros(len(y), dtype=bool)
    mask[test_idx] = True
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def group_split(groups, seed, test_frac=0.2, label="group"):
    """Greedy grup bazli bolme: bir grubun tum uyeleri ayni tarafa gider.

    scaffold protokolu icin groups = Bemis-Murcko scaffold,
    ligand-disjoint protokolu icin groups = canonical SMILES.
    """
    return _greedy_group_split(groups, seed, test_frac, label)


def scaffold_split(scaffolds, seed, test_frac=0.2):
    """Greedy Bemis-Murcko split: whole scaffold families go to one partition.

    Scaffold groups are shuffled per seed, then appended to the test set until
    the target fraction is reached. Disjointness is asserted at runtime.
    """
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(scaffolds, return_inverse=True)
    order = rng.permutation(len(uniq))

    target = int(round(test_frac * len(scaffolds)))
    sizes = np.bincount(inverse, minlength=len(uniq))

    test_groups, running = [], 0
    for g in order:
        if running >= target:
            break
        test_groups.append(g)
        running += sizes[g]

    in_test = np.isin(inverse, test_groups)
    train_idx = np.flatnonzero(~in_test)
    test_idx = np.flatnonzero(in_test)

    assert not (
        set(scaffolds[train_idx]) & set(scaffolds[test_idx])
    ), "Scaffold leakage between train and test."
    return train_idx, test_idx


def _greedy_group_split(groups, seed, test_frac, label):
    """scaffold_split ile ayni algoritma, herhangi bir gruplama anahtari icin."""
    rng = np.random.default_rng(seed)
    uniq, inverse = np.unique(groups, return_inverse=True)
    order = rng.permutation(len(uniq))
    target = int(round(test_frac * len(groups)))
    sizes = np.bincount(inverse, minlength=len(uniq))

    test_groups, running = [], 0
    for g in order:
        if running >= target:
            break
        test_groups.append(g)
        running += sizes[g]

    in_test = np.isin(inverse, test_groups)
    train_idx = np.flatnonzero(~in_test)
    test_idx = np.flatnonzero(in_test)
    assert not (
        set(np.asarray(groups)[train_idx]) & set(np.asarray(groups)[test_idx])
    ), f"{label} leakage between train and test."
    return train_idx, test_idx


def make_inner_folds(split_kind, X_tr, y_tr, groups_tr, n_splits, seed):
    """Inner folds must match the outer protocol.

    scaffold -> GroupKFold on scaffolds: inner validation folds are
                scaffold-disjoint from inner training folds, so model
                selection optimizes the same kind of generalization the
                outer loop reports.
    random   -> StratifiedKFold on pKd deciles.

    Returns an explicit list of (train_idx, val_idx) pairs. We materialize the
    folds rather than passing a CV object because StratifiedKFold would
    otherwise try to stratify on the continuous pKd target.
    """
    if split_kind in ("scaffold", "ligand"):
        cv = GroupKFold(n_splits=n_splits)
        return list(cv.split(X_tr, y_tr, groups=groups_tr))

    edges = np.quantile(y_tr, np.linspace(0, 1, 11)[1:-1])
    bins = np.digitize(y_tr, edges)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(X_tr, bins))


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------


def all_metrics(y_true, y_pred) -> dict:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "evs": float(explained_variance_score(y_true, y_pred)),
        "pearson_r": float(stats.pearsonr(y_true, y_pred)[0]),
        "spearman_rho": float(stats.spearmanr(y_true, y_pred)[0]),
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help=".npz with X, y, scaffold")
    p.add_argument("--model", required=True, choices=["svm", "rf", "xgb", "ridge", "lasso", "knn", "dt", "mlp", "cb"])
    p.add_argument(
        "--split", required=True,
        choices=["random", "scaffold", "ligand"],
        help="ligand = canonical SMILES-disjoint (ayni molekul iki tarafa dusmez)",
    )
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--mode", choices=["nested", "fixed", "asymmetric", "wide"], default="nested",
        help="tuning arm; see make_model docstring",
    )
    p.add_argument("--outdir", default="results")
    p.add_argument("--inner-folds", type=int, default=3)
    p.add_argument("--n-jobs", type=int, default=-1)
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.mode == "nested" else f"_{args.mode}"
    tag = f"{args.model}_{args.split}_seed{args.seed}{suffix}"
    outfile = outdir / f"{tag}.json"
    if outfile.exists():
        print(f"[skip] {outfile} already exists")
        return

    d = np.load(args.data, allow_pickle=True)
    X, y, scaffolds = d["X"], d["y"].astype(np.float64), d["scaffold"]

    if args.split == "random":
        tr, te = stratified_random_split(y, args.seed)
    elif args.split == "scaffold":
        tr, te = scaffold_split(scaffolds, args.seed)
    else:  # ligand-disjoint
        if "canonical" not in d:
            raise SystemExit(
                f"{args.data} icinde 'canonical' dizisi yok; ligand protokolu icin "
                "build_fs4.py / build_fs56.py yeniden calistirilmali."
            )
        tr, te = group_split(d["canonical"], args.seed, label="ligand")

    X_tr, X_te, y_tr, y_te = X[tr], X[te], y[tr], y[te]

    pipe, grid = make_model(args.model, args.seed, args.mode)
    inner_groups = d["canonical"][tr] if args.split == "ligand" else scaffolds[tr]
    inner_folds = make_inner_folds(
        args.split, X_tr, y_tr, inner_groups, args.inner_folds, args.seed
    )

    search = GridSearchCV(
        pipe,
        grid,
        scoring="r2",
        cv=inner_folds,
        n_jobs=args.n_jobs,
        refit=True,
        error_score="raise",
    )

    import warnings

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0
    n_convergence_warnings = sum(
        1 for w in caught if "onvergence" in str(w.message) or
        "not converge" in str(w.message)
    )

    t1 = time.perf_counter()
    y_pred = search.predict(X_te)
    pred_s = time.perf_counter() - t1

    best_pipe = search.best_estimator_
    result = {
        "model": args.model,
        "mode": args.mode,
        "split": args.split,
        "seed": args.seed,
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "n_columns_kept": best_pipe.named_steps["scrub"].n_kept_,
        "n_binary_columns": best_pipe.named_steps["winsor"].n_binary_,
        "best_params": {k: str(v) for k, v in search.best_params_.items()},
        "inner_best_r2": float(search.best_score_),
        "metrics": all_metrics(y_te, y_pred),
        "fit_seconds": fit_s,
        "predict_seconds": pred_s,
        "n_inner_fits": int(len(search.cv_results_["params"]) * args.inner_folds),
        "n_convergence_warnings": int(n_convergence_warnings),
        "host": platform.node(),
    }
    result["n_train_scaffolds"] = int(len(set(scaffolds[tr])))
    result["n_test_scaffolds"] = int(len(set(scaffolds[te])))
    if "canonical" in d:
        shared = set(d["canonical"][tr]) & set(d["canonical"][te])
        result["n_shared_ligands"] = int(len(shared))
        result["frac_test_records_shared"] = float(
            np.isin(d["canonical"][te], list(shared)).mean()
        ) if shared else 0.0

    # Per-sample predictions: lets you re-run any metric or paired test later
    # without repeating 30+ hours of compute.
    np.savez_compressed(
        outdir / f"{tag}_preds.npz", y_true=y_te, y_pred=y_pred, test_idx=te
    )
    outfile.write_text(json.dumps(result, indent=2))

    m = result["metrics"]
    print(
        f"[done] {tag}  R2={m['r2']:.4f}  RMSE={m['rmse']:.3f}  "
        f"cols={result['n_columns_kept']}  {fit_s/60:.1f} min  "
        f"best={search.best_params_}"
    )


if __name__ == "__main__":
    main()
