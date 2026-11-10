#!/usr/bin/env python
"""
wide - asymmetric farki (eslestirilmis), yani GENIS gridle olculen
"tuning kazanci". analyze_v5 yalnizca wide - nested veriyor; makaledeki
"kazanc modele gore on kat degisiyor" iddiasi icin bu lazim.

Ayrica karsilastirma olsun diye nested - asymmetric'i de basar.

Kullanim:
    python wide_gain.py                      # results_fs4 varsayilan
    python wide_gain.py --results results_fs4
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy import stats

SEEDS = [13, 42, 77, 101, 2024, 7, 123, 512, 1337, 31415,
         3, 11, 29, 55, 89, 144, 233, 377, 610, 987]
MODELS = ["svm", "cb", "xgb", "mlp", "dt", "knn"]
SPLITS = ["random", "scaffold"]


def find_r2_key(rec):
    """JSON'daki R2 alaninin adini bul (isimlendirme surumden surume degisti)."""
    for k in ("r2", "test_r2", "R2", "r2_test", "score"):
        if k in rec and isinstance(rec[k], (int, float)):
            return k
    # ic ice sozluk olabilir
    for k, v in rec.items():
        if isinstance(v, dict):
            for kk in ("r2", "test_r2", "R2"):
                if kk in v and isinstance(v[kk], (int, float)):
                    return f"{k}.{kk}"
    # son care: adinda r2 gecen ilk sayisal alan
    for k, v in rec.items():
        if "r2" in k.lower() and isinstance(v, (int, float)):
            return k
    return None


def get_val(rec, key):
    if "." in key:
        a, b = key.split(".", 1)
        return float(rec[a][b])
    return float(rec[key])


def load(resdir, model, split, seed, mode, key):
    suffix = "" if mode == "nested" else f"_{mode}"
    p = os.path.join(resdir, f"{model}_{split}_seed{seed}{suffix}.json")
    with open(p) as fh:
        return get_val(json.load(fh), key)


def nb_pvalue(diffs, ratio=0.25):
    """Nadeau-Bengio duzeltilmis yeniden orneklemeli t-testi."""
    d = np.asarray(diffs, dtype=float)
    J = len(d)
    m = d.mean()
    s2 = d.var(ddof=1)
    if s2 == 0:
        return (0.0 if m == 0 else 0.0), m, 0.0
    var = (1.0 / J + ratio) * s2
    t = m / np.sqrt(var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    half = stats.t.ppf(0.975, df=J - 1) * np.sqrt(var)
    return p, m, half


def holm(pvals):
    order = np.argsort(pvals)
    n = len(pvals)
    adj = np.empty(n)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def arm_diff(resdir, split, arm_a, arm_b, key, ratio):
    """arm_a - arm_b, modeller icinde eslestirilmis."""
    rows = []
    for m in MODELS:
        try:
            a = [load(resdir, m, split, s, arm_a, key) for s in SEEDS]
            b = [load(resdir, m, split, s, arm_b, key) for s in SEEDS]
        except FileNotFoundError:
            continue
        d = np.array(a) - np.array(b)
        p_nb, mean, half = nb_pvalue(d, ratio)
        if np.allclose(d, 0):
            p_w = 1.0
        else:
            p_w = stats.wilcoxon(d, zero_method="zsplit").pvalue
        rows.append([m, mean, half, int((d > 0).sum()), p_w, p_nb])
    if not rows:
        return []
    adj_w = holm([r[4] for r in rows])
    adj_nb = holm([r[5] for r in rows])
    for i, r in enumerate(rows):
        r[4], r[5] = adj_w[i], adj_nb[i]
    rows.sort(key=lambda r: -r[1])
    return rows


def show(title, rows):
    print(f"\n=== {title} (Holm ailesi = {len(rows)}) ===")
    for m, mean, half, wins, pw, pnb in rows:
        mark = "*" if (pw < 0.05 and pnb < 0.05) else ("~" if pw < 0.05 else " ")
        print(f" {mark} {m:6} d={mean:+.4f}  [{mean-half:+.4f}, {mean+half:+.4f}]"
              f"  wins={wins}/{len(SEEDS)}  W p={pw:.4f}  NB p={pnb:.4f}")
    print("   * = her iki testte anlamli, ~ = yalnizca Wilcoxon")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_fs4")
    ap.add_argument("--ratio", type=float, default=0.25,
                    help="n_test/n_train, NB varyansi icin (varsayilan 0.25)")
    args = ap.parse_args()

    probe = sorted(glob.glob(os.path.join(args.results, "*_wide.json")))
    if not probe:
        raise SystemExit(f"{args.results} icinde *_wide.json yok")
    with open(probe[0]) as fh:
        rec = json.load(fh)
    key = find_r2_key(rec)
    if key is None:
        raise SystemExit(f"R2 alani bulunamadi. Mevcut alanlar: {sorted(rec)}")
    print(f"R2 alani: '{key}'   |  ratio={args.ratio}  |  dizin={args.results}")

    for split in SPLITS:
        show(f"TUNING KAZANCI (wide - asymmetric) | {split}",
             arm_diff(args.results, split, "wide", "asymmetric", key, args.ratio))
        show(f"karsilastirma icin (nested - asymmetric) | {split}",
             arm_diff(args.results, split, "nested", "asymmetric", key, args.ratio))

    print("\nNot: 'wide - asymmetric', genis gridle olculen tuning kazancidir;")
    print("makaledeki 'kazanc modele gore on kat degisiyor' iddiasi bununla da")
    print("sinanir. Kazanclarin ORANI onemli, mutlak degeri degil.")


if __name__ == "__main__":
    main()
