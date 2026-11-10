#!/usr/bin/env python
"""
TRUBA tarafi tamamlandi mi? Tek komutluk son kontrol.

Beklenen envanter:
  results_fs4   nested      9 model x 3 split x 20 seed = 540
  results_fs4   fixed       9 model x 2 split x 20 seed = 360
  results_fs4   asymmetric  9 model x 2 split x 20 seed = 360
  results_fs4   wide        6 model x 2 split x 20 seed = 240
  results_fs5   nested      9 model x 2 split x 20 seed = 360
  results_fs6   nested      9 model x 2 split x 20 seed = 360
                                                 TOPLAM  2220

Her dosya ayrica acilir: JSON gecerli mi, r2 var mi, NaN mi?

Kullanim:  python final_check.py
"""
import json
import os
import sys

SEEDS = [13, 42, 77, 101, 2024, 7, 123, 512, 1337, 31415,
         3, 11, 29, 55, 89, 144, 233, 377, 610, 987]

ALL9 = ["svm", "rf", "xgb", "cb", "mlp", "dt", "knn", "ridge", "lasso"]
WIDE6 = ["svm", "cb", "xgb", "mlp", "dt", "knn"]

# (dizin, mod, modeller, split'ler)
EXPECTED = [
    ("results_fs4", "nested",     ALL9,  ["random", "scaffold", "ligand"]),
    ("results_fs4", "fixed",      ALL9,  ["random", "scaffold"]),
    ("results_fs4", "asymmetric", ALL9,  ["random", "scaffold"]),
    ("results_fs4", "wide",       WIDE6, ["random", "scaffold"]),
    ("results_fs5", "nested",     ALL9,  ["random", "scaffold"]),
    ("results_fs6", "nested",     ALL9,  ["random", "scaffold"]),
]


def fname(model, split, seed, mode):
    suffix = "" if mode == "nested" else f"_{mode}"
    return f"{model}_{split}_seed{seed}{suffix}.json"


def main():
    total_expected = 0
    total_found = 0
    missing_all = []
    bad_all = []

    for d, mode, models, splits in EXPECTED:
        exp = []
        for m in models:
            for s in splits:
                for seed in SEEDS:
                    exp.append((m, s, seed))
        total_expected += len(exp)

        missing, bad, ok = [], [], 0
        for m, s, seed in exp:
            p = os.path.join(d, fname(m, s, seed, mode))
            if not os.path.exists(p):
                missing.append((m, s, seed))
                continue
            try:
                with open(p) as fh:
                    rec = json.load(fh)
                r2 = rec.get("r2", rec.get("test_r2"))
                if r2 is None:
                    bad.append((m, s, seed, "r2 alani yok"))
                elif r2 != r2:  # NaN
                    bad.append((m, s, seed, "r2 = NaN"))
                else:
                    ok += 1
            except Exception as e:
                bad.append((m, s, seed, f"{type(e).__name__}: {e}"))

        total_found += ok
        status = "TAMAM" if (not missing and not bad) else "EKSIK"
        print(f"[{status:5}] {d:12} {mode:11} {ok:4}/{len(exp):4}"
              f"   eksik={len(missing):3} bozuk={len(bad):3}")

        for m, s, seed in missing[:10]:
            missing_all.append(f"  {d} {mode:11} {m:6} {s:9} seed={seed}")
        if len(missing) > 10:
            missing_all.append(f"  ... {d}/{mode}: {len(missing)-10} tane daha")
        for m, s, seed, why in bad[:10]:
            bad_all.append(f"  {d} {mode:11} {m:6} {s:9} seed={seed}  -> {why}")

    print()
    print(f"TOPLAM: {total_found} / {total_expected}")

    if missing_all:
        print("\nEKSIK DOSYALAR:")
        print("\n".join(missing_all))
    if bad_all:
        print("\nBOZUK DOSYALAR:")
        print("\n".join(bad_all))

    if total_found == total_expected:
        print("\n>>> TRUBA tarafi BITTI. Indirilecek:")
        print("    tar czf ligandbench_sonuclar.tar.gz \\")
        print("        results_fs4 results_fs5 results_fs6 \\")
        print("        analysis*.json *.py *.sh")
        return 0
    else:
        print("\n>>> Henuz bitmedi. Kuyruk:  squeue -u $USER")
        return 1


if __name__ == "__main__":
    sys.exit(main())
