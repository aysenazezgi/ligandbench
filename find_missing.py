#!/usr/bin/env python3
"""
Eksik hucreleri bulur ve bir is listesi dosyasi yazar.

Kosular tekrar tekrar 'launch failed requeued held' durumuna dustugu icin,
tum array'i bastan gondermek yerine YALNIZCA eksik hucreleri hedefleyen bir
liste uretiyoruz. Tekrar tekrar calistirilabilir: her seferinde kalan
eksikleri yazar, liste kisaldikca gonderilecek is sayisi da azalir.

    python find_missing.py                      # sadece rapor + liste
    python find_missing.py --drop-mlp           # fs5/fs6 MLP hucrelerini sil

--drop-mlp neden: FS5/FS6 kosusu 3 Ekim'den once baslayan islerde eski
MLP ayariyla (early_stopping=True) hesaplandi, sonrakiler yeni ayarla.
Karisik durumda tutarli degil; hepsini silip yeniden hesaplamak gerekiyor.
"""
from __future__ import annotations
import argparse, json, glob, os, sys

MODELS = ["svm", "rf", "xgb", "cb", "mlp", "knn", "dt", "ridge", "lasso"]
SPLITS = ["random", "scaffold"]
SEEDS = [13, 42, 77, 101, 2024, 7, 123, 512, 1337, 31415,
         3, 11, 29, 55, 89, 144, 233, 377, 610, 987]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["fs5", "fs6"])
    ap.add_argument("--out", default="missing_cells.txt")
    ap.add_argument("--cells-per-job", type=int, default=8)
    ap.add_argument("--drop-mlp", action="store_true",
                    help="mevcut MLP hucrelerini sil (eski ayarla hesaplanmis olabilir)")
    args = ap.parse_args()

    if args.drop_mlp:
        n = 0
        for ds in args.datasets:
            for f in glob.glob(f"results_{ds}/mlp_*"):
                os.remove(f); n += 1
        print(f"silinen MLP dosyasi: {n}")

    missing = []
    for ds in args.datasets:
        have = set()
        for f in glob.glob(f"results_{ds}/*.json"):
            try:
                r = json.load(open(f))
            except Exception:
                continue
            have.add((r["model"], r["split"], r["seed"]))
        for m in MODELS:
            for s in SPLITS:
                for seed in SEEDS:
                    if (m, s, seed) not in have:
                        missing.append(f"{ds} {m} {s} {seed}")
        print(f"{ds}: {len(have)}/360 tamam")

    with open(args.out, "w") as fh:
        fh.write("\n".join(missing) + ("\n" if missing else ""))

    n_jobs = (len(missing) + args.cells_per_job - 1) // args.cells_per_job
    print(f"\neksik hucre: {len(missing)}  ->  {args.out}")
    if not missing:
        print("Hepsi tamam, gonderilecek is yok.")
        return
    print(f"is basina {args.cells_per_job} hucre  ->  {n_jobs} is")
    print(f"\n  sbatch --array=0-{n_jobs - 1} run_truba_fill.sh")


if __name__ == "__main__":
    main()
