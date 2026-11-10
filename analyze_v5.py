#!/usr/bin/env python3
"""
nested_cv.py ciktilarini makalenin ihtiyaci olan analizlere cevirir.

Hakem geri bildirimine gore eklenen/duzeltilen kisimlar:

  * KONTROLLU ABLATION. Ayni split'ler uzerinde fixed / asymmetric / nested
    kollari eslestirilmis olarak karsilastirilir. Makalenin ana iddiasini
    (siralama degisimi tuning'den kaynaklaniyor) tasiyan analiz budur.
  * BOOTSTRAP CI KALDIRILDI. Split'ler bagimsiz degil; bagimsiz percentile
    bootstrap ile bagimlilik tartismasi celisiyordu. Mutlak skorlar icin
    ortalama +- standart sapma, FARKLAR icin Nadeau-Bengio varyansina
    dayali guven araligi raporlanir.
  * TOST. "Anlamli fark yok" esdegerlik demek degil; verilen marj icinde
    esdegerlik iddiasi ayrica test edilir.
  * TUM METRIKLER. Siralamanin metrige duyarli olup olmadigi R2, RMSE, MAE,
    MedAE, EVS, Pearson r ve Spearman rho uzerinden gosterilir.
  * HOLM AILESI acikca yazdirilir.

Kullanim:
    python analyze.py --results results_fs4/ --out tables_fs4/
    python analyze.py --results results_fs4/ --out tables_fs4/ --tost-margin 0.01
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

METRICS = ["r2", "rmse", "mae", "medae", "evs", "pearson_r", "spearman_rho"]
LOWER_IS_BETTER = {"rmse", "mae", "medae"}
MODES = ["fixed", "asymmetric", "nested", "wide"]


# ---------------------------------------------------------------- yardimcilar
def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Holm step-down duzeltilmis p-degerleri (monotonluk uygulanir)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj.tolist()


def nb_stats(diffs, n_train, n_test):
    """Nadeau-Bengio duzeltilmis t-testi + fark icin %95 guven araligi.

    Tekrarli rastgele bolmelerde egitim kumeleri buyuk olcude ortustugu icin
    farklar bagimsiz degildir. Duzeltme, ortalama farkin varyansini
    s^2/J yerine (1/J + n_test/n_train) * s^2 ile tahmin eder.

    -> (t, p, ci_lo, ci_hi, df)
    """
    d = np.asarray(diffs, dtype=float)
    J = len(d)
    df = J - 1
    if J < 3 or np.allclose(d, 0):
        return 0.0, 1.0, 0.0, 0.0, df
    se = np.sqrt(d.var(ddof=1) * (1.0 / J + n_test / n_train))
    if se <= 0:
        return 0.0, 1.0, float(d.mean()), float(d.mean()), df
    t = d.mean() / se
    p = float(2 * stats.t.sf(abs(t), df=df))
    crit = stats.t.ppf(0.975, df=df)
    return float(t), p, float(d.mean() - crit * se), float(d.mean() + crit * se), df


def tost(diffs, n_train, n_test, margin):
    """Esdegerlik testi (two one-sided tests), NB varyansi ile.

    H0: |gercek fark| >= margin. p < 0.05 ise verilen marj icinde
    esdegerlik iddia edilebilir. "Anlamli fark yok" tek basina bunu vermez.
    """
    d = np.asarray(diffs, dtype=float)
    J = len(d)
    df = J - 1
    se = np.sqrt(d.var(ddof=1) * (1.0 / J + n_test / n_train))
    if se <= 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    p_lo = stats.t.sf((d.mean() + margin) / se, df=df)
    p_hi = stats.t.cdf((d.mean() - margin) / se, df=df)
    return float(max(p_lo, p_hi))


def load(results_dir: Path):
    """-> (cells, sizes, params)

    cells[(model, split, mode)][seed] = {metric: value}
    params[(model, split, mode)] = [ {param: secilen deger}, ... ]
    """
    cells: dict = {}
    sizes: dict = {}
    params: dict = {}
    for f in sorted(results_dir.glob("*.json")):
        r = json.loads(f.read_text())
        mode = r.get("mode", "nested")
        key = (r["model"], r["split"], mode)
        cells.setdefault(key, {})[r["seed"]] = {
            m: r["metrics"][m] for m in METRICS if m in r["metrics"]
        }
        sizes.setdefault(r["split"], (r["n_train"], r["n_test"]))
        if r.get("best_params"):
            params.setdefault(key, []).append(r["best_params"])
    return cells, sizes, params


def series(cells, model, split, mode, metric="r2"):
    d = cells.get((model, split, mode), {})
    return {s: v[metric] for s, v in d.items() if metric in v}


# ------------------------------------------------------------------- analizler
def summary_table(cells, split, mode, models, metric="r2"):
    rows = []
    for m in models:
        v = list(series(cells, m, split, mode, metric).values())
        if v:
            rows.append((m, float(np.mean(v)), float(np.std(v, ddof=1)), len(v)))
    rows.sort(key=lambda r: r[1], reverse=metric not in LOWER_IS_BETTER)
    return rows


def pairwise(cells, split, mode, models, sizes, metric="r2", tost_margin=None):
    """Bir (split, mode) hucresindeki tum model ciftleri. Holm ailesi = bu kume."""
    n_tr, n_te = sizes[split]
    rows = []
    for a, b in itertools.combinations(models, 2):
        sa = series(cells, a, split, mode, metric)
        sb = series(cells, b, split, mode, metric)
        seeds = sorted(set(sa) & set(sb))
        if len(seeds) < 6:
            continue
        d = np.array([sa[s] - sb[s] for s in seeds])
        p_w = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d).pvalue)
        t, p_nb, lo, hi, _ = nb_stats(d, n_tr, n_te)
        row = {"a": a, "b": b, "n": len(seeds), "mean_diff": float(d.mean()),
               "wins_a": int((d > 0).sum()), "p_w_raw": p_w, "p_nb_raw": p_nb,
               "t_nb": t, "ci_lo": lo, "ci_hi": hi}
        if tost_margin:
            row["p_tost"] = tost(d, n_tr, n_te, tost_margin)
        rows.append(row)
    if rows:
        for r, adj in zip(rows, holm_bonferroni([r["p_w_raw"] for r in rows])):
            r["p_w"] = adj
        for r, adj in zip(rows, holm_bonferroni([r["p_nb_raw"] for r in rows])):
            r["p_nb"] = adj
    return rows


def ablation(cells, split, models, sizes, metric="r2"):
    """Kollar arasi eslestirilmis fark: ayni model, ayni seed, ayni bolme.

    Makalenin nedensel iddiasini tasiyan analiz: veri, bolmeler, fold'lar ve
    preprocessing sabit; degisen tek sey tuning protokolu.
    """
    n_tr, n_te = sizes[split]
    out = {}
    for lo_mode, hi_mode in [("asymmetric", "nested"), ("fixed", "nested"),
                             ("fixed", "asymmetric")]:
        rows = []
        for m in models:
            s_lo = series(cells, m, split, lo_mode, metric)
            s_hi = series(cells, m, split, hi_mode, metric)
            seeds = sorted(set(s_lo) & set(s_hi))
            if len(seeds) < 6:
                continue
            d = np.array([s_hi[s] - s_lo[s] for s in seeds])
            p_w = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d).pvalue)
            t, p_nb, ci_lo, ci_hi, _ = nb_stats(d, n_tr, n_te)
            rows.append({"model": m, "n": len(seeds), "mean_diff": float(d.mean()),
                         "wins": int((d > 0).sum()), "p_w_raw": p_w,
                         "p_nb_raw": p_nb, "ci_lo": ci_lo, "ci_hi": ci_hi})
        if rows:
            for r, adj in zip(rows, holm_bonferroni([r["p_w_raw"] for r in rows])):
                r["p_w"] = adj
            for r, adj in zip(rows, holm_bonferroni([r["p_nb_raw"] for r in rows])):
                r["p_nb"] = adj
        out[f"{hi_mode}-{lo_mode}"] = rows
    return out


def ranking_stability(cells, split, mode, models):
    """Siralama metrige duyarli mi? R2 siralamasi ile diger metrikler."""
    base = [m for m, *_ in summary_table(cells, split, mode, models, "r2")]
    out = {}
    for metric in METRICS[1:]:
        ranked = [m for m, *_ in summary_table(cells, split, mode, models, metric)]
        if len(ranked) != len(base) or not base:
            continue
        pos_base = list(range(len(base)))
        pos_other = [ranked.index(m) for m in base]
        # scipy'nin eski surumlerinde SpearmanrResult.statistic yok;
        # [0] her surumde calisir.
        rho = float(stats.spearmanr(pos_base, pos_other)[0])
        out[metric] = (rho, ranked)
    return base, out


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_fs4")
    ap.add_argument("--out", default="tables")
    ap.add_argument("--metric", default="r2", choices=METRICS)
    ap.add_argument("--tost-margin", type=float, default=0.01,
                    help="esdegerlik marji, R2 biriminde (0 = TOST yapma)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cells, sizes, params = load(Path(args.results))
    if not cells:
        raise SystemExit(f"{args.results} icinde .json yok")

    models = sorted({k[0] for k in cells})
    SPLIT_ORDER = ("random", "scaffold", "ligand")
    splits = [s for s in SPLIT_ORDER if any(k[1] == s for k in cells)]
    splits += sorted({k[1] for k in cells} - set(SPLIT_ORDER))
    modes = [m for m in MODES if any(k[2] == m for k in cells)]
    print(f"modeller: {len(models)} | protokoller: {splits} | kollar: {modes}")

    report = {"summary": {}, "pairwise": {}, "ablation": {}, "ranking_stability": {}}

    # 1) mutlak skorlar (bootstrap CI yok -- split'ler bagimsiz degil)
    for mode in modes:
        for split in splits:
            rows = summary_table(cells, split, mode, models, args.metric)
            if not rows:
                continue
            print(f"\n=== {args.metric.upper()} | {split} split | kol: {mode} "
                  f"(ortalama +- sd) ===")
            for m, mu, sd, n in rows:
                print(f"  {m:6s}  {mu:.4f} +- {sd:.4f}   n={n}")
            report["summary"][f"{mode}|{split}"] = rows

    # 2) kontrollu ablation
    for split in splits:
        abl = ablation(cells, split, models, sizes, args.metric)
        if not any(abl.values()):
            continue
        report["ablation"][split] = abl
        for name, rows in abl.items():
            if not rows:
                continue
            print(f"\n=== ABLATION {name} | {split} split "
                  f"(ayni bolmeler, eslestirilmis; Holm ailesi = {len(rows)}) ===")
            for r in rows:
                star = "*" if r["p_nb"] < 0.05 else ("~" if r["p_w"] < 0.05 else " ")
                print(f" {star} {r['model']:6s}  d={r['mean_diff']:+.4f}  "
                      f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  "
                      f"wins={r['wins']}/{r['n']}  "
                      f"W p={r['p_w']:.4f}  NB p={r['p_nb']:.4f}")
            print("   * = her iki testte anlamli, ~ = yalnizca Wilcoxon")

    # 3) model ciftleri (kol bazinda)
    for mode in modes:
        for split in splits:
            rows = pairwise(cells, split, mode, models, sizes, args.metric,
                            args.tost_margin)
            if not rows:
                continue
            report["pairwise"][f"{mode}|{split}"] = rows
            print(f"\n=== IKILI KARSILASTIRMALAR | {split} | kol: {mode} "
                  f"(Holm ailesi = {len(rows)} cift) ===")
            for r in sorted(rows, key=lambda r: r["p_nb"]):
                star = "*" if r["p_nb"] < 0.05 else ("~" if r["p_w"] < 0.05 else " ")
                eq = ""
                if args.tost_margin and "p_tost" in r:
                    eq = f"  TOST p={r['p_tost']:.3f}"
                    if r["p_tost"] < 0.05:
                        eq += f" (|d|<{args.tost_margin} esdeger)"
                print(f" {star} {r['a']:6s} vs {r['b']:6s}  d={r['mean_diff']:+.4f}  "
                      f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  "
                      f"wins={r['wins_a']}/{r['n']}  "
                      f"W p={r['p_w']:.4f}  NB p={r['p_nb']:.4f}{eq}")

    # 3b) protokoller arasi: random vs ligand-disjoint vs scaffold
    #     Ayni model, ayni kol, ayni seed -> protokolun tek basina etkisi.
    #     Leakage analizi random split'te test kayitlarinin dortte birinde
    #     birebir ayni molekulun egitimde oldugunu gosterdi; bu blok o
    #     tekrarin skorlara ne kadar katkida bulundugunu olcer.
    if len(splits) > 1:
        print("\n=== PROTOKOL KARSILASTIRMASI (ayni model, ayni kol, eslestirilmis) ===")
        report["protocol_effect"] = {}
        for mode in modes:
            for lo, hi in [("ligand", "random"), ("scaffold", "random"),
                           ("scaffold", "ligand")]:
                if lo not in splits or hi not in splits:
                    continue
                rows = []
                for m in models:
                    s_lo = series(cells, m, lo, mode, args.metric)
                    s_hi = series(cells, m, hi, mode, args.metric)
                    seeds = sorted(set(s_lo) & set(s_hi))
                    if len(seeds) < 6:
                        continue
                    d = np.array([s_hi[s] - s_lo[s] for s in seeds])
                    # iki protokolun test boyutlari ayni mertebede; NB icin
                    # yuksek protokolun boyutlarini kullaniyoruz
                    n_tr, n_te = sizes[hi]
                    p_w = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d).pvalue)
                    t, p_nb, ci_lo, ci_hi, _ = nb_stats(d, n_tr, n_te)
                    rows.append({"model": m, "n": len(seeds),
                                 "mean_diff": float(d.mean()), "wins": int((d > 0).sum()),
                                 "p_w_raw": p_w, "p_nb_raw": p_nb,
                                 "ci_lo": ci_lo, "ci_hi": ci_hi})
                if not rows:
                    continue
                for r, adj in zip(rows, holm_bonferroni([r["p_w_raw"] for r in rows])):
                    r["p_w"] = adj
                for r, adj in zip(rows, holm_bonferroni([r["p_nb_raw"] for r in rows])):
                    r["p_nb"] = adj
                report["protocol_effect"][f"{mode}|{hi}-{lo}"] = rows
                print(f"\n  {hi} - {lo} | kol: {mode}  (Holm ailesi = {len(rows)})")
                for r in sorted(rows, key=lambda r: -r["mean_diff"]):
                    star = "*" if r["p_nb"] < 0.05 else ("~" if r["p_w"] < 0.05 else " ")
                    print(f"   {star} {r['model']:6s} d={r['mean_diff']:+.4f}  "
                          f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  "
                          f"wins={r['wins']}/{r['n']}  "
                          f"W p={r['p_w']:.4f}  NB p={r['p_nb']:.4f}")

    # 3c) genis grid duyarlilik kolu: wide - nested (ayni model, ayni seed)
    if "wide" in modes and "nested" in modes:
        print("\n=== GENIS GRID DUYARLILIGI (wide - nested, eslestirilmis) ===")
        print("  Grid kenarina yapisan modeller icin arama uzayini genisletmek")
        print("  kazanci ne kadar degistiriyor?")
        report["wide_effect"] = {}
        for split in splits:
            rows = []
            for m in models:
                s_n = series(cells, m, split, "nested", args.metric)
                s_w = series(cells, m, split, "wide", args.metric)
                seeds = sorted(set(s_n) & set(s_w))
                if len(seeds) < 6:
                    continue
                d = np.array([s_w[x] - s_n[x] for x in seeds])
                n_tr, n_te = sizes[split]
                p_w_ = 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d).pvalue)
                t, p_nb, lo, hi, _ = nb_stats(d, n_tr, n_te)
                rows.append({"model": m, "n": len(seeds), "mean_diff": float(d.mean()),
                             "wins": int((d > 0).sum()), "p_w_raw": p_w_,
                             "p_nb_raw": p_nb, "ci_lo": lo, "ci_hi": hi})
            if not rows:
                continue
            for r, adj in zip(rows, holm_bonferroni([r["p_w_raw"] for r in rows])):
                r["p_w"] = adj
            for r, adj in zip(rows, holm_bonferroni([r["p_nb_raw"] for r in rows])):
                r["p_nb"] = adj
            report["wide_effect"][split] = rows
            print(f"\n  {split} split  (Holm ailesi = {len(rows)})")
            for r in sorted(rows, key=lambda r: -r["mean_diff"]):
                star = "*" if r["p_nb"] < 0.05 else ("~" if r["p_w"] < 0.05 else " ")
                print(f"   {star} {r['model']:6s} d={r['mean_diff']:+.4f}  "
                      f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  "
                      f"wins={r['wins']}/{r['n']}  "
                      f"W p={r['p_w']:.4f}  NB p={r['p_nb']:.4f}")

    # 4) siralama metrige duyarli mi
    for mode in modes:
        for split in splits:
            base, stab = ranking_stability(cells, split, mode, models)
            if not stab:
                continue
            report["ranking_stability"][f"{mode}|{split}"] = {
                "r2_order": base,
                "by_metric": {k: v[1] for k, v in stab.items()},
                "spearman_vs_r2": {k: v[0] for k, v in stab.items()},
            }
            print(f"\n=== SIRALAMA KARARLILIGI | {split} | kol: {mode} ===")
            print(f"  R2 sirasi: {' > '.join(base)}")
            for metric, (rho, ranked) in stab.items():
                flag = "" if rho > 0.95 else "   <-- siralama degisiyor"
                print(f"  {metric:12s} Spearman(R2 sirasi) = {rho:+.3f}{flag}")

    # 5) secilen hiperparametrelerin dagilimi (arama uzayi yeterli miydi?)
    if params:
        report["selected_params"] = {}
        for (model, split, mode), plist in sorted(params.items()):
            if mode != "nested" or len(plist) < 5:
                continue
            per_param: dict = {}
            for p in plist:
                for k, v in p.items():
                    per_param.setdefault(k.replace("model__", ""), []).append(str(v))
            report["selected_params"][f"{model}|{split}"] = {
                k: dict(Counter(v)) for k, v in per_param.items()
            }
        if report["selected_params"]:
            print("\n=== SECILEN HIPERPARAMETRELER (nested kol) ===")
            print("  (bir deger seed'lerin cogunda secildiyse ve gridin ucundaysa, "
                  "arama uzayi dar olabilir)")
            for key, d in report["selected_params"].items():
                model, split = key.split("|")
                parts = []
                for k, counts in d.items():
                    top = sorted(counts.items(), key=lambda kv: -kv[1])
                    shown = ", ".join(f"{val}x{n}" for val, n in top[:3])
                    parts.append(f"{k}: {shown}")
                print(f"  {model:6s} {split:9s} " + " | ".join(parts))

    (out / "analysis.json").write_text(json.dumps(report, indent=2))
    print(f"\n{out / 'analysis.json'} yazildi.")
    print("Not: mutlak skorlar icin guven araligi verilmiyor (split'ler bagimsiz "
          "degil); araliklar yalnizca eslestirilmis FARKLAR icin, NB varyansiyla.")


if __name__ == "__main__":
    main()
