#!/bin/bash
#SBATCH --job-name=wide
#SBATCH --account=aergin
#SBATCH --partition=barbun
#SBATCH --array=0-29
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# ---------------------------------------------------------------------------
# GENIS GRID duyarlilik kolu (FS4).
#
# Neden: secilen hiperparametre dagilimi, dokuz modelin BESINDE secilen
# degerin 20/20 seed'de grid kenarinda oldugunu gosterdi (SVM C alt uc ve
# epsilon ust uc, CatBoost depth+iterations ust uc, DT max_depth alt uc,
# XGBoost lr alt uc, MLP lr ve mimari uc). Bu, tuning kazanclarinin ALT SINIR
# oldugu anlamina geliyor. Bu kol grid'leri genisletip kazancin ne kadar
# degistigini olcer.
#
# Kapsam: 6 model x 2 split x 20 seed = 240 hucre, 30 is.
# RF/Ridge/Lasso dahil degil -- onlarin secimleri grid icinde kaliyor,
# genis grid ile birebir ayni sonucu verirlerdi.
#
# Sonuclar results_fs4/ icine <model>_<split>_seed<N>_wide.json olarak yazilir;
# mevcut nested/asymmetric/fixed sonuclarina DOKUNMAZ.
#
# GEREKSINIM: nested_cv.py = nested_cv_v3.py (wide kolu olan surum)
#
#   Kontrol:  DRYRUN=1 SLURM_ARRAY_TASK_ID=0 bash run_truba_wide.sh
#   Gonderim: sbatch run_truba_wide.sh
# ---------------------------------------------------------------------------

set -uo pipefail

N_JOBS=30
PER_CELL_THREADS=5
PARALLEL_CELLS=8

MODELS=(svm cb xgb mlp dt knn)
SPLITS=(random scaffold)
SEEDS=(13 42 77 101 2024 7 123 512 1337 31415 3 11 29 55 89 144 233 377 610 987)

job=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID yok}

cells=()
c=0
for m in "${MODELS[@]}"; do
  for s in "${SPLITS[@]}"; do
    for seed in "${SEEDS[@]}"; do
      if (( c % N_JOBS == job )); then
        cells+=("$m $s $seed")
      fi
      c=$((c+1))
    done
  done
done

echo "is=$job hucre=${#cells[@]} host=$(hostname 2>/dev/null) $(date)"
printf '  %s\n' "${cells[@]}"
[[ "${DRYRUN:-0}" == "1" ]] && exit 0

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs results_fs4

module purge
module load comp/python/miniconda3
eval "$(conda shell.bash hook)"
conda activate ligandbench

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

printf '%s\n' "${cells[@]}" | xargs -P "$PARALLEL_CELLS" -n 3 bash -c '
  m=$0; s=$1; seed=$2
  log="logs/cell_wide_${m}_${s}_${seed}.log"
  python nested_cv.py --data fs4.npz --model "$m" --split "$s" --seed "$seed" \
      --mode wide --outdir results_fs4 --inner-folds 3 \
      --n-jobs '"$PER_CELL_THREADS"' > "$log" 2>&1 \
    && echo "[ok]   $m $s $seed $(tail -1 "$log")" \
    || echo "[HATA] $m $s $seed -- $log"
'
echo "bitti $(date)"
