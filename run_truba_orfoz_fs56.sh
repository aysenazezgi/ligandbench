#!/bin/bash
#SBATCH --job-name=nestedcv_fs56
#SBATCH --account=aergin
#SBATCH --partition=orfoz
#SBATCH --array=0-89                  # 103 is x 56 cekirdek; 720 hucre bunlara paylastirilir
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# ---------------------------------------------------------------------------
# Morgan temsilleri: 9 model x 2 temsil (FS5, FS6) x 2 split x 20 seed = 720 hucre.
# Her is yarim node alir, icinde 7 hucreyi paralel kosar (7 x 8 = 56 thread).
# Sonuclar temsil basina ayri klasore yazilir: results_fs5/ ve results_fs6/.
#
# Gereken dosyalar ayni dizinde: fs5.npz, fs6.npz, nested_cv.py
#   Kontrol:   DRYRUN=1 SLURM_ARRAY_TASK_ID=0 bash run_truba_orfoz_fs56.sh
#   Gonderim:  sbatch run_truba_orfoz_fs56.sh
#   Analiz:    python analyze.py --results results_fs5/ --out tables_fs5/
#              python analyze.py --results results_fs6/ --out tables_fs6/
# ---------------------------------------------------------------------------

set -uo pipefail

N_JOBS=90
PER_CELL_THREADS=7
PARALLEL_CELLS=8

DATASETS=(fs5 fs6)
MODELS=(svm rf xgb cb mlp knn dt ridge lasso)
SPLITS=(random scaffold)
SEEDS=(13 42 77 101 2024 7 123 512 1337 31415 3 11 29 55 89 144 233 377 610 987)

job=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID yok}

cells=()
c=0
for ds in "${DATASETS[@]}"; do
  for m in "${MODELS[@]}"; do
    for s in "${SPLITS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        if (( c % N_JOBS == job )); then
          cells+=("$ds $m $s $seed")
        fi
        c=$((c+1))
      done
    done
  done
done

echo "is=$job hucre_sayisi=${#cells[@]} host=$(hostname 2>/dev/null) $(date)"
printf '  %s\n' "${cells[@]}"

if [[ "${DRYRUN:-0}" == "1" ]]; then
  exit 0
fi

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs results_fs5 results_fs6

module purge
module load comp/python/miniconda3
eval "$(conda shell.bash hook)"
conda activate ligandbench

# Paralellik GridSearchCV isci sayisindan geliyor; BLAS tek thread kalsin.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

printf '%s\n' "${cells[@]}" | xargs -P "$PARALLEL_CELLS" -n 4 bash -c '
  ds=$0; m=$1; s=$2; seed=$3
  log="logs/cell_${ds}_${m}_${s}_${seed}.log"
  echo "[basla] $ds $m $s $seed $(date +%H:%M:%S)"
  python nested_cv.py --data "${ds}.npz" --model "$m" --split "$s" --seed "$seed" \
      --outdir "results_${ds}" --inner-folds 3 --n-jobs '"$PER_CELL_THREADS"' > "$log" 2>&1 \
    && echo "[ok]    $ds $m $s $seed $(tail -1 "$log")" \
    || echo "[HATA]  $ds $m $s $seed -- $log"
'

echo "bitti $(date)"
