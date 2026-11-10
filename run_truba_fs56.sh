#!/bin/bash
#SBATCH --job-name=fs56
#SBATCH --account=aergin
#SBATCH --partition=hamsi
#SBATCH --array=0-89                   # 90 is x 56 cekirdek; 720 hucre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# ---------------------------------------------------------------------------
# Morgan temsilleri, DUZELTILMIS preprocessing ile:
# 2 temsil (FS5, FS6) x 9 model x 2 split x 20 seed = 720 hucre.
#
# Onceki kosu gecersizdi: winsorization ikili sutunlara da uygulaniyordu ve
# %1'den seyrek bitleri siliyordu (FS5'te 2048 bitin 1138'i). nested_cv.py
# artik ikili sutunlari tespit edip dokunmadan geciriyor.
#
# Sonuclar: results_fs5/ ve results_fs6/
#
#   Kontrol:  DRYRUN=1 SLURM_ARRAY_TASK_ID=0 bash run_truba_fs56.sh
#   Gonderim: sbatch run_truba_fs56.sh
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

echo "is=$job hucre=${#cells[@]} host=$(hostname 2>/dev/null) $(date)"
printf '  %s\n' "${cells[@]}"
[[ "${DRYRUN:-0}" == "1" ]] && exit 0

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs results_fs5 results_fs6

module purge
module load comp/python/miniconda3
eval "$(conda shell.bash hook)"
conda activate ligandbench

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

printf '%s\n' "${cells[@]}" | xargs -P "$PARALLEL_CELLS" -n 4 bash -c '
  ds=$0; m=$1; s=$2; seed=$3
  log="logs/cell_${ds}_${m}_${s}_${seed}.log"
  python nested_cv.py --data "${ds}.npz" --model "$m" --split "$s" --seed "$seed" \
      --mode nested --outdir "results_${ds}" --inner-folds 3 \
      --n-jobs '"$PER_CELL_THREADS"' > "$log" 2>&1 \
    && echo "[ok]   $ds $m $s $seed $(tail -1 "$log")" \
    || echo "[HATA] $ds $m $s $seed -- $log"
'
echo "bitti $(date)"
