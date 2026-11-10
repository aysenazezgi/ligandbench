#!/bin/bash
#SBATCH --job-name=fill
#SBATCH --account=aergin
#SBATCH --partition=barbun
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# ---------------------------------------------------------------------------
# Eksik hucreleri doldurur. find_missing.py'nin urettigi missing_cells.txt'yi
# okur; her array gorevi kendi dilimini alir.
#
#   python find_missing.py --drop-mlp
#   sbatch --array=0-N run_truba_fill.sh     # N'i find_missing.py soyler
#
# --no-requeue: is baslatilamazsa SLURM onu 'held' durumunda asili birakmak
# yerine dusurur. Boylece kuyruk tikanmaz; eksikler bir sonraki turda
# find_missing.py ile yeniden bulunur. Tekrar tekrar calistirmak guvenlidir,
# nested_cv.py mevcut JSON'lari atlar.
#
# barbun: 40 cekirdek/node -> 8 hucre x 5 thread.
# ---------------------------------------------------------------------------

set -uo pipefail

CELLS_PER_JOB=${CELLS_PER_JOB:-8}
THREADS=5
LIST=${LIST:-missing_cells.txt}

job=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID yok}
start=$(( job * CELLS_PER_JOB + 1 ))
end=$(( start + CELLS_PER_JOB - 1 ))

cd "${SLURM_SUBMIT_DIR:-.}"
mapfile -t cells < <(sed -n "${start},${end}p" "$LIST")

echo "is=$job satir ${start}-${end} hucre=${#cells[@]} host=$(hostname 2>/dev/null) $(date)"
printf '  %s\n' "${cells[@]}"
[[ "${DRYRUN:-0}" == "1" ]] && exit 0
[[ ${#cells[@]} -eq 0 ]] && { echo "bu iste hucre yok"; exit 0; }

mkdir -p logs results_fs5 results_fs6

module purge
module load comp/python/miniconda3
eval "$(conda shell.bash hook)"
conda activate ligandbench

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

printf '%s\n' "${cells[@]}" | xargs -P "$CELLS_PER_JOB" -n 4 bash -c '
  ds=$0; m=$1; s=$2; seed=$3
  log="logs/cell_${ds}_${m}_${s}_${seed}.log"
  python nested_cv.py --data "${ds}.npz" --model "$m" --split "$s" --seed "$seed" \
      --mode nested --outdir "results_${ds}" --inner-folds 3 \
      --n-jobs '"$THREADS"' > "$log" 2>&1 \
    && echo "[ok]   $ds $m $s $seed $(tail -1 "$log")" \
    || echo "[HATA] $ds $m $s $seed -- $log"
'
echo "bitti $(date)"
