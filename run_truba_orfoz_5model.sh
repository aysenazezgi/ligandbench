#!/bin/bash
#SBATCH --job-name=nestedcv5
#SBATCH --account=aergin
#SBATCH --partition=orfoz
#SBATCH --array=0-28                   # 29 is x 56 cekirdek; 200 hucre bunlara paylastirilir
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56             # orfoz kurali: node basina 56 veya 112 cekirdek
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# ---------------------------------------------------------------------------
# orfoz kuyrugu kucuk isleri kabul etmiyor (56/112 cekirdek sarti). Bu yuzden
# her is bir yarim node alir ve icinde 7 hucreyi paralel, her birini 8
# thread'le kosar (7 x 8 = 56).
#
# Hucre c, is (c % 29)'ye gider -> her is SVM/RF/XGB/Ridge karisimi alir,
# boylece yuk dengeli olur ve hicbir is sadece pahali SVM'lerle kalmaz.
#
# Guvenli yeniden gonderim: nested_cv.py mevcut JSON'lari atlar.
#   Kontrol icin:   DRYRUN=1 SLURM_ARRAY_TASK_ID=0 bash run_truba_orfoz_5model.sh
#   Gonderim:       sbatch run_truba_orfoz_5model.sh
# ---------------------------------------------------------------------------

set -uo pipefail

N_JOBS=29
PER_CELL_THREADS=8
PARALLEL_CELLS=7

MODELS=(lasso knn dt mlp cb)
SPLITS=(random scaffold)
SEEDS=(13 42 77 101 2024 7 123 512 1337 31415 3 11 29 55 89 144 233 377 610 987)

job=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID yok}

# Tum 80 hucreyi uret, bu ise dusenleri sec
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

echo "is=$job hucre_sayisi=${#cells[@]} host=$(hostname 2>/dev/null) $(date)"
printf '  %s\n' "${cells[@]}"

if [[ "${DRYRUN:-0}" == "1" ]]; then
  exit 0
fi

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs results

module purge
module load comp/python/miniconda3
eval "$(conda shell.bash hook)"
conda activate ligandbench

# Paralellik GridSearchCV isci sayisindan geliyor (--n-jobs 8); BLAS tek
# thread kalsin, yoksa MLP gibi modellerde cekirdekler asiri yuklenir.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

printf '%s\n' "${cells[@]}" | xargs -P "$PARALLEL_CELLS" -n 3 bash -c '
  m=$0; s=$1; seed=$2
  log="logs/cell_${m}_${s}_${seed}.log"
  echo "[basla] $m $s $seed $(date +%H:%M:%S)"
  python nested_cv.py --data fs4.npz --model "$m" --split "$s" --seed "$seed" \
      --outdir results --inner-folds 3 --n-jobs '"$PER_CELL_THREADS"' > "$log" 2>&1 \
    && echo "[ok]    $m $s $seed $(tail -1 "$log")" \
    || echo "[HATA]  $m $s $seed -- $log"
'

echo "bitti $(date)"
