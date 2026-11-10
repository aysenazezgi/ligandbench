#!/bin/bash
#SBATCH --job-name=fs4_lig
#SBATCH --account=aergin
#SBATCH --partition=hamsi
#SBATCH --array=0-22                   # 23 is x 56 cekirdek; 180 hucre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# ---------------------------------------------------------------------------
# LIGAND-DISJOINT protokol (FS4, nested kol): 9 model x 20 seed = 180 hucre.
#
# Neden: leakage analizi random split'te test kayitlarinin %26.8'inin TAM
# ayni molekulunun egitim setinde bulundugunu gosterdi (ayni ligand, farkli
# kompleks). Bu kol canonical SMILES'e gore gruplar; boylece random split'in
# iyimserliginin ne kadari tam tekrardan, ne kadari kimyasal benzerlikten
# geliyor ayrisir.
#
# GEREKSINIM: fs4.npz icinde 'canonical' dizisi olmali -> build_fs4.py'nin
# guncel surumuyle yeniden uretilmeli.
#
# Sonuclar: results_fs4/<model>_ligand_seed<N>.json
#
#   Kontrol:  DRYRUN=1 SLURM_ARRAY_TASK_ID=0 bash run_truba_ligand.sh
#   Gonderim: sbatch run_truba_ligand.sh
# ---------------------------------------------------------------------------

set -uo pipefail

N_JOBS=23
PER_CELL_THREADS=7
PARALLEL_CELLS=8

MODES=(nested)
MODELS=(svm rf xgb cb mlp knn dt ridge lasso)
SPLITS=(ligand)
SEEDS=(13 42 77 101 2024 7 123 512 1337 31415 3 11 29 55 89 144 233 377 610 987)

job=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID yok}

cells=()
c=0
for mode in "${MODES[@]}"; do
  for m in "${MODELS[@]}"; do
    for s in "${SPLITS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        if (( c % N_JOBS == job )); then
          cells+=("$mode $m $s $seed")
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
mkdir -p logs results_fs4

module purge
module load comp/python/miniconda3
eval "$(conda shell.bash hook)"
conda activate ligandbench

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

printf '%s\n' "${cells[@]}" | xargs -P "$PARALLEL_CELLS" -n 4 bash -c '
  mode=$0; m=$1; s=$2; seed=$3
  log="logs/cell_fs4_${mode}_${m}_${s}_${seed}.log"
  python nested_cv.py --data fs4.npz --model "$m" --split "$s" --seed "$seed" \
      --mode "$mode" --outdir results_fs4 --inner-folds 3 \
      --n-jobs '"$PER_CELL_THREADS"' > "$log" 2>&1 \
    && echo "[ok]   $mode $m $s $seed $(tail -1 "$log")" \
    || echo "[HATA] $mode $m $s $seed -- $log"
'
echo "bitti $(date)"
