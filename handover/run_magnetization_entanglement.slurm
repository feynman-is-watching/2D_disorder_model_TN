#!/usr/bin/env bash
#SBATCH --job-name=tn-magnetization
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: sbatch --array=1-N $0 JOBFILE OUTDIR [runner options]" >&2
    exit 2
fi
root="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$root"
jobs=$1
out=$2
shift 2
task=${SLURM_ARRAY_TASK_ID:?Submit as a 1-based Slurm job array}
row=$(awk -v task="$task" '{ sub(/#.*/, "") } NF && ++n == task { print; exit }' "$jobs")
read -r length bell eta realization tmax dense extra <<< "$row"
if [[ -z "$tmax" || -n "$extra" || ( "$dense" != 0 && "$dense" != 1 ) ]]; then
    echo "Expected L BELL ETA R TMAX DENSE (0/1) for job $task, got '$row'" >&2
    exit 2
fi

export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 COTENGRA_NUM_WORKERS=1
dense_option=()
if [[ "$dense" == 1 ]]; then
    dense_option+=(--dense)
fi
exec "${PY:-python}" "$root/scripts/run_magnetization_entanglement.py" "$@" \
    --L "$length" --bell "$bell" --eta "$eta" --r "$realization" \
    --tmax "$tmax" --out "$out" "${dense_option[@]}"
