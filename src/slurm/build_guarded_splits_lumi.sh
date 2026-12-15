#!/bin/bash
#SBATCH --job-name=guarded_splits
#SBATCH --output=outfiles/guarded_splits_%j.out
#SBATCH --partition=small          # LUMI-C partial node; one process with a worker pool
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G                  # 2G/core, the ratio above which billing jumps
#SBATCH --time=02:00:00
#SBATCH --account=project_462001448 # CPU project; the GPU project is 462001155
#
# Write <dataset>/split_random_guarded.tsv for one spectral dataset: split_random.tsv
# minus every train/val row whose molecule is also an atmomaccs or atmomaccs_tms
# molecule.  The dataset configs point `split_file` at the guarded copy, so training
# cannot start until it exists.  Login nodes have no python, hence this job.
#
#   mkdir -p outfiles
#   sbatch src/slurm/build_guarded_splits_lumi.sh
#   sbatch src/slurm/build_guarded_splits_lumi.sh gecko_new_mixed_augment_random_atmomaccs_test
#
# The dataset defaults to mixed_augment_full_sample_tms_atmomaccs_tms_test (the TMS
# counterpart of mixed_augment_full_sample_atmomaccs_test).  It must be listed in
# build_fp2mol_datasets.py's SPECTRAL_LAYOUT; -d rejects a name that is not.
#
# Overridable (defaults in brackets):
#   REPO      checkout to run from        [/scratch/project_462001155/$USER/DiffEIMS]
#   DATA_DIR  data root holding neims/    [$REPO/data]
#   VENV      python env                  [/scratch/project_462001155/$USER/pyg_venv]
#   SIF       container image             [LUMI AI Factory multitorch]
#
# Only train/val rows are ever removed; test rows are left alone, because for the
# *_atmomaccs_test datasets the test split IS the atmomaccs pool.  The script
# verifies its own output and exits non-zero if any guarded molecule survived in
# train/val, so a non-zero exit here means: do not train on that dataset.
#
# Re-running is safe: the guarded file is rewritten from split_random.tsv each time.

module load Local-LAIF lumi-aif-singularity-bindings

set -uo pipefail

DATASET="${1:-${DATASET:-mixed_augment_full_sample_tms_atmomaccs_tms_test}}"

SIF="${SIF:-/appl/local/laifs/containers/lumi-multitorch-u24r70f21m50t210-20260513_121430/lumi-multitorch-full-u24r70f21m50t210-20260513_121430.sif}"
REAL="$(realpath "${PROJECT_ROOT:-/scratch/project_462001155/$USER}")"
REPO="${REPO:-$REAL/DiffEIMS}"
VENV="${VENV:-$REAL/pyg_venv}"
DATA_DIR="${DATA_DIR:-$REPO/data}"

die() {
    echo "ERROR: $*" >&2
    exit 1
}

for p in "$SIF" "$VENV" "$REPO" "$DATA_DIR"; do
    [[ -e "$p" ]] || die "not found: $p (override via the env vars above)"
done

cd "$REPO"

# ── Pre-checks ───────────────────────────────────────────────────────────────
# Fail now rather than inside the container, with the fix in the message.
grep -q "\"$DATASET\"" data_processing/build_fp2mol_datasets.py \
    || die "'$DATASET' is not in SPECTRAL_LAYOUT in data_processing/build_fp2mol_datasets.py; update this checkout."

# neims-pipeline writes its datasets under its own data/neims, which is not this
# repo's.  Whatever links the two (a symlink, a copy) has to be in place already:
# the guard is computed from labels.tsv next to the split file it rewrites.
SPLIT="$DATA_DIR/neims/$DATASET/mist_inputs/split_random.tsv"
if [[ ! -s "$SPLIT" ]]; then
    echo "ERROR: $SPLIT not found." >&2
    echo "       The dataset must be visible under this repo's data root. If the" >&2
    echo "       pipeline built it elsewhere, link it in, e.g.:" >&2
    echo "         ln -s $REAL/neims-pipeline/data/neims/$DATASET \\" >&2
    echo "               $DATA_DIR/neims/$DATASET" >&2
    exit 1
fi
for guard in atmomaccs_new/mist_inputs atmomaccs_new/mist_inputs_tms; do
    [[ -s "$DATA_DIR/neims/$guard/labels.tsv" ]] \
        || die "$DATA_DIR/neims/$guard/labels.tsv is missing; both guard datasets are needed."
done

export SINGULARITY_BIND="${SINGULARITY_BIND:+$SINGULARITY_BIND,}$REAL:$REAL:rw"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

WORKERS="${WORKERS:-$SLURM_CPUS_PER_TASK}"
OUT="$DATA_DIR/neims/$DATASET/mist_inputs/split_random_guarded.tsv"

echo "guarded splits | node $(hostname) | dataset $DATASET | workers $WORKERS"
start_time=$(date +%s)

srun singularity exec "$SIF" bash -c "
    source $VENV/bin/activate
    set -euo pipefail
    cd $REPO/data_processing
    python build_guarded_splits.py \
        --data-dir '$(realpath "$DATA_DIR")' \
        -d '$DATASET' \
        --workers $WORKERS
"
status=$?

# build_guarded_splits.py verifies its own output and exits non-zero on failure, so
# only confirm that this job is what produced the file sitting there now.
if (( status == 0 )); then
    [[ -s "$OUT" && $(stat -c %Y "$OUT") -ge $start_time ]] \
        || die "$OUT was not written by this job; check the log above."
    echo "Wrote $OUT"
    echo "Rows: $(( $(wc -l < "$OUT") - 1 )) (split_random.tsv has $(( $(wc -l < "$SPLIT") - 1 )))"
fi

echo "Total runtime: $(( $(date +%s) - start_time )) seconds (exit $status)"
exit $status
