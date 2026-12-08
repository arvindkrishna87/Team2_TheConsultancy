#!/bin/bash
# Presentation 4, Team 2 Coders: nested CV, one array task per outer test group (A-E).
# Each task tunes on the other four groups, then predicts the held-out group with
#   - the ensemble of the selected trial's 4 inner models (no refit), and
#   - a single refit model (for comparison),
# both from the same search (--mode both).
#
# Embedding length is set by EMBED_DIM (default 128). For the 512 baseline:
#   sbatch --export=ALL,EMBED_DIM=512 nested_cv.sbatch
#
# Before submitting:  mkdir -p /home/npg2887/Alyssa_Presentation4_base_code/logs
# Rerunning after a time-limit kill: submit the same command again (same EMBED_DIM).
# Finished trials are kept; an interrupted trial is rerun with the same settings.
# To rerun only some folds, e.g. A and C:  sbatch --array=0,2 nested_cv.sbatch
#SBATCH --account=e32998
#SBATCH --partition=normal
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-4
#SBATCH --job-name=NESTED_CV
#SBATCH --output=/home/npg2887/Alyssa_Presentation4_base_code/logs/%x_%A_%a.out
#SBATCH --error=/home/npg2887/Alyssa_Presentation4_base_code/logs/%x_%A_%a.err

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}

EMBED_DIM=${EMBED_DIM:-128}
FOLDS=(A B C D E)
OUTER=${FOLDS[$SLURM_ARRAY_TASK_ID]}

echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  outer=${OUTER}  embed_dim=${EMBED_DIM}"
echo "Start time: $(date)"
echo "Host: $(hostname)"

cd /home/npg2887/Alyssa_Presentation4_base_code || exit 1

# The splits file sits either in nested_splits/ or next to this script.
GROUPS_NPZ=nested_splits/nested_groups.npz
[ -f "$GROUPS_NPZ" ] || GROUPS_NPZ=nested_groups.npz
[ -f "$GROUPS_NPZ" ] || { echo "nested_groups.npz not found"; exit 1; }

python3 -u nested_cv.py \
    --outer_fold "$OUTER" \
    --groups_npz "$GROUPS_NPZ" \
    --embeddings_dir /projects/e32998/patch_embeddings \
    --labels_csv /projects/e32998/STAT390_Fall2026/Team6_InstructionalTeam/Code/Presentation4_base_code/extra_benign_case_grade_match.csv \
    --patches_dir /projects/e32998/patch_images \
    --output_dir "nested_cv_runs_embed${EMBED_DIM}" \
    --embed_dim "$EMBED_DIM" \
    --mode both \
    --n_trials 40 \
    --sobol_startup_trials 16 \
    --epochs 30 \
    --batch_size 1 \
    --num_workers 2 \
    --per_slice_cap 500 \
    --max_slices_per_stain 5 \
    --seed 42

STATUS=$?
echo "End time: $(date)  exit status: $STATUS"
exit $STATUS
