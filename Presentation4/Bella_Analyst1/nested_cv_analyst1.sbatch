#!/bin/bash
# Analysts, choice 1: one array task per outer test group (A-E). Each task tunes
# at the 512-length embedding, refits (baseline), rebuilds the selected trial's
# four inner models (ensemble), and saves every probability for the held-out group.
#
# Nested CV: one array task per outer test group (A-E). Each task tunes on the
# other four groups, refits, and evaluates the held-out group once.
#
# Before submitting:
#   mkdir -p /home/pnx4472/Presentation4_base_code_edit/logs   (Slurm opens the log files
#   before this script runs, so the folder must already exist)
#   sbatch nested_cv.sbatch
#
# Rerunning after a time-limit kill: submit the same file again (same --output_dir).
# Finished trials are kept; an interrupted trial is rerun with the same settings.
# To rerun only some folds, e.g. A and C:  sbatch --array=0,2 nested_cv.sbatch
#SBATCH --account=e32998
#SBATCH --partition=long
#SBATCH --time=120:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-4
#SBATCH --job-name=ANALYST1_ENSEMBLE
#SBATCH --output=/home/pnx4472/Presentation4_base_code_edit/logs/%x_%A_%a.out
#SBATCH --error=/home/pnx4472/Presentation4_base_code_edit/logs/%x_%A_%a.err
#SBATCH --mail-type=ALL
#SBATCH --mail-user=izabellakulczycka2027@u.northwestern.edu

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
echo "Start time: $(date)"
echo "Host: $(hostname)"

cd /home/pnx4472/Presentation4_base_code_edit || exit 1

FOLDS=(A B C D E)
OUTER=${FOLDS[$SLURM_ARRAY_TASK_ID]}

# embed_dim stays 512 (config.py MODEL_CONFIG); only test-fold model changes
python3 -u nested_cv.py \
    --outer_fold "$OUTER" \
    --groups_npz nested_splits/nested_groups.npz \
    --embeddings_dir /projects/e32998/patch_embeddings \
    --labels_csv /projects/e32998/STAT390_Fall2026/Team6_InstructionalTeam/Code/Presentation4_base_code/extra_benign_case_grade_match.csv \
    --patches_dir /projects/e32998/patch_images \
    --output_dir nested_cv_runs_analyst1 \
    --n_trials 40 \
    --sobol_startup_trials 16 \
    --epochs 30 \
    --batch_size 1 \
    --num_workers 2 \
    --per_slice_cap 500 \
    --max_slices_per_stain 5 \
    --seed 42

echo "End time: $(date)"
