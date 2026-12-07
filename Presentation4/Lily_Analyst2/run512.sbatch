#!/bin/bash
#SBATCH --account=e32998
#SBATCH --partition=long
#SBATCH --time=120:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-4
#SBATCH --job-name=P4_EMB512
#SBATCH --output=/home/oky0687/stat390/p4_choice2/runs/run512/logs/%x_%A_%a.out
#SBATCH --error=/home/oky0687/stat390/p4_choice2/runs/run512/logs/%x_%A_%a.err

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

export EMBED_DIM=512
echo "Job ID: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}  EMBED_DIM=${EMBED_DIM}"
echo "Start time: $(date)"

cd /home/oky0687/stat390/p4_choice2/code || exit 1
FOLDS=(A B C D E)
OUTER=${FOLDS[$SLURM_ARRAY_TASK_ID]}

python3 -u nested_cv.py \
    --outer_fold "$OUTER" \
    --groups_npz nested_groups.npz \
    --embeddings_dir /projects/e32998/patch_embeddings \
    --labels_csv /projects/e32998/STAT390_Fall2026/Team6_InstructionalTeam/Code/Presentation4_base_code/extra_benign_case_grade_match.csv \
    --patches_dir /projects/e32998/patch_images \
    --output_dir /home/oky0687/stat390/p4_choice2/runs/run512/nested_cv_runs \
    --n_trials 40 --sobol_startup_trials 16 --epochs 30 \
    --batch_size 1 --num_workers 2 --per_slice_cap 500 \
    --max_slices_per_stain 5 --seed 42

echo "End time: $(date)"
