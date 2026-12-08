#!/bin/bash
# Analysts, choice 1: compare refit vs ensemble after all five folds of
# nested_cv_analyst1.sbatch have finished. Takes a minute; no GPU needed.
#   sbatch analyze_ensemble.sbatch
# or chain it:  sbatch --dependency=afterok:<ARRAY_JOB_ID> analyze_ensemble.sbatch
#SBATCH --account=e32998
#SBATCH --partition=short
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --job-name=ANALYST1_ANALYSIS
#SBATCH --output=/home/pnx4472/Presentation4_base_code_edit/logs/%x_%j.out
#SBATCH --error=/home/pnx4472/Presentation4_base_code_edit/logs/%x_%j.err

module purge
module load python-anaconda3/2019.10
eval "$(conda shell.bash hook)"
conda activate /projects/e32998/env

cd /home/pnx4472/Presentation4_base_code_edit || exit 1
python3 -u analyze_ensemble.py --runs_dir nested_cv_runs_analyst1
