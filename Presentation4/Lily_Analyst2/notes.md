# Presentation 4 – Analyst choice 2 – Lily Wu (Team 2)
128-length vs 512-length patch embedding, nested CV, all 99 cases

## What changed from the P4 base code
- config.py: 'embed_dim' now reads EMBED_DIM from the job script (default 512):
    'embed_dim': int(os.environ.get('EMBED_DIM', 512))
  Original kept as code/config_original.py
- Nothing else in the code changed. Both runs use the same code, splits
  (nested_groups.npz), search space (40 Optuna trials, 16 Sobol) and seed 42.

## Job scripts (run from this folder)
- run512.sbatch: EMBED_DIM=512 (baseline), job 4510017, 5 array tasks (folds A–E)
- run128.sbatch: EMBED_DIM=128 (choice 2), job 4510037, 5 array tasks (folds A–E)
- Fixed from the base nested_cv.sbatch: /home/netid paths, and the splits path
  (nested_groups.npz is in code/, not code/nested_splits/)
- Submitted Dec 2; all 10 tasks finished the same day

## Folder layout
- code/                         P4 base code files used by the runs
- runs/run512, runs/run128/     logs/ and nested_cv_runs/
    nested_results.csv          per-fold and pooled accuracy, recalls, selected settings
    outer_X/best_params.json    selected hyperparameters and epoch for fold X
    outer_X/predictions.csv     test probabilities for fold X
    outer_X/plots/              per-run loss plots
  (refit.pth checkpoints and Optuna study folders are only in Lily's home copy)
- analysis/                     comparison scripts and their outputs

## Analysis scripts (run in this order, from analysis/)
1. compare_predictions.py  -> case_comparison.csv (512 vs 128, case by case)
2. loss_curves.py          -> loss_curves_foldA–E.png, loss_summary.csv
3. probability_compare.py  -> prob_512_vs_128.png; prints test balanced CE,
                              Brier score and the McNemar test
4. check_embed_dim.py      (run from runs/) checks patch_projector weight shape:
                              512 x 1536 vs 128 x 1536

## Main results (99 cases)
- Accuracy 94/99 (512) vs 93/99 (128); benign recall 32/35 both;
  high-grade recall 62/64 vs 61/64
- Only change of class: case 50 (fold C). Wrong in both: 33, 44, 56, 46, 86
- McNemar exact: 1 vs 0 discordant cases, p = 1.0
- Mean validation loss at the selected epoch: 0.138 (512) vs 0.158 (128);
  higher at 128 in 4 of 5 folds (all but D)

## Caveats
- Each run retuned its own hyperparameters, so differences = embedding length
  + the settings selected for it
- One seed per run
- Training loss includes the entropy term; validation loss doesn't
