# Waggle experiment log

## 2026-11-30 — automation handoff

Repo instructions read: `README.md`, `slurm_train.sbatch`, `slurm_predict.sbatch`.

Current pipeline:
- Train a binary waggle detector on annotated windows.
- Predict waggle segments + duration via thresholding/hysteresis.
- Optional direction estimate via optical flow.
- RC path in sbatch files: `/nobackup/archive/usr/adameuba/waggle_chat`.
- Train outputs: `runs/train/<jobid>/best.pt`, `last.pt`, train/val manifests.
- Predict requires `VIDEO` and `CKPT` environment variables.

Paper decision rule:
1. Use video-level splits, not random window splits.
2. Report segment precision/recall/F1, duration error, and circular angle error where direction is evaluated.
3. Compare against simple baselines/ablations: threshold variants, no-hysteresis, motion-only baseline if available, and prior waggle-decoding systems.
4. The contribution must be clear against Wario et al. 2017 and Grison et al.: dataset/benchmark, generalization, simpler low-resource pipeline, or biological measurement.

Watcher queue guidance:
- Keep training disabled until data paths and annotation counts are verified on RC.
- First enabled job should be one training run; prediction jobs depend on the resulting `best.pt`.
- Sync only small summaries: manifests counts, training logs, prediction CSVs, metrics JSON/CSV/MD.
