# Report and slide figures

Source-labelled numeric exports: `results/figures_data/README.md`.
All image outputs, including numeric plots, stay in `runs/figures/`.

From the repository root:

```bash
source env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python analysis/figures/collect.py
python analysis/figures/plot.py --figure k_curves
python analysis/figures/plot.py --figure k_components
python analysis/figures/plot.py --figure quality_time
python analysis/figures/plot.py --figure holdout
python analysis/figures/plot.py --figure interventions
python analysis/figures/plot.py --figure leaderboard
python analysis/figures/check.py
```

Each plot invocation renders one PNG300dpi and SVG with editable text. It enforces a60-second wall-time budget after rendering.
The collector only reads existing numeric results; it never loads models or dataset images.
The checker validates source-labelled CSVs and numeric figure artifacts without inference.

GPU qualitative figures require operator submission. Inspect the two smoke panels and their color legend before running the full job.

```bash
qsub -l gpu_type=L40S -v SMOKE=1 jobs/figures_masks.qsub
# Only after smoke inspection:
qsub -l gpu_type=L40S -v SMOKE=0 jobs/figures_masks.qsub
```

The GPU script uses live research D4 TTA, the frozen A1-i head and TVS fixed epoch2.
Official per-image A is used for explicitly labelled qualitative selection, never model selection.
The reviewer missing-GT statement for audit21 is recorded as a human judgment, not a new inferred annotation.
