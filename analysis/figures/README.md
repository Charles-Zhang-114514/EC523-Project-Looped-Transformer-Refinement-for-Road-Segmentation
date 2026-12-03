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

Each plot invocation renders one PNG300dpi and SVG with editable text. Add --slides for a dark #2B2B2B, white-text 16:9 copy under runs/figures/slides, with axis titles20pt; report originals are preserved. It enforces a60-second wall-time budget after rendering.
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

For the shared-time revision only, run `python analysis/figures/collect.py --quality-time-only`, then redraw quality_time.
All three curves use E0 synchronized model milliseconds/image from results/wave3/s5; no submission I/O timing is plotted.
Generate the five presentation copies separately:

```bash
python analysis/figures/plot.py --figure k_curves --slides
python analysis/figures/plot.py --figure holdout --slides
python analysis/figures/plot.py --figure interventions --slides
python analysis/figures/plot.py --figure leaderboard --slides
python analysis/figures/plot.py --figure quality_time --slides
```

The mask GPU job now tests filtering/ranking in SMOKE=1 before inference. Random/audit21 sampling is unchanged.
Only selected cases need GT road/valid >=1%. Pick two smallest/two largest delta_err=(FP+FN)8-(FP+FN)0 per domain,
plus strict A1<A2<A4<A8 with maximum A8-A1. No qualifying rising case means no rising example; ties break by ID.
index.csv records the rule, valid/road pixel counts, GT road fraction, delta_err and FP/FN at K0/1/2/4/8.
The same predictions also produce row5 (RGB/y0/K1/K4/K8-vs-GT) and grid2x3 (RGB/GT/y0 then K1/K4/K8-vs-GT)
copies under runs/figures/slides/masks/JOB_FOLDER. Model inference, report-panel colors and the qsub are unchanged.

## Durable scores and recovery

The GPU scorer writes every completed image to `scores.csv`, then closes/fsyncs the file before any sample selection.
The complete `scores.manifest.json` records CSV, checkpoint, draft and split hashes plus smoke mode and scoring core checks.
A fresh full pass retains about0.92GiB of packed prediction masks in host memory so selection starts only after durable scores exist.
No encoder features or extra model weights are written. Partial CSVs are not accepted as complete split evaluations.

CPU-only selection and summary regression tests:

```bash
source env.sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest tests.test_figures_masks
```

To rerun selection/rendering, keep `scores.csv` beside `scores.manifest.json` and use a fresh output directory:

```bash
python analysis/figures/make_masks.py --from-scores runs/figures/masks/full_SOURCE_JOB/scores.csv --out runs/figures/masks/full_NEW_JOB
```

Real-image rendering still requires a GPU: the CSV contains scores, not mask pixels. Recovery infers only the unique selected images,
reuses all saved scores, and does not start the official-metric process pool or rescore835 images. All model/scoring provenance and expected IDs
must match. A recovery of a two-image bundle also needs `--smoke`; the recovery qsub supports the same setting through `SMOKE=1`.

The existing scoring qsub is unchanged. The new recovery-only qsub takes FROM_SCORES:

```bash
qsub -l gpu_type=L40S -v SMOKE=0,FROM_SCORES=runs/figures/masks/full_SOURCE_JOB/scores.csv jobs/figures_masks_resume.qsub
```

`run.json` distinguishes `score_images`, `inferred_images`, `scores_reused`, current core checks and original scoring core checks.
`selection_summary.json` is written before drawing. The source bundle and all nonempty prior output directories remain intact.
