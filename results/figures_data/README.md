# Figure data and provenance

Run from the repository root after sourcing env.sh, with OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1.
Run `python analysis/figures/collect.py`, then `python analysis/figures/plot.py --figure NAME` separately for each figure.
Every CSV row contains source_file and source_field. Scalars are copied or explicitly computed arithmetic; no official metric is reimplemented.

| Artifact (PNG300dpi + SVG in runs/figures/) | CSV | Source files and fields |
| --- | --- | --- |
| k_curves | k_curves.csv | results/wave3/s5/metrics.json:modes/E0/evaluation_groups; results/wave5/cd_bs/metrics.json:runs/CD_s0/evaluation_groups; results/wave6/metrics.json:runs/TVS_s1/evaluation_groups; results/draft_head_v3/metrics.json:tta_comparisons[A1-i,s0,Val-rep].d4 supplies K0 |
| k_components | k_curves.csv | Same sources as k_curves; road_iou, cldice, boundary_iou, each domain |
| quality_time | quality_time.csv | All three curves share results/wave3/s5/metrics.json:resource_statistics/E0/Val-rep/*/mean_seconds multiplied by1000 (ms/image), using identical refiner architecture/per-step cost on L40S; A from the K-curve sources |
| holdout | holdout.csv | results/wave5/holdout/metrics.json:run/holdout_curve and run/selection_curve, epoch and L_by_domain; stars mark per-domain maxima |
| interventions | interventions.csv | results/exp_infer/e0_v2_s*/metrics.json:evaluation/ablations/*/groups/*/*/scores/quality; results/infer_probe/metrics.json:intervention_comparison/rows, y0_answer_keep_residual; results/exp/e1_reset_s* and e3_single_s*/metrics.json:evaluation/groups; three seeds, sample SD |
| leaderboard | leaderboard.csv | User-provided public leaderboard components in the 2026-12-02 task; A=0.5 IoU+0.3 clDice+0.2 BIoU, all in percentage points |
| refiner_summary.md/csv | refiner_seeds.csv | results/exp/*/metrics.json:evaluation/groups; results/exp_infer/e0_v2_s*/metrics.json:evaluation/ablations and results/infer_probe/metrics.json:intervention_comparison/rows; results/wave1/ensemble_bias/metrics.json:splits/Val-rep/groups and biased_val_rep; results/wave2/refiner, wave3/s5 and refiner_d4, wave4/detail_head, wave5/cd_bs and holdout, wave6/metrics.json:runs/*/evaluation_groups (or run/evaluation_groups for HO); L=0.2 A1+0.2 A2+0.6 A4 |
| resources.md/csv | resources.csv | results/resources/metrics.json:parameters, frozen_parameters, training, inference; results/draft_head/A1-i/metrics.json:trainable_parameters; wave2-6 job records; both submission acceptance metrics.json:runs/*/run/phases |
| manual_audit.md/csv | manual_audit.csv | results/manual_audit/summary.md:red_main category table, already aggregated judgments |
| leaderboard_check.md/csv | leaderboard_check.csv | leaderboard.csv; total=0.2 Clean A1+0.2 Clean A2+0.4 Clean A4+0.2 Stress A4; compare with supplied totals to tolerance0.01 |

Only these new figure CSVs/Markdown and analysis scripts are tracked. Rendered images remain under runs/.

Observed limitations:
- TVS is trained on Train+Val-sel and its seed was selected on Val-rep; the selected TVS score is optimistic. Plot annotations retain this distinction.
- Original e0/e6 draft setups differ; intervention plots use the linear draft without TTA, while final-pipeline K curves use the common D4 TTA conv_up draft.
- Refiner summary uses a common descriptive L even when original selection used0.25/0.25/0.5. It does not reselect any checkpoint. Its observation column preserves archived outcomes.
- E0 is one fixed reference: RS/RW and inference-only comparisons against it are not seed-paired estimates. N=1 rows have no seed SD. Other pairs use the same seed. No statistical significance is claimed.
- Quality/time uses a shared E0 synchronized model-time axis on L40S for E0/CD/TVS (same architecture/per-step cost); CD/TVS do not have independent latency measurements in that figure. Encoder and I/O are excluded. Historical resource-table measurements retain their separate scope and GPU type.
- Missing resource fields are NA. The resource table does not infer missing GPU hours or extrapolate K values.
- The manual audit is one reviewer on30 selected Urban degradation cases from linear-draft e0, not a prevalence estimate or an audit of the current TVS model.
- Leaderboard components are rounded inputs; recomputed totals need only agree within0.01, not match every printed decimal.

GPU mask workflow uses analysis/figures/make_masks.py and jobs/figures_masks.qsub.
Run SMOKE=1 first (two images, one per domain), inspect output, then SMOKE=0 (full835-image ranking).
Outputs: runs/figures/masks/smoke_JOB_ID or full_JOB_ID, with index.csv/run.json/README.md; mask slides also go to runs/figures/slides/masks/JOB_FOLDER. Numeric slide variants use plot.py --slides and preserve report originals.
Only one process initializes CUDA. Spawned workers call the official image_counts/summarize on CPU.
Full random examples use default_rng(0), Urban then Rural, sorted split filenames, four per domain.
Selected cases require GT road pixels / valid pixels >=1%; per domain, select two smallest/two largest delta_err=(FP+FN)8-(FP+FN)0, plus the strict A1<A2<A4<A8 case with maximum A8-A1. Ties break by ID; missing qualifying cases are reported, never replaced by relaxed rules.
Audit21 ID is read from runs/manual_audit/key.csv at runtime. Dataset-derived images and indexes are never tracked.
Changes in a K panel compare K to K-1, including the undisplayed K3 and K7; colors are not correctness labels.
