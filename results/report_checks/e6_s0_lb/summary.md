# Matched e6 s0 leaderboard-proxy check

## Gate

G: PASS; Clean Val-rep Overall A versus the archived original e6 submission.
Maximum absolute difference: 0.0; tolerance: 1e-05.

## Measurement

| Pipeline | Clean K1 A | Clean K2 A | Clean K4 A | Stress K4 A | LB x100 |
|---|---:|---:|---:|---:|---:|
| A1-i s0 (no TTA) + e6 s0 | 0.540162009156 | 0.541691146643 | 0.543100152192 | 0.540608362434 | 54.173236452319 |
| A1-i s0 + D4 TTA + TVS s1 | 0.553529980104 | 0.555921407167 | 0.560020532107 | 0.557698504844 | 55.743819126604 |

Observed (b) minus (a): 1.570582674284 points on Val-rep.
Observed public leaderboard difference: 42.42 - 42.21 = 0.21 points.
This is a measurement; no adoption decision rule or new selection is applied.

## Sources and protocol

- Clean gate: results/exp/e6_convdraft_s0/metrics.json -> evaluation.groups.Overall.
- TVS values are copied unchanged from results/wave6/metrics.json -> runs.TVS_s1.
- Stress: runs/stress/seed523/{manifest.json,generation.json}; single seed 523, 835 images.
- Inference: evaluate_draft_tta.evaluate(tta="none"); original-view encoder + frozen draft + inference_steps.
- Official image_counts are accumulated as Counts, then summarized; no per-image score averaging.
- The reused evaluator also scores y0 in memory; the report retains only K1/K2/K4. No image, mask, probability or feature is saved.
- Machine-readable groups, counts, hashes and smoke evidence are in metrics.json.
