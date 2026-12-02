# Observed resources

Observed measurements retain GPU type and timing scope. Do not average across GPUs or interpret job wall time as GPU utilization. NA means not recorded.

| kind | run | gpu | parameters | source_file | source_field | train_seconds | job_seconds | train_GiB | allocated_GPU_hours | K | scope | phase | seconds_per_image | phase_GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parameters | e0_v2 | NA | 1193025 | results/resources/metrics.json | parameters/0/values; runs/logs/ec523-e0-s0.o8339750:4 | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| parameters | e1_reset | NA | 1193025 | results/resources/metrics.json | parameters/1/values; runs/logs/ec523-e1-s0.o8339753:4 | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| parameters | e2_nofb | NA | 1193025 | results/resources/metrics.json | parameters/2/values; runs/logs/ec523-e2-s0.o8339754:4 | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| parameters | e3_single | NA | 1193025 | results/resources/metrics.json | parameters/3/values; runs/logs/ec523-e3-s0.o8339755:4 | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| parameters | e4_untied | NA | 3562305 | results/resources/metrics.json | parameters/4/values; runs/logs/ec523-e4-s0.o8432874:4 | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| parameters | e5_noadd | NA | 1193025 | results/resources/metrics.json | parameters/5/values; runs/logs/ec523-e5-s0.o8451634:4 | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| frozen parameters (linear-draft setup) | encoder | NA | 303129600 | results/resources/metrics.json | frozen_parameters/values/encoder | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| frozen parameters (linear-draft setup) | probe | NA | 3073 | results/resources/metrics.json | frozen_parameters/values/probe | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| conv_up draft head parameters | A1-i s0 | NA | 656865 | results/draft_head/A1-i/metrics.json | trainable_parameters | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| training | e0_v2_s0 | NVIDIA L40S | NA | results/resources/metrics.json | training/0 | 2152.121489 | 2616.000000 | 6.170773 | 0.726667 | NA | NA | NA | NA | NA |
| training | e0_v2_s1 | NVIDIA L40S | NA | results/resources/metrics.json | training/1 | 2109.297857 | 2602.000000 | 6.170773 | 0.722778 | NA | NA | NA | NA | NA |
| training | e0_v2_s2 | NVIDIA A40 | NA | results/resources/metrics.json | training/2 | 3754.615985 | 4401.000000 | 6.390328 | 1.222500 | NA | NA | NA | NA | NA |
| training | e0_v2_s0_rerun | NVIDIA L40S | NA | results/resources/metrics.json | training/3 | 2081.722896 | 2487.000000 | 6.170773 | 0.690833 | NA | NA | NA | NA | NA |
| training | e1_reset_s0 | NVIDIA L40S | NA | results/resources/metrics.json | training/4 | 2139.979898 | 2629.000000 | 6.170773 | 0.730278 | NA | NA | NA | NA | NA |
| training | e1_reset_s1 | NVIDIA A40 | NA | results/resources/metrics.json | training/5 | 3717.744783 | 4383.000000 | 6.390328 | 1.217500 | NA | NA | NA | NA | NA |
| training | e1_reset_s2 | NVIDIA L40S | NA | results/resources/metrics.json | training/6 | 2111.863410 | 2644.000000 | 6.170773 | 0.734444 | NA | NA | NA | NA | NA |
| training | e2_nofb_s0 | NVIDIA L40S | NA | results/resources/metrics.json | training/7 | 2070.233427 | 2544.000000 | 6.061398 | 0.706667 | NA | NA | NA | NA | NA |
| training | e2_nofb_s1 | NVIDIA A40 | NA | results/resources/metrics.json | training/8 | 3702.883633 | 4373.000000 | 6.280953 | 1.214722 | NA | NA | NA | NA | NA |
| training | e2_nofb_s2 | NVIDIA A100 80GB PCIe | NA | results/resources/metrics.json | training/9 | 2030.892744 | 2605.000000 | 6.282603 | 0.723611 | NA | NA | NA | NA | NA |
| training | e3_single_s0 | NVIDIA A100 80GB PCIe | NA | results/resources/metrics.json | training/10 | 1341.027258 | 1863.000000 | 3.014413 | 0.517500 | NA | NA | NA | NA | NA |
| training | e3_single_s1 | NVIDIA A40 | NA | results/resources/metrics.json | training/11 | 2404.579315 | 2951.000000 | 3.012764 | 0.819722 | NA | NA | NA | NA | NA |
| training | e3_single_s2 | NVIDIA L40S | NA | results/resources/metrics.json | training/12 | 1408.068239 | 1787.000000 | 2.793208 | 0.496389 | NA | NA | NA | NA | NA |
| training | e4_untied_s0 | NVIDIA A100 80GB PCIe | NA | results/resources/metrics.json | training/13 | 2104.946127 | 2899.000000 | 6.418457 | 0.805278 | NA | NA | NA | NA | NA |
| training | e4_untied_s1 | NVIDIA L40S | NA | results/resources/metrics.json | training/14 | 2106.142730 | 2560.000000 | 6.197252 | 0.711111 | NA | NA | NA | NA | NA |
| training | e4_untied_s2 | NVIDIA A40 | NA | results/resources/metrics.json | training/15 | 3755.752133 | 4264.000000 | 6.416807 | 1.184444 | NA | NA | NA | NA | NA |
| training | e5_noadd_s0 | NVIDIA A40 | NA | results/resources/metrics.json | training/16 | 3745.613812 | 4379.000000 | 6.390331 | 1.216389 | NA | NA | NA | NA | NA |
| training | e5_noadd_s1 | NVIDIA L40S | NA | results/resources/metrics.json | training/17 | 2090.541564 | 2553.000000 | 6.170776 | 0.709167 | NA | NA | NA | NA | NA |
| training | e5_noadd_s2 | NVIDIA A100 80GB PCIe | NA | results/resources/metrics.json | training/18 | 2243.002754 | 2832.000000 | 6.391981 | 0.786667 | NA | NA | NA | NA | NA |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/0 | NA | NA | NA | NA | 1 | two-phase CLI phase wall time including I/O, not pure model latency | encoding | 0.148730 | 1.304207 |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/1 | NA | NA | NA | NA | 1 | two-phase CLI phase wall time including I/O, not pure model latency | refinement | 0.044710 | 0.539695 |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/2 | NA | NA | NA | NA | 2 | two-phase CLI phase wall time including I/O, not pure model latency | encoding | 0.143566 | 1.304207 |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/3 | NA | NA | NA | NA | 2 | two-phase CLI phase wall time including I/O, not pure model latency | refinement | 0.054117 | 0.543602 |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/4 | NA | NA | NA | NA | 4 | two-phase CLI phase wall time including I/O, not pure model latency | encoding | 0.147885 | 1.304207 |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/5 | NA | NA | NA | NA | 4 | two-phase CLI phase wall time including I/O, not pure model latency | refinement | 0.079126 | 0.543602 |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/6 | NA | NA | NA | NA | 8 | two-phase CLI phase wall time including I/O, not pure model latency | encoding | 0.144541 | 1.304207 |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/7 | NA | NA | NA | NA | 8 | two-phase CLI phase wall time including I/O, not pure model latency | refinement | 0.127345 | 0.543602 |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/8 | NA | NA | NA | NA | NA | encoding wall time includes loading and float32 cache I/O | encoding | 0.126227 | 1.304207 |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/9 | NA | NA | NA | NA | 1 | cumulative synchronized init+steps, excludes encoder/metrics/output writing | refiner | 0.012156 | 0.524070 |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/10 | NA | NA | NA | NA | 2 | cumulative synchronized init+steps, excludes encoder/metrics/output writing | refiner | 0.023510 | 0.527977 |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/11 | NA | NA | NA | NA | 4 | cumulative synchronized init+steps, excludes encoder/metrics/output writing | refiner | 0.046089 | 0.531883 |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/12 | NA | NA | NA | NA | 6 | cumulative synchronized init+steps, excludes encoder/metrics/output writing | refiner | NA | NA |
| historical inference | e0 v2 | NVIDIA A40 | NA | results/resources/metrics.json | inference/13 | NA | NA | NA | NA | 8 | cumulative synchronized init+steps, excludes encoder/metrics/output writing | refiner | 0.091086 | 0.531883 |
| wave job | cache | NVIDIA L40S | NA | results/wave2/refiner/metrics.json | jobs/0 | NA | 1486 | NA | 0.412778 | NA | NA | NA | NA | NA |
| wave job | RW_s0 | NVIDIA L40S | NA | results/wave2/refiner/metrics.json | jobs/1 | NA | 1240 | 6.173218 | 0.344444 | NA | NA | NA | NA | NA |
| wave job | RW_s1 | NVIDIA L40S | NA | results/wave2/refiner/metrics.json | jobs/2 | NA | 1103 | 6.173218 | 0.306389 | NA | NA | NA | NA | NA |
| wave job | RS_s0 | NVIDIA L40S | NA | results/wave2/refiner/metrics.json | jobs/3 | NA | 3057 | 6.173218 | 0.849167 | NA | NA | NA | NA | NA |
| wave job | RS_s1 | NVIDIA L40S | NA | results/wave2/refiner/metrics.json | jobs/4 | NA | 3173 | 6.173218 | 0.881389 | NA | NA | NA | NA | NA |
| wave job | RS_s2 | NVIDIA L40S | NA | results/wave2/refiner/metrics.json | jobs/5 | NA | 3011 | 6.173218 | 0.836389 | NA | NA | NA | NA | NA |
| wave job | RW_s2 | NVIDIA L40S | NA | results/wave2/refiner/metrics.json | jobs/6 | NA | 1149 | 6.173218 | 0.319167 | NA | NA | NA | NA | NA |
| wave job | RS_D4_s0 | NVIDIA L40S | NA | results/wave3/refiner_d4/metrics.json | jobs/0 | NA | 3587 | 6.219810 | 0.996389 | NA | NA | NA | NA | NA |
| wave job | RS_D4_s1 | NVIDIA L40S | NA | results/wave3/refiner_d4/metrics.json | jobs/1 | NA | 3572 | 6.219810 | 0.992222 | NA | NA | NA | NA | NA |
| wave job | RS_D4_s2 | NVIDIA L40S | NA | results/wave3/refiner_d4/metrics.json | jobs/2 | NA | 3422 | 6.219810 | 0.950556 | NA | NA | NA | NA | NA |
| wave job | RW_D4_s0 | NVIDIA L40S | NA | results/wave3/refiner_d4/metrics.json | jobs/3 | NA | 1503 | 6.219810 | 0.417500 | NA | NA | NA | NA | NA |
| wave job | RW_D4_s1 | NVIDIA L40S | NA | results/wave3/refiner_d4/metrics.json | jobs/4 | NA | 1498 | 6.219810 | 0.416111 | NA | NA | NA | NA | NA |
| wave job | RW_D4_s2 | NVIDIA L40S | NA | results/wave3/refiner_d4/metrics.json | jobs/5 | NA | 1507 | 6.219810 | 0.418611 | NA | NA | NA | NA | NA |
| wave job | DR_S_s0 | NVIDIA L40S | NA | results/wave4/detail_head/metrics.json | jobs/0 | NA | 3568 | 7.462248 | 0.991111 | NA | NA | NA | NA | NA |
| wave job | DR_S_s1 | NVIDIA L40S | NA | results/wave4/detail_head/metrics.json | jobs/1 | NA | 4574 | 7.462248 | 1.270556 | NA | NA | NA | NA | NA |
| wave job | DR_S_s2 | NVIDIA L40S | NA | results/wave4/detail_head/metrics.json | jobs/2 | NA | 3639 | 7.462248 | 1.010833 | NA | NA | NA | NA | NA |
| wave job | DR_W_s0 | NVIDIA L40S | NA | results/wave4/detail_head/metrics.json | jobs/3 | NA | 1578 | 7.462126 | 0.438333 | NA | NA | NA | NA | NA |
| wave job | DR_W_s1 | NVIDIA L40S | NA | results/wave4/detail_head/metrics.json | jobs/4 | NA | 1473 | 7.462248 | 0.409167 | NA | NA | NA | NA | NA |
| wave job | DR_W_s2 | NVIDIA L40S | NA | results/wave4/detail_head/metrics.json | jobs/5 | NA | 1505 | 7.462248 | 0.418056 | NA | NA | NA | NA | NA |
| wave job | CD_s0 | NVIDIA L40S | NA | results/wave5/cd_bs/metrics.json | jobs/0 | NA | 3653.000000 | 6.219810 | 1.014722 | NA | NA | NA | NA | NA |
| wave job | CD_s1 | NVIDIA L40S | NA | results/wave5/cd_bs/metrics.json | jobs/1 | NA | 3544.000000 | 6.219810 | 0.984444 | NA | NA | NA | NA | NA |
| wave job | CD_s2 | NVIDIA L40S | NA | results/wave5/cd_bs/metrics.json | jobs/2 | NA | 3653.000000 | 6.219810 | 1.014722 | NA | NA | NA | NA | NA |
| wave job | BS_s0 | NVIDIA L40S | NA | results/wave5/cd_bs/metrics.json | jobs/3 | NA | 3652.000000 | 6.266687 | 1.014444 | NA | NA | NA | NA | NA |
| wave job | BS_s1 | NVIDIA L40S | NA | results/wave5/cd_bs/metrics.json | jobs/4 | NA | 3411.000000 | 6.266687 | 0.947500 | NA | NA | NA | NA | NA |
| wave job | BS_s2 | NVIDIA L40S | NA | results/wave5/cd_bs/metrics.json | jobs/5 | NA | 3540.000000 | 6.266687 | 0.983333 | NA | NA | NA | NA | NA |
| wave job | HO_s0 | NVIDIA L40S | NA | results/wave5/holdout/metrics.json | jobs/0 | NA | 3509.000000 | 6.219810 | 0.974722 | NA | NA | NA | NA | NA |
| wave job | P8_s0 | NVIDIA L40S | NA | results/wave6/metrics.json | jobs/0 | NA | 3575.000000 | 6.219810 | 0.993056 | NA | NA | NA | NA | NA |
| wave job | P8_s1 | NVIDIA L40S | NA | results/wave6/metrics.json | jobs/1 | NA | 3574.000000 | 6.219810 | 0.992778 | NA | NA | NA | NA | NA |
| wave job | P8_s2 | NVIDIA L40S | NA | results/wave6/metrics.json | jobs/2 | NA | 3546.000000 | 6.219810 | 0.985000 | NA | NA | NA | NA | NA |
| wave job | W_s0 | NVIDIA L40S | NA | results/wave6/metrics.json | jobs/3 | NA | 1553.000000 | 6.219810 | 0.431389 | NA | NA | NA | NA | NA |
| wave job | W_s1 | NVIDIA L40S | NA | results/wave6/metrics.json | jobs/4 | NA | 1572.000000 | 6.219810 | 0.436667 | NA | NA | NA | NA | NA |
| wave job | W_s2 | NVIDIA L40S | NA | results/wave6/metrics.json | jobs/5 | NA | 1504.000000 | 6.219810 | 0.417778 | NA | NA | NA | NA | NA |
| wave job | TVS_s0 | NVIDIA L40S | NA | results/wave6/metrics.json | jobs/6 | NA | 4276.000000 | 6.219810 | 1.187778 | NA | NA | NA | NA | NA |
| wave job | TVS_s1 | NVIDIA L40S | NA | results/wave6/metrics.json | jobs/7 | NA | 4278.000000 | 6.219810 | 1.188333 | NA | NA | NA | NA | NA |
| wave job | TVS_s2 | NVIDIA L40S | NA | results/wave6/metrics.json | jobs/8 | NA | 4541.000000 | 6.219810 | 1.261389 | NA | NA | NA | NA | NA |
| submission acceptance | tvs clean_k1 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/tvs/8894869/metrics.json | runs/clean_k1/run/phases/encoding | NA | NA | NA | NA | 1 | phase wall time incl. model loading and I/O; clean K4 has traces | encoding | 0.451132 | 2.152292 |
| submission acceptance | tvs clean_k1 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/tvs/8894869/metrics.json | runs/clean_k1/run/phases/refinement | NA | NA | NA | NA | 1 | phase wall time incl. model loading and I/O; clean K4 has traces | refinement | 0.028417 | 0.542140 |
| submission acceptance | tvs clean_k2 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/tvs/8894869/metrics.json | runs/clean_k2/run/phases/encoding | NA | NA | NA | NA | 2 | phase wall time incl. model loading and I/O; clean K4 has traces | encoding | 0.451768 | 2.152292 |
| submission acceptance | tvs clean_k2 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/tvs/8894869/metrics.json | runs/clean_k2/run/phases/refinement | NA | NA | NA | NA | 2 | phase wall time incl. model loading and I/O; clean K4 has traces | refinement | 0.035378 | 0.546046 |
| submission acceptance | tvs clean_k4 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/tvs/8894869/metrics.json | runs/clean_k4/run/phases/encoding | NA | NA | NA | NA | 4 | phase wall time incl. model loading and I/O; clean K4 has traces | encoding | 0.451832 | 2.152292 |
| submission acceptance | tvs clean_k4 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/tvs/8894869/metrics.json | runs/clean_k4/run/phases/refinement | NA | NA | NA | NA | 4 | phase wall time incl. model loading and I/O; clean K4 has traces | refinement | 0.061529 | 0.546046 |
| submission acceptance | tvs clean_k8 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/tvs/8894869/metrics.json | runs/clean_k8/run/phases/encoding | NA | NA | NA | NA | 8 | phase wall time incl. model loading and I/O; clean K4 has traces | encoding | 0.450058 | 2.152292 |
| submission acceptance | tvs clean_k8 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/tvs/8894869/metrics.json | runs/clean_k8/run/phases/refinement | NA | NA | NA | NA | 8 | phase wall time incl. model loading and I/O; clean K4 has traces | refinement | 0.069891 | 0.546046 |
| submission acceptance | tvs stress_k4 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/tvs/8894869/metrics.json | runs/stress_k4/run/phases/encoding | NA | NA | NA | NA | 4 | phase wall time incl. model loading and I/O; clean K4 has traces | encoding | 0.449511 | 2.152292 |
| submission acceptance | tvs stress_k4 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/tvs/8894869/metrics.json | runs/stress_k4/run/phases/refinement | NA | NA | NA | NA | 4 | phase wall time incl. model loading and I/O; clean K4 has traces | refinement | 0.045907 | 0.546046 |
| submission acceptance | cd clean_k1 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/cd/8894870/metrics.json | runs/clean_k1/run/phases/encoding | NA | NA | NA | NA | 1 | phase wall time incl. model loading and I/O; clean K4 has traces | encoding | 0.449674 | 2.152292 |
| submission acceptance | cd clean_k1 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/cd/8894870/metrics.json | runs/clean_k1/run/phases/refinement | NA | NA | NA | NA | 1 | phase wall time incl. model loading and I/O; clean K4 has traces | refinement | 0.027913 | 0.542140 |
| submission acceptance | cd clean_k2 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/cd/8894870/metrics.json | runs/clean_k2/run/phases/encoding | NA | NA | NA | NA | 2 | phase wall time incl. model loading and I/O; clean K4 has traces | encoding | 0.449791 | 2.152292 |
| submission acceptance | cd clean_k2 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/cd/8894870/metrics.json | runs/clean_k2/run/phases/refinement | NA | NA | NA | NA | 2 | phase wall time incl. model loading and I/O; clean K4 has traces | refinement | 0.033947 | 0.546046 |
| submission acceptance | cd clean_k4 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/cd/8894870/metrics.json | runs/clean_k4/run/phases/encoding | NA | NA | NA | NA | 4 | phase wall time incl. model loading and I/O; clean K4 has traces | encoding | 0.450355 | 2.152292 |
| submission acceptance | cd clean_k4 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/cd/8894870/metrics.json | runs/clean_k4/run/phases/refinement | NA | NA | NA | NA | 4 | phase wall time incl. model loading and I/O; clean K4 has traces | refinement | 0.095213 | 0.546046 |
| submission acceptance | cd clean_k8 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/cd/8894870/metrics.json | runs/clean_k8/run/phases/encoding | NA | NA | NA | NA | 8 | phase wall time incl. model loading and I/O; clean K4 has traces | encoding | 0.448488 | 2.152292 |
| submission acceptance | cd clean_k8 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/cd/8894870/metrics.json | runs/clean_k8/run/phases/refinement | NA | NA | NA | NA | 8 | phase wall time incl. model loading and I/O; clean K4 has traces | refinement | 0.069848 | 0.546046 |
| submission acceptance | cd stress_k4 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/cd/8894870/metrics.json | runs/stress_k4/run/phases/encoding | NA | NA | NA | NA | 4 | phase wall time incl. model loading and I/O; clean K4 has traces | encoding | 0.449207 | 2.152292 |
| submission acceptance | cd stress_k4 | NVIDIA L40S | 1193025 | runs/submission_tta_acceptance/cd/8894870/metrics.json | runs/stress_k4/run/phases/refinement | NA | NA | NA | NA | 4 | phase wall time incl. model loading and I/O; clean K4 has traces | refinement | 0.046407 | 0.546046 |
