# Implementation map

Paths are relative to repository root. Use the individual scripts from [the run guide](../REPRODUCIBILITY.md).

|Stage|Source and outputs|
|---|---|
|Time split and identity|src/create_database, src/mstc/tc6_protocol.py and scripts/build_tc6_p3_caches.py establish temporal splits, UUIDs and evaluation membership. src/recon/data_loader.py reads native event times.|
|Relation stream|experiments/p1/phase2b_tc6_p1/20261222_p1_vs_9g/scripts/build_tc6_p1_cache.py builds node, template and split arrays. train_f2_cell.py uses src/paper2/streaming_model.py with the window-pair C kernel. R10-M maps FORK to CLONE. Validation and test export debiased relation scores.|
|Context|experiments/paper2_recon/thesis_clear_trans_run/build_struct_history.py and struct_hist_kernel.cpp provide the history used by causalite_trans_model.py. thesis_trans_21/recover_frozen_scores.py reconstructs valid context aggregates. The similarly named v23 wrapper is a separate historical path.|
|Attribution|src/paper2/backend.py and backend_v2.py support ch3_trans_backend.py. VAL estimates the empirical body and tail, weak, strong and pair thresholds, and node thresholds. The node rule combines direct and propagated evidence, cross-stage corroboration, orthogonal co-source damping and cold-start evidence.|
|Residual|thesis_trans_23/v23_ch3_modules.py builds five temporal held-out VAL blocks, uses hierarchical reference groups, masks invalid observations and shrinks residuals. The final branch recalibrates POT and the node decision. The frozen-threshold variant is an ablation.|
|Confirmation|thesis_trans_23/v23_stage1_audit.py calls the native window and subject feature routines in thesis_inv_v2. Closed-window nomination and active confirmation use a width of eight. The detection-only extracts omit downstream reconstruction work.|
|Queue|V2 uses first emission and complete score tie blocks for FP budgets. The queue export contains only emitted alerts.|
|Ranking|Fixed-background ADP promotes emitted nodes above Base-C background scores. Q0 measures the emitted queue separately.|
|Ablation|The V2 ch3 table contains 16 variants across 30 cells. FP per seed for Base-C, 00, 01, 10_sh, 11_sh and 11_k8 is 132.4, 213.0, 172.4, 208.0, 167.4 and 157.2. The reduction from 00 to 11_k8 is 26.20%.|

[Detection code and evidence](../../../experiments/v2_netflow_ab/) use the corrected CLEARSCOPE network endpoints. The context residual branch shrinks toward the reference estimate and recalibrates with VAL. A second qualifying closed window must contain new native activity. The final queue unions the residual and base detections with confirmed Top-8 candidates.

For each dataset and seed, the observed CausaLite FP count sets the cap. Select the maximum TP across the seven external operating points within that cap. This retrospective comparison uses TEST truth. Streaming throughput divides total raw TEST events by summed Deploy stream times. Total time includes training, validation, preparation and inference. Per-dataset rounding explains the 0.001 s difference between the summed rows and stored total.

## CLEARSCOPE E3 case

The five-run mean FP falls from 73.2 for U2 (00) to 41.2 for 11_k8. In a separate backend ablation, disabling propagated co-source damping raises Base-C FP from 35.0 to 261.8 per seed. The [Figure 8b histograms](../../../experiments/v2_netflow_ab/v18_posthoc/fig8b_score_histograms.csv) cover only THEIA E3, CADETS E3 and THEIA E5, whose inputs are unchanged.
