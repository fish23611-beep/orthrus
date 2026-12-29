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
|Queue|causalite_p1_final/code/p1_common.py merges the frozen Base-C and recalibrated alerts with confirmed subjects. First emission wins. Score ties in Q0 use UUID order. The Parquet view uses entity type and UUID. See publication_r5/code/audit_r5_micro.json.|
|Ranking|thesis_trans_22/ch3_union_adp_v22.py retains the exact ADP functions and fixed Base-C non-alert background. It promotes emitted nodes above the background using their queue scores.|
|Ablation|The original A1–A6 controls and backend variants are recorded under experiments/p1/phase2b_tc6_p1/20261223_p1_round3_C. ch3_ablation.csv retains the later factorial contrasts. The width-16 combination has 634 TP and 741 FP. Width eight retains 634 TP with 693 FP.|
|Review|The review evaluator counts checked nodes up to the available alerts per cell. Expected, guaranteed and stored tie handling are separate. Same-coverage comparisons use all 60 opportunities. Paired comparisons use only scenarios detected by both systems.|
