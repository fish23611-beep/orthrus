# Table S2. Best seed by node-level MCC for each local method and dataset.

## THEIA_E3

| Method | Seed | Top-MCC Tie Seeds | TP | FP | TN | FN | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ORTHRUS | 2 | — | 11 | 46 | 699131 | 107 | 0.1930 | 0.0932 | 0.1257 | 0.1340 | 0.7717 | 0.0626 | 0.7761 |
| VELOX | 2 | — | 16 | 450 | 698727 | 102 | 0.0343 | 0.1356 | 0.0548 | 0.0679 | 0.8782 | 0.0572 | 0.3492 |
| ProvFusion (Group B FP32) | 2 | — | 85 | 27 | 699150 | 33 | 0.7589 | 0.7203 | 0.7391 | 0.7393 | 0.9862 | 0.6471 | 0.9999 |
| MSTC-PIDS (Ours) | 2 | — | 17 | 2 | 699175 | 101 | 0.8947 | 0.1441 | 0.2482 | 0.3590 | 0.8582 | 0.1644 | 0.9261 |

## THEIA_E5

| Method | Seed | Top-MCC Tie Seeds | TP | FP | TN | FN | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ORTHRUS | 0 | — | 2 | 7 | 747376 | 67 | 0.2222 | 0.0290 | 0.0513 | 0.0802 | 0.8080 | 0.0069 | 0.2222 |
| VELOX | 1 | — | 2 | 0 | 747383 | 67 | 1.0000 | 0.0290 | 0.0563 | 0.1702 | 0.8480 | 0.0297 | 1.0000 |
| ProvFusion (Group B FP32) | 0 | — | 11 | 5 | 747378 | 58 | 0.6875 | 0.1594 | 0.2588 | 0.3310 | 0.8180 | 0.1393 | 1.0000 |
| MSTC-PIDS (Ours) | 0 | — | 4 | 0 | 747383 | 65 | 1.0000 | 0.0580 | 0.1096 | 0.2408 | 0.8417 | 0.0217 | 1.0000 |

- Highest unrounded MCC wins among defined values. Exact ties for the highest MCC go to the lowest numeric seed ID. Table S1 gives the full set of runs.
