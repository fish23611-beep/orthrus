# Table 2. Main node-level detection comparison for Plan A (Protocol 1, α = 1.00).

## THEIA_E3

| Method | Group / statistic | TP | FP | TN | FN | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THREATRACE† | A / Literature, best of 5 | 118 | 701k | — | — | 0.00 | 1.00 | 0.0003* | 0.00 | — | — | 0.10 |
| NODLINK† | A / Literature, best of 5 | 94 | 445k | — | — | 0.00 | 0.80 | 0.0004* | -0.00 | — | — | 0.50 |
| MAGIC† | A / Literature, best of 5 | 74 | 196k | — | — | 0.00 | 0.63 | 0.0008* | -0.00 | — | — | 0.00 |
| FLASH† | A / Literature, best of 5 | 3 | 8k | — | — | 0.00 | 0.03 | 0.0007* | 0.00 | — | — | 0.05 |
| KAIROS† | A / Literature, best of 5 | 2 | 337 | — | — | 0.01 | 0.02 | 0.0088* | 0.00 | — | — | 0.50 |
| ORTHRUS-ano‡ | B / Literature, single result | 8 | 0 | — | — | 1.00 | — | — | 0.26 | — | — | — |
| ORTHRUS | A / Local, mean ± SD | 10.33 ± 0.58 | 44.67 ± 1.15 | 699132.33 ± 1.15 | 107.67 ± 0.58 | 0.1878 ± 0.0045 | 0.0876 ± 0.0049 | 0.1194 ± 0.0054 | 0.1281 ± 0.0051 | 0.7702 ± 0.0090 | 0.0459 ± 0.0191 | 0.5637 ± 0.2551 |
| VELOX | A / Local, mean ± SD | 5.33 ± 9.24 | 152.67 ± 257.51 | 699024.33 ± 257.51 | 112.67 ± 9.24 | 0.0114 ± 0.0198 | 0.0452 ± 0.0783 | 0.0183 ± 0.0316 | 0.0226 ± 0.0392 | 0.8566 ± 0.0187 | 0.0203 ± 0.0320 | 0.1210 ± 0.1976 |
| ProvFusion (Group B FP32) | B / Local, mean ± SD | 83.00 ± 5.29 | 35.67 ± 22.30 | 699141.33 ± 22.30 | 35.00 ± 5.29 | 0.7163 ± 0.1133 | 0.7034 ± 0.0448 | 0.7043 ± 0.0445 | 0.7070 ± 0.0430 | 0.9874 ± 0.0016 | 0.6444 ± 0.0663 | 0.9945 ± 0.0093 |
| MSTC-PIDS (Ours) | A / Local, mean ± SD | 11.67 ± 10.12 | 3.00 ± 3.61 | 699174.00 ± 3.61 | 106.33 ± 10.12 | 0.5382 ± 0.4743 | 0.0989 ± 0.0857 | 0.1666 ± 0.1443 | 0.2301 ± 0.1998 | 0.8535 ± 0.0094 | 0.1804 ± 0.0139 | 0.9532 ± 0.0406 |

## THEIA_E5

| Method | Group / statistic | TP | FP | TN | FN | Precision | Recall | F1 | MCC | AUROC | AUPRC | ADP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THREATRACE† | A / Literature, best of 5 | 64 | 722k | — | — | 0.00 | 0.93 | 0.0002* | -0.01 | — | — | 0.05 |
| NODLINK† | A / Literature, best of 5 | 57 | 273k | — | — | 0.00 | 0.83 | 0.0004* | 0.01 | — | — | 0.00 |
| MAGIC† | A / Literature, best of 5 | 68 | 445k | — | — | 0.00 | 0.99 | 0.0003* | 0.00 | — | — | 1.00 |
| FLASH† | A / Literature, best of 5 | 31 | 311k | — | — | 0.00 | 0.45 | 0.0002* | -0.00 | — | — | 0.02 |
| KAIROS† | A / Literature, best of 5 | 2 | 15 | — | — | 0.12 | 0.03 | 0.0465* | 0.05 | — | — | 0.50 |
| ORTHRUS-ano‡ | B / Literature, single result | 2 | 0 | — | — | 1.00 | — | — | 0.17 | — | — | — |
| ORTHRUS | A / Local, mean ± SD | 0.67 ± 1.15 | 4.33 ± 2.52 | 747378.67 ± 2.52 | 68.33 ± 1.15 | 0.0741 ± 0.1283 | 0.0097 ± 0.0167 | 0.0171 ± 0.0296 | 0.0267 ± 0.0463 | 0.8111 ± 0.0060 | 0.0057 ± 0.0022 | 0.1798 ± 0.0733 |
| VELOX | A / Local, mean ± SD | 2.00 ± 0.00 | 3.33 ± 3.06 | 747379.67 ± 3.06 | 67.00 ± 0.00 | 0.5278 ± 0.4111 | 0.0290 ± 0.0000 | 0.0539 ± 0.0022 | 0.1179 ± 0.0458 | 0.8544 ± 0.0058 | 0.0300 ± 0.0004 | 1.0000 ± 0.0000 |
| ProvFusion (Group B FP32) | B / Local, mean ± SD | 3.67 ± 6.35 | 14.33 ± 20.65 | 747368.67 ± 20.65 | 65.33 ± 6.35 | 0.2292 ± 0.3969 | 0.0531 ± 0.0920 | 0.0863 ± 0.1494 | 0.1103 ± 0.1911 | 0.8324 ± 0.0206 | 0.0503 ± 0.0771 | 0.3577 ± 0.5568 |
| MSTC-PIDS (Ours) | A / Local, mean ± SD | 1.33 ± 2.31 | 8.67 ± 15.01 | 747374.33 ± 15.01 | 67.67 ± 2.31 | 0.3333 ± 0.5774 | 0.0193 ± 0.0335 | 0.0365 ± 0.0633 | 0.0802 ± 0.1390 | 0.8307 ± 0.0106 | 0.0093 ± 0.0109 | 0.3630 ± 0.5526 |

- The shared local TEST UUID universe contains 699,295 nodes and 118 ground-truth positives for THEIA_E3, and 747,452 nodes and 69 ground-truth positives for THEIA_E5.
- Local rows show the arithmetic mean ± sample SD over seeds 0, 1, and 2 (ddof = 1). All seeds enter the aggregate. Undefined seed-level Precision, F1, and MCC follow the frozen zero-substitution convention for aggregation. Table S1 shows the archived undefined entries.
- Group A contains the local training-only comparisons. ProvFusion is the native FP32, training-only cross-paradigm comparison in Group B. MSTC-PIDS recorded zero held-out VAL 50/50 false positives for each of its six runs.
- † Bilot et al. (KDD 2026), PIDSMaker Table 1, reports best-of-five runs on its published benchmark. FP values marked k retain the published precision. * denotes F1 derived in the frozen comparison from the published counts. — denotes an unavailable literature entry.
- ‡ Jiang et al. (USENIX Security 2025), ORTHRUS Table 1, reports a single ORTHRUS-ano result per dataset using full-corpus Word2Vec and test-time K-means.
