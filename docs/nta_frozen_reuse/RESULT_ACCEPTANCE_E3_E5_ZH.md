# E3/E5 单 Epoch 结果验收

验收基准为 u4090 上的 `fix/nta-runtime-v3.2-no-auto-gates`，HEAD 为 `221c913b8399416a432ed8af21114d35833ab6ec`。基准 worktree 在启动时干净。下列路径以 `/mnt/datadisk/yby/mstc/artifacts` 为根。

| 数据集 | 冻结目录 | 生成版本 | 状态 |
| --- | --- | --- | --- |
| E3 | `nta_runtime_v3_2_epoch/THEIA_E3/run-20261119-qpSAYJ/model` | `fd3e1fb4a41a6db1e9b532a1c5b19614bb448ce3`，历史监督版本，原生采样 2 线程 | COMPLETE，M0/M1 完成，exit 0，acceptance.complete=true |
| E5 | `nta_runtime_v3_2_no_auto_gates_epoch/THEIA_E5/run-20261119-143822-e5-epoch1-resume/model` | `221c913b8399416a432ed8af21114d35833ab6ec`，no-auto-gates，原生采样 8 线程 | COMPLETE，M0/M1 完成，exit 0，acceptance.complete=true |

两份冻结凭据和状态均记录 `test_read=false`。只读检查验证了原始分数、校准器、阈值、checkpoint 及历史 B/S0 节点文件的 SHA-256。实验合同中的正常源身份与当前源一致，逐窗口核对了 VAL 事件 ID。完整路径、各模式哈希、归档节点指标和实测字段对比见 [E3 验收凭据](evidence/THEIA_E3_acceptance.json)、[E5 验收凭据](evidence/THEIA_E5_acceptance.json)。

| 数据集 | 合同 SHA-256 | 冻结凭据 SHA-256 |
| --- | --- | --- |
| E3 | `3cf5371d3344588bc4f2dabe04e8f99685b1ed063152d235d85a5fdc2f39b03e` | `055c79e26bdec266cf1929acda18b776edf55e54a97ff59341fd82e40b3b0a7f` |
| E5 | `2a2fee5da2e77632a4e70496d73adc61b1c1349ea315e492f46619f2d041d25e` | `bbd65d4c44ca97f3a0e87ff0306634b22c7cb7b73b31b1a6029be2fb332eceb5` |

| 数据集与模型 | Epoch | checkpoint SHA-256 | `frozen/<模型>/normal_val_raw.npy` SHA-256 |
| --- | ---: | --- | --- |
| E3 M0 | 6 | `3577fefcf78fd03ac4e4bd82df3b531f6553e33b4bfe9392b55cea8a507bb92e` | `8a0eb1809ed59c883871ec1e2974f264823583edf22754364d5b95e3865fa25b` |
| E3 M1 | 1 | `6eed906409b12919a0772c4035f10f4010071dc3dab4abc1868033e5ed8014d4` | `2916f031e3ddccd1c01ec4e642eb807a67b9fe8bf3b29f705b7a2c0f6c0e2072` |
| E5 M0 | 6 | `c437040560345f54bfb7c40004a230a7f565a559117159636d9f98a9b7aadda8` | `74e8597d7df56b2b1aec19c3ce9105db9d8bb3fd5b60ecbf231296f83a1a18a4` |
| E5 M1 | 1 | `6062dfe8e7089d011609265a160a18b616f5b3e2f7c9f2ecf8c432eb8263cdbc` | `26ecccf28aa21dd5608c21c8e90c695931509dc4897dbca1636f5864b2bcc4ad` |

M0 checkpoint 位于 `stage3_20261116/{E3_formal_v2,E5_formal_seed0_v1}/THEIA_E{3,5}/seed_0/B/epoch_006/checkpoint.pt`。M1 checkpoint 位于各冻结目录的 `M1/epoch_001/checkpoint.pt`，两份 `M1/best_val.npy` 分别与自己的冻结 M1 原始分数字节相同。配置为 seed 0、float32、`rcd_nta_v1`、microbatch 512、候选预算 4。M0 使用正式 B 的 6 Epoch 配置，M1 使用 NTA 1 Epoch。均按正常 VAL 经验分布、事件留一校准、双端点节点 Top-5 均值和 0.999 分位阈值冻结。

| 数据集 | TRAIN 事件 | VAL 事件 / 窗口 | VAL ID（含端点） | 每模型原始字节 | 候选均值 | 冷启动比例 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| E3 | 4,063,357 | 257,199 / 33 | 4,063,357–4,320,555 | 11,317,140 | 1.204328 | 69.8817% |
| E5 | 12,385,364 | 3,965,758 / 91 | 12,385,364–16,351,121 | 174,493,736 | 2.545654 | 36.3527% |

原始分数为每行 44 字节的结构化数组。事件及端点为 little-endian i64，三类类型索引为 i16，`loss_type`、`score_nta` 和 `nta_relation_evidence` 为 f32，候选数为 i8，冷启动为 bool。两个数据集的 M0/M1 各自逐行对齐，端点、类型、候选数和冷启动完全相同。两个模型各事件的 `loss_type` 和 `score_nta` 均有差异，原始冻结文件只记录候选数。

| 数据集 | M0 B/S1 阈值 | M1 NTA/S0 阈值 | M1 NTA/S1 阈值 |
| --- | ---: | ---: | ---: |
| E3 | 5.4116236386909335 | 5.929210725558374 | 5.967583641741738 |
| E5 | 7.541214520543217 | 7.76792401670782 | 7.76792401670782 |

## 已可读取的 TEST 结果

独立历史 B/S0 归档位于 `stage3_20261116/E3_TEST_B_seed0_v1` 和 `stage3_20261116/E5_TEST_B_seed0_optimized_v1`，使用同一正式 B checkpoint，可直接读取为历史参照。指标单位为 TEST 中出现的节点。档案中另有端点代理事件指标，代理标签标记带有攻击节点端点的事件，和真实事件级攻击标签的定义不同。

| 历史 B/S0 | 节点 / 阳性 | 阳性比例 | AP / AUPRC | AUROC | Precision | Recall | MCC | FPR | TP / FP / TN / FN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E3 | 699,295 / 118 | 0.016874% | 0.00417024 | 0.771583 | 0.0030722 | 0.0508475 | 0.0118296 | 0.0027847 | 6 / 1,947 / 697,230 / 112 |
| E5 | 747,452 / 69 | 0.009231% | 0.00111065 | 0.937341 | 0 | 0 | −0.0005006 | 0.0027068 | 0 / 2,023 / 745,360 / 69 |

| 历史 B/S0 | Recall@100 / 500 / 1000 / 5000 | Precision@100 / 500 / 1000 / 5000 |
| --- | --- | --- |
| E3 | 0.025424 / 0.042373 / 0.050847 / 0.076271 | 0.03 / 0.01 / 0.006 / 0.0018 |
| E5 | 0 / 0 / 0 / 0.159420 | 0 / 0 / 0 / 0.0022 |

M0 B/S1 和 M1 NTA/S0、NTA/S1 的原始 VAL 和校准工件可用于正式评估。三项配置的攻击检测指标仍需固定 TEST 事件流的模型输出。M1 两个模式共享一次前向，历史 B/S0 直接复用。B Epoch 6 与 NTA Epoch 1 的效果比较属于训练预算不匹配的先导实验。
