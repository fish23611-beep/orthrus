# Stage 9G 复现记录

从仓库根目录执行。保留阶段目录及日期，以便脚本定位同级产物。原始报告及四表按原字节保存在 results，文中的历史路径只用于溯源。final 保存封版表。上游运行记录 REPRO_COMMANDS.sh 指向 1e02958，配置中的谱系依次为 97fe309 → ccfed86 → 0bdb6ca → 1e02958。按文件提取该链自 e219678 起的 src、scripts、config、tests 增量。Endpoint-LN、Cosine 和 no-Static-KL 旁支未用于该运行。

## 冻结回放

在相应日期目录恢复 P3 的 cache（含 nodes_meta.tsv.gz、node_types.npy、compact_test.npz、gt_neutral.json）、Stage 7 的 benchmark_manifest.json、9A 的 stream30.csv、9F 的 cache/preds 与 cache/eval、9G v1 的 cache/preds。只在独立副本运行。replay.py 先用 freeze_9g.phase1_merge_and_persist_preds 合并首次报警，再运行原 evaluate_cell 和 build_core_tables，在 freeze/cache 与 freeze 目录写入结果并逐字节比较。

```bash
E=experiments/stage9g
G=$E/phase2b_tc6_stage9g
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$G"/20261221_stage9g_v1/mstc_9g.py
python "$E/replay.py"
```

本次发布对 30 格回放，cells、dataset、macro、overlap 四表完全一致。31 项前端 CPU 测试通过。扩大到 MSTC 测试共 154 项通过，test_branch_and_immutable_baseline 依赖历史分支引用，在该发布仓库失败。未重新训练、运行 125 折或重测 S0 耗时。

## 从 TC6 输入生成分数

自行取得 DARPA TC 授权数据，按 phase2b_tc6_v1 下 resolved_splits.json 的 parquet_dir 准备各集事件日分区和 subject、file、netflow 节点表。采用项目自定义严格前向划分，不能替换为默认 PM6 划分。GT 来自仓库子模块。需要旧 THEIA 特征对照时，按 build_tc6_p3_caches.py 的路径提供 artifacts/mstc_phase2_1_v1/features_cache。先完成根 README 安装。在新 shell 中运行以下训练步骤，按需设置 PY_PARQUET 指向带 pyarrow 的 Python。仅生成协议和矩阵，跳过与训练无关的旧 B3 勘误审计。

```bash
E=experiments/stage9g
P=$E/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1
mkdir -p "$P"/{configs,audit,logs,runs,reports}
PYTHONPATH="$P/scripts" python -c 'import step03_freeze_protocol_and_errata as s; s.write_frozen_protocol_and_matrix()'
bash "$P/scripts/run_p3_cache_build.sh"
python "$P/scripts/run_stage45_orchestrator.py"
python "$P/scripts/step07_aggregate_and_audit.py"
```

调度器调用 scripts/run_phase2b_tc6_p3_g11.py，动态加载 run_phase2b_dira.py 和 run_mstc_phase2_semantic.py。使用 config/experiments/mstc_phase2b_tc6_p3_g11_v1.yml，保留每格 runs 下的训练清单、验证校准、冻结子图和 eval/test_scores。不要只拷贝汇总 CSV。

## 从冻结前端重新检测

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$E"/phase2b_tc6_6a_fast/*/scripts/step03_weak_temporal_probe_and_shift.py
python "$E"/phase2b_tc6_6b/*/scripts/run_stage6b_all30.py
python "$E"/phase2b_tc6_6c/*/scripts/run_stage6c_all30.py
S7=$E/phase2b_tc6_stage7/20261220_stage7_v1
S8=$E/phase2b_tc6_stage8/20261220_stage8_v1
python "$S7/scripts/stage7_baselines_and_manifest.py"
python "$S7/scripts/run_stage7_probe.py" --mode full
python "$S8/scripts/mstc_stage8_replay.py" "$S7/probe_30.csv" --out "$S8/check30.csv"
python "$S8/scripts/run_stage8a.py"
python "$E"/phase2b_tc6_stage9/*/scripts/run_stage9a.py
for stage in d e f g; do
  python "$E"/phase2b_tc6_stage9"$stage"/*v*/run_9"$stage".py
  python "$E"/phase2b_tc6_stage9"$stage"/*v*/report_9"$stage".py
done
python "$E/replay.py"
```

6B/6C 生成 cache_egap、cache_g2，7 使用 mstc_stage7_probe.py，8A 与 9A 生成流式参照。9D 生成 preds_p1、ADP 和折内结果，9E 生成 cells，9F 生成底座和评估缓存。9G 使用这些缓存与 P3 分数。完整输入就绪后可用下列命令复核单规则部署路径。

```bash
python experiments/stage9g/phase2b_tc6_stage9g/20261221_stage9g_freeze/bench_single_rule_s0.py
```

以上从原始输入开始的命令未在空环境端到端运行。历史比较报告还使用外部 ORTHRUS、PIDSMaker、8B/9B 导出及资源日志。完整 freeze_9g.py 的基线审计需要 unified_8methods_s0.csv、three_strong_5seed.csv、adp.csv、各基线格及原日志。它们不随源码分发，replay.py 仅重算本方法四表。原始 SHA256SUMS.txt 只覆盖 v1 报告和四表，根目录 SHA256SUMS.stage9g 覆盖仓库普通文件，子模块由 Git 固定版本。
