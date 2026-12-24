# 复现 P1

以下命令使用 Bash，从仓库根目录运行。实验脚本会在所在轮次写入结果，请把训练与评估放在独立的可写副本中。保留 Linux 符号链接。

## 从逐格证据复算终表

验证时使用 Python 3.10.19、pandas 2.2.2 和 NumPy。推荐新环境使用 Python 3.11 或 3.12。历史 scripts/report.py 使用 Python 3.11 起支持的索引语法。

~~~bash
sha256sum -c --quiet paper/P1/manifests/SHA256SUMS
work=$(mktemp -d)
mkdir -p "$work/experiments/stage9g"
cp -a experiments/p1 "$work/experiments/"
cp -a experiments/stage9g/final "$work/experiments/stage9g/"
F=experiments/p1/phase2b_tc6_p1/20261223_p1_round3_C/final_paper_tables
python "$work/$F/paper.py"
for f in "$F"/*.csv "$F/PAPER_ALL_DATA_ZH.md"; do
    cmp "$f" "$work/$f" || exit 1
done
~~~

预期 12 份 CSV 和中文汇总一致。openpyxl 或 xlsxwriter 可用时脚本在副本额外生成工作簿。不同 pandas 版本可能改变浮点文本格式。每套基线全表 300 行，其中七种外部方法各 30 行。untuned 将 VELOX_UNIFIED 统一为 VELOX。tuned 对照 dispatch、状态和评测，按方法、数据集与种子核对指标，绝对容差 1e-6。表 6 文件名中的 210 指基线来源格，文件实际包含 37 行分组汇总。原始 Round 3 报告只记录当时完成的 161 个 tuned 格。

## 从事件输入运行

1. 自行取得 DARPA Transparent Computing E3/E5 对应六集授权数据，按[基座说明](../../experiments/stage9g/README.md)准备事件分区、subject、file、netflow 和 manifest.json。路径按 resolved_splits.json 中的 parquet_dir 从仓库根解析。保留 TC6 的 TRAIN、VAL、TEST 时间边界。
2. 用 git submodule update --init Ground_Truth/darpa 取得对应版本的 GT，或提供同版本授权副本。按基座流程生成或恢复 experiments/stage9g/phase2b_tc6_p3_g11/20261219_tc6_p3_g11_v1/cache 下每集的四项输入，见[依赖图](P1_DEPENDENCY_MAP.md)。历史 ADP 需在 experiments/stage9g/pidsmaker_5baselines_repro/src/PIDSMaker-6.0.0 提供对应源码。
3. 按根目录环境说明安装依赖。验证环境使用 PyTorch 2.4.1，历史 GPU 路径需匹配的 CUDA。缓存子进程默认用当前解释器，也可以通过 P1_DUCKDB_PYTHON 指向带 DuckDB、NumPy 的解释器。bench.py 在主环境直接导入 DuckDB。提供 GCC、libgomp、G++ 及足够的缓存、模型和临时空间。保留原脚本已有的磁盘检查，数据目录检查基于当前工作目录。
4. 如已有同版本的 P1 缓存和模型，可直接恢复到 20261222_p1_vs_9g/cache/<dataset> 与 models/<dataset>/s<seed>。后端需 val_S2_mean.npy 和 test_S2_mean.npy，计时还需模型检查点。否则按下列命令运行。训练导出验证和测试分数，流式评估由独立进程完成。

~~~bash
P=experiments/p1/phase2b_tc6_p1
V=$P/20261222_p1_vs_9g/scripts
R=$P/20261223_p1_round3_C
for d in THEIA_E3 CADETS_E3 CLEARSCOPE_E3 THEIA_E5 CADETS_E5 CLEARSCOPE_E5; do
    python "$V/build_tc6_p1_cache.py" --datasets "$d"
    for s in 0 1 2 3 4; do
        python "$V/train_f2_cell.py" --dataset "$d" --seed "$s" --epochs 12
        python "$V/eval_stream_cell.py" --dataset "$d" --seed "$s" --verify-prefix
    done
done
bash "$R/scripts/start.sh" cpu
~~~

最后一步使用已有 2C 锚点，执行 C 与后端消融，逐格结果写到 Round 3 的 state。前端 A1–A6 消融另用 bash "$R/scripts/start.sh" gpu。若重做 Round 2C 的 Netflow 实验，先在带 DuckDB 的环境运行对应 scripts/build_netflow_meta_cache.py，再运行 scripts/run_round2c.py。制表命令消费随附的冻结 CSV，不会自动将新训练的 state 替换成论文结果。

## 验证范围

本次装配验证了终表、逐格配置、CPU 前向与梯度、权重、MCC、D1、原生内核和脚本导入。未重放全量 GPU 训练或重新生成原始 GT。CPU 对照每集取 TEST 前 512 条中属于首个窗口的事件，压缩节点编号并保留类型。将流式输出与独立 NumPy 实现及批量前缀接口对照，并把重复输入后的 C++ 度与 Python 邻居集合对照。六集共 2,593 条事件、1,074 个窗口内节点，203 维特征最大绝对偏差小于 2.37×10⁻⁷，度一致。
