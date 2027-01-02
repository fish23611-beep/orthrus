# P1 DEPENDENCY MAP

[Run guide](REPRODUCIBILITY.md) · [Implementation map](docs/methodology.md) · [Data](DATA_AVAILABILITY.md) · [Files and hashes](manifests/asset_manifest.csv) · [Source dependencies](manifests/source_manifest.json) · [Model inventory](manifests/model_manifest.json)
# 历史 P1 依赖图

仓库基座为 MSTC Stage 9G 的 2973bd33656a79f729119b6931c31356ec1f5e4a。以下路径均相对仓库根。实验目录为 experiments/p1/phase2b_tc6_p1。

|生产者|产物与消费者|
|---|---|
|experiments/stage9g/phase2b_tc6_v1/preflight 下的 resolved_splits.json|六集 Parquet 位置和日期边界，供 build_tc6_p1_cache.py 和 bench.py 使用|
|experiments/p1/phase2b_tc6_stage7 下的 benchmark_manifest.json|评估域、日期及方法定义，与逐格 dispatch.json 对照|
|Stage 9G 的 P3 cache|conversion_manifest.json 和 compact_test.npz 用于构建对账。gt_neutral.json、nodes_meta.tsv.gz 与 compact_test.npz 用于冻结后的 GT 评估|
|src/paper2|schema 提供事件语义，streaming_model 提供 RelationMLPFrontend，backend 与 backend_v2 提供协作评分和评估工具|
|analyses 中的 stage7b5_core.py、stage6_e5_config.py|前者提供窗口历史内核，后者提供其导入配置。未移植历史实验的整套审计入口|
|20261222_p1_vs_9g/scripts|common_p1_tc6.py 定位输入，构建缓存、训练 F2、导出验证和测试分数，eval_stream_cell.py 执行早期配置的流式评估|
|Stage 9G 的 stage9b_eval_and_adp.py 和 mstc_stage7_probe.py|评估域、MCC 和排名函数。历史 ADP 路径还需要 PIDSMaker 6.0.0|
|CPU 消融、2A、2B、2C|保留各轮脚本和逐格数据。2B 的 Full B/H 对应 C + V1。2C 的 C 提供最终运行的逐格核对锚点|
|20261223_p1_round3_C/scripts|run_r3 调用 back、round2c_v2、front 和 masks。bench 计时，paper.py 在相邻 final_paper_tables 中制表|
|experiments/p1/phase2b_tc6_stage9b_all8|两套全量基线 CSV 和 tuned 逐格证据。表格直接读这些文件，无需基线训练环境|
|experiments/p1/phase2b_tc6_stage9g 下的 cells.csv 和 macro.csv|两个相对符号链接复用 experiments/stage9g/final 同名文件。ranking.csv 来自冻结对照|

## 原生代码

脚本 common_p1_tc6.py 从自身上一级的 kernels 读取 causal_viewc_p1.c。该源文件等于 CAUSAL_VIEWC_C、一个换行和 CAUSAL_VIEWC_STREAM_EXT_C 的字节拼接。SHA256 为 4280a17d9cdcd074d6856a4b84dd0c9622944532c9137d7efafbd7b0eb6c4f51。加载器按源码散列缓存编译结果，使用 gcc -O3 -fopenmp -shared -fPIC 和 libm。运行时无需 Stage 11B、11C。Round 3 的 back.py 单独用 G++ 编译 degree.cpp，通过 ctypes 更新去重无向度。

## 边界

历史 report.py 使用原始 state、resources.json、完整 STATUS 路径和共同覆盖审计。基线历史汇总脚本还读取预审计计划、配置、GT 覆盖和效率材料。这些输入未随精简证据发布。复算论文请使用 paper.py。历史取证材料中的文件名、路径模式与 UUID 属于实验观测，不能用作部署目录。无需加载 R3-AB、Direction A 训练配置或 Entity Calibration 研究目录。
