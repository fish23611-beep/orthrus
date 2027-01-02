# P1 V2 发布清单

[文件清单](manifests/asset_manifest.csv)记录资产来源、长度与 SHA-256。[模型清单](manifests/model_manifest.json)列出 60 份权重，另有 60 份训练摘要收录在文件清单中。双 CLEARSCOPE 的 10 对模型及摘要来自 V2，另外 20 对沿用原文件。

[源文件依赖](manifests/source_manifest.json) · [移除的旧路径](manifests/retired_paths.txt) · [复现说明](REPRODUCIBILITY.md)

在仓库根目录执行 `sha256sum --quiet -c paper/P1/manifests/SHA256SUMS`。校验清单覆盖上述文件及发布输入，排除 SHA256SUMS 本身。
