# 本机 outputs 同步

已从 manage 同步目录布局、四阶段索引和轻量分析结果。旧本机路径保留为兼容链接。

`four_stage/*/stages.tsv` 的 `source_under_outputs` 列相对于 `manage:/share/home/dengkn/SDPO_SVC/outputs`。本机已有的产物可走阶段链接，其余产物留在 manage。

下载范围为四阶段索引和每个分析目录下三层内、单文件不超过 2 MiB 的报告。同名但内容不同的报告用 `.manage` 标记远端版本，详见 `output_sync_conflicts_20261211.tsv`。
