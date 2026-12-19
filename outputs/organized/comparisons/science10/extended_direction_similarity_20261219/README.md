# Science-10 与 Science-50、Math-50 的更新方向

通过 `ssh sysu-login` 在 Slurm 的 `x86_64` 分区执行。主作业 763736 使用 24 核，补充作业 763737 使用 6 核。两者均只用 CPU。输入见 [主清单](paths.json)、[RL-CSD](rlcsd/paths.json) 和 [检查点说明](../检查点.md)。

## 指标

取第 0 至 35 层注意力的 q、k、v、o 和 MLP 的 gate、up、down 共 252 个权重矩阵，按名称和形状对齐。将存储值转成 FP64 后计算差分、点积和能量。

- 早期更新为 `S10 − science10_base`，长程更新为 `S50 − science50_base`。比较的是累计更新，长程更新包含前期变化。
- 另一参照为 `M50 − Qwen3-4B-Instruct-2507`。各方法使用自己的 Math-50。两次 Science 的起点均为本方法 Math-50，只有 TailAdamW 的短链起点为 Math-10。
- 对一组矩阵的更新 X、Y，整体余弦为 `Σ⟨Xᵢ,Yᵢ⟩ / √(Σ‖Xᵢ‖² × Σ‖Yᵢ‖²)`。逐矩阵均值给每个矩阵相同权重。范数为所有矩阵拼接后的 L2 范数。
- 历史抽样只使用第 0、17、35 层的 21 个矩阵，复核时查看 `sample21.json`。本次计算完整更新的余弦，历史截断 SVD 指标另见 [分层结果](../science10_direction_similarity_20261202/stratified_update_summary.csv)。

## 运行与输出

在集群的本目录执行 `sbatch run.sbatch`，在 `rlcsd/` 执行 `sbatch run.sbatch`。使用相邻的 `../science10_direction_similarity_20261202/measure_parallel.py` 和 `../../cross/math_science_cross_20261129/measure_equal_step_geometry.py` 读取输入。每个线程限制 BLAS 为单线程。

主作业结束时自动执行 `python3 combine_horizontal.py`。若 RL-CSD 更晚完成，待两者都完成后再执行一次该命令。脚本从两个目录的 `per_matrix.csv` 独立复算每条余弦、两种均值和范数，再与 `summary.json` 及 `sample21.json` 校验，生成 `horizontal_summary.csv` 和 `横向比较.md`。

`provenance.json` 记录作业号、输入路径、存储精度、矩阵名称和内容摘要。每个输入的摘要按矩阵名排序，对各矩阵转成 FP64 后的字节计算 SHA256，将十六进制摘要顺序拼接后再取一次 SHA256。它只覆盖参与计算的投影矩阵。
