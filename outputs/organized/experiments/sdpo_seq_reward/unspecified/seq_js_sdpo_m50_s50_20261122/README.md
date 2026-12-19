# Sequence JS SDPO Math50/Science50

该实验使用 Sequence JS SDPO，学习率为 1e-5，Math 和 Science 各训练 50 步。

## 内容

- `launch.py` 生成 Math50/Science50 训练命令。
- `evaluate.py` 运行阶段评测。
- `run.sbatch` 是原始训练入口。
- `analysis/reward/job_675297_log_audit/` 保存训练日志审计和 repetition probe。
- 几何结果位于 [`outputs/organized/comparisons/geometry`](../../../../comparisons/geometry/)，相关目录包括 `math_prefix99_controls_20261202` 和 `job_623736_spectrum`。
