# Dense JS 579948：SVC 与六项指标

原模型为 Math 第 93 步检查点；base=previous=Qwen3-4B-Instruct-2507。
SVC 参数：rank=64，alpha=1，strength=0.5，oversample=8，niter=2，seed=0。

399 个张量全部逐元素相同，最大绝对差为 0；252 个校准矩阵的 gamma_min=gamma_max=1。首任务边界按当前 SVC 公式为恒等变换。

| 指标 | SVC 后重新计算 |
|---|---:|
| 整体 NSS | 4.30018892282e-05 |
| 逐矩阵 NSS 均值 | 5.2387404596e-05 |
| 最大主角均值（度） | 1.37220827403 |
| 最大主角的全局最大值（度） | 11.2831616132 |
| Bottom-50% 能量占比（%） | 10.4354247667 |
| Top-1% 能量占比（%） | 24.3095454951 |

几何口径：W 的 fp64 smaller-Gram eigh、Top-64 左奇异子空间；能量口径：delta W 的 CPU fp32 SVD，全体 252 个投影矩阵汇总。
与历史能量记录有微小数值差异；权重完全相同，差异不代表 SVC 效果。

SVC 作业 668908 COMPLETED，用时 18:42；分析作业 668909 两部分 COMPLETED，用时 06:04 / 04:22。
模型：`/share/home/dengkn/SDPO_SVC/outputs/reward_granularity/dense_js579948_svc_20261116/hf_model`
