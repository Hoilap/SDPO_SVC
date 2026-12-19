# Organized outputs

这里保存的是实际移动后的实验目录，`source_link` 已移除。

- `experiments/` 按方法和配置分组
- `comparisons/` 保存跨实验分析
- `99_unclassified/` 保存暂时无法可靠归类的目录
- `inventories/migration.csv` 记录原始路径和新路径

Git 同步范围与共享文件系统上的产物见 [GIT_INDEX.md](GIT_INDEX.md)。

删除规则：这里的目录就是当前数据位置。删除某个实验目录会直接删除该实验文件。删除前先查看 `inventories/migration.csv` 和目录内的 `manifest.json`。仓库中的少量原始 W&B 或数据目录可能含有它们自己的内部符号链接，删除父目录只会删除这些链接及其所在目录，不会自动删除链接指向的外部路径。
