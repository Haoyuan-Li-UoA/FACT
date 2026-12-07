# 发布副本的迁移修复

原工作区保留不动。公开副本与来源文件的SHA-256对应见 `provenance/source_files.csv`，其中标注哪些文件因路径迁移或修复而变化。

1. 将源主机绝对项目路径转换为 `__FACT_ROOT__` 占位符；工作区外的数据目录统一到项目内 `external_data/`，由 `tools/prepare_workspace.py` 解析。
2. PULSE、CLIP和Qwen模型默认位置统一为项目内 `external_data/model_cache/`；固定revision和下载入口另有清单。
3. 内部paper/modeling软链接实化为源码文件，根目录保留 `modeling → ecg-image-modeling` 兼容链接。
4. PULSE上游 `evaluation/eval_arena.py` 的函数参数漏逗号，以及 `evaluation/evaluate_ecgbench.py` 的一行未注释英文，均在发布副本中作最小语法修复。它们不改变FACT历史预测或指标。
5. 原始患者级CSV、图像、权重、特征、日志和认证配置不进入公开仓库。历史结果和模型按私有归档恢复；公开实验表保留汇总数值及原产物位置。

尚未重新训练主模型，未把路径修复宣称为论文方法差异已经解决。
