# FACT论文项目与历史实验

本仓库整理 FACT 的全病程心脏疾病评估代码：临床 Set-MAE、PULSE ECG图像任务头、分数融合、CODE-15%到UKB预后迁移、成都冻结外部验证、筛查收益分析和AF泛化实验。历史信号模型、LoRA、特征融合、蒸馏及形态辅助监督尝试也保留代码和结果索引。

目标是在另一台主机恢复现有研究状态，并明确区分已保存结果的复算、冻结模型推断和从头重新训练。

## 从这里开始

| 内容 | 入口 |
|---|---|
| 项目明细和公共数据下载地址 | [项目明细](docs/PROJECT_DETAILS.md) |
| 新主机环境与数据恢复步骤 | [迁移与复现](docs/REPRODUCTION.md) |
| 论文工作到代码、模型和结果的18项对应 | [工作对应表](results/paper_work_map.csv) |
| 所有已发现历史配置和结果记录 | [实验索引](experiments/attempts.csv) |
| 历史汇总指标的逐项数值 | [指标长表](experiments/metrics_long.csv) |
| 各次尝试相关的预测、权重及日志位置 | [产物索引](experiments/artifacts.csv) |
| 历史实验的阅读方式 | [历史实验说明](docs/EXPERIMENT_HISTORY.md) |
| 正文与现存产物的差异 | [复现状态](docs/REPRODUCIBILITY_STATUS.md) |

## 新主机快速验证

在 Python 3.12 环境中：

```bash
git clone https://github.com/Haoyuan-Li-UoA/FACT.git
cd FACT
python3.12 -m venv .venv
.venv/bin/python -m pip install -r environments/core.requirements.txt
.venv/bin/python tools/prepare_workspace.py
.venv/bin/python tools/restore_private.py --archive-dir /path/to/FACT_private --only chengdu_clean ukb_clean fact_results_models
.venv/bin/python tools/doctor.py
.venv/bin/python tools/reproduce/verify_results.py
```

上述验证读取私有包中保存的逐例预测，复算15项IHD结果、9项AF结果和10项主表基线结果，并检查T1两阶段融合公式。它不要求GPU，也不把已有论文数值硬编码成模型输出。全量训练环境、其余缓存恢复和权重安装见迁移文档。

## 代码目录

- `pipeline/`：UKB与成都数据整理、标签、ECG渲染和CODE15清单。
- `ecg-image-modeling/`：主要临床、图像、融合与预后模型实现。
- `modeling`：指向 `ecg-image-modeling` 的兼容链接。
- `ecg-af-prognosis-AAAI-2027/scripts/`：论文专用基线、验证、统计与绘图。
- `ecg-af-prognosis-AAAI-2027/paper/`：代码附录及其导入兼容模块。
- `ecg-signal-modeling/`：信号模型、教师、手工特征及历史探索。
- `PULSE/`、`ECGFounder/`、`HeartLang/`：项目使用的第三方代码，保留原有许可证文件。
- `Ecg_image_ECDD_results/code/`：历史结果包对应的代码副本。
- `tools/`：路径迁移、私有包恢复、依赖检查和验证工具。

## 数据和结果的交付方式

本公开仓库包含代码、环境锁定记录、任务映射、实验索引和汇总指标。成都／UKB整理后数据、ECG图像、逐例预测、特征、模型权重和历史日志位于单独的私有迁移包；每个包有逐文件SHA-256清单和归档校验和。公共数据集在项目明细中链接到原始发布页面。

复现状态中记录的论文与当前结果差异尚未因整理而消失。迁移成功、历史结果复算一致和从头训练复现论文，是三个分别验证的步骤。
