# 历史实验说明

## 如何查找一次尝试

`experiments/attempts.csv` 逐项保留发现的配置、指标、选择结果和库存记录。`attempt_id` 基于原始相对路径；`duplicate_of` 指向内容哈希相同的较早条目。记录数包含配置和重复快照，不能当作独立训练次数。

- `metadata_file`：原始配置或结果文件，恢复私有包后可直接打开。
- `metadata_sha256`：原文件版本。
- `related_artifacts`：配置中实际引用或在对应目录找到的预测、权重、历史等文件；没有记录的关系不会被补写成已确认。
- `status`：区分存在汇总指标与仅有配置／库存，不将配置文件存在等同于实验成功。
- `experiments/metrics_long.csv`：逐条数值型汇总指标，保留完整metric路径，便于区分train/val/test、任务和模态。
- `experiments/artifacts.csv`：模型、CSV、日志和配置的完整文件位置及大小；逐例内容留在私有包。

## 尝试类别

| 类别 | 主要代码与实验标签 | 结果位置 |
|---|---|---|
| 临床表征 | Set-MAE、单任务、多任务、raw logistic、概率与pairwise版本 | `ecg-image-modeling/outputs/models/clinical*`、`metrics/clinical*` |
| ECG图像任务头 | CLS基线、CNN2、attention、Transformer、lead-aware、HQ/low-quality变体 | `outputs/models/ecg*`、`outputs/metrics/ecg*` |
| LoRA与残差修正 | direct classification、residual、gated residual、clinical-first modifier | `outputs/models/*lora*`、`*modifier*`及同名预测 |
| 表征层融合 | concat、cross attention、clinical CLS、projection及embedding fusion | `outputs/metrics/fusion*`、`prognosis_embedding_fusion*` |
| 分数融合 | probability/logit/rank blend、gated MLP、stacking、task-specific blend | `outputs/metrics/score*`、`outputs/predictions/score*` |
| 预后与时间修正 | CODE15死亡／AF诊断预训练、UKB微调、clinical anchor、noanchor | `outputs/code15/`、`code15_ukb_finetune/`、`metrics/*anchor*` |
| AF后结局 | HF、卒中、历史死亡终点及不同临床池化 | `outputs/metrics/*af*`、论文AF结果目录；正式AF T3为HF |
| 信号基座与手工特征 | ECGFounder、HeartLang、ST-MEM、ECG-JEPA、HuBERT、MERL、CLEF、ECG-FM | `ecg-signal-modeling/outputs/metrics/`、`fusion/`、`handcrafted_*` |
| 信号教师与蒸馏 | supervised student、feature distillation、QRS tokenizer、signal-to-image morphology | `ecg-signal-modeling/outputs/models/`、论文 `experiments/models/` |
| 基线与外部验证 | RF-CL情景、common-feature LR、PULSE/Qwen零样本、历史商业API输出 | 论文 `experiments/results/` 各专用子目录 |
| 稳健性与部署价值 | G1/G3五seed、风格stress、风险分层、固定预算、校准、DCA、NRI/IDI | `risk_stratification/`、`style_stress/`、`social_impact/` |

正式论文的取数从 `results/paper_work_map.csv` 和 `results/verified_results.csv` 开始。探索结果、失败尝试、smoke运行和后来更换的终点仍可检索，但不替代正式结果。

商业API历史输出可以复算其已保存结果；重新调用需要另行提供环境变量凭据，会产生外部请求和费用，迁移工具不会自动调用，也不会打包原凭据。
