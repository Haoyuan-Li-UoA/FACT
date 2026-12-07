# 项目明细

## 研究目标与任务

FACT从ECG图像和临床变量输出心脏疾病全病程风险。主要疾病是IHD；AF检验框架的泛化。对应代码、权重和结果路径详见 [18项工作清单](../results/paper_work_map.csv)。

| 任务 | 终点 | 主要代码 | 正式结果位置 |
|---|---|---|---|
| IHD T1 | 现患识别 | `ecg-image-modeling/scripts/train_clinical_multitask.py`、`train_ecg_patch_head.py`、`train_score_fusion_head.py` | `ecg-image-modeling/outputs/version_snapshots/2026-06-04_current_best/predictions/04–06_*` |
| IHD T2 | 严格五年新发IHD | 上述分支及 `ecg-af-prognosis-AAAI-2027/scripts/build_formal_prediction_registry.py` | `ecg-af-prognosis-AAAI-2027/experiments/results/formal_predictions/individual/04–06_*` |
| IHD T3 | IHD后五年全因死亡 | `train_code15_image_patch_prognosis.py`、`finetune_code15_patch_on_ukb_prognosis.py`、`train_ecg_anchor_clinical_prognosis.py`、`train_clinical_ecg_anchor_fusion_prognosis.py` | 冻结快照 `19–21_*` 及 `outputs/code15_ukb_finetune/code15_ihd_5y_death_stratified_split/` |
| 成都T1/T2 | 完全冻结外部验证 | `eval_external_community_frozen_qc.py`、`eval_external_community_frozen_fusion.py` | `experiments/results/community_frozen_qc/`、`community_frozen_fusion/` |
| 筛查收益 | 固定预算捕获、风险富集 | `run_social_impact_experiments.py`、`risk_stratification_vs_rfcl.py` | `experiments/results/social_impact/`、`risk_stratification/` |
| AF T1/T2/T3 | 现患、新发、AF后五年HF | 共用临床、ECG和融合代码；AF预后使用 `infer_and_fuse_clinical_hfstroke_on_ecg_cohort.py` | `experiments/results/ukb_af_three_task_predictions/` |

## 数据集下载与访问

| 数据集 | 在项目中的角色 | 官方地址 | 迁移方式 |
|---|---|---|---|
| CODE-15% v1.0.0 | ECG死亡预训练及信号实验 | [Zenodo原始发布](https://zenodo.org/records/4916206) | 下载 `exams.csv` 与 `exams_part0.zip` 至 `exams_part17.zip`；本地现存标准化信号另在私有缓存包中 |
| UK Biobank | 临床与ECG开发队列 | [UK Biobank数据访问入口](https://www.ukbiobank.ac.uk/enable-your-research/apply-for-access/) | 需要获准访问；已有清洗产物在私有UKB包中 |
| 成都社区队列 | 真实归档ECG外部验证 | 无公开下载地址 | 使用本人获准持有的私有成都数据包 |
| PTB-XL v1.0.3 | 可选公共ECG基准及相关资源 | [PhysioNet发布页](https://physionet.org/content/ptb-xl/1.0.3/) · [文件目录](https://physionet.org/files/ptb-xl/1.0.3/) | 按官方校验清单下载；不是FACT主表的UKB替代队列 |
| PTB-XL+ v1.0.1 | 可选ECG测量与特征基准 | [PhysioNet发布页](https://physionet.org/content/ptb-xl-plus/1.0.1/) · [文件目录](https://physionet.org/files/ptb-xl-plus/1.0.1/) | 与PTB-XL受试者配套 |
| LUDB v1.0.1 | 相关定界测量资源 | [PhysioNet发布页](https://physionet.org/content/ludb/1.0.1/) · [文件目录](https://physionet.org/files/ludb/1.0.1/) | 属于相关研究资源，不作为FACT主结果训练数据 |

CODE-15%发布页列出345,779次检查、233,770名患者及18个信号分包。历史本地提取曾有缺失波形分片，需保留原有 `ecg-signal-modeling/manifests/` 和审计记录，不能将现存缓存当作官方完整数据集。以上公共链接核对于2026年12月8日。

## 基础模型和工具来源

| 组件 | 官方来源 | 本项目固定信息 |
|---|---|---|
| PULSE-7B | [Hugging Face权重](https://huggingface.co/PULSE-ECG/PULSE-7B) · [项目页面](https://aimedlab.github.io/PULSE/) | 本地使用revision `3b497b425ade2717f76ba0b14202823b83668011`；私有包将权重实化保存 |
| CLIP ViT L 14 336 | [Hugging Face权重](https://huggingface.co/openai/clip-vit-large-patch14-336) | PULSE视觉塔及部分对照依赖；可通过 `tools/fetch_models.py` 放到项目内缓存 |
| ECGFounder | [官方代码](https://github.com/PKUDigitalHealth/ECGFounder) | 信号对照；现存基础权重在foundation_weights包中 |
| HeartLang | [官方代码](https://github.com/PKUDigitalHealth/HeartLang) | 历史信号／教师实验，权重和派生产物单独归档 |
| ECG Image Kit | [官方代码](https://github.com/alphanumericslab/ecg-image-kit) | 实际UKB渲染入口为本项目 `pipeline/step3_ecg_image_gen.py` |

其他信号基座的随项目源码和许可证保留在 `ecg-signal-modeling/models/`；各次实验引用的权重、特征及结果路径可从历史产物索引定位。

## 私有数据包

| 包名 | 包含内容 | 恢复位置 |
|---|---|---|
| `chengdu_clean.tar.gz` | 全部成都clean表、标签、审计及整理后ECG图像 | `community_data_clean/` |
| `ukb_clean.tar.gz` | UKB清洗表、特征、结局及模型manifest | `ukb_clincial_data_clean/`、`ukb_all/`、`ecg-image-modeling/outputs/manifests/` |
| `fact_results_models.tar.gz` | 所有已保存尝试的逐例结果、模型、训练历史和日志，含正式冻结快照 | 原有各研究目录的 `outputs/` 和论文 `experiments/` |
| `foundation_weights.tar.gz` | 信号基础权重及对应来源目录 | `ecg-signal-modeling/checkpoints/`、`models/`、`HeartLang/checkpoints/` |
| `image_feature_caches.tar.gz` | 全部现存PULSE图像特征缓存 | `ecg-image-modeling/outputs/features/` |
| `signal_feature_caches.tar.gz` | 全部现存信号／形态／探针特征缓存 | `ecg-signal-modeling/outputs/features/` |
| `standardized_signals.tar.gz` | 现存UKB与CODE15标准化信号分片 | `ecg-signal-modeling/outputs/signal_data/` |
| `pulse_foundation.tar.gz` | PULSE-7B固定revision的实化权重和配置 | `external_data/model_cache/PULSE-7B/` |
| `supporting_inputs.tar.gz` | 输入清单、原始说明文档、论文源文件及提交支持包 | 输入清单保留原位置；历史源材料位于 `migration_sources/original/` |
| `model_assets/` 与 `model_assets.files.csv` | 固定revision的CLIP与Qwen权重、处理器和配置 | 使用恢复工具的 `--with-model-assets` 放入 `external_data/model_cache/` |

每个包旁边的 `.files.csv` 记录逐文件SHA-256，`.tar.gz.sha256` 记录归档SHA-256。原有18.8 GB `alldata.zip` 以 `ukb_ecg_source.zip` 名称另交付，是UKB ECG源XML归档，不重复嵌套压缩。源主机的该ZIP与额外模型目录使用硬链接节省本地副本空间；传输时按普通文件复制即可。

本项目的FACT历史尝试不包含后续独立的ECG-LTN证据遵循度研究；相关公共数据入口列在上表以便定位，但没有将另一项目的实验混入FACT实验目录。
