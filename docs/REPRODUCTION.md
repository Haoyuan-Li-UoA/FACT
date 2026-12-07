# 新主机迁移与复现

## 验收层次

1. **恢复研究状态**：源码、清洗数据、所有现存结果、权重、缓存、环境记录和路径配置到位。
2. **复算保存结果**：从原始逐例预测重新计算34项主模型／基线结果，核对哈希和两阶段融合公式。
3. **重新运行模型**：在合适的独立环境中验证合成输入、冻结推断和训练入口。依赖缺失或与论文不一致的历史版本在状态文档中明确列出。

已保存结果可完整迁移，不等于当前所有论文数字均已从头重新训练验证。任何新训练写入 `runs/` 或新的out-tag，保留冻结快照。

## 主机准备

源码环境记录为Python 3.12.13。以下命令仅在项目内建立环境，不需要修改系统Python或Conda base。

用于结果复算：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r environments/core.requirements.txt
```

用于主要GPU训练和PULSE代码：

```bash
python3.12 -m venv .venv-train
.venv-train/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r environments/ecdd.requirements.txt
```

`environments/ecdd.requirements.txt` 是源主机183个包的精确版本记录，PyTorch为2.5.1+cu121、Transformers为4.37.2。附录环境另存为 `fact-code-appendix.requirements.txt`，其PyTorch为CPU版、Transformers为4.57.6。不要将它与GPU训练锁文件混装。

`.venv-qwen25vl` 的环境记录也单独保存。环境名称不能作为Qwen所需类已经可导入的证明；新主机运行该历史分支前，应验证 `Qwen2_5_VLForConditionalGeneration`，必要时使用单独的现代Transformers环境。已有商业API结果可复算，迁移工具不会重发请求。

## 恢复私有数据和模型

把全部私有 `.tar.gz`、同名 `.files.csv` 和 `.sha256` 文件放在新主机的一个私有目录，例如 `/path/to/FACT_private`。不要将该目录放进公开Git仓库。

首次恢复必须在路径迁移之前执行：

```bash
.venv/bin/python tools/restore_private.py --archive-dir /path/to/FACT_private --with-model-assets
.venv/bin/python tools/prepare_workspace.py --relocate-private
.venv/bin/python tools/doctor.py
```

恢复工具先校验归档SHA-256，再逐文件校验内容，拒绝越界路径、链接和覆盖不同内容的数据文件。包中若包含已做迁移修复的公开源码的历史原版，原版另存至 `migration_sources/original/`，不会覆盖发布副本。重复执行时，已有且哈希一致的文件会跳过；若已经执行过路径迁移，文件内容可能变化，此时不要用原始哈希覆盖它，应另建干净目录恢复。

如需重新渲染UKB原始信号，还需把单独交付的ZIP放回约定位置：

```bash
cp /path/to/FACT_private/ukb_ecg_source.zip ./alldata.zip
```

完整保留压缩包和全部解压产物需要约数百GB磁盘空间；迁移前按交付清单中的实际压缩和未压缩字节数核对容量。

`prepare_workspace.py` 将源码中的路径占位符转换为本机项目路径，并可流式替换恢复manifest和run config中的旧主机路径；创建 `modeling → ecg-image-modeling` 兼容链接。原始归档保持不变，迁移记录写入 `validation/relocation.json`。

仅复算论文结果时，可以先恢复三个较小包：

```bash
.venv/bin/python tools/restore_private.py --archive-dir /path/to/FACT_private --only chengdu_clean ukb_clean fact_results_models
.venv/bin/python tools/prepare_workspace.py
.venv/bin/python tools/reproduce/verify_results.py
```

这一步不需要图像／信号特征大包、GPU或模型下载。

## 验证与运行

```bash
.venv/bin/python tools/doctor.py
.venv/bin/python tools/reproduce/verify_results.py
.venv-train/bin/python tools/smoke_models.py
```

验证输出都写入 `validation/`。`verify_results.py` 复算24项IHD／AF结果与10项基线，并检查IHD/AF T1融合的逐例线性组合。`smoke_models.py` 用合成CPU张量验证缺失感知临床encoder、MAE、分类头和576-patch CNN2，不读患者数据。

若没有恢复基础模型包，可下载固定revision：

```bash
.venv-train/bin/python tools/fetch_models.py --list
.venv-train/bin/python tools/fetch_models.py --models pulse clip
```

下载进入 `external_data/model_cache/`。Qwen分支可另行下载 `--models qwen`。它们是体积较大的网络下载，不会由doctor或结果验证隐式触发。

## 训练入口与依赖顺序

| 顺序 | 操作 | 入口与必要输入 |
|---|---|---|
| 1 | 核对清洗表与患者划分 | `ecg-image-modeling/scripts/build_manifests.py`；UKB清洗表、图像manifest |
| 2 | 临床MAE和下游分支 | `ecg-image-modeling/scripts/train_clinical_multitask.py`；clinical manifest、raw feature schema |
| 3 | ECG渲染 | `pipeline/step3_ecg_image_gen.py`；UKB源XML及清洗标签；`--limit 0` 才是全量，默认为小样本 |
| 4 | 冻结PULSE表征 | `ecg-image-modeling/scripts/extract_pulse_patch_embeddings.py`；渲染图像manifest、PULSE/CLIP权重 |
| 5 | ECG任务头 | `ecg-image-modeling/scripts/train_ecg_patch_head.py`；缓存metadata、CLS和patch数组 |
| 6 | 分数融合 | `train_score_fusion_head.py`、`evaluate_multiscore_fusion.py`；同一患者划分的分支预测 |
| 7 | CODE15图像及预训练 | `pipeline/step4g_build_code15_task_manifests.py`、`step4h_generate_code15_lowq_images.py`、`train_code15_image_patch_prognosis.py` |
| 8 | UKB预后微调与融合 | `finetune_code15_patch_on_ukb_prognosis.py`、`train_ecg_anchor_clinical_prognosis.py`、`train_clinical_ecg_anchor_fusion_prognosis.py` |
| 9 | 成都冻结验证 | `eval_external_community_frozen_qc.py`、`eval_external_community_frozen_fusion.py`；成都clean表、图像缓存和已锁定权重 |
| 10 | 结果登记与统计 | `build_formal_prediction_registry.py`、风险分层／预算脚本及显著性脚本 |

所有具体历史配置由 `experiments/attempts.csv` 指向原始run config和预测；不能用当前脚本默认参数替代历史配置。部分一次性生成步骤没有保存独立入口，已经在复现状态中登记，不编造命令。

## 当前仍需补齐的训练输入

源主机配置曾引用工作区外的 `Peng_Thesis_external_data`，该目录在本次打包时不存在。包中保留了现存清洗表、标准化信号和全部现存特征，但没有伪造原来不存在的目录。

- 历史 `outputs/features/pulse_patch_lowq/metadata.csv` 当前缺失；不得直接把另一个近似缓存软链接成它来宣称逐字节复现。
- CODE15原始HDF5及完整渲染图像manifest指向已缺失的外部目录。下载CODE15后可按数据流水线重建；已保存的标准化信号与训练结果仍可恢复和复算。
- UKB ECG源XML归档是另交付的 `alldata.zip`，不重复压缩。重建图像时应保留真实患者划分和标签版本。
- 从头训练是否重现论文均值，需要重新执行与检查；不能将保存结果复算或synthetic smoke写成端到端重训通过。

因此doctor分别给出 `results_recalculation_ready` 与 `historical_training_inputs_complete`，让恢复成功和训练输入完整性分别可见。
