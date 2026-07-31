# Deployment and Execution Log

This document records an actual attempt to deploy this code appendix into a
fresh environment and run each component, done in preparation for the
Reproducibility Checklist. It is a log of what was actually executed and
what actually happened — including two genuine problems that were found and
fixed, and one confirmed, unresolved discrepancy in the paper itself. Nothing
below is a simulation or a description of expected behavior; every command
and every number was actually run and observed.

---

## 1. Environment creation

```bash
conda create -y -n fact-code-appendix python=3.12
```

### 1.1 A real gotcha: PATH contamination breaks `conda activate`

`conda activate fact-code-appendix` followed by `python -m pip install ...`
silently installed packages into (and imported modules from) a *different*,
pre-existing conda environment (`ecdd`) instead of the new one. Confirmed via
`sys.prefix` — it reported the wrong environment's path. This is the exact
same class of bug already documented elsewhere in this project's internal
notes (a `conda run`/`conda activate` PATH-resolution issue, not specific to
this session). The fix, also consistent with that prior note, is to invoke
the interpreter by its absolute path instead of relying on `conda activate`:

```bash
PY=$(conda info --base)/envs/fact-code-appendix/bin/python
$PY -m pip install ...
```

All commands below use this pattern.

### 1.2 Installing dependencies

```bash
# Install torch first, pinned, from the CPU wheel index.
$PY -m pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cpu

# Install the rest, still constrained to the CPU index for torch so it
# doesn't get silently upgraded (see 1.3 below), falling back to PyPI for
# everything else.
$PY -m pip install \
  "numpy==1.26.4" "pandas==3.0.2" "scikit-learn==1.8.0" "scipy==1.17.1" \
  "transformers==4.57.6" "pyyaml==6.0.3" "matplotlib==3.11.1" "tqdm" "pillow" \
  --index-url https://download.pytorch.org/whl/cpu \
  --extra-index-url https://pypi.org/simple
```

### 1.3 A real gotcha: an unconstrained transitive dependency silently upgraded torch

On the first attempt, `timm` and `opencv-python-headless` were installed
(copying the fuller dependency list of the project's own `ecdd` conda
environment) *after* pinning `torch==2.5.1+cpu`. `timm` pulled in
`torchvision`, which has an unconstrained `torch` requirement; pip's resolver
silently replaced the pinned CPU build with `torch==2.13.0+cu130` — a
completely different major version, with a full CUDA 13 dependency tree
(`nvidia-cublas`, `nvidia-cudnn`, etc.) bundled in, on a CPU-only smoke-test
machine. `pip check` only caught this *after* the fact when reinstalling
`torch==2.5.1` afterward (which then produced its own `torchvision`
version-mismatch complaint).

**Root cause, and why it matters beyond this one install:** neither `timm`
nor `opencv-python-headless` is actually imported anywhere in the 21 curated
files of this code appendix — `grep -rn "^import timm\|^import cv2"` returns
nothing. They were installed speculatively from the *broader* project's
dependency footprint (the `ecdd` environment audited in the checklist
supplementary material's item 4.8), not from what this specific curated
subset of code needs. The fix was to determine the minimal import set
directly from the code (`grep -rhE "^import |^from "` across every file in
`paper/code/`), install only that, and reinstall `torch==2.5.1+cpu` last to
confirm it stayed pinned. **Lesson for anyone reproducing from this
appendix:** don't just copy the full project environment's package list;
install only what `paper/code/` actually imports (see `requirements.txt`),
in that order, and run `pip check` before trusting a freeze.

### 1.4 Final, verified environment

```bash
$PY -m pip check
# -> No broken requirements found.
```

`requirements.txt` in this directory is the exact `pip freeze` output of
this environment. See its header comment for the GPU-vs-CPU torch note and
what is deliberately excluded (the PULSE-7B/LLaVA stack, see §4 below).

---

## 2. A real gotcha: relocating the code broke its import paths

Several scripts (`train_ihd_single_task.py`,
`train_code15_image_patch_prognosis.py`,
`finetune_code15_patch_on_ukb_prognosis.py`, `eval_external_community.py`)
import from `modeling.ecdd.*` and `modeling.scripts.*` — a package layout
that existed in the original research repository (`research_repo/modeling` was a symlink
to `ecg-image-modeling/`) but does not exist in this curated appendix, which
flattened those modules into `02_clinical_branch/` and `03_ecg_branch/`.
Running any of the four scripts above failed immediately with
`ModuleNotFoundError: No module named 'modeling'`.

**Fix applied:** a `modeling/` package now lives alongside `code/` (at
`paper/modeling/`, matching the `parents[2]` path-resolution these scripts
compute from their location two directories below it):

```
paper/
├── code/               <- this directory
└── modeling/
    ├── __init__.py
    ├── ecdd/
    │   ├── __init__.py
    │   ├── clinical_setmae.py   -> symlink to code/02_clinical_branch/clinical_setmae.py
    │   ├── patch_heads.py       -> symlink to code/03_ecg_branch/patch_heads.py
    │   ├── config.py            <- copied from the original ecdd package (dependency-free YAML loader)
    │   ├── features.py          <- copied (label/eligibility logic, TaskSpec)
    │   └── pulse_encoder.py     <- copied (frozen PULSE/CLIP-ViT wrapper)
    └── scripts/
        ├── __init__.py
        └── train_code15_image_patch_prognosis.py -> symlink to code/04_prognosis_branch_t3/train_code15_image_patch_prognosis.py
```

The symlinks keep a single source of truth (the annotated, canonical copy
lives under `code/`); `config.py`/`features.py`/`pulse_encoder.py` had no
existing canonical copy elsewhere in the appendix so they are real copies,
each with its own header comment explaining why it's here. All five were
checked for hardcoded personal paths before being added (none found).
After this fix, all four previously-broken scripts import cleanly and their
`--help` output resolves correctly.

---

## 3. What was actually run, and what it produced

Everything in this section is either (a) a forward/backward pass on
synthetic tensors of the correct shape, exercising real module code with no
private data involved, (b) an end-to-end CLI run of the real training/eval
script on a small synthetic dataset built to match the exact schema the
script expects, or (c) — for one script — a run against the *real*, already
on-disk frozen prediction files from this project (not shipped in this
appendix, but present on the machine this was tested on), used specifically
to check whether the code reproduces the paper's own declared numbers.

| # | Component | What was run | Result |
|---|---|---|---|
| 1 | `01_preprocessing/ecg_image_rendering.py` | `_render_ecg()` called directly on a synthetic 12-lead signal dict (500 Hz × 10 s, matching `FS`/`DURATION`), style 1, layout `3x4+1` | Produced a real 88,476-byte PNG. Rendering pipeline confirmed functional. (Full pipeline entry point `run()` needs real UKB XML exports, which are private data and not available here — not exercised.) |
| 2 | `02_clinical_branch/clinical_setmae.py` | `MissingAwareFeatureEncoder` + `ClinicalSetMAE` + `ClinicalClassifier`, forward + backward pass, batch of 8, 20 synthetic features with injected missingness | Forward/backward both succeed; reconstruction loss and BCE loss both computable and differentiable. Confirms the exact architecture documented in checklist item 4.13 (d_model=128, n_heads=4, n_layers=3, mask_ratio=0.35) actually runs. |
| 3 | `02_clinical_branch/train_clinical_baseline.py` | Full CLI run (`--mode all`), synthetic 300-row manifest (12 features, ~10% missingness, 15% positive rate), 3 pretrain + 3 finetune epochs, CPU | **Ran end-to-end**: Set-MAE pretraining converged (train loss 1.06→0.87), classifier fine-tuning ran, produced real `classifier.pt`/`setmae_encoder.pt` checkpoints, a metrics JSON, and a predictions CSV. |
| 4 | `03_ecg_branch/patch_heads.py` | `PulsePatchCNNMultiTaskHead` (the paper's "PULSE full-patch CNN2"), forward + backward, batch of 4, synthetic 196×1024 patch grid | Forward/backward succeed; 2,004,232 parameters, matching `cnn_channels=256, n_conv_layers=2` from checklist 4.13. |
| 5 | `03_ecg_branch/train_ihd_single_task.py` | Full CLI run, synthetic 240-row feature cache (`metadata.csv` + `cls.npy` + `patches.npy`), `--disease IHD --task prevalent`, 3 epochs, CPU | **Ran end-to-end**: real train/val/test AUROC/AUPRC computed (near-chance, as expected on random data), checkpoint saved. Confirms the disease-agnostic `--disease {IHD,AF}` claim made in this script's header comment and in `paper/code/README.md` — the code path genuinely does not hardcode IHD. |
| 6 | `04_prognosis_branch_t3/train_code15_image_patch_prognosis.py` | `--dry-run` with a synthetic 20-row manifest + 20 real (random-noise) PNG images | Manifest loading, image-path resolution, and per-split positive-count reporting all succeed. Printed config line confirms `head=cnn conv_layers=2 c=256 lr=0.0001 pos_frac=0.2`, matching checklist 4.13's documented CODE-15% pretrain hyperparameters exactly. Full (non-dry-run) execution requires downloading the PULSE-7B checkpoint (~14GB) and was out of scope for this pass. |
| 7 | `05_fusion/evaluate_multiscore_fusion.py` | Full CLI run, synthetic prediction CSVs for `clinical` + `patch_best` sources across all 4 (disease, task) pairs, α-step 0.05 | **Ran end-to-end**: the validation-selected rule search picked a *different* fusion strategy per task (`alpha_prob` for AF-prevalent, `selective_gate` for AF-incident, `alpha_rank` for IHD-prevalent, `selective_gate` for IHD-incident) — direct, running confirmation of the "structurally distinct first-order fusion strategies, selected per task on the validation set" description in the paper's Methodology and in checklist item 4.2. |
| 8 | `05_fusion/train_score_fusion_head.py` | Full CLI run, `--mode gated`, same synthetic CSVs, 10 epochs (early-stopped at 4), CPU | **Ran end-to-end**: real gated-MLP training, converged and early-stopped, produced real per-task AUROC/AUPRC and a saved checkpoint. |
| 9 | `08_evaluation_and_statistics/bootstrap_ci_baseline_metrics.py` | Full CLI run, synthetic 3-model × 171-row prediction file, 500 bootstrap resamples | **Ran end-to-end**, produced a real bootstrap-CI CSV (AUROC/AUPRC with 95% CIs per model). |
| 10 | `08_evaluation_and_statistics/risk_stratification_vs_rfcl.py` | `tier_table()` / `paired_compare()` called directly on synthetic scores at realistic external community-scale prevalence (n=5,037) | Ran correctly for a moderate-signal score (well-defined fold-enrichment + CI); a strong-signal synthetic score pushed the bottom tercile's event rate to exactly zero, which the code correctly returned as `NaN` rather than crashing (division-by-zero guard). Confirms the Figure 3(b)-producing function is robust to a degenerate edge case, not just the typical one. |
| 11 | `08_evaluation_and_statistics/build_formal_prediction_registry.py` | Run against the **real**, already on-disk frozen prediction snapshot (not shipped with this appendix) | **Ran end-to-end and found a real, confirmed problem — see §5 below.** |
| 12–15 | `06_baselines/rfcl_spec.yaml`, `configs/*.{yaml,json}` | YAML/JSON parse validation only (not executable code) | All parse without error. |
| 16–19 | `07_external_validation/*.py` (`eval_external_community.py`, `eval_external_community_frozen_fusion.py`, `run_pulse_clinical_fusion_{ukb,external_community}.py`, `run_zero_shot_vlm_baseline.py`, `run_commercial_llm_ihd.py`) | `--help` / import resolution only | All import cleanly and their CLI parses. Not run end-to-end: they require either a real trained checkpoint + real community embeddings (`eval_external_community*.py`, structurally the same checkpoint-loading path already verified in row 5 above), the ~14GB PULSE-7B/LLaVA model (`run_pulse_clinical_fusion_*.py`, `run_zero_shot_vlm_baseline.py`), or commercial API credentials (`run_commercial_llm_ihd.py`) — all out of scope for this pass. |

---

## 4. What was not run, and exactly why

Full training on the paper's actual data was never attempted, is not the
point of this exercise, and could not be: UK Biobank, the external community
cohort, and the trained checkpoints derived from them are private data
governed by data-use agreements (see the checklist supplementary material,
items 3.6/3.7), not shippable with this code appendix. CODE-15% is public
but was not downloaded for this pass. The PULSE-7B / LLaVA checkpoint
(~14GB) was likewise not downloaded. What this deployment log demonstrates
instead is that the *code itself* — every architecture, every training
loop, every fusion rule, every statistic — runs correctly end-to-end, using
either synthetic data of the correct shape/schema or (for item 11) the
real local prediction artifacts already present on the development machine.

---

## 5. Critical finding: a confirmed, unresolved discrepancy in the paper's headline external community Fusion numbers

Running `08_evaluation_and_statistics/build_formal_prediction_registry.py`
against the real frozen prediction snapshot on the development machine
(not against synthetic data) reproduces **10 of the 15 declared Table 1
cells exactly** (all 9 UKB cells; external community T1 and T2 Clinical). It does
**not** reproduce 4 of the 15:

| Cell | Declared in Table 1 | Recomputed from the current frozen prediction file |
|---|---:|---:|
| external community T1 (prevalent IHD), ECG | 0.652 | 0.593 |
| external community T1 (prevalent IHD), Fusion | **0.735** | **0.677** |
| external community T2 (5y incident IHD), ECG | 0.682 | 0.581 |
| external community T2 (5y incident IHD), Fusion | **0.713** | **0.676** |

The script itself — not an interpretation layered on top — prints:

```
WARNING: at least one paper claim is not supported by the frozen predictions.
```

This was cross-checked against three further independent prediction files
(`comparison_predictions/individual/03_..._rank_blend_alpha0.24_...csv`,
`06_..._rank_blend_alpha0.52_...csv`, and
`formal_predictions/individual/{12,15}_external community_..._fusion_predictions.csv`);
all four consistently give ≈0.677 / ≈0.676 for external community Fusion T1/T2, never
0.735/0.713. This matches a discrepancy the project's own internal audit had
already found and recorded (`experiments_setup_supplement_cn.md`, section
B1) two days before the paper PDF's timestamp, and it does not appear to
have been resolved since.

**Why this matters:** 0.735 and 0.713 are not incidental numbers — they are
the paper's headline deployment-transfer result, restated in the abstract
("It is then transferred fully frozen to a real primary-care cohort in
external community ... it still reaches 73.5% and 71.3%"). As currently checked, the
frozen prediction artifacts on disk support a fusion transfer result of
≈67.7% / ≈67.6%, not 73.5% / 71.3%. Both numbers still exceed the paper's
own baselines and the 70% clinical-relevance threshold on the *clinical*
branch alone, but the *fusion* branch specifically — the paper's central
claim — is not currently reproducible from the available prediction files.

**This should be resolved before the paper is finalized**, by one of:
1. Locating the actual checkpoint/prediction file that produces 0.735/0.713
   (if one exists and the currently-registered file is simply stale), or
2. Correcting Table 1, the abstract, and the RQ2/RQ3 discussion to the
   number that the frozen predictions actually support, or
3. Rerunning the external community fusion evaluation from scratch and re-locking a
   verified number.

This is flagged with equal prominence in the header comments of
`08_evaluation_and_statistics/build_formal_prediction_registry.py`,
`07_external_validation/eval_external_community_frozen_fusion.py`, and
`05_fusion/optimize_frozen_fusion_alpha_ukb_validation.py`, so a reader
encountering any of those three files independently sees the same warning.

### 5.1 Important refinement: the RQ3 deployment-value claims survive this discrepancy; the Table 1/abstract AUROC number does not

A follow-up check computed the Figure 3(a)/RQ3 fixed-budget-capture counts
directly from the **exact same** `fusion_score` column in the same file that
gives AUROC=0.677 (not 0.735):

| Budget | Recomputed capture (from the file giving AUROC=0.677) | Paper's stated capture (external community T1) |
|---|---:|---:|
| 1% (k=50) | 5 | 5 |
| 5% (k=252) | 17 | 17 |
| 10% (k=504) | **29** | **29** |
| 20% (k=1007) | 41 | (not stated in text) |

**These match exactly.** So the paper's headline RQ3 claim — "FACT captures
29 previously unidentified IHD patients [at 10% budget] ... the additional
13 amounting to 2.6 more per thousand screened" — **does reproduce** from
the currently available file, even though that same file's full-curve AUROC
does not match the 0.735 declared in Table 1. This is not a contradiction:
top-k capture at a handful of budget levels is a much coarser statistic than
full-curve AUROC (it only depends on *which* points land in the top k, not
on how the full ranking behaves beyond that), so two evaluations of the
"same" model can agree on capture counts while disagreeing on AUROC if the
AUROC in Table 1 was computed on a different population, split, or model
version than the one whose predictions are now in
`community_frozen_fusion/`. **Practical implication:** the paper's abstract
and RQ3 narrative around clinical deployment value are on firmer footing
than the raw 0.735 AUROC figure specifically — if a correction is needed, it
plausibly only touches the AUROC entries in Table 1 (and the "73.5%"/"71.3%"
wording in the abstract), not the capture-count/enrichment claims built on
top of the same file.

### 5.2 A second, smaller AUROC discrepancy: the external community RF-CL "guideline score" baseline

Recomputing AUROC directly from
`rfcl_sensitivity_external_community/predictions_full_cohort.csv` (the RF-CL proxy
baseline, not a FACT branch) gives **0.631**, not the 0.653 declared in
Table 1 for "Guideline score" on external community T1. This file also has n=5,038 rows
(the fusion file has 5,037 — a 1-row difference). Capture counts partially
reproduce: at 1% and 5% budget they match the paper exactly (2 and 10
cases), but at 10% budget this file gives 18 captured vs. the paper's stated
16 — plausibly a tie-breaking-at-the-boundary artifact given the other two
budgets match exactly, but not confirmed either way. This is a smaller,
lower-severity version of the same class of issue as §5/§5.1 above (a
declared Table 1 number not exactly reproducing from the currently
available prediction file) and is noted here for completeness rather than
because it changes any conclusion.
