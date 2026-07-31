# Code Appendix — AAAI 2027, "Facing the FACTs for Primary Cardiac Care"

This directory is a curated code appendix for the Reproducibility Checklist
(see `../reproducibility_checklist_supplementary_material.md`). Every file
here is copied unmodified except for (a) a header comment block added at the
top stating which paper equation/table/figure it corresponds to, and (b) five
files that had a hardcoded local filesystem path anonymized to an environment
variable or a `<PLACEHOLDER>` (flagged individually below).

## This code has actually been deployed and run — see `DEPLOYMENT.md`

A fresh conda environment was created from scratch, dependencies were pinned
and installed, and every component in this appendix was either run
end-to-end on synthetic data of the correct shape/schema, or exercised at
the import/CLI level. Two real bugs surfaced by relocating the code into
this appendix (a broken `modeling.*` import path, an unconstrained
transitive dependency silently upgrading `torch`) were found and fixed.
`DEPLOYMENT.md` is the full log: exact commands, exact output, and a
results table per component. `requirements.txt` is the exact `pip freeze`
of the verified environment.

**One finding from that deployment pass needs the authors' attention before
submission:** running `08_evaluation_and_statistics/
build_formal_prediction_registry.py` against the real frozen prediction
files (already on the development machine, not shipped here) shows that
Table 1's headline external community Fusion numbers — 0.735 (T1) and 0.713 (T2),
restated in the abstract — do **not** reproduce from any currently
available prediction file; all of them consistently give ≈0.677/≈0.676
instead. The registry script itself prints a warning to this effect. See
`DEPLOYMENT.md`, §5, for the full evidence trail.

## Scope: what is and is not included

This is **not** a full mirror of the project's research repository. It only
includes code that corresponds to a result actually shown in the submitted
9-page paper (Table 1, Table 2, Table 3, Figure 1–3, or the RQ1–RQ3 text).
During development, several additional analyses were explored and are
documented in the project's internal notes but are **not** part of the
submitted paper text — these were deliberately left out of this appendix
rather than presented as if they were paper content:

- Calibration (Brier score / ECE / O-E ratio) and decision-curve analysis
- NRI / IDI reclassification metrics
- A China-PAR baseline comparison
- Commercial multimodal LLM (Claude / Gemini / GPT) zero-shot baselines
- An earlier AF→heart-failure signal-domain distillation pipeline, since
  superseded by the PULSE-image pipeline that actually produced Table 3

(`08_evaluation_and_statistics/run_social_impact_experiments.py` is a partial
exception: it computes both the published fixed-budget-capture curve *and*
the unpublished calibration/DCA analysis in one script. It is included
because of the former, with the latter flagged in its header comment.)

## Directory structure and paper mapping

| Folder | Contents | Paper mapping |
|---|---|---|
| `01_preprocessing/` | ECG image rendering pipeline | Experimental Setup (ecg-image-kit rendering); Checklist 4.3 |
| `02_clinical_branch/` | Set-MAE architecture + training | FACT-Clinical, Methodology; Table 1/3 Clinical columns |
| `03_ecg_branch/` | PULSE patch-head ("CNN2") architecture + training | FACT-ECG, Methodology; Table 1/3 ECG columns (T1/T2, both diseases) |
| `04_prognosis_branch_t3/` | CODE-15%→UKB two-stage prognosis transfer | FACT-ECG prognosis branch E_ecg^prog; UKB T3 row of Table 1 |
| `05_fusion/` | Score-level fusion (first-order bank + meta-learner + gated MLP) | FACT-Fusion, Methodology; Fusion columns of Table 1/3 |
| `06_baselines/` | RF-CL guideline-score specification | Table 1 "Guideline score" row, T1 column |
| `07_external_validation/` | external community frozen inference; PULSE-7B zero-shot baseline (`run_zero_shot_vlm_baseline.py`, plus its structural dependencies `run_commercial_llm_ihd.py` and the UKB/external community clinical+ECG mode drivers) | RQ2 (Table 1 external community rows); Table 1/Figure 3 "PULSE-7B" rows |
| `08_evaluation_and_statistics/` | Prediction registry, bootstrap CI, risk enrichment | Table 1 provenance; Figure 3(b); Checklist 4.10–4.12 |
| `configs/` | Shared pipeline configuration | Data-split and architecture defaults referenced throughout |
| `../modeling/` (one level up, sibling of `code/`) | `modeling.ecdd.*` / `modeling.scripts.*` package shim | Required by several `03_ecg_branch/`/`04_prognosis_branch_t3/`/`07_external_validation/` scripts that import this exact module path; see `DEPLOYMENT.md` §2 for why it exists and how it's built (symlinks back into `code/` plus three small supporting modules). |

Two files in `07_external_validation/` — `run_commercial_llm_ihd.py` and
`run_zero_shot_vlm_baseline.py` — are included only because
`run_pulse_clinical_fusion_ukb.py`/`run_pulse_clinical_fusion_external_community.py`
import shared helper functions from them; their own headline outputs
(commercial LLM baselines) are excluded from this paper per the Scope rules
below. See their own header comments for the exact distinction.

## The AF experiment (Table 3 / supplementary Appendix A) reuses this same code

There is no separate "AF" code tree. The paper's Table 3 ("Generality beyond
IHD") is produced by retraining the exact same architecture on AF labels
instead of IHD labels:

- `03_ecg_branch/train_ihd_single_task.py` is disease-agnostic (`--disease
  {IHD,AF}`, reading `years_to_{disease}`), so it is used unchanged for the
  AF-T1/T2 ECG columns.
- `05_fusion/evaluate_multiscore_fusion.py` and
  `05_fusion/train_score_fusion_head.py` both declare
  `TASKS = [("AF","prevalent"), ("AF","incident"), ("IHD","prevalent"),
  ("IHD","incident")]` explicitly — AF and IHD are fused through the same
  code path, side by side, not a forked copy.
- The AF-T3 (AF→heart-failure) branch is described as reusing the frozen
  prognosis-adapted PULSE representation from `04_prognosis_branch_t3/`; the
  exact script invocation for that specific checkpoint was not independently
  re-verified for this appendix (see the reproducibility-checklist
  supplementary material, Appendix A.7, for what was and was not confirmed).
- Unlike IHD, the AF experiment does not yet have an equivalent to
  `08_evaluation_and_statistics/build_formal_prediction_registry.py`
  (a SHA-256-checksummed provenance registry). This gap is disclosed in
  Appendix A of the supplementary material and should be closed before the
  repository is de-anonymized and released.

## Anonymized paths

Several files in this directory had hardcoded development filesystem paths
or project names. They now use an environment variable with a relative
default, or neutral placeholders, so the code is runnable from a repository
checkout without exposing the original path:

| File | Replaced with |
|---|---|
| `01_preprocessing/ecg_image_rendering.py` | `FACT_EXTERNAL_DATA_ROOT` env var (relative default) |
| `04_prognosis_branch_t3/train_code15_image_patch_prognosis.py` | `FACT_EXTERNAL_DATA_ROOT` env var (relative default) |
| `08_evaluation_and_statistics/risk_stratification_vs_rfcl.py` | `FACT_RESULTS_ROOT` env var (relative default) |
| `configs/default.yaml` | `<PROJECT_ROOT>` / `<EXTERNAL_DATA_ROOT>` placeholders and neutral relative paths |

Three further files with the same issue (a China-PAR evaluation script, an
NRI/IDI script, a calibration/DCA figure script) were sanitized during the
same pass but subsequently excluded from this directory entirely under the
Scope rules above; they are not present here.

## License

New code in this appendix will be released under the MIT License upon
publication. Frozen third-party components it depends on (not included here)
retain their own licenses: PULSE / LLaVA — Apache License 2.0; ecg-image-kit —
BSD 3-Clause License. See Checklist item 4.5 in the supplementary material for
details.
