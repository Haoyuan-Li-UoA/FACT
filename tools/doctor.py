"""Inspect migration prerequisites without loading clinical records or model weights."""
from pathlib import Path
import importlib.util
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
CHECKS={
 'clean_chengdu':'community_data_clean/clinical_features.csv',
 'clean_ukb':'ukb_all/clinical_features_raw.csv',
 'ihd_predictions':'ecg-af-prognosis-AAAI-2027/experiments/results/formal_predictions/predictions.csv',
 'af_predictions':'ecg-af-prognosis-AAAI-2027/experiments/results/ukb_af_three_task_predictions/manifest.csv',
 'clinical_checkpoint':'ecg-image-modeling/outputs/models/clinical_setmae_multitask_allukb_mae_rawfeatures_no_label_impute/multitask_best.pt',
 'ecg_checkpoint':'ecg-image-modeling/outputs/models/ecg_patch_head_pulse_patch_cnn2_c256_lr1e4_pos20_lowq/best.pt',
 'prognosis_checkpoint':'ecg-image-modeling/outputs/code15_ukb_finetune/code15_ihd_5y_death_stratified_split/best.pt',
 'community_features':'ecg-image-modeling/outputs/features/community_external_val/summary.json',
 'historical_pulse_patch_lowq_cache':'ecg-image-modeling/outputs/features/pulse_patch_lowq/metadata.csv',
 'code15_rendered_images':'external_data/code15_images_lowq_5y_mortality/manifest.csv',
 'pulse_foundation':'external_data/model_cache/PULSE-7B/config.json',
}


def main():
    state={'python':sys.version.split()[0],
           'packages':{name:importlib.util.find_spec(name) is not None for name in ['numpy','pandas','sklearn','torch','transformers','yaml']},
           'files':{name:{'path':path,'present':(ROOT/path).exists()} for name,path in CHECKS.items()}}
    state['results_recalculation_ready']=all(state['files'][k]['present'] for k in ['ihd_predictions','af_predictions']) and all(state['packages'][k] for k in ['numpy','pandas','sklearn'])
    state['historical_training_inputs_complete']=all(v['present'] for v in state['files'].values())
    (ROOT/'validation').mkdir(exist_ok=True)
    (ROOT/'validation/doctor.json').write_text(json.dumps(state,indent=2))
    print(json.dumps(state,indent=2))


if __name__=='__main__':
    main()
