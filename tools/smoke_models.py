"""Exercise released clinical and ECG architectures on synthetic CPU tensors."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import torch
    from modeling.ecdd.clinical_setmae import MissingAwareFeatureEncoder,ClinicalSetMAE,ClinicalClassifier
    from modeling.ecdd.patch_heads import build_patch_head
    torch.set_num_threads(2)
    torch.manual_seed(42)
    encoder=MissingAwareFeatureEncoder(6,d_model=32,n_heads=4,n_layers=1,dropout=0)
    values=torch.randn(2,6)
    observed=torch.tensor([[1,0,1,1,0,1],[1,1,0,1,1,0]],dtype=torch.float32)
    reconstruction,mask=ClinicalSetMAE(encoder)(values,observed)
    logits=ClinicalClassifier(encoder,dropout=0)(values,observed)
    assert reconstruction.shape==(2,6) and mask.shape==(2,6)
    assert logits.shape==(2,) and torch.isfinite(logits).all()
    head=build_patch_head('cnn',patch_dim=16,cnn_channels=16,n_conv_layers=2,mlp_hidden=16,n_diseases=2,n_onset_bins=5,dropout=0)
    output=head(torch.randn(2,16),torch.randn(2,576,16))
    assert output['prevalent_logits'].shape==(2,2)
    assert output['incident_logits'].shape==(2,2)
    assert output['onset_logits'].shape==(2,2,5)
    assert all(torch.isfinite(t).all() for t in output.values())
    (ROOT/'validation').mkdir(exist_ok=True)
    result={'clinical_missing_aware_forward':'passed','clinical_masked_reconstruction':'passed',
            'ecg_576_patch_cnn2_forward':'passed','device':'cpu','seed':42}
    (ROOT/'validation/synthetic_smoke.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':
    main()
