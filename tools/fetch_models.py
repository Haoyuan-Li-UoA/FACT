"""Download public model snapshots into the project; no credentials are stored."""
from pathlib import Path
import argparse
import json

ROOT=Path(__file__).resolve().parents[1]
MODELS={
 'pulse':('PULSE-ECG/PULSE-7B','3b497b425ade2717f76ba0b14202823b83668011','PULSE-7B'),
 'clip':('openai/clip-vit-large-patch14-336','ce19dc912ca5cd21c8a653c79e251e808ccabcd1','CLIP'),
 'qwen':('Qwen/Qwen2.5-VL-3B-Instruct','66285546d2b821cf421d4f5eb2576359d3770cd3','Qwen2.5-VL-3B-Instruct'),
}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',nargs='+',choices=MODELS,default=['pulse','clip'])
    p.add_argument('--list',action='store_true',help='Show fixed revisions without downloading.')
    args=p.parse_args()
    selected={name:{'repo_id':MODELS[name][0],'revision':MODELS[name][1],
                    'destination':str(ROOT/'external_data/model_cache'/MODELS[name][2])} for name in args.models}
    if args.list:
        print(json.dumps(selected,indent=2));return
    from huggingface_hub import snapshot_download
    for obj in selected.values():
        snapshot_download(repo_id=obj['repo_id'],revision=obj['revision'],local_dir=obj['destination'])
    (ROOT/'validation').mkdir(exist_ok=True)
    (ROOT/'validation/public_model_downloads.json').write_text(json.dumps(selected,indent=2))
    print(json.dumps({'downloaded_models':list(selected)}))


if __name__=='__main__':
    main()
