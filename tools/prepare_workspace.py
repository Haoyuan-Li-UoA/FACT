"""Resolve release path placeholders inside this checkout after migration."""
from pathlib import Path
import argparse
import json
import os
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SUFFIXES = {'.py', '.sh', '.yaml', '.yml', '.json', '.toml', '.cfg', '.ini', '.txt'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--relocate-private', action='store_true', help='Also rewrite old-host paths in restored text manifests and run configs.')
    args = parser.parse_args()
    replacements = [
        ('__FACT_ROOT__', str(ROOT)),
        ('__FACT_HOME__', str(Path.home())),
        ('<PROJECT_ROOT>', str(ROOT)),
        ('<EXTERNAL_DATA_ROOT>', str(ROOT/'external_data')),
    ]
    # Build old paths from pieces so preparing this script cannot erase its own rules.
    if args.relocate_private:
        old = '/home/' + 'hli962/project/' + 'Peng_Thesis'
        replacements += [(old+'_external_data', str(ROOT/'external_data')),
                         (old, str(ROOT))]
    updated = []
    for base, dirs, names in os.walk(ROOT, followlinks=False):
        dirs[:] = [d for d in dirs if d not in {'.git','.venv','__pycache__','validation','private'} and not d.startswith('.venv')]
        for name in names:
            path = Path(base)/name
            if path.resolve() == Path(__file__).resolve() or path.is_symlink():
                continue
            private = any(p in path.relative_to(ROOT).parts for p in ['outputs','ukb_all','ukb_clincial_data_clean','community_data_clean','experiments'])
            allowed = path.suffix in SOURCE_SUFFIXES or (args.relocate_private and path.suffix == '.csv')
            if not allowed or (private and not args.relocate_private and 'outputs' in path.parts):
                continue
            # Streaming keeps even large private CSV relocation memory-bounded.
            temp_path = None
            changed = False
            try:
                with path.open('r', encoding='utf-8', newline='') as source:
                    with tempfile.NamedTemporaryFile('w', encoding='utf-8', newline='', dir=path.parent, delete=False) as target:
                        temp_path = Path(target.name)
                        for line in source:
                            replacement=line
                            for before, after in replacements:
                                replacement = replacement.replace(before, after)
                            changed |= replacement != line
                            target.write(replacement)
                if changed:
                    os.chmod(temp_path, path.stat().st_mode & 0o777)
                    temp_path.replace(path)
                    updated.append(str(path.relative_to(ROOT)))
                else:
                    temp_path.unlink()
            except UnicodeDecodeError:
                if temp_path and temp_path.exists():
                    temp_path.unlink()
    alias = ROOT/'modeling'
    if not alias.exists() and not alias.is_symlink():
        alias.symlink_to('ecg-image-modeling', target_is_directory=True)
    elif alias.is_symlink() and alias.resolve() != (ROOT/'ecg-image-modeling').resolve():
        raise RuntimeError('Existing modeling symlink points elsewhere')
    for folder in ['external_data','validation','runs']:
        (ROOT/folder).mkdir(exist_ok=True)
    pulse_config=ROOT/'external_data/model_cache/PULSE-7B/config.json'
    if pulse_config.exists():
        obj=json.loads(pulse_config.read_text())
        if 'mm_vision_tower' in obj:
            obj['mm_vision_tower']=str(ROOT/'external_data/model_cache/CLIP')
            pulse_config.write_text(json.dumps(obj,indent=2))
    (ROOT/'validation/relocation.json').write_text(json.dumps({'files_updated':updated,'root':str(ROOT)},indent=2))
    print(json.dumps({'files_relocated':len(updated),'root':str(ROOT)}))


if __name__=='__main__':
    main()
