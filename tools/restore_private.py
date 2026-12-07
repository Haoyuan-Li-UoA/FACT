"""Restore trusted private archives into a fresh checkout, verifying payload hashes."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import tarfile

ROOT=Path(__file__).resolve().parents[1]


def file_hash(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):
            digest.update(chunk)
    return digest.hexdigest()


def restore(archive, root):
    name=archive.name.removesuffix('.tar.gz')
    manifest=archive.with_name(name+'.files.csv')
    checksum=archive.with_name(archive.name+'.sha256')
    if not manifest.exists() or not checksum.exists():
        raise RuntimeError('Missing manifest or archive checksum: '+archive.name)
    expected=checksum.read_text().split()[0]
    if file_hash(archive)!=expected:
        raise RuntimeError('Archive checksum mismatch: '+archive.name)
    with manifest.open(newline='') as f:
        entries={r['path']:r for r in csv.DictReader(f)}
    public_sources=set()
    release_manifest=root/'provenance/source_files.csv'
    if release_manifest.exists():
        with release_manifest.open(newline='') as f:
            public_sources={r['path'] for r in csv.DictReader(f)}
    count=0
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            destination=(root/member.name).resolve()
            if not destination.is_relative_to(root.resolve()) or not member.isfile() or member.name not in entries:
                raise RuntimeError('Unsafe or unregistered archive member')
            record=entries.pop(member.name)
            if destination.exists():
                if destination.is_file() and file_hash(destination)==record['sha256']:
                    count+=1
                    continue
                if member.name in public_sources:
                    # Public copies contain documented portability repairs. Preserve
                    # the historical original separately instead of overwriting them.
                    destination=root/'migration_sources/original'/member.name
                    if destination.exists():
                        if destination.is_file() and file_hash(destination)==record['sha256']:
                            count+=1;continue
                        raise RuntimeError('Historical source destination differs: '+member.name)
                else:
                    raise RuntimeError('Refusing to overwrite different existing file: '+member.name)
            destination.parent.mkdir(parents=True,exist_ok=True)
            digest=hashlib.sha256()
            with tar.extractfile(member) as source, destination.open('xb') as target:
                os.chmod(destination,0o600)
                for chunk in iter(lambda:source.read(8*1024**2),b''):
                    digest.update(chunk);target.write(chunk)
            if digest.hexdigest()!=record['sha256']:
                raise RuntimeError('Restored payload checksum mismatch: '+member.name)
            count+=1
    if entries:
        raise RuntimeError('Archive missing registered files')
    print(json.dumps({'archive':archive.name,'restored_or_verified_files':count}),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--archive-dir',type=Path,required=True)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--only',nargs='*',help='Archive stems, e.g. chengdu_clean ukb_clean fact_results_models')
    p.add_argument('--with-model-assets',action='store_true',help='Also copy and verify model_assets/ from the private delivery directory.')
    args=p.parse_args()
    archives=sorted(args.archive_dir.glob('*.tar.gz'))
    if args.only:
        archives=[a for a in archives if a.name.removesuffix('.tar.gz') in args.only]
    if not archives:
        raise RuntimeError('No selected archives')
    args.root.mkdir(parents=True,exist_ok=True)
    for archive in archives:
        restore(archive,args.root)
    if args.with_model_assets:
        manifest=args.archive_dir/'model_assets.files.csv'
        with manifest.open(newline='') as f:
            entries=list(csv.DictReader(f))
        for record in entries:
            source=(args.archive_dir/'model_assets'/record['path']).resolve()
            destination=(args.root/'external_data/model_cache'/record['path']).resolve()
            if not source.is_relative_to((args.archive_dir/'model_assets').resolve()) or not destination.is_relative_to(args.root.resolve()):
                raise RuntimeError('Unsafe model asset path')
            if file_hash(source)!=record['sha256']:
                raise RuntimeError('Model asset hash mismatch')
            if destination.exists():
                if file_hash(destination)!=record['sha256']:
                    raise RuntimeError('Refusing to overwrite different model asset')
                continue
            destination.parent.mkdir(parents=True,exist_ok=True)
            with source.open('rb') as src,destination.open('xb') as target:
                os.chmod(destination,0o600)
                for chunk in iter(lambda:src.read(8*1024**2),b''):target.write(chunk)
            if file_hash(destination)!=record['sha256']:
                raise RuntimeError('Copied model asset hash mismatch')
        print(json.dumps({'verified_model_assets':len(entries)}))


if __name__=='__main__':
    main()
