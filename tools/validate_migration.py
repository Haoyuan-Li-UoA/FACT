"""Small synthetic integration checks for archive restoration boundaries."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import io
import json
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('restore',Path(__file__).with_name('restore_private.py'))
RESTORE=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RESTORE)


def archive(directory, name, payloads):
    target=directory/(name+'.tar.gz')
    with tarfile.open(target,'w:gz') as tar:
        for path,data in payloads.items():
            info=tarfile.TarInfo(path);info.size=len(data)
            tar.addfile(info,io.BytesIO(data))
    with (directory/(name+'.files.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);writer.writeheader()
        writer.writerows({'path':p,'bytes':len(d),'sha256':hashlib.sha256(d).hexdigest()} for p,d in payloads.items())
    (directory/(name+'.tar.gz.sha256')).write_text(hashlib.sha256(target.read_bytes()).hexdigest()+'  '+target.name+'\n')
    return target


def main():
    (ROOT/'validation').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/'validation') as temp:
        temp=Path(temp);destination=temp/'checkout';destination.mkdir()
        normal=archive(temp,'normal',{'data/processed.txt':b'FACT synthetic migration check\n'})
        RESTORE.restore(normal,destination)
        RESTORE.restore(normal,destination)
        assert (destination/'data/processed.txt').read_bytes()==b'FACT synthetic migration check\n'
        (destination/'data/processed.txt').write_text('changed')
        try:RESTORE.restore(normal,destination)
        except RuntimeError:pass
        else:raise AssertionError('Overwrite guard did not reject modified data')
        malicious=archive(temp,'unsafe',{'../escape.txt':b'blocked'})
        try:RESTORE.restore(malicious,destination)
        except RuntimeError:pass
        else:raise AssertionError('Path traversal not rejected')
        assert not (temp/'escape.txt').exists()
        (destination/'provenance').mkdir()
        (destination/'provenance/source_files.csv').write_text('path\nmodule.py\n')
        (destination/'module.py').write_text('portable copy')
        old=archive(temp,'historical',{'module.py':b'historical source'})
        RESTORE.restore(old,destination)
        assert (destination/'module.py').read_text()=='portable copy'
        assert (destination/'migration_sources/original/module.py').read_bytes()==b'historical source'
    result={'payload_checksum':'passed','idempotent_restore':'passed','overwrite_guard':'passed',
            'path_traversal_guard':'passed','historical_source_preservation':'passed'}
    (ROOT/'validation/migration_restore_checks.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':
    main()
