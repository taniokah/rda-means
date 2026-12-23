"""Verify the source archive and extract it into a new working directory."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

root=Path(__file__).resolve().parent
digests={name:sha for sha,name in (line.split('  ',1) for line in (root/'SHA256SUMS').read_text().splitlines())}
def check(data, expected, name):
    if hashlib.sha256(data).hexdigest()!=expected:
        raise RuntimeError('Checksum mismatch for '+name)
def unpack(stage, dest):
    name='protocols/'+stage+'.zip'
    path=root/name
    check(path.read_bytes(),digests[name],name)
    with zipfile.ZipFile(path) as z:
        if z.testzip():
            raise RuntimeError('Damaged ZIP')
        if 'SHA256SUMS' in z.namelist():
            for line in z.read('SHA256SUMS').decode().splitlines():
                sha,f=line.split('  ',1)
                check(z.read(f),sha,f)
        if 'protocol.json' in z.namelist():
            for f,h in json.loads(z.read('protocol.json')).get('hashes',{}).items():
                check(z.read(f),h,f)
        dest.mkdir(parents=True,exist_ok=False)
        z.extractall(dest)
    print(stage,'verified and extracted to',dest)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=[Path(k).stem for k in digests if k.endswith('.zip')])
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    unpack(a.stage,a.out)
