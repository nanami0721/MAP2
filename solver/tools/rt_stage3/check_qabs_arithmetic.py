#!/usr/bin/env python3
"""Retain an actual-field Qabs corruption negative test without altering its source."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'scripts'))
from nd_metrics import assemble
import h5py
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error('choose a new evidence directory')
    assemble(a.manifest)  # Original weak-net-heating raw case must pass.
    a.out.mkdir(parents=True)
    m=json.loads(a.manifest.read_text());original=[]
    for shard in m['shards']:
        source=a.manifest.parent/shard['file'];target=a.out/shard['file'];shutil.copy2(source,target)
        original.append(dict(file=shard['file'],sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
    target=a.out/m['shards'][0]['file']
    with h5py.File(target,'r+') as f:
        r=f['radiation_diagnostics'];T=float(r[0,0,0,0,0]);chi=float(r[0,1,0,0,0])
        emission=4*np.pi*chi*(5.670374419e-5/np.pi*T**4)
        delta=4096*np.finfo(float).eps*emission
        r[0,3,0,0,0]=float(r[0,3,0,0,0])+delta
    for shard in m['shards']:shard['sha256']=hashlib.sha256((a.out/shard['file']).read_bytes()).hexdigest()
    bad=a.out/'manifest.json';bad.write_text(json.dumps(m,indent=2)+'\n')
    try:assemble(bad)
    except ValueError as error:
        if str(error)!='radiation Qabs diagnostic mismatch':raise
        rejection=str(error)
    else:raise ValueError('corrupted actual Qabs diagnostic was accepted')
    result=dict(status='pass',original_manifest=str(a.manifest.resolve()),original_shards=original,
                retained_corrupt_manifest=str(bad.resolve()),corruption_delta_cgs=delta,
                corruption_emission_eps=4096,rejection=rejection,
                note='The copied shard hash was intentionally refreshed so failure tests the numerical identity rather than only a file hash.')
    (a.out/'negative-test-result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
