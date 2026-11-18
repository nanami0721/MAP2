#!/usr/bin/env python3
"""Reject coherent stale accepted RT diagnostics against unchanged actual Solar U."""
import argparse,hashlib,json,os,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'scripts'))
from nd_metrics import assemble
import h5py


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--initial-manifest',type=Path,required=True);p.add_argument('--final-manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error('preserve existing evidence; choose a fresh output directory')
    assemble(a.initial_manifest);assemble(a.final_manifest)
    initial=json.loads(a.initial_manifest.read_text());final=json.loads(a.final_manifest.read_text())
    for key in ['global_shape','block_shape','eos_table_sha256','unit_density','unit_velocity']:
        if initial['config'][key]!=final['config'][key]:raise ValueError('stale-RT fixture shape/EOS identity mismatch')
    if final['config']['eos']!='solar_free_energy_table':raise ValueError('this fixture exercises production Solar EOS validation')
    blocks={}
    for sh in initial['shards']:
        path=a.initial_manifest.parent/sh['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sh['sha256']:raise ValueError('initial shard hash mismatch')
        with h5py.File(path) as f:
            for k,bid in enumerate(f['block_ids'][:]):blocks[int(bid)]=f['radiation_diagnostics'][k]
    a.out.mkdir(parents=True)
    for sh in final['shards']:
        path=a.final_manifest.parent/sh['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sh['sha256']:raise ValueError('final shard hash mismatch')
        copy=a.out/sh['file'];shutil.copy2(path,copy)
        with h5py.File(copy,'r+') as f:
            for k,bid in enumerate(f['block_ids'][:]):f['radiation_diagnostics'][k]=blocks[int(bid)]
        sh['sha256']=hashlib.sha256(copy.read_bytes()).hexdigest()
    bad=a.out/'manifest.json';bad.write_text(json.dumps(final,indent=2)+'\n')
    try:assemble(bad)
    except ValueError as error:
        if str(error)!='radiation T does not match accepted energy':raise
        rejection=str(error)
    else:raise ValueError('coherent stale Solar RT diagnostics were accepted')
    result=dict(status='pass',initial_source_manifest=str(a.initial_manifest.resolve()),final_source_manifest=str(a.final_manifest.resolve()),retained_corrupt_manifest=str(bad.resolve()),rejection=rejection,mutation='Copied all initial RT diagnostic columns by global block ID into final shard; actual final U/B and final metadata remain intact. Copied hashes intentionally refreshed so test reaches the EOS energy-consistency check.')
    (a.out/'negative-test-result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
