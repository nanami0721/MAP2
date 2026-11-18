#!/usr/bin/env python3
"""Turn immutable failed normal-stage material into an exact static RT v2 replay."""
import argparse,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
import h5py,numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error('preserve existing evidence; choose a fresh output directory')
    m=json.loads(a.manifest.read_text());T=chi=seen=None;meta=None
    for sh in m['shards']:
        path=a.manifest.parent/sh['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sh['sha256']:raise ValueError('failed medium shard SHA mismatch')
        with h5py.File(path) as f:
            current=json.loads(bytes(f['metadata'][:]))
            if meta is None:
                meta=current;count=int(np.prod(meta['augmented_shape']));T=np.full(count,np.nan);chi=np.full(count,np.nan);seen=np.zeros(count,int)
            ids=f['global_node_ids'][:].astype(int);T[ids]=f['T'][:];chi[ids]=f['chi'][:];seen[ids]+=1
    if np.any(seen!=1) or not np.isfinite(T).all() or not np.isfinite(chi).all():raise ValueError('failed medium ownership invalid')
    c=meta['config'];D=c['ndim'];n=meta['augmented_shape'];shape=(1,*n[::-1]);a.out.mkdir(parents=True)
    medium=a.out/'medium.h5'
    with h5py.File(medium,'w') as f:
        f['T']=T.reshape(shape);f['chi']=chi.reshape(shape)
        B=5.670374419e-5/np.pi*T*T*T*T
        f['boundary']=np.broadcast_to(B.reshape(shape),(24,*shape)).copy()
    config=dict(format='map.rt.input.v2',ndim=D,ncomp=c['ncomp'],shape=meta['shape'][:D],block_shape=meta['block_shape'][:D],
                lower_cm=meta['lower_cm'][:D],upper_cm=meta['upper_cm'][:D],periodic_axes=meta['periodic_axes'][:D],
                packs_per_rank=c['packs_per_rank'],angle_batch_size=3,
                output_intensity=True,shared_face_heating=True,quadrature=dict(rule=c['radiation']['quadrature']),
                periodic_relative_tolerance=1e-10,periodic_max_matvec=1000,medium_h5=str(medium.resolve()))
    if not all(config['periodic_axes']):raise ValueError('this exact replay helper currently requires all-periodic stages')
    if config['quadrature']['rule']!='LSE_S4':raise ValueError('this replay helper currently pins the24-angle LSE_S4 boundary shape')
    (a.out/'input.json').write_text(json.dumps(config,indent=2)+'\n')
    (a.out/'replay-receipt.json').write_text(json.dumps(dict(source_manifest=str(a.manifest.resolve()),source_manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),medium_sha256=hashlib.sha256(medium.read_bytes()).hexdigest(),copied_fields='bit-identical T and chi by global node ID; no analytic reinitialization',status='static_replay_input_only'),indent=2)+'\n')
    print(a.out/'input.json')


if __name__=='__main__':main()
