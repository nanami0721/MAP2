#!/usr/bin/env python3
"""Verified, explicit 2D3V MHD schema-2 -> schema-3 checkpoint conversion.

Original files stay read-only. Output retains the complete original manifest,
its SHA256 and original source/dependency identity in the restart origin chain.
"""
import argparse, hashlib, json, pathlib, shutil
import h5py
import numpy as np

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def canonical(j):
    return json.dumps(j,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
def convert(src,dst):
    src=pathlib.Path(src).resolve(); dst=pathlib.Path(dst).resolve()
    if dst.exists(): raise ValueError('destination must not exist')
    j=json.loads(src.read_text()); md=j['metadata']; c=md['config']
    if j['schema_version']!=2 or md['schema_version']!=2 or md['kind']!='checkpoint':
        raise ValueError('requires schema-2 checkpoint')
    if hashlib.sha256(canonical(md)).hexdigest()!=j['metadata_sha256']:
        raise ValueError('original metadata SHA256 mismatch')
    for k,v in md.items():
        if j.get(k)!=v: raise ValueError('original manifest/metadata mismatch: '+k)
    if c['ndim']!=2 or c['vector_components']!=3 or c['variables']!=['rho','mx','my','mz','E','Bz']:
        raise ValueError('only exact 2D3V MHD layout can migrate')
    if c['centering']['U']!='Cell' or c['centering']['BxFace']!='FaceX' or c['centering']['ByFace']!='FaceY':
        raise ValueError('old centering mismatch')
    ct={'hll_uct':'uct_hll','amrvac_uct_contact':'uct_contact'}.get(c['ct'],c['ct'])
    if ct not in ('uct_hll','uct_contact'): raise ValueError('unknown CT')
    nc={k:c[k] for k in ['ndim','global_shape','bounds','block_shape','physics','problem','gamma','cfl','shear_a','perturb_sigma','perturb_amplitude','perturb_kx','wave_direction','output_times','checkpoint_times','t_end','packs_per_rank','precision','reconstruction','riemann','time_integrator']}
    nc.update(ncomp=3,ct=ct,boundary=[c['boundary_x'],c['boundary_y'],'periodic'],velocity=c['velocity_initial'],magnetic=c['magnetic_initial'],pressure=c['pressure_initial'],perturb_z=0.0)
    fields=[dict(name=n,index=i,centering='Cell') for i,n in enumerate(['rho','mx','my','mz','E','Bz'])]+[dict(name='BxFace',centering='FaceX'),dict(name='ByFace',centering='FaceY')]
    origin=dict(migration='verified_schema2_to_schema3',manifest=str(src),manifest_sha256=sha(src),source_sha256=md['source_sha256'],dependency_sha256=md['dependency_sha256'],original_manifest=j)
    clock={k:md[k] for k in ['time','dt','nstep','rejected','retries','next_event']};clock['origin']=origin
    meta=dict(schema_version=3,kind='checkpoint',config=nc,fields=fields,source_sha256=md['source_sha256'],dependency_sha256=md['dependency_sha256'],clock=clock)
    nx,ny,_=c['global_shape']; bx,by,_=c['block_shape']; nbx=nx//bx; nby=ny//by
    arrays=[np.full((6,1,ny,nx),np.nan),np.full((1,1,ny,nx+1),np.nan),np.full((1,1,ny+1,nx),np.nan)]
    seen=set(); payload=[]
    for shard in j['shards']:
        rel=pathlib.Path(shard['file'])
        if rel.is_absolute() or '..' in rel.parts: raise ValueError('unsafe shard path')
        p=src.parent/rel
        if sha(p)!=shard['sha256'] or p.stat().st_size!=shard['bytes']: raise ValueError('old shard hash/bytes mismatch')
        ids=shard['blocks']
        with h5py.File(p,'r') as f:
            text=bytes(f['metadata_json'][:])
            if hashlib.sha256(text).hexdigest()!=j['metadata_sha256'] or json.loads(text)!=md: raise ValueError('embedded old metadata mismatch')
            if f['BlockId'].shape!=(len(ids),) or f['BlockId'][:].tolist()!=ids: raise ValueError('old BlockId mismatch')
            data=[]
            for name,shape in [('U',(len(ids),6,by,bx)),('BxFace',(len(ids),1,by,bx+1)),('ByFace',(len(ids),1,by+1,bx))]:
                if f[name].shape!=shape: raise ValueError('old field shape mismatch '+name)
                a=f[name][:]
                if not np.isfinite(a).all(): raise ValueError('nonfinite old field '+name)
                data.append(a[:,:,None,:,:])
        for b,ident in enumerate(ids):
            if ident in seen or not 0<=ident<nbx*nby: raise ValueError('duplicate/invalid old block')
            seen.add(ident); y=(ident//nbx)*by;x=(ident%nbx)*bx
            for f,a in enumerate(data):
                sy,sx=a.shape[-2:];dest=arrays[f][:,:,y:y+sy,x:x+sx];mask=np.isfinite(dest)
                if np.any(dest[mask]!=a[b][mask]): raise ValueError('old conflicting shared face')
                dest[:]=a[b]
        payload.append((ids,data))
    if len(seen)!=nbx*nby or any(not np.isfinite(a).all() for a in arrays): raise ValueError('old field/block coverage incomplete')
    for f,a in enumerate(arrays[1:]):
        axis=-1 if f==0 else -2
        if nc['boundary'][f]=='periodic' and not np.array_equal(np.take(a,0,axis),np.take(a,-1,axis)):
            raise ValueError('old periodic shared face mismatch')
    tmp=dst.with_name(dst.name+'.tmp')
    if tmp.exists(): raise ValueError('migration temporary destination exists')
    tmp.mkdir(parents=True); shards=[]
    try:
        for r,(ids,data) in enumerate(payload):
            file=f'rank_{r}.h5'
            with h5py.File(tmp/file,'x') as f:
                f.create_dataset('metadata',data=np.frombuffer(canonical(meta),dtype='u1'))
                f.create_dataset('block_ids',data=np.asarray(ids,dtype='<i4'))
                for name,a in zip(['U','BxFace','ByFace'],data):f.create_dataset(name,data=a.astype('<f8'))
            shards.append(dict(file=file,sha256=sha(tmp/file),block_ids=ids))
        out=dict(meta,shards=shards);(tmp/'manifest.json').write_text(json.dumps(out,indent=2)+'\n')
        tmp.rename(dst)
    except BaseException:
        # Keep failed temporary artifacts for diagnosis; never alter originals.
        raise
    return dict(original_manifest_sha256=sha(src),converted_manifest_sha256=sha(dst/'manifest.json'),blocks=len(seen),destination=str(dst))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args();print(json.dumps(convert(a.manifest,a.output),indent=2))
