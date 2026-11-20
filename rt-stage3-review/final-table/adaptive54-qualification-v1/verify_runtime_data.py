#!/usr/bin/env python3
"""Portable qualification-only binding of immutable opacity metadata variants.

This is an identity bridge, never an opacity numerical or production acceptance.
Original offline reports keep their original HDF SHA. No accepted ledger is made.
"""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def canonical(j):return hashlib.sha256(json.dumps(j,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def same_payload(original,runtime):
    import h5py
    with h5py.File(original) as a,h5py.File(runtime) as b:
        if set(a)!=set(b) or dict(a.attrs)!=dict(b.attrs):raise ValueError('HDF dataset/root attributes changed')
        ma=json.loads(bytes(a['metadata'][...]));mb=json.loads(bytes(b['metadata'][...]))
        if ma.pop('qualification_status')!='prototype_only' or mb.pop('qualification_status')!='parent_frozen_candidate' or ma!=mb:raise ValueError('only prototype→qualification metadata status may differ')
        rows=[]
        for name in sorted(set(a)-{'metadata'}):
            x,y=a[name],b[name]
            if not isinstance(x,h5py.Dataset) or not isinstance(y,h5py.Dataset) or x.dtype!=y.dtype or x.shape!=y.shape or dict(x.attrs)!=dict(y.attrs):raise ValueError('dataset dtype/shape/attributes changed '+name)
            xb,yb=x[...].tobytes(order='C'),y[...].tobytes(order='C')
            if xb!=yb:raise ValueError('numerical dataset bytes changed '+name)
            rows.append(dict(name=name,dtype=x.dtype.str,shape=list(x.shape),bytes_sha256=hashlib.sha256(xb).hexdigest(),bytes=len(xb)))
        return dict(all_numerical_datasets_bitwise_equal=True,all_other_metadata_equal=True,changed_metadata={'qualification_status':['prototype_only','parent_frozen_candidate']},datasets=rows,numerical_payload_sha256=canonical(rows)),mb

def verify(manifest,hashes_only=False):
    manifest=Path(manifest).resolve();j=read(manifest);base=manifest.parent
    if j.get('format')!='map.opacity.qualification_runtime_binding.v1' or j.get('opacity_qualification')!=1 or j.get('production_accepted') is not False or j.get('accepted_ledger') is not None:raise ValueError('qualification-only identity bridge cannot assert production acceptance')
    def locate(p):
        path=Path(p['path'])
        if path.is_absolute() or '..' in path.parts:raise ValueError('portable payload path must be relative below bundle')
        path=base/path
        if sha(path)!=p['sha256']:raise ValueError('portable file SHA mismatch '+str(path))
        return path
    for p in j['files'].values():locate(p)
    for p in j['physical_data'].values():locate(p)
    if not hashes_only:
        proof,meta=same_payload(locate(j['files']['offline_original']),locate(j['physical_data']['opacity_table']))
        if proof!=j['numerical_equality']:raise ValueError('runtime payload equality certificate changed')
        if (meta['identity']!=j['physical_identity'] or meta['identity']['eos_table_sha256']!=j['physical_data']['eos_table']['sha256'] or meta['identity']['continuum_model_sha256']!=canonical(read(locate(j['physical_data']['model_manifest']))) or meta['numerical_schema_sha256']!=j['physical_data']['numerical_schema']['sha256'] or meta['mixed_jet_protocol_sha256']!=j['physical_data']['mixed_protocol']['sha256']):raise ValueError('EOS/model/schema/protocol identity mismatch')
    return j

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='command',required=True)
    v=sp.add_parser('verify');v.add_argument('manifest',type=Path);v.add_argument('--hashes-only',action='store_true')
    a=sp.add_parser('prepare')
    for name in ['prototype','runtime','eos','offline-acceptance']:
        a.add_argument('--'+name,type=Path,required=True);a.add_argument('--'+name+'-sha256',required=True)
    a.add_argument('--source-root',type=Path,default=ROOT);a.add_argument('--out',type=Path,required=True)
    x=p.parse_args(argv)
    if x.command=='verify':j=verify(x.manifest,x.hashes_only);print(json.dumps(dict(status='portable_identity_verified_not_production_acceptance',table=j['physical_data']['opacity_table'],numerical_payload_sha256=j['numerical_equality']['numerical_payload_sha256'],hashes_only=x.hashes_only)));return
    if x.out.exists():raise ValueError('new immutable output directory required')
    for name in ['prototype','runtime','eos','offline_acceptance']:
        if sha(getattr(x,name))!=getattr(x,name+'_sha256'):raise ValueError('frozen input changed '+name)
    proof,meta=same_payload(x.prototype,x.runtime)
    if x.prototype_sha256 not in x.offline_acceptance.read_text():raise ValueError('external offline acceptance does not name original table SHA')
    x.out.mkdir(parents=True);files={}
    def copy(name,path,target):
        shutil.copyfile(path,x.out/target);pin=dict(path=target,sha256=sha(x.out/target));files[name]=pin;return pin
    physical=dict(opacity_table=copy('runtime_table',x.runtime,'opacity-qualification.h5'),eos_table=copy('eos_table',x.eos,'solar-potential-v3.h5'))
    copy('offline_original',x.prototype,'opacity-offline-original.h5');copy('offline_parent_decision',x.offline_acceptance,'OFFLINE_PARENT_ACCEPTANCE.md')
    for key,filename in [('model_manifest','continuum-model-c1-v1.json'),('numerical_schema','logbicubic-schema-v1.json'),('mixed_protocol','c1-mixed-protocol-v1.json')]:physical[key]=copy(key,x.source_root/'solver/data/opacity'/filename,filename)
    for filename in ['NORAD_NOTICE.txt','VAN_HOOF_LICENSE.txt']:copy(filename,x.source_root/'solver/data/opacity'/filename,filename)
    copy('verifier',Path(__file__),'verify_runtime_data.py')
    report=dict(format='map.opacity.qualification_runtime_binding.v1',status='qualification_only_runtime_identity_bound',opacity_qualification=1,production_accepted=False,accepted_ledger=None,physical_data=physical,physical_identity=meta['identity'],files=files,numerical_equality=proof,offline_acceptance_scope='External parent decision names original HDF SHA. This verifier establishes only exact numerical inheritance to runtime HDF; it grants no scientific acceptance.',promotion_policy='Qualification-only complete-endpoint/coupling evidence must pin this exact runtime SHA/source/input. Production requires separately reviewed coupled gates and external ledger naming exact runtime SHA/report; no circular or synthetic acceptance.',source_binding_policy='Offline historical generator/source identities remain unchanged. Each dynamic result separately pins actual native source/binary/input/table identity.')
    manifest=x.out/'RUNTIME_DATA.json';manifest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');verify(manifest)
    print(json.dumps(dict(manifest=str(manifest.resolve()),sha256=sha(manifest),runtime_sha256=physical['opacity_table']['sha256'],numerical_payload_sha256=proof['numerical_payload_sha256'])))
if __name__=='__main__':main()
