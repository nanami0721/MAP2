#!/usr/bin/env python3
"""Metadata/reference integrity controls; no native thermal matrix is run."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
spec=importlib.util.spec_from_file_location('real_thermal_tested',ROOT/'solver/tools/rt_stage3/real_thermal_audit.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
np=m.np
PLAN=ROOT/'docs/RT_STAGE3_QUALIFICATION_PLAN.json'
CASES=next(g for g in m.read(PLAN)['groups'] if g['id']=='real_EOS_thermal')['cases']
SOURCE='f'*64


def fixture(d,case):
    run=d/case['id'];run.mkdir();eospath=d/'EOS.h5';opacitypath=d/'opacity.h5'
    eospath.write_bytes(b'pinned EOS fixture');opacitypath.write_bytes(b'pinned opacity fixture')
    binary=d/'native/map_solver';binary.parent.mkdir(exist_ok=True);binary.write_bytes(b'native binary identity fixture')
    receipt=binary.parent/'build_parameters.json';receipt.write_text(json.dumps(dict(source_sha256=SOURCE,binary_sha256=m.sha(binary),ndim=1,ncomp=1)))
    identity=dict(atomic_sha256='a'*64,abundance_sha256='b'*64,energy_zero='specified physical zero')
    eos=types.SimpleNamespace(meta=dict(identity=identity));model='c'*64
    opacity=types.SimpleNamespace(metadata=dict(identity=dict(eos_table_sha256=m.sha(eospath),continuum_model_sha256=model)))
    inp=d/(case['id']+'.ini');given=dict(eos='solar_free_energy_table',physics='euler',problem='radiation_thermal',unit_density=case['rho_cgs'],radiation_density=1,
        unit_length=case['domain_cm'],unit_velocity=1e6,radiation_fixed_dt=case['fixed_dt_seconds']/100,t_end=.002,radiation_batch=3,eos_table_sha256=m.sha(eospath),opacity_table_sha256=m.sha(opacitypath),opacity_model_sha256=model,opacity_mean=case['mean'],radiation_audit='stages')
    inp.write_text(''.join(f'{k}={v}\n' for k,v in given.items()))
    cfg=dict(ndim=1,ncomp=1,packs_per_rank=2,global_shape=[4,1,1],block_shape=[2,1,1],eos='solar_free_energy_table',physics='euler',problem='radiation_thermal',
        eos_table_sha256=m.sha(eospath),**{'eos_'+k:v for k,v in identity.items()},unit_density=case['rho_cgs'],unit_length=case['domain_cm'],unit_velocity=1e6,
        bounds=[0,1,0,1,0,1],perturb_amplitude=0,velocity=[0,0,0],radiation=dict(opacity_table_sha256=m.sha(opacitypath),opacity_model_sha256=model,
            opacity_mean=case['mean'],mode='thermal_only',boundary='fixed_blackbody',quadrature='LSE_S4',initial_temperature=6000.,initial_density=1.,boundary_temperature=4000.,
            fixed_dt=case['fixed_dt_seconds']/100,wave_mode=0))
    count=round(case['physical_endpoint_seconds']/case['fixed_dt_seconds'])
    summary=dict(input_sha256=m.sha(inp),source_sha256=SOURCE,build=dict(source_sha256=SOURCE),binary_sha256=m.sha(binary),
        command=[str(binary),'--input',str(inp),'--run-dir',str(run)],config=cfg,time=.002,nstep=count,new_accepted_steps=count,retry_count=0,rejected_attempts=0)
    (run/'run_summary.json').write_text(json.dumps(summary))
    books=[dict(step=i+1,attempt=0,dt_seconds=case['fixed_dt_seconds'],time_end=(i+1)*case['fixed_dt_seconds']/100,stages=[dict(attempt=0,stage=0,state_version=i),dict(attempt=0,stage=1,state_version=i)]) for i in range(count)]
    (run/'radiation_steps.jsonl').write_text(''.join(json.dumps(q)+'\n' for q in books))
    return dict(id=case['id'],run=str(run),input=m.pin(inp)),eos,opacity,eospath,opacitypath


class Integrity(unittest.TestCase):
    def test_duplicate_sixth_ID_and_reused_directory_rejected(self):
        rows=[dict(id=c['id'],run='/raw/'+str(i)) for i,c in enumerate(CASES)]
        m.run_records(rows,CASES)
        bad=copy.deepcopy(rows);bad[-1]['id']=bad[0]['id']
        with self.assertRaises(ValueError):m.run_records(bad,CASES)
        bad=copy.deepcopy(rows);bad[-1]['run']=bad[0]['run']
        with self.assertRaises(ValueError):m.run_records(bad,CASES)

    def test_full_physical_cache_tuple(self):
        data=dict(EOS='a',opacity='b',model='c');base=CASES[0];key=m.physical_key(base,data)
        for field,value in [('rho_cgs',2e-7),('shape',[8]),('domain_cm',2e8),('T_initial_K',6100),('T_bath_K',4100),('physical_endpoint_seconds',.3),('mean','rosseland')]:
            c=copy.deepcopy(base);c[field]=value;self.assertNotEqual(key,m.physical_key(c,data))
        for field in data:
            changed=dict(data);changed[field]='different';self.assertNotEqual(key,m.physical_key(base,changed))
        c=copy.deepcopy(base);c['fixed_dt_seconds']/=2;self.assertEqual(key,m.physical_key(c,data))

    def test_exact_metadata_and_binary_pins(self):
        with tempfile.TemporaryDirectory() as directory:
            row,eos,op,ep,pp=fixture(Path(directory),CASES[0]);summary,pins,ids=m.run_identity(CASES[0],row,SOURCE,eos,op,ep,pp)
            self.assertEqual(len(pins),5);self.assertEqual(ids['eos_table_sha256'],m.sha(ep));self.assertEqual(summary['retry_count'],0)

    def test_metadata_corruptions_rejected(self):
        for field in ['source','input','binary','EOS','opacity','model','mean','endpoint','steps','retry','rejected','dt','step_clock','attempt','step_id','empty_book']:
            with self.subTest(field=field),tempfile.TemporaryDirectory() as directory:
                row,eos,op,ep,pp=fixture(Path(directory),CASES[0]);run=Path(row['run']);p=run/'run_summary.json';s=m.read(p)
                if field=='source':s['source_sha256']='0'*64
                if field=='input':s['input_sha256']='0'*64
                if field=='binary':s['binary_sha256']='0'*64
                if field=='EOS':s['config']['eos_table_sha256']='0'*64
                if field=='opacity':s['config']['radiation']['opacity_table_sha256']='0'*64
                if field=='model':s['config']['radiation']['opacity_model_sha256']='0'*64
                if field=='mean':s['config']['radiation']['opacity_mean']='rosseland'
                if field=='endpoint':s['time']*=2
                if field=='steps':s['nstep']-=1
                if field=='retry':s['retry_count']=1
                if field=='rejected':s['rejected_attempts']=1
                p.write_text(json.dumps(s));bookpath=run/'radiation_steps.jsonl';books=[json.loads(x) for x in bookpath.read_text().splitlines()]
                if field=='dt':books[0]['dt_seconds']*=2
                if field=='step_clock':books[0]['time_end']*=2
                if field=='attempt':books[0]['stages'][0]['attempt']=1
                if field=='step_id':books[0]['step']=0
                if field=='empty_book':books=[]
                bookpath.write_text(''.join(json.dumps(q)+'\n' for q in books))
                with self.assertRaises(ValueError):m.run_identity(CASES[0],row,SOURCE,eos,op,ep,pp)

    def test_shape_finite_and_positive_arrays(self):
        for value in [np.ones((4,1)),np.ones(1),np.array([1,1,float('nan'),1]),np.zeros(4),np.array([1,1,float('inf'),1])]:
            with self.assertRaises(ValueError):m.positive_array(value,4,'T')

    def test_qualify_reference_unresolved_and_resolved_thresholds(self):
        for resolved in [False,True]:
            with self.subTest(resolved=resolved),tempfile.TemporaryDirectory() as directory:
                d=Path(directory);rows=[]
                for case in CASES:
                    row,eos,op,ep,pp=fixture(d,case);rows.append(row)
                runs=d/'runs.json';runs.write_text(json.dumps(rows));output=d/'report.json'
                def ref(case,eos,op,steps):return np.full(4,6000.+(.001 if steps==4 and not resolved else 0))
                def actual(run,*args):
                    index=int(Path(run).name[-1]);return np.full(4,6000.+4e-4/4**index)
                with patch.object(m,'source_sha',return_value=SOURCE),patch.object(m,'get_reference',return_value=eos),patch.object(m,'OpacityReference',return_value=op),patch.object(m,'reference',side_effect=ref) as reference,patch.object(m,'endpoint_temperature',side_effect=actual):
                    report=m.qualify(PLAN,runs,ep,pp,output,8,SOURCE)
                self.assertEqual(reference.call_count,4)
                self.assertEqual(report['status'],'pass' if resolved else 'unresolved_or_failed')
                self.assertEqual(report['orders']['planck']['resolved'],resolved)
                self.assertEqual(report['source_sha256'],SOURCE)
                arithmetic=report['reference_arithmetic']
                self.assertEqual(arithmetic['requested_dtype'],'numpy.longdouble')
                self.assertEqual(arithmetic['dtype_name'],np.dtype(np.longdouble).name)
                self.assertEqual(arithmetic['bits'],int(np.finfo(np.longdouble).bits))
                self.assertEqual(arithmetic['epsilon'],float(np.finfo(np.longdouble).eps))
                self.assertEqual(arithmetic['float64_bits'],int(np.finfo(np.float64).bits))
                self.assertEqual(arithmetic['float64_epsilon'],float(np.finfo(np.float64).eps))
                self.assertEqual(arithmetic['extra_precision_over_float64'],bool(np.finfo(np.longdouble).eps<np.finfo(np.float64).eps))
                self.assertEqual(m.read(output)['reference_arithmetic'],arithmetic)


    def test_nonfinite_reference_cannot_qualify(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);rows=[]
            for case in CASES:
                row,eos,op,ep,pp=fixture(d,case);rows.append(row)
            runs=d/'runs.json';runs.write_text(json.dumps(rows))
            with patch.object(m,'source_sha',return_value=SOURCE),patch.object(m,'get_reference',return_value=eos),patch.object(m,'OpacityReference',return_value=op),patch.object(m,'reference',return_value=np.full(4,float('nan'))):
                with self.assertRaises(ValueError):m.qualify(PLAN,runs,ep,pp,d/'report.json',8,SOURCE)
            self.assertFalse((d/'report.json').exists())

    def test_endpoint_raw_identity_finite_and_ownership_shape(self):
        for mode in ['valid','source','shape','nan']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as directory:
                d=Path(directory);row,eos,op,ep,pp=fixture(d,CASES[0]);summary=m.read(Path(row['run'])/'run_summary.json')
                meta={k:summary[k] for k in ['source_sha256','binary_sha256','input_sha256','config']};meta['clock']=dict(time=summary['time'],nstep=summary['nstep'])
                if mode=='source':meta['source_sha256']='0'*64
                event=d/'manifest.json';event.write_text(json.dumps(meta));raw=np.ones((9,1,1,4))*6000
                if mode=='shape':raw=np.ones((9,4,1,1))*6000
                if mode=='nan':raw[0,0,0,0]=float('nan')
                fake=types.SimpleNamespace(events=lambda p:[event],assemble=lambda p:dict(radiation_diagnostics=raw),set_table_override=lambda p:None)
                with patch.dict(sys.modules,{'nd_metrics':fake}):
                    if mode=='valid':self.assertEqual(m.endpoint_temperature(Path(row['run']),summary,ep,4).shape,(4,))
                    else:
                        with self.assertRaises(ValueError):m.endpoint_temperature(Path(row['run']),summary,ep,4)

    def test_changed_frozen_three_dt_plan_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);plan=m.read(PLAN);group=next(g for g in plan['groups'] if g['id']=='real_EOS_thermal');group['cases'][0]['fixed_dt_seconds']=.02
            p=d/'plan.json';p.write_text(json.dumps(plan))
            with patch.object(m,'source_sha',return_value=SOURCE):
                with self.assertRaisesRegex(ValueError,'frozen'):m.qualify(p,d/'no-runs',d/'no-eos',d/'no-op',d/'out',8,SOURCE)


if __name__=='__main__':unittest.main()
