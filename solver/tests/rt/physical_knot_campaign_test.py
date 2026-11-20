#!/usr/bin/env python3
"""Bounded selector/trajectory negative controls; no native physics claims."""
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
spec=importlib.util.spec_from_file_location('physical_knot_tested',ROOT/'solver/tools/rt_stage3/physical_knot_campaign.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
np=m.libraries()[0]


class EOS:
    def _evaluate(self,rho,logT):
        a=np.asarray(rho)
        return {k:np.full_like(a,v,dtype=float) for k,v in dict(e=5.,cv=1e8,cs2=1e12,p=1e5).items()}


class Reference:
    def __init__(self,root=True):
        self.x=np.log([1e-8,1e-7,1e-6]);self.y=np.log([5000.,6000.,7000.]);self.valid=np.ones((2,2),dtype=int);self.root=root
    def evaluate(self,rho,T,mean='planck'):
        rho,T=np.broadcast_arrays(np.asarray(rho),np.asarray(T))
        if np.any(rho<math.exp(self.x[0])*(1-1e-14)) or np.any(rho>math.exp(self.x[-1])*(1+1e-14)):raise ValueError('domain')
        if np.any(T<5000*(1-1e-14)) or np.any(T>7000*(1+1e-14)):raise ValueError('domain')
        return dict(kappa=np.ones_like(rho,dtype=float),chi=rho,dlogk_dlogT=2*np.log(T/6000) if self.root else np.ones_like(T))


def data_fixture(d):
    model=d/'model.json';model.write_text('{}')
    return {k:m.pin(model) for k in ['model_manifest','eos_table','opacity_table','numerical_schema','mixed_protocol','ledger','independent_report']}


class SelectorAndTrajectories(unittest.TestCase):
    def test_four_valid_incident_cells_required(self):
        ref=Reference();q=m.node_select(ref,EOS());self.assertEqual(q['incident_valid_cell_count'],4);self.assertAlmostEqual(q['rho'],1e-7);self.assertAlmostEqual(q['T'],6000)
        ref.valid[0,1]=0;self.assertIsNone(m.node_select(ref,EOS()))

    def test_EOS_envelope_failure_cannot_be_bypassed(self):
        class BadEOS:
            def _evaluate(self,*a):raise ValueError('EOS out of mask')
        self.assertIsNone(m.node_select(Reference(),BadEOS()))

    def test_root_is_real_derivative_sign_change(self):
        q=m.extremum_select(Reference(),EOS(),'planck');self.assertIsNotNone(q);self.assertAlmostEqual(q['T'],6000,places=7)
        self.assertIsNone(m.extremum_select(Reference(False),EOS(),'planck'))
        class Flat(Reference):
            def evaluate(self,*a,**k):
                q=super().evaluate(*a,**k);q['dlogk_dlogT']=np.zeros_like(q['chi']);return q
        self.assertIsNone(m.extremum_select(Flat(),EOS(),'planck'))

    def test_whole_domain_both_sides_does_not_prove_trajectory(self):
        histories={0:dict(rho=[.9,.9],T=[5900,5900],Fy=[-.1,-.1]),1:dict(rho=[1.1,1.1],T=[6100,6100],Fy=[.1,.1])}
        counts,_=m.trajectory(histories,1.,6000);self.assertEqual(counts,dict(rho=0,T=0,joint=0,extremum=0))
        histories[0]=dict(rho=[.9,1.1],T=[5900,6100],Fy=[-.1,.1])
        counts,witness=m.trajectory(histories,1.,6000);self.assertEqual(counts,dict(rho=1,T=1,joint=1,extremum=1));self.assertEqual(witness['joint'][0]['global_node_id'],0)

    def test_equality_or_flat_Fy_does_not_prove_crossing(self):
        h={0:dict(rho=[1.,1.1],T=[6000,6100],Fy=[0.,.1])};counts,_=m.trajectory(h,1.,6000);self.assertFalse(any(counts.values()))

    def test_native12_configs_preserve_energy_and_two_CT_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            data=data_fixture(Path(directory));ref=Reference();node=m.node_select(ref,EOS());roots={k:m.extremum_select(ref,EOS(),k) for k in ['planck','rosseland']}
            rows=m.configs(data,node,roots);self.assertEqual(len(rows),12)
            self.assertEqual({r['mean'] for r in rows},{'planck','rosseland'})
            for row in rows:
                c=row['config'];self.assertEqual(c['opacity_qualification'],0);self.assertEqual(c['eos'],'solar_free_energy_table');self.assertEqual(c['radiation_audit'],'stages');self.assertEqual(row['expected_steps'],64)
                self.assertAlmostEqual(c['radiation_fixed_dt']*c['unit_length']/c['unit_velocity'],row['physical_dt_seconds'])
                if row['kind'].startswith('mhd_'):
                    self.assertEqual((c['ndim'],c['ncomp']),(2,2));self.assertIn(c['ct'],['uct_hll','uct_contact']);self.assertEqual(c['problem'],'radiation_wave')
                if row['kind'] in ['thermal','flow']:self.assertNotEqual(c['problem'],'radiation_wave')
                for axis in 'xyz'[c['ncomp']:]:
                    self.assertNotIn('magnetic_'+axis,c);self.assertNotIn('velocity_'+axis,c)

    def test_development_recipe_rejected_before_any_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);data=data_fixture(d);bindings=d/'bindings.json';bindings.write_text('{}')
            ref=Reference();out=d/'prepare'
            with patch.object(m,'data_read',return_value=(data,ref,EOS())):
                result=m.prepare(bindings,out,True)
            self.assertFalse(result['qualification']);self.assertEqual(result['native_runs_executed'],0)
            with self.assertRaisesRegex(ValueError,'cannot execute'):m.recipe_read(out/'recipe.json')
            self.assertEqual(m.read(out/'recipe.json')['generated_microstates'],0)

    def test_commands_bind12_native_runs_and_actual_final_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);data=data_fixture(d);bindings=d/'data.json';bindings.write_text('{}')
            with patch.object(m,'data_read',return_value=(data,Reference(),EOS())):m.prepare(bindings,d/'prepared',True)
            recipe=d/'prepared/recipe.json';r=m.read(recipe);r['qualification']=True
            approval=d/'approval.json';approval.write_text('{}');target=d/'future-final.json';output=d/'commands.json'
            fake=types.SimpleNamespace(verify_bundle=lambda *a,**k:dict(physical_data=data))
            with patch.object(m,'recipe_read',return_value=r),patch.object(m,'driver',return_value=fake):
                result=m.commands(recipe,approval,d/'seed.json',target,d/'future-runs',output)
            gate=m.read(output)['tasks']['gate:C1_actual_knot_crossings'];commands=gate['commands']
            self.assertEqual((result['native_runs_executed'],len(commands)),(0,25));self.assertFalse(target.exists())
            self.assertEqual(sum(c['role']=='launch' for c in commands),12)
            self.assertEqual(sum(c['argv'][0]==str(ROOT/'scripts/validate') for c in commands),12)
            self.assertEqual(commands[-1]['argv'][commands[-1]['argv'].index('--bundle')+1],str(target.resolve()))
            self.assertTrue(all(c['timeout_seconds']>0 for c in commands));self.assertFalse(Path(gate['gate_report']).exists())

    def test_parent_input_freeze_must_match_recipe_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);data=data_fixture(d);b=d/'data.json';b.write_text('{}')
            with patch.object(m,'data_read',return_value=(data,Reference(),EOS())):
                m.prepare(b,d/'prepared',True);p=d/'prepared/recipe.json';r=m.read(p);r['qualification']=True;p.write_text(json.dumps(r))
                approval=d/'approval.json';approval.write_text(json.dumps(dict(status='approved',recipe_sha256='0'*64)))
                with self.assertRaisesRegex(ValueError,'parent candidate input freeze'):m.recipe_read(p,approval)

    def test_missing_root_stays_unresolved(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);data=data_fixture(d);b=d/'bindings.json';b.write_text('{}')
            with patch.object(m,'data_read',return_value=(data,Reference(False),EOS())):
                m.prepare(b,d/'out',True)
            r=m.read(d/'out/recipe.json');self.assertEqual(len(r['cases']),10);self.assertEqual(set(r['unresolved']),{'near_extremum_planck','near_extremum_rosseland'})

    def test_missing_accepted_ledger_cannot_be_formal_data(self):
        p=ROOT/'build/rt-stage3-opacity-c1/evidence-aggregate-fixture-v1/data-bindings.json'
        if not p.exists():self.skipTest('optional retained candidate fixture absent')
        with self.assertRaisesRegex(ValueError,'accepted physical ledger'):m.data_read(p,False)

    def test_synthetic_accepted_ledger_is_insufficient(self):
        candidate=ROOT/'build/rt-stage3-opacity-c1/evidence-aggregate-fixture-v1/data-bindings.json'
        if not candidate.exists():self.skipTest('optional retained candidate absent')
        base,ref,_=m.data_read(candidate,True)
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);report=d/'synthetic.json';report.write_text('{"status":"pass","purpose":"SYNTHETIC TEST ONLY"}')
            ledger=d/'ledger.json';ledger.write_text(json.dumps(dict(status='accepted',table_sha256=base['opacity_table']['sha256'],identity=ref.metadata['identity'],independent_report=m.pin(report))))
            data={**base,'ledger':m.pin(ledger),'independent_report':m.pin(report)};p=d/'data.json';p.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'synthetic ledger is insufficient'):m.data_read(p,False)

    def test_previous_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);(d/'report.json').write_text('preserved')
            with self.assertRaises(FileExistsError):m.audit(None,None,None,None,d)
            self.assertEqual((d/'report.json').read_text(),'preserved')


class RawAudits(unittest.TestCase):
    def fixture(self,d):
        ref=Reference();ref.expected_data=data_fixture(d);data=ref.expected_data
        from final_qualification import canonical
        rad={k:data[v]['sha256'] for k,v in [('opacity_table_sha256','opacity_table'),('opacity_acceptance_sha256','ledger'),('opacity_acceptance_report_sha256','independent_report')]}
        rad.update(opacity_model_sha256=canonical({}),opacity_mean='planck',opacity_qualification=False)
        source='f'*64;meta=dict(build=dict(source_sha256=source),config=dict(radiation=rad,eos_table_sha256=data['eos_table']['sha256']))
        tables={};book=dict(stages=[])
        for stage in [0,1]:
            folder=d/f'radiation_audit/step_0_attempt_0/stage_{stage}';folder.mkdir(parents=True);(folder/'manifest.json').write_text('{}')
            this={**meta,'state_version':0,'attempt':0,'stage':stage};book['stages'].append(dict(state_version=0,attempt=0,stage=stage))
            rho=np.array([1e-7*(1+(-1 if stage==0 else 1)*1e-4),1e-7]);T=np.array([5999. if stage==0 else 6001.,6000.])
            tables[folder]=(None,dict(rho=rho,T=T,chi=rho.copy(),internal_energy_cgs=rho*5,material_center_valid=np.ones(2)),this)
        folder=d/'radiation_accepted/state_1';folder.mkdir(parents=True);(folder/'manifest.json').write_text(json.dumps(dict(state_version=1,stage=-1,attempt=0)));tables[folder]=copy.deepcopy(tables[d/'radiation_audit/step_0_attempt_0/stage_1']);tables[folder][2].update(stage=-1,state_version=1)
        event=d/'event_0001';event.mkdir();(event/'manifest.json').write_text(json.dumps(dict(clock=dict(nstep=1))))
        (d/'radiation_steps.jsonl').write_text(json.dumps(book)+'\n')
        row=dict(id='flow-planck',mean='planck',target=dict(rho=1e-7,T=6000.),required_crossings=['rho','T','joint'])
        return ref,row,source,tables

    def test_actual_stage_queries_and_same_ID_witness(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);ref,row,source,tables=self.fixture(d)
            with patch('radiation_metrics.stage_fields',side_effect=lambda p,*args,**kwargs:tables[p]):result=m.raw_audit(d,row,ref,EOS(),source)
            self.assertEqual(result['status'],'pass');self.assertEqual(result['counts']['joint'],1);self.assertEqual(result['chi_relative_max'],0)

    def test_rejected_attempt_cannot_supply_crossing(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);ref,row,source,tables=self.fixture(d)
            for _,fields,_ in tables.values():
                fields['rho'][:]=1e-7*(1-1e-4);fields['chi']=fields['rho'].copy();fields['T'][:]=5999.;fields['internal_energy_cgs']=fields['rho']*5
            for stage in [0,1]:
                folder=d/f'radiation_audit/step_0_attempt_1/stage_{stage}';folder.mkdir(parents=True);(folder/'manifest.json').write_text('{}')
                entry=copy.deepcopy(tables[d/f'radiation_audit/step_0_attempt_0/stage_{stage}']);entry[2]['attempt']=1
                entry[1]['rho'][:]=1e-7*(1+1e-4);entry[1]['chi']=entry[1]['rho'].copy();entry[1]['T'][:]=6001.;entry[1]['internal_energy_cgs']=entry[1]['rho']*5;tables[folder]=entry
            with patch('radiation_metrics.stage_fields',side_effect=lambda p,*args,**kwargs:tables[p]):result=m.raw_audit(d,row,ref,EOS(),source)
            self.assertEqual(result['status'],'unresolved');self.assertEqual(result['counts']['joint'],0)

    def test_boundary_nodes_do_not_supply_material_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory);ref,row,source,tables=self.fixture(d)
            for _,fields,_ in tables.values():fields['material_center_valid'][0]=0
            with patch('radiation_metrics.stage_fields',side_effect=lambda p,*args,**kwargs:tables[p]):result=m.raw_audit(d,row,ref,EOS(),source)
            self.assertEqual(result['status'],'unresolved');self.assertEqual(result['counts']['joint'],0)

    def test_bad_chi_missing_stage_and_wrong_raw_identity_fail(self):
        for failure in ['chi','stage','identity','zero_chi','nan_T','empty_mask','duplicate_stage']:
            with tempfile.TemporaryDirectory() as directory:
                d=Path(directory);ref,row,source,tables=self.fixture(d);folder=d/'radiation_audit/step_0_attempt_0/stage_1'
                if failure=='chi':tables[folder][1]['chi']*=2
                if failure=='zero_chi':tables[folder][1]['chi'][0]=0
                if failure=='nan_T':tables[folder][1]['T'][0]=float('nan')
                if failure=='empty_mask':tables[folder][1]['material_center_valid'][:]=0
                if failure=='duplicate_stage':tables[folder][2]['stage']=0
                if failure=='stage':(folder/'manifest.json').unlink()
                if failure=='identity':tables[folder][2]['config']['radiation']['opacity_table_sha256']='0'*64
                with patch('radiation_metrics.stage_fields',side_effect=lambda p,*args,**kwargs:tables[p]):
                    with self.assertRaises(ValueError):m.raw_audit(d,row,ref,EOS(),source)


if __name__=='__main__':unittest.main()
