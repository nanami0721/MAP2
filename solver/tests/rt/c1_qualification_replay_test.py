#!/usr/bin/env python3
"""Read-only scoring coverage/partial/reference controls using analytic fixtures."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(os.environ.get('MAP_DEPENDENCY_ROOT',ROOT/'build/step2'))/'validation-python'))
sys.path.insert(0,str(ROOT/'solver/tools/opacity'));sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'));sys.path.insert(0,str(ROOT/'solver/tests/rt'))
import numpy as np
import h5py
import c1_qualification_replay as m
from c1_final_fresh_plan import sample
from composite_lineage_test import fixture as table_fixture
from final_qualification import write,read,sha


def fixture(base):
    c=table_fixture(base);nested=read(c['base']/'new/input.json');points,stream,groups=sample(nested,2026111801)
    case=dict(format='map.opacity.final_fresh_random_source_input.v1',identity=nested['identity'],logrho=nested['logrho'],logT=nested['logT'],valid_cell=nested['valid_cell'],mask_reason_flags=nested['mask_reason_flags'],states=points,nodes=[])
    inp=base/'fresh.json';write(inp,case);auth=base/'fresh-auth.json';accept=base/'fresh-reference.json';rawdir=base/'fresh-raw';rawdir.mkdir()
    write(auth,dict(status='parent_authorized_global_c1_raw_collection',input_sha256=sha(inp),runner_sha256=sha(ROOT/'solver/tools/opacity/c1_collect_states.py'),mixed_certifier_sha256=sha(ROOT/'solver/tools/opacity/c1_mixed_certify.py'),eos_table_sha256=c['data']['eos_table']['sha256'],generator_dependencies=[dict(path=path,sha256=sha(ROOT/path)) for path in sorted(m.closure(ROOT,['solver/tools/opacity/c1_collect_states.py']))]))
    write(accept,dict(status='parent_accepted_direct_derivative_reference',derivative_helper_sha256=sha(ROOT/'solver/tools/opacity/direct_derivatives.py'),batched_helper_sha256=sha(ROOT/'solver/tools/opacity/batched_derivatives.py')))
    identity=dict(input_sha256=sha(inp),runner_sha256=read(auth)['runner_sha256'],authorization_sha256=sha(auth),reference_acceptance_sha256=sha(accept));completed=[]
    for gid,(key,states) in enumerate(sorted(groups.items(),key=lambda item:float.fromhex(item[0]))):
        states.sort(key=lambda p:p['x']);rows=[]
        for state in states:
            x,y=state['x'],state['y'];F=.2*x+.3*y+.01*x*y;means=dict(planck=float(np.exp(F)),rosseland=float(np.exp(F+.1)));D=[[.2+.01*y,.3+.01*x]]*2
            packet=dict(means=means,log_derivatives=D,response_h_halving_change=[[0.,0.],[0.,0.]],UV_envelope=dict(planck=0.,rosseland=0.),KKT={f'{axis}:{h}':dict(weighted_Hessian_min_eigenvalue=1.,relative_constraint_residual=0.,KKT_active_residual=0.,composition_response_norm=0.) for axis in ['rho','T'] for h in [2e-5,1e-5]},equilibrium_residuals=dict(element_residual=0.,charge_residual=0.,moment_residual=0.,chemical_macro_reaction_residual=0.))
            rows.append(dict(state=state,controls=dict(passed=True),reference={name:dict(fine=packet,coarse_forcing=dict(log_derivatives=D)) for name in ['order2','order4']}))
        raw=rawdir/f'T{gid:04d}.states.jsonl';raw.write_text(''.join(json.dumps(row)+'\n' for row in rows));pop=rawdir/f'T{gid:04d}.populations.h5'
        with h5py.File(pop,'w') as f:
            f['metadata']=np.frombuffer(json.dumps(dict(identity=identity)).encode(),dtype='u1');f['state_id']=[s['state_id'] for s in states];f['rho']=[s['rho'] for s in states];f['T']=[s['T'] for s in states];f['solved']=np.ones(len(states),dtype='u1');f['resolved_n']=np.ones((len(states),2))
        receipt=rawdir/f'T{gid:04d}.json';write(receipt,dict(status='complete',identity=identity,states=len(states),raw=raw.name,raw_sha256=sha(raw),populations=pop.name,populations_sha256=sha(pop)))
        completed.append(dict(key=key,receipt=receipt.name,receipt_sha256=sha(receipt),states=len(states)))
    index=rawdir/'index.json';write(index,dict(status='all_raw_states_and_mixed_jets_complete_not_opacity_table',identity=identity,certified_nodes=0,completed=completed))
    contract=dict(input_sha256=sha(inp),states=len(points),cells=2,T=len(groups),point_records_sha256=hashlib.sha256(json.dumps(points,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest())
    args=SimpleNamespace(input=inp,input_sha256=sha(inp),table=c['table'],table_sha256=sha(c['table']),authorization=auth,authorization_sha256=sha(auth),reference_acceptance=accept,reference_acceptance_sha256=sha(accept),raw_directory=rawdir,raw_index_sha256=sha(index),subset_completed_groups=None,point_family='random',out=base/'score')
    return args,contract


def score(args,contract):
    with patch.dict(m.FROZEN,contract,clear=True),contextlib.redirect_stdout(io.StringIO()):return m.score(args)


def alter_first_raw(args,change):
    index=read(args.raw_directory/'index.json');entry=index['completed'][0];p=args.raw_directory/entry['receipt'];receipt=read(p);raw=args.raw_directory/receipt['raw'];rows=[json.loads(line) for line in raw.read_text().splitlines()];change(rows);raw.write_text(''.join(json.dumps(row)+'\n' for row in rows));receipt['raw_sha256']=sha(raw);write(p,receipt);entry['receipt_sha256']=sha(p);write(args.raw_directory/'index.json',index);args.raw_index_sha256=sha(args.raw_directory/'index.json')


class ReplayTest(unittest.TestCase):
    def test_full_coverage_pass_and_partial_never_final(self):
        for partial in [False,True]:
            with self.subTest(partial=partial),tempfile.TemporaryDirectory() as folder:
                args,contract=fixture(Path(folder))
                if partial:
                    args.subset_completed_groups=4;index=read(args.raw_directory/'index.json');index['completed']=index['completed'][:4];index['status']='awaiting_parent_first_batch_review';write(args.raw_directory/'index.json',index);args.raw_index_sha256=sha(args.raw_directory/'index.json')
                self.assertEqual(score(args,contract),0);report=read(args.out/'REPORT.json')
                self.assertTrue(report['numerical_gates_pass']);self.assertEqual(report['complete_final_random_coverage'],not partial)
                self.assertEqual(report['scored_points'],4 if partial else 8);self.assertIn('partial_points_pass_not_final' if partial else 'full_random_points_pass_not_production_acceptance',report['status'])

    def test_subset_failure_reports_actual_failed_state_not_final(self):
        with tempfile.TemporaryDirectory() as folder:
            args,contract=fixture(Path(folder));args.subset_completed_groups=4
            def change(rows):
                for ref in rows[0]['reference'].values():
                    for kind in ['fine','coarse_forcing']:ref[kind]['log_derivatives']=[[.7,.9],[.7,.9]]
            alter_first_raw(args,change);self.assertEqual(score(args,contract),2);report=read(args.out/'REPORT.json');self.assertEqual(len(report['failed_state_ids']),1);self.assertEqual(report['status'],'partial_points_failed_not_final')

    def test_full_cannot_use_partial_index_or_wrong_prefix(self):
        for mode in ['partial','prefix','duplicate']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                args,contract=fixture(Path(folder));index=read(args.raw_directory/'index.json')
                if mode=='partial':index['completed']=index['completed'][:4];index['status']='awaiting_parent_first_batch_review'
                if mode=='prefix':index['completed'][0],index['completed'][1]=index['completed'][1],index['completed'][0];args.subset_completed_groups=1
                if mode=='duplicate':index['completed'][-1]=index['completed'][0]
                write(args.raw_directory/'index.json',index);args.raw_index_sha256=sha(args.raw_directory/'index.json')
                with self.assertRaisesRegex(ValueError,'complete raw index|complete prefix'):score(args,contract)
                self.assertFalse(read(args.out/'REPORT.json')['complete_final_random_coverage'])

    def test_reference_failure_blocks_scoring_even_when_pass_flag_true(self):
        for mode in ['spectral','forcing','Hessian','UV','equilibrium','nonfinite']:
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as folder:
                args,contract=fixture(Path(folder));args.subset_completed_groups=1
                def change(rows):
                    refs=rows[0]['reference'];high=refs['order4']['fine']
                    if mode=='spectral':refs['order2']['fine']['means']['planck']*=2
                    if mode=='forcing':refs['order4']['coarse_forcing']['log_derivatives'][0][0]+=1
                    if mode=='Hessian':next(iter(high['KKT'].values()))['weighted_Hessian_min_eigenvalue']=-1
                    if mode=='UV':high['UV_envelope']['planck']=.01
                    if mode=='equilibrium':high['equilibrium_residuals']['moment_residual']=1e-8
                    if mode=='nonfinite':high['log_derivatives'][0][0]=float('nan')
                alter_first_raw(args,change)
                with self.assertRaises(ValueError):score(args,contract)
                self.assertEqual(read(args.out/'REPORT.json')['status'],'blocked_integrity_or_reference_failure')

    def test_stopped_prefix_is_explicit_diagnostic_and_retains_original_cause(self):
        with tempfile.TemporaryDirectory() as folder:
            args,contract=fixture(Path(folder));index=read(args.raw_directory/'index.json');index['status']='failed_raw_evidence_preserved';index['cause']='KeyboardInterrupt()';write(args.raw_directory/'index.json',index);args.raw_index_sha256=sha(args.raw_directory/'index.json');args.subset_completed_groups=4
            with self.assertRaisesRegex(ValueError,'explicit stopped-prefix'):score(args,contract)
            args.out=Path(folder)/'stopped-score';args.allow_stopped_prefix=True;self.assertEqual(score(args,contract),0);report=read(args.out/'REPORT.json')
            self.assertEqual(report['status'],'partial_points_pass_not_final');self.assertEqual(report['source_index_cause'],'KeyboardInterrupt()');self.assertEqual(report['source_index_status'],'failed_raw_evidence_preserved');self.assertFalse(report['complete_final_random_coverage'])
            args.out=Path(folder)/'must-not-full';args.subset_completed_groups=None
            with self.assertRaisesRegex(ValueError,'full scoring requires'):score(args,contract)

    def test_current_production_contract_rejects_other_point_count(self):
        with tempfile.TemporaryDirectory() as folder:
            args,contract=fixture(Path(folder))
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaisesRegex(ValueError,'30324keys/7581cells'):m.score(args)


if __name__=='__main__':unittest.main()
