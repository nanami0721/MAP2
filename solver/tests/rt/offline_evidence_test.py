#!/usr/bin/env python3
"""Negative identity tests for physical evidence vs later runtime source."""
import copy
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'solver/tools/rt_stage3'))
import offline_evidence as oe
from final_qualification import read,write,sha,canonical


class OfflineEvidenceTest(unittest.TestCase):
    def fixture(self,folder):
        root=folder/'source';root.mkdir();entries=[]
        # Synthetic source tree, no physical numerical acceptance inferred.
        for relative in oe.CORE:
            p=root/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('"""identity fixture"""\n')
        p=root/'solver/tools/opacity/continuum.py';p.write_text('from local_support import helper\n')
        q=p.with_name('local_support.py');q.write_text('def helper(): return 1\n')
        for relative in sorted(oe.closure(root,['solver/tools/opacity/continuum.py'])):
            entries.append(dict(path=relative,sha256=sha(root/relative)))
        for relative in oe.BUNDLES:
            p=root/relative;p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text('{}\n' if relative.endswith('.json') else 'fixture\n')
        inventory=root/'solver/data/opacity/source-inventory-v1.json';inventory.parent.mkdir(parents=True,exist_ok=True)
        raw=folder/'actual-cross-section.dat';raw.write_text('fixture raw data\n')
        write(inventory,dict(sources={'cross-section.dat':dict(sha256=sha(raw))}))
        data={}
        for name in ['eos_table','opacity_table','model_manifest','numerical_schema','mixed_protocol']:
            p=folder/(name+'.json');write(p,dict(kind=name));data[name]=dict(path=str(p),sha256=sha(p))
        snapshot=folder/'generation.json';write(snapshot,dict(commit='1'*40,source_sha256='2'*64,generator_dependencies=entries))
        originals=[]
        for name,digest in oe.required_data(root).items():
            originals.append(dict(name=name,path=str(raw) if name.startswith('opacity_source:') else name,sha256=digest,source_relative=not name.startswith('opacity_source:')))
        checker=folder/'checker.py';checker.write_text('# independent checker fixture\n')
        env=folder/'environment.json';write(env,dict(numpy='fixture'))
        evidence=folder/'scored-reference.json';write(evidence,dict(status='pass',scope='synthetic identity control'))
        report=folder/'report.json';write(report,dict(format='map.opacity.offline_evidence.v1',status='pass',gate='opacity_global_values_derivatives',
            generation=dict(commit='1'*40,source_sha256='2'*64,snapshot_receipt=dict(path=str(snapshot),sha256=sha(snapshot))),
            identities=dict(table_sha256=data['opacity_table']['sha256'],eos_table_sha256=data['eos_table']['sha256'],model_identity_sha256=canonical(read(data['model_manifest']['path'])),
                model_manifest_file_sha256=data['model_manifest']['sha256'],numerical_schema_sha256=data['numerical_schema']['sha256'],mixed_protocol_sha256=data['mixed_protocol']['sha256']),
            generator_entrypoints=['solver/tools/opacity/continuum.py'],generator_dependencies=entries,original_data=originals,
            validation_dependencies=[dict(path=str(checker),sha256=sha(checker)),dict(path=str(env),sha256=sha(env))],raw_evidence=[dict(path=str(evidence),sha256=sha(evidence))]))
        return root,data,report

    def test_later_runtime_only_source_change_is_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,data,report=self.fixture(Path(tmp));original=read(report)
            p=root/'solver/src/rt/driver.hpp';p.parent.mkdir(parents=True);p.write_text('// later runtime/qualification change\n')
            pins=oe.validate(report,root,data,'opacity_global_values_derivatives')
            self.assertTrue(pins);self.assertEqual(read(report),original)

    def test_readonly_cli_retains_generation_and_rejects_changed_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,data,report=self.fixture(Path(tmp));binding=Path(tmp)/'data.json';write(binding,data)
            original=report.read_bytes();arguments=['--source-root',str(root),'--data-bindings',str(binding),
                '--data-bindings-sha256',sha(binding),'--report',str(report),'--report-sha256',sha(report),
                '--gate','opacity_global_values_derivatives']
            stream=io.StringIO()
            with contextlib.redirect_stdout(stream):oe.main(arguments)
            self.assertEqual(json.loads(stream.getvalue())['status'],'pass');self.assertEqual(report.read_bytes(),original)
            Path(data['opacity_table']['path']).write_text('changed table bytes\n')
            with self.assertRaises(ValueError):oe.main(arguments)
            report.write_bytes(original+b' ')
            with self.assertRaises(ValueError):oe.main(arguments)

    def test_generator_change_or_missing_transitive_dependency_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,data,report=self.fixture(Path(tmp));r=read(report)
            r['generator_dependencies']=[x for x in r['generator_dependencies'] if not x['path'].endswith('local_support.py')];write(report,r)
            with self.assertRaisesRegex(ValueError,'closure incomplete'):oe.validate(report,root,data,r['gate'])
        with tempfile.TemporaryDirectory() as tmp:
            root,data,report=self.fixture(Path(tmp));(root/oe.CORE[0]).write_text('# changed formula\n')
            with self.assertRaisesRegex(ValueError,'dependency changed'):oe.validate(report,root,data,'opacity_global_values_derivatives')

    def test_unrecorded_tree_keeps_honest_component_only_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,data,report=self.fixture(Path(tmp));r=read(report)
            snapshot=Path(r['generation']['snapshot_receipt']['path'])
            original=Path(tmp)/'original-authorization.json';write(original,dict(status='authorized',component_bytes=r['generator_dependencies']))
            write(snapshot,dict(components=[dict(path=p['path'].removeprefix('solver/'),sha256=p['sha256']) for p in r['generator_dependencies']],scope='historical full tree not recorded'))
            r['generation']=dict(identity_scope='components_only_tree_unrecorded',commit=None,source_sha256=None,
                snapshot_receipt=dict(path=str(snapshot),sha256=sha(snapshot)),original_receipts=[dict(path=str(original),sha256=sha(original))])
            write(report,r)
            self.assertTrue(oe.validate(report,root,data,r['gate']))
            r['generation']['commit']='7'*40;write(report,r)
            with self.assertRaisesRegex(ValueError,'later git/source identity'):oe.validate(report,root,data,r['gate'])

    def test_retagged_snapshot_wrong_model_and_missing_data_rejected(self):
        for defect in ['snapshot','model','data','pending']:
            with self.subTest(defect=defect),tempfile.TemporaryDirectory() as tmp:
                root,data,report=self.fixture(Path(tmp));r=read(report)
                if defect=='snapshot':r['generation']['source_sha256']='3'*64
                if defect=='model':r['identities']['model_identity_sha256']=data['model_manifest']['sha256']
                if defect=='data':r['original_data'].pop()
                if defect=='pending':r['status']='pending'
                write(report,r)
                with self.assertRaises(ValueError):oe.validate(report,root,data,'opacity_global_values_derivatives')


if __name__=='__main__':unittest.main()
