#!/usr/bin/env python3
"""Adaptive parent exposure contract: exact composition and omission/corruption rejection."""
import copy,json,os,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'solver/tools/opacity'),str(ROOT.parent/'build/step2/validation-python')]
import c1_composed_qualification_replay as cq
from unittest.mock import patch

class ParentExposureTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.folder=Path(self.tmp.name)
        # Full cardinalities exercise all1006 retained rows and18 protected replacements.
        self.original=dict(points=[dict(id=i,key=[float(i+.1).hex(),float(i//32+.2).hex()],x=i+.1,y=i//32+.2,rho=i+1.,T=i//32+1.,original_cell=[i//32,i%32],stratum=[i//32,i%32],independent_integral_and_FD_check=(i<32)) for i in range(1024)])
        exposed=list(range(17))+[567];self.replacements=[]
        for k,i in enumerate(exposed):
            r=copy.deepcopy(self.original['points'][i]);r.update(id=1024+k,replaces_exposed_id=i,x=i+.15,rho=i+1.05,key=[float(i+.15).hex(),r['key'][1]]);self.replacements.append(r)
        byold={p['replaces_exposed_id']:p for p in self.replacements};self.parent=dict(status='frozen_1006_original_unexposed_plus_18_new',original_plan_sha256='c1a289537b5a2f550f75f752ef47989a026dae46182f94344ce7dc33222372ca',exposure_sha256=cq.ADAPTIVE_EXPOSURE_SHA,replacement_sha256=cq.ADAPTIVE_REPLACEMENT_SHA,points=[byold.get(p['id'],p) for p in self.original['points']])
        self.replacement=dict(points=self.replacements,original_plan_sha256=self.parent['original_plan_sha256'],exposure_sha256=cq.ADAPTIVE_EXPOSURE_SHA,candidate_sha256='candidate')
        self.exposure=dict(status='intentionally_stopped_prior_candidate_independent_partial',complete_points=17,complete_integrals=153,completed_ids=list(range(17)),conservatively_treat_next_inflight_id_as_consumed=567)
        self.manifest=dict(table=dict(sha256='candidate'))
        self.docs={'protected_parent_points':(self.original,self.parent['original_plan_sha256']),'adaptive_parent_points':(self.parent,cq.ADAPTIVE_PARENT_SHA),'parent_replacement_points':(self.replacement,cq.ADAPTIVE_REPLACEMENT_SHA),'parent_exposure_receipt':(self.exposure,cq.ADAPTIVE_EXPOSURE_SHA)}
        self.save()
    def save(self):
        for k,(doc,digest) in self.docs.items():
            p=self.folder/(k+'.json');p.write_text(json.dumps(doc));self.manifest[k]=dict(path=str(p),sha256=digest)
    def run_contract(self):return cq.adaptive_parent_contract(self.manifest,None,pinner=lambda p:Path(p['path']))
    def test_exact_composition_passes(self):self.assertEqual(len(self.run_contract()),1024)
    def test_missing_mandatory_pin_rejected(self):
        for name in ['adaptive_parent_points','parent_replacement_points','parent_exposure_receipt']:
            v=self.manifest.pop(name)
            with self.assertRaises(ValueError):self.run_contract()
            self.manifest[name]=v
    def test_exposed_old_reintroduced_rejected(self):
        self.parent['points'][0]=self.original['points'][0];self.save()
        with self.assertRaises(ValueError):self.run_contract()
    def test_inflight567_omitted_rejected(self):
        self.replacement['points']=self.replacements[:-1];self.save()
        with self.assertRaises(ValueError):self.run_contract()
    def test_replacement_other_candidate_rejected(self):
        self.replacement['candidate_sha256']='wrong';self.save()
        with self.assertRaises(ValueError):self.run_contract()
    def test_replacement_different_stratum_rejected(self):
        self.replacements[0]['T']+=1;self.save()
        with self.assertRaises(ValueError):self.run_contract()

if __name__=='__main__':unittest.main()
