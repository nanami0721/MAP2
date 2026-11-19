"""No physical solves: collection rejection and incident-cell budget checks."""
import hashlib,json,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from c1_assemble_nested_cached import check_collection,incident_budget
from compare_interpolants import evaluate

class NestedAssemblyTests(unittest.TestCase):
    def test_refined_incident_budget_recomputed_from_geometry(self):
        x=np.array([0.,1.,2.]);y=np.array([0.,.5,1.,2.]);v=np.ones((2,3),dtype='u1')
        expected=min(16*np.log1p(1e-4)/(1*.5),4e-4/.5,4e-4/1)
        self.assertEqual(incident_budget(x,y,v,1,1),expected)
        with self.assertRaises(ValueError):incident_budget(x,y,np.zeros_like(v),1,1)

    def test_available_first_refined_interval_cached_replay(self):
        root=Path(__file__).resolve().parents[4]
        base=root/'build/rt-stage3-opacity-c1';inp=base/'nested-T31-support-v2.json'
        samples=root/'build/rt-stage3-opacity-formal/qualification-v3-coarse.samples.jsonl'
        if not inp.exists() or not samples.exists():self.skipTest('local source evidence not installed')
        case=json.loads(inp.read_text());x=np.asarray(case['logrho']);y=np.asarray(case['logT']);valid=np.asarray(case['valid_cell']);parents=np.asarray(case['physical_parent_cell']);jets={}
        for owner,nodes,directory in (('old',case['reused_nodes'],base/'global-raw-v1'),('new',case['nodes'],base/'nested-T31-new-raw-v1')):
            for node in nodes:
                if node['j'] not in (4,5,6):continue
                ci=node.get('original_i',node['i']);cj=node.get('original_j',node['j']);path=directory/f'jet-{ci:03d}-{cj:03d}.json'
                if not path.exists():self.skipTest('first inserted T row not yet collected')
                cert=json.loads(path.read_text());self.assertTrue(cert['certified'])
                self.assertLessEqual(max(h['empirical_uncertainty'] for h in cert['hierarchy']),incident_budget(x,y,valid,node['i'],node['j']))
                jets[node['i'],node['j']]=np.asarray(cert['log_jets'])
        count=0;maximum=0.
        with samples.open() as records:
            for row in map(json.loads,records):
                if row['j']!=4:continue
                point=(row['logrho'],row['logT']);i=int(np.searchsorted(x,point[0],side='right')-1);j=int(np.searchsorted(y,point[1],side='right')-1)
                self.assertEqual(tuple(parents[i,j]),(row['i'],row['j']))
                data=np.empty((2,2,2,4))
                for a in (0,1):
                    for b in (0,1):data[:,a,b,:]=jets[i+a,j+b]
                f,d=evaluate(x[i:i+2],y[j:j+2],data[:,:,:,0],data[:,:,:,1:3],data[:,:,:,3],point,'bicubic_hermite_C1')
                ref=np.log([row['reference_means'][m] for m in ('planck','rosseland')]);rd=np.asarray(row['reference_log_derivatives'])
                self.assertTrue(np.all(abs(np.expm1(f-ref))<=1e-3))
                ratio=abs(d-rd)/(.01*np.maximum(abs(rd),.1));self.assertTrue(np.all(ratio<=1));maximum=max(maximum,float(np.max(ratio)));count+=1
        self.assertEqual(count,252);self.assertAlmostEqual(maximum,.2625483694116276,places=12)

    def test_collection_exact_state_namespace_and_controls(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);identity={'input_sha256':'original'};key=['rho','T']
            row={'state':{'key':key,'state_id':73},'controls':{'passed':True}}
            rp=root/'raw.jsonl';rp.write_text(json.dumps(row)+'\n');pp=root/'pop.h5';pp.write_bytes(b'opaque frozen bytes')
            digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            receipt=dict(status='complete',identity=identity,raw=rp.name,raw_sha256=digest(rp),populations=pp.name,populations_sha256=digest(pp),states=1)
            cp=root/'receipt.json';cp.write_text(json.dumps(receipt));group=dict(receipt=cp.name,receipt_sha256=digest(cp))
            index=dict(status='all_raw_states_and_mixed_jets_complete_not_opacity_table',identity=identity,completed=[group]);case=dict(counts=dict(distinct_T=1,states=1),states=[dict(key=key,state_id=73)])
            self.assertEqual(check_collection(root,index,case),{tuple(key):73})
            wrong=dict(case,states=[dict(key=key,state_id=0)])
            with self.assertRaises(ValueError):check_collection(root,index,wrong)
            index['completed'].append(group);case['counts']['distinct_T']=2
            with self.assertRaises(ValueError):check_collection(root,index,case)

if __name__=='__main__':unittest.main()
