"""Storage-only checks; no physical states, EOS, KKT or source integrals."""
import hashlib,json,math,sys,tempfile,unittest
from types import SimpleNamespace
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from c1_tail_validate_streamed import grid_digest,cached_rows,contractions,validate_provenance_modes
from c1_tail_bounds import CP,CR

def toy_spectrum(edges,order):
    # A positive affine opacity is a numerical unit input, not an EOS state.
    gl,gw=np.polynomial.legendre.leggauss(order);mid=(edges[:-1]+edges[1:])/2;half=np.diff(edges)/2
    x=(mid[:,None]+half[:,None]*gl).ravel();w=(half[:,None]*gw).ravel();decay=np.exp(-x);den=-np.expm1(-x)
    wp=w*x**3*decay/den/CP;wr=w*x**4*decay/den**2/CR;basis=np.array([np.ones_like(x),x])
    return type('ToySpectrum',(),dict(x=x,w=w,basis=basis,pk=basis@wp,wr=wr))()

class StreamingTests(unittest.TestCase):
    def test_provenance_modes_fail_closed(self):
        fields=dict(compare_original_pilot_directory=None,
                    compare_original_pilot_index_sha256=None,
                    cache_directory=None,cache_index_sha256=None)
        comparison=dict(compare_original_pilot_index_sha256='old-index',
                        compare_original_pilot_input_sha256='old-input')
        case=dict(original_tail_comparison_keys=[['rho','T']])
        cache=dict(external_cache_index_sha256='cache-index',external_cache_runner_sha256='old-runner')
        validate_provenance_modes({}, {}, SimpleNamespace(**fields))
        for declared_case,auth in ((case,comparison),({},comparison),(case,{}),({},cache),({},dict(original_tail_comparison_keys=[['rho','T']])),(dict(compare_original_pilot_index_sha256='old-index'),{})):
            with self.subTest(auth=auth,case=declared_case):
                with self.assertRaises(ValueError):
                    validate_provenance_modes(declared_case,auth,SimpleNamespace(**fields))
        for mode,auth,declared_case in (('comparison',comparison,case),('cache',cache,{})):
            names=(['compare_original_pilot_directory','compare_original_pilot_index_sha256']
                   if mode=='comparison' else ['cache_directory','cache_index_sha256'])
            complete=dict(fields);complete[names[0]]=Path('/unused');complete[names[1]]='index'
            validate_provenance_modes(declared_case,auth,SimpleNamespace(**complete))
            with self.assertRaises(ValueError):
                validate_provenance_modes({}, {}, SimpleNamespace(**complete))
            for missing in names:
                incomplete=dict(complete);incomplete[missing]=None
                with self.assertRaises(ValueError):
                    validate_provenance_modes(declared_case,auth,SimpleNamespace(**incomplete))
            broken=dict(auth);broken.pop(next(iter(broken)))
            with self.assertRaises(ValueError):
                validate_provenance_modes(declared_case,broken,SimpleNamespace(**complete))

    def test_unchanged_nodes_weights_and_positive_sums(self):
        coefficients=np.array([[2.,.01],[3.,.02]])
        for a,b in ((1e-10,1e-8),(100.,150.)):
            edges=np.geomspace(a,b,73)
            for order in (2,4):
                full=toy_spectrum(edges,order);before=contractions(full,coefficients);parts=[[],[]];xx=[];ww=[]
                for i in range(0,len(edges)-1,11):
                    chunk=toy_spectrum(edges[i:min(i+11,len(edges)-1)+1],order);xx.extend(chunk.x);ww.extend(chunk.w)
                    for state,value in enumerate(contractions(chunk,coefficients)):parts[state].append(value)
                self.assertEqual(grid_digest(full.x),grid_digest(xx));self.assertEqual(grid_digest(full.w),grid_digest(ww))
                after=[(math.fsum(p[0] for p in row),math.fsum(p[1] for p in row)) for row in parts]
                np.testing.assert_allclose(after,before,rtol=1e-14,atol=0)

    def test_external_reference_never_relabels_or_writes(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);identity={'actual_original_runner':'frozen-old'};rows=[dict(key=['0x1.0p+0','0x1.0p+1'],state_id=73,passed=True)]
            raw=root/'T0000.states.jsonl';raw.write_text(json.dumps(rows[0])+'\n');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            receipt=root/'T0000.json';receipt.write_text(json.dumps(dict(status='pass',identity=identity,states_sha256=sha(raw))))
            group=dict(receipt=receipt.name,receipt_sha256=sha(receipt));original_bytes=(receipt.read_bytes(),raw.read_bytes())
            path,record,got=cached_rows(root,group,{tuple(rows[0]['key'])},identity)
            self.assertEqual(record['identity'],identity);self.assertEqual(got[0]['state_id'],73);self.assertEqual(path,receipt)
            self.assertEqual(original_bytes,(receipt.read_bytes(),raw.read_bytes()))
            with self.assertRaises(ValueError):cached_rows(root,group,{tuple(rows[0]['key'])},{'actual_original_runner':'new'})

if __name__=='__main__':unittest.main()
