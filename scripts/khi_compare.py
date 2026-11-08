"""Compare frozen v1 KHI diagnostics against a qualified independent reference."""
import csv,hashlib,json,pathlib,sys
import numpy as np
from metrics import conservation
ref=pathlib.Path(sys.argv[1]);freeze=json.loads((ref/'FROZEN_REFERENCE.json').read_text())
if freeze['state']!='frozen-qualified'or freeze['qualification']['status']!='pass':raise ValueError('reference is not frozen and qualified')
for file,expected in freeze['files'].items():
 if hashlib.sha256((ref/file).read_bytes()).hexdigest()!=expected:raise ValueError('frozen reference changed: '+file)
fine=str(freeze['finest_reference']);data=np.loadtxt(ref/'runs'/('n'+fine)/('map_khi_'+fine+'.user.hst'));ta=data[:,0];ar=2*np.hypot(data[:,8],data[:,9])/data[:,10];kr=data[:,7];gr=freeze['qualification']['growth_fine'];reports=[]
for path in sys.argv[2:]:
 run=pathlib.Path(path);summary=json.loads((run/'summary.json').read_text());c=summary['config'];n=c['global_shape'][0]
 if c['problem']!='khi_periodic_smooth_v1'or c['global_shape']!=[n,n,1]or n not in [128,256,512]or c['gamma']!=5/3 or c['shear_a']!=.025 or c['perturb_sigma']!=.05 or c['perturb_amplitude']!=.01 or c['perturb_kx']!=4*np.pi or c['cfl']!=.3 or c['bounds']!=[0.,1.,0.,1.,0.,1.]:raise ValueError('not the frozen KHI v1 configuration')
 rows=list(csv.DictReader((run/'diagnostics_online.csv').open()));sample=[r for r in rows if int(r['output_event_id'])>=0 and float(r['time'])<=1+1e-14];t=np.array([float(r['time'])for r in sample]);a=np.array([float(r['A_mode'])for r in sample]);k=np.array([float(r['Ky'])for r in sample]);
 if len(t)!=21 or np.max(abs(t-ta))>2e-14:raise ValueError('missing/extra exact early-time diagnostic events')
 mask=(t>=.2-1e-14)&(t<=.8+1e-14);x=t[mask];y=np.log(a[mask]);g=float(np.sum((x-x.mean())*(y-y.mean()))/np.sum((x-x.mean())**2));fit_rms=float(np.sqrt(np.mean((y-(y.mean()+g*(x-x.mean())))**2)));amask=t>=.2-1e-14;ea=np.abs(a-ar)/np.maximum(abs(ar),1e-5);ek=np.abs(k-kr)/np.maximum(abs(kr),1e-8);eg=abs(g-gr)/max(abs(gr),.1);err=max(float(ea[amask].max()),float(ek[amask].max()),eg);threshold={128:.2,256:.1,512:.05}[n];con,_=conservation(run,[2,1,1,1,4]);growth=float(a[16]/a[4]);ok=err<=threshold and con<=1e-10 and summary['retry_count_total']==0 and summary['nan_count']==0
 if n==512:ok=ok and g>0 and growth>1.5
 reports.append(dict(n=n,run=str(run),status='pass'if ok else'fail',max_relative=err,A_max_relative=float(ea[amask].max()),Ky_max_relative=float(ek[amask].max()),growth_relative=eg,growth=g,growth_fit_rms=fit_rms,A08_over_A02=growth,threshold=threshold,conservation=con,retry=summary['retry_count_total'],reconstruction_fallback=summary['reconstruction_fallback_count_total'],hlle=summary['hlle_count_total']))
reports.sort(key=lambda r:r['n']);complete=[r['n']for r in reports]==[128,256,512];monotone=complete and reports[2]['max_relative']<=reports[1]['max_relative']+.01 and reports[1]['max_relative']<=reports[0]['max_relative']+.01
result=dict(test='T04',status='pass'if complete and monotone and all(r['status']=='pass'for r in reports)else'fail',reference_freeze_sha256=hashlib.sha256((ref/'FROZEN_REFERENCE.json').read_bytes()).hexdigest(),trend_with_one_percentage_point_budget=bool(monotone),cases=reports);print(json.dumps(result,indent=2));sys.exit(0 if result['status']=='pass'else 1)
