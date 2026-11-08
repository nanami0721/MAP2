"""Qualification of independent AthenaK reference; no solver flux imports."""
import hashlib,json,pathlib,sys
import numpy as np
root=pathlib.Path(sys.argv[1]);pair=sys.argv[2:]or['1024','2048']
def series(n):
 p=root/'runs'/('n'+n)/('map_khi_'+n+'.user.hst');d=np.loadtxt(p);expected=np.arange(21)*.05
 if d.shape!=(21,11)or np.max(np.abs(d[:,0]-expected))>2e-14:raise ValueError('reference missing exact event samples')
 amp=2*np.hypot(d[:,8],d[:,9])/d[:,10];ky=d[:,7];mask=(d[:,0]>=.2-1e-14)&(d[:,0]<=.8+1e-14);t=d[mask,0];y=np.log(amp[mask]);g=float(np.sum((t-t.mean())*(y-y.mean()))/np.sum((t-t.mean())**2));res=float(np.sqrt(np.mean((y-(y.mean()+g*(t-t.mean())))**2)));return d[:,0],amp,ky,g,res,p
lo,hi=map(series,pair);mask=hi[0]>=.2-1e-14;ea=np.abs(hi[1]-lo[1])/np.maximum(abs(hi[1]),1e-5);ek=np.abs(hi[2]-lo[2])/np.maximum(abs(hi[2]),1e-8);eg=abs(hi[3]-lo[3])/max(abs(hi[3]),.1);qualified=max(ea[mask].max(),ek[mask].max(),eg)<=.01
result={'status':'pass'if qualified else'fail','test':'T04-reference-qualification','pair':pair,'A_max_relative':float(ea[mask].max()),'Ky_max_relative':float(ek[mask].max()),'growth_relative':eg,'growth_coarse':lo[3],'growth_fine':hi[3],'growth_fit_rms_coarse':lo[4],'growth_fit_rms_fine':hi[4],'threshold':.01,'samples':[],'sources':[]}
for row in zip(hi[0],lo[1],hi[1],ea,lo[2],hi[2],ek):result['samples'].append(dict(zip(['time','A_coarse','A_fine','A_relative','Ky_coarse','Ky_fine','Ky_relative'],map(float,row))))
for x in [lo,hi]:result['sources'].append({'path':str(x[-1]),'sha256':hashlib.sha256(x[-1].read_bytes()).hexdigest()})
print(json.dumps(result,indent=2));(root/('qualification-'+'-'.join(pair)+'.json')).write_text(json.dumps(result,indent=2)+'\n');sys.exit(0 if qualified else 1)
