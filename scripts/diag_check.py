import json,pathlib,sys
import numpy as np
from metrics import assemble,enstrophy,events,primitive
reports=[]
for run in sys.argv[1:]:
 u,m=assemble(events(run)[0]);c=m['metadata']['config'];nx,ny,_=c['global_shape'];dx=1/nx;dy=1/ny;x=(np.arange(nx)+.5)*dx;y=(np.arange(ny)+.5)*dy;_,v,_=primitive(u,c['gamma']);omega=(np.roll(v[1],-1,1)-np.roll(v[1],1,1))/(2*dx)-(np.roll(v[0],-1,0)-np.roll(v[0],1,0))/(2*dy);exact=np.sin(4*np.pi*dx)/dx*np.cos(4*np.pi*x[None,:])-np.sin(2*np.pi*dy)/dy*np.cos(2*np.pi*y[:,None]);dinf=float(np.max(np.abs(omega-exact)));expected=( (np.sin(4*np.pi*dx)/dx)**2+(np.sin(2*np.pi*dy)/dy)**2)/4;err=abs(enstrophy(u,c)-expected);reports.append(dict(run=run,Dinf=dinf,enstrophy_error=float(err),status='pass'if dinf<=1e-12 and err<=1e-11 else'fail'))
print(json.dumps(dict(test='S2-DIAG',status='pass'if all(r['status']=='pass'for r in reports)else'fail',cases=reports),indent=2));sys.exit(0 if all(r['status']=='pass'for r in reports)else 1)
