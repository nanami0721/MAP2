"""Read-only raw MHD fields and frozen independent acceptance calculations."""
import csv,hashlib,json,pathlib
import numpy as np
import h5py
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(pathlib.Path(p).read_text())
def field(path,event=None):
 path=pathlib.Path(path)
 if event is not None:path=path/event
 elif path.is_file():path=path.parent
 elif not (path/'manifest.json').exists():
  dirs=[q for q in list(path.glob('event_*'))+[path/'terminal_snapshot'] if (q/'manifest.json').is_file()]
  if not dirs:raise ValueError('no committed MHD field snapshot')
  path=max(dirs,key=lambda q:(load(q/'manifest.json')['time'],load(q/'manifest.json')['nstep']))
 j=load(path/'manifest.json');c=j['config'];nx,ny,_=c['global_shape'];bx,by,_=c['block_shape'];nbx=nx//bx
 U=np.full((6,ny,nx),np.nan);X=np.full((ny,nx+1),np.nan);Y=np.full((ny+1,nx),np.nan);maxdup=0
 for sh in j['shards']:
  assert (path/sh['file']).stat().st_size==sh['bytes'] and sha(path/sh['file'])==sh['sha256']
  with h5py.File(path/sh['file']) as f:
   raw=bytes(f['metadata_json'][:]);assert hashlib.sha256(raw).hexdigest()==j['metadata_sha256']
   assert json.loads(raw.decode())==j['metadata']
   for key,value in j['metadata'].items():assert j[key]==value
   for k,b in enumerate(f['BlockId'][:]):
    b=int(b);x=(b%nbx)*bx;y=(b//nbx)*by;U[:,y:y+by,x:x+bx]=f['U'][k];xx=f['BxFace'][k,0];yy=f['ByFace'][k,0]
    for target,value in [(X[y:y+by,x:x+bx+1],xx),(Y[y:y+by+1,x:x+bx],yy)]:
     mask=np.isfinite(target)
     if mask.any():maxdup=max(maxdup,float(np.max(np.abs(target[mask]-value[mask]))))
     target[:]=value
 assert np.isfinite(U).all() and np.isfinite(X).all() and np.isfinite(Y).all()
 B=np.array([.5*(X[:,:-1]+X[:,1:]),.5*(Y[:-1,:]+Y[1:,:]),U[5]])
 p=(c['gamma']-1)*((U[4]-.5*np.sum(U[1:4]**2,axis=0)/U[0])-.5*np.sum(B**2,axis=0))
 dx=(c['bounds'][1]-c['bounds'][0])/nx;dy=(c['bounds'][3]-c['bounds'][2])/ny
 div=np.diff(X,axis=1)/dx+np.diff(Y,axis=0)/dy
 return dict(U=U,X=X,Y=Y,B=B,p=p,div=div,meta=j,maxdup=maxdup,dx=dx,dy=dy,path=str(path))
def common(C,name,p):
 p=pathlib.Path(p);j=load(p/'run_summary.json');f=field(p)
 if f['meta']['time']!=j['time'] or f['meta']['nstep']!=j['nstep'] or f['meta']['source_sha256']!=j['source_sha256'] or f['meta']['config']!=j['config']:raise ValueError('selected raw terminal state disagrees with run summary')
 initial=field(p,'event_0000') if (p/'event_0000').exists() else None
 if initial is None:
  parent=f['meta']['parent_manifest_sha256'];provided=getattr(C,'initial_manifest',None)
  choices=[pathlib.Path(provided)] if provided else p.parent.glob('*/event_*/manifest.json')
  matches=[q for q in choices if q.is_file() and sha(q)==parent]
  if not matches:raise ValueError('restart validation needs raw parent checkpoint; use --initial-manifest')
  initial=field(matches[0])
 def integrals(ff):
  vol=ff['dx']*ff['dy'];return np.r_[np.sum(ff['U'],axis=(1,2))*vol,.5*np.sum(ff['B']**2)*vol,np.sum(ff['B'][0])*vol,np.sum(ff['B'][1])*vol]
 raw_initial=integrals(initial);raw_final=integrals(f);budget=np.array(j['boundary_flux_budget']);res=raw_final[:6]-raw_initial[:6]+budget
 stored_error=max(float(np.max(abs(raw_initial-np.array(j['initial_integrals']))/np.maximum(1.,abs(raw_initial)))),float(np.max(abs(raw_final-np.array(j['final_integrals']))/np.maximum(1.,abs(raw_final)))),float(np.max(abs(res-np.array(j['conservation_residual']))/np.maximum(1.,abs(raw_initial[:6])))))
 norm=float(np.max(abs(f['div'])))*min(f['dx'],f['dy'])/max(1.,float(np.max(abs(f['B']))))
 scale=np.maximum(1.,abs(raw_initial[:6]));con=float(np.max(abs(res)/scale))
 magnetic_flux_change=float(np.max(abs(raw_final[7:9]-raw_initial[7:9])))
 div_increment=(float(np.max(abs(f['div']-initial['div']))) if initial is not None else j['final_divB_Linf']+j['initial_divB_Linf'])*min(f['dx'],f['dy'])/max(1.,float(np.max(abs(f['B']))))
 csv_error=0.
 if (p/'diagnostics_online.csv').exists():
  rows=list(csv.DictReader((p/'diagnostics_online.csv').open()))
  for event in sorted(list(p.glob('event_*'))+([p/'terminal_snapshot'] if (p/'terminal_snapshot/manifest.json').exists() else [])):
   ff=field(p,event.name);t=ff['meta']['time'];matches=[r for r in rows if abs(float(r['time'])-t)<1e-13]
   if len(matches)!=1:raise RuntimeError('missing/duplicate online event sample')
   row=matches[0];vol=ff['dx']*ff['dy'];values=dict(zip(['mass','mx','my','mz','total_energy','Bz_integral'],np.sum(ff['U'],axis=(1,2))*vol));values.update(magnetic_energy=.5*float(np.sum(ff['B']**2))*vol,Bx_integral=float(np.sum(ff['B'][0]))*vol,By_integral=float(np.sum(ff['B'][1]))*vol,min_rho=float(ff['U'][0].min()),min_p=float(ff['p'].min()),divB_Linf=float(np.max(abs(ff['div']))))
   csv_error=max(csv_error,max(abs(float(row[k])-v)/max(1.,abs(v)) for k,v in values.items()))
 periodic=j['config']['boundary_x']=='periodic' and j['config']['boundary_y']=='periodic'
 C.check(name+'-invariants',stored_error<1e-11 and (not periodic or np.max(abs(budget))==0) and norm<1e-12 and div_increment<1e-12 and (not periodic or magnetic_flux_change<1e-11) and csv_error<1e-11 and con<1e-10 and f['p'].min()>1e-12 and f['U'][0].min()>1e-12 and f['maxdup']==0 and j['energy_correction_count']==0,divB_normalized=norm,divB_increment_normalized=div_increment,magnetic_flux_change=magnetic_flux_change,online_offline_relative_error=csv_error,conservation_residual=con,min_p=float(f['p'].min()),shared_face_difference=f['maxdup'],rejected=j['rejected_attempts'],raw_summary_integral_residual_error=stored_error,selected_terminal=str(pathlib.Path(f['path']).name),selected_nstep=f['meta']['nstep'])
 return f

def compare(C,name,a,b,tol=1e-12):
 fa,fb=field(a),field(b);errors={k:float(np.max(abs(fa[k]-fb[k])))/max(1.,float(np.max(abs(fa[k]))),float(np.max(abs(fb[k])))) for k in ['U','X','Y']};C.check(name,max(errors.values())<tol,errors=errors,tolerance=tol)
def wave_error(p,kind):
 f=field(p);c=f['meta']['config'];t=f['meta']['time'];nx,ny,_=c['global_shape'];dx,dy=f['dx'],f['dy'];kx=0 if kind=='y' else 2*np.pi;ky=0 if kind=='x' else 2*np.pi;kn=np.hypot(kx,ky);nn=np.array([kx,ky])/kn;ee=np.array([-nn[1],nn[0]]);A=.1
 sinc=lambda x:np.sinc(x/np.pi)
 xx=(np.arange(nx)+.5)*dx;yy=(np.arange(ny)+.5)*dy;th=kx*xx[None,:]+ky*yy[:,None]-kn*t
 # exact volume average velocity and Bz, exact flux area average Bx/By
 s=A*np.sin(th)*sinc(.5*kx*dx)*sinc(.5*ky*dy);z=A*np.cos(th)*sinc(.5*kx*dx)*sinc(.5*ky*dy)
 vel=np.array([-ee[0]*s,-ee[1]*s,-z]);vnum=f['U'][1:4]/f['U'][0]
 tx=kx*np.arange(nx+1)[None,:]*dx+ky*yy[:,None]-kn*t;ty=kx*xx[None,:]+ky*np.arange(ny+1)[:,None]*dy-kn*t
 X=nn[0]+ee[0]*A*np.sin(tx)*sinc(.5*ky*dy);Y=nn[1]+ee[1]*A*np.sin(ty)*sinc(.5*kx*dx)
 errors=[float(np.mean(abs(vnum[v]-vel[v]))) for v in range(3)]+[float(np.mean(abs(f['X']-X))),float(np.mean(abs(f['Y']-Y))),float(np.mean(abs(f['U'][5]-z)))]
 return sum(errors),errors

