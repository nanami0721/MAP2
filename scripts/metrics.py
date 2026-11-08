"""Independent output assembly/diagnostics. Does not import solver numerical code."""
import csv,hashlib,json,pathlib,sys,time
import numpy as np
import h5py
METRIC_VERSION='periodic-centered-v1'
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def assemble(path):
 path=pathlib.Path(path);m=json.loads(path.read_text());meta=m['metadata'];c=meta['config'];nx,ny,nz=c['global_shape']
 if m['schema_version']!=1 or nz!=1:raise ValueError('unsupported schema/dimension')
 for key in ['time','nstep','output_event_id']:
  if m[key]!=meta[key]:raise ValueError('manifest/metadata '+key+' mismatch')
 u=np.empty((5,ny,nx),dtype=np.float64);covered=np.zeros((ny,nx),dtype=np.uint8);ids=set();nb=0
 for s in m['shards']:
  rel=pathlib.Path(s['path'])
  if rel.is_absolute() or '..' in rel.parts:raise ValueError('unsafe shard path')
  p=path.parent/rel
  if p.stat().st_size!=s['bytes'] or sha(p)!=s['sha256']:raise ValueError('missing/corrupt shard')
  with h5py.File(p,'r') as f:
   raw=bytes(f['metadata/json'][:])
   if hashlib.sha256(raw).hexdigest()!=m['metadata_sha256']:raise ValueError('metadata hash mismatch')
   if json.loads(raw.decode())!=meta:raise ValueError('inconsistent time/metadata')
   starts=f['blocks/global_cell_start'][:];shapes=f['blocks/shape'][:];logical=f['blocks/logical'][:];levels=f['blocks/level'][:];bid=f['blocks/id'][:];data=f['fields/U'][:]
   if list(f['metadata/global_shape'][:])!=[nx,ny,1] or data.dtype!=np.dtype('float64'):raise ValueError('shape/precision mismatch')
   for b,(start,shape) in enumerate(zip(starts,shapes)):
    x,y,z=map(int,start);bx,by,bz=map(int,shape)
    if z!=0 or bz!=1 or levels[b]!=0 or bid[b] in ids or x<0 or y<0 or x+bx>nx or y+by>ny or list(logical[b])!=[x//bx,y//by,0] or x%bx or y%by:raise ValueError('invalid/duplicate block')
    if int(bid[b])!=x//bx+(nx//bx)*(y//by):raise ValueError('invalid BlockId')
    ids.add(int(bid[b]));covered[y:y+by,x:x+bx]+=1;u[:,y:y+by,x:x+bx]=data[b,:,0];nb+=1
 if nb!=m['global_block_count'] or np.any(covered!=1):raise ValueError('missing/overlapping cells')
 if not np.isfinite(u).all():raise ValueError('nonfinite output')
 return u,m

def primitive(u,gamma):
 rho=u[0];vel=u[1:4]/rho;p=(gamma-1)*(u[4]-.5*np.sum(u[1:4]*vel,axis=0));return rho,vel,p

def enstrophy(u,c):
 if c['boundary_x']!='periodic' or c['boundary_y']!='periodic':raise ValueError('periodic enstrophy metric requires both boundaries periodic')
 _,v,_=primitive(u,c['gamma']);nx,ny,_=c['global_shape'];lo,hi,yl,yh,*_=c['bounds'];dx=(hi-lo)/nx;dy=(yh-yl)/ny
 omega=(np.roll(v[1],-1,axis=1)-np.roll(v[1],1,axis=1))/(2*dx)-(np.roll(v[0],-1,axis=0)-np.roll(v[0],1,axis=0))/(2*dy)
 return .5*np.mean(omega*omega)

def output_diagnostics(run):
 start=time.perf_counter();run=pathlib.Path(run);rows=[]
 for path in events(run):
  u,m=assemble(path);meta=m['metadata'];c=meta['config'];rows.append(dict(schema_version=1,run_id=meta['run_id'],output_event_id=m['output_event_id'],nstep=m['nstep'],time=m['time'],source_manifest_sha256=sha(path),metric_version=METRIC_VERSION,enstrophy=enstrophy(u,c),assembly_status='pass'))
 if not rows:raise ValueError('no committed outputs')
 with (run/'diagnostics_output.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 return dict(outputs=len(rows),offline_seconds=time.perf_counter()-start,global_U_bytes=int(max(np.prod(assemble(p)[0].shape)*8 for p in events(run))))

def norm(a,b,scale):
 x=np.abs(a-b)/np.array(scale)[:,None,None];return dict(D1=float(np.mean(x)),Dinf=float(np.max(x)))

def events(run):
 paths=list(pathlib.Path(run).glob('event_*/manifest.json'))+list(pathlib.Path(run).glob('terminal_snapshot/manifest.json'));return sorted(paths,key=lambda p:json.loads(p.read_text())['time'])

def conservation(run,scale):
 with (pathlib.Path(run)/'diagnostics_online.csv').open() as f:rows=list(csv.DictReader(f))
 q=np.array([[float(r[k]) for k in ['mass','mx','my','mz','total_energy']]for r in rows]);u,m=assemble(events(run)[0]);c=m['metadata']['config'];area=(c['bounds'][1]-c['bounds'][0])*(c['bounds'][3]-c['bounds'][2]);den=np.mean(np.abs(u),axis=(1,2))*area+np.array(scale)*area
 return float(np.max(np.abs(q-q[0])/den)),rows

def validate_uniform(run):
 paths=events(run);a,ma=assemble(paths[0]);b,mb=assemble(paths[-1]);s=json.loads((pathlib.Path(run)/'summary.json').read_text());n=norm(a,b,[1,1,1,1,3]);con,_=conservation(run,[1,1,1,1,3]);ok=n['Dinf']<=1e-12 and con<=1e-11 and s['nstep']==100 and mb['nstep']==100 and s['retry_count_total']==0 and s['reconstruction_fallback_count_total']==0 and s['hlle_count_total']==0
 return dict(test='T01',status='pass' if ok else 'fail',**n,conservation=con,summary=s)

def smooth_error(run):
 u,m=assemble(events(run)[-1]);c=m['metadata']['config'];nx,ny,_=c['global_shape'];x=(np.arange(nx)+.5)/nx;y=(np.arange(ny)+.5)/ny;t=m['time'];rho=1+.2*np.sinc(1/nx)*np.sinc(1/ny)*np.sin(2*np.pi*(x[None,:]+y[:,None]-t));
 if abs(t-1)>1e-14 or nx!=ny or nx not in [32,64,128] or c['problem']!='smooth_advection':raise ValueError('T02 requires square 32/64/128 at t=1')
 err=float(np.mean(np.abs(u[0]-rho)));con,_=conservation(run,[1,1,1,1,3]);s=json.loads((pathlib.Path(run)/'summary.json').read_text());return dict(n=nx,rho_L1=err,conservation=con,retry=s['retry_count_total'],status='metrics_only' if con<=1e-11 and s['retry_count_total']==0 else 'fail')

def validate_sod(run):
 from exact_sod import cell_average
 u,m=assemble(events(run)[-1]);c=m['metadata']['config'];rho,vel,p=primitive(u,c['gamma']);rot=c['problem']=='sod_y';
 if abs(m['time']-.2)>1e-14 or c['global_shape']!=([8,512,1]if rot else[512,8,1]) or c['gamma']!=1.4:raise ValueError('T03 requires specified 512x8 rotated grid, gamma1.4, t=.2')
 n=c['global_shape'][1 if rot else 0];ref,q=cell_average(n,m['time'],16);ref32,_=cell_average(n,m['time'],32);qualification=float(np.mean(np.abs(ref-ref32)));values=np.stack([rho,vel[1 if rot else 0],p]);line=values.mean(axis=2 if rot else 1);errors=np.mean(np.abs(line-ref),axis=1);trans=float(np.max(np.abs(values-(line[:,:,None] if rot else line[:,None,:]))));s=json.loads((pathlib.Path(run)/'summary.json').read_text());initial,mi=assemble(events(run)[0]);area=(c['bounds'][1]-c['bounds'][0])*(c['bounds'][3]-c['bounds'][2]);budget=np.array(s['boundary_flux_integral']);residual=float(np.max(np.abs(np.mean(u-initial,axis=(1,2))*area+budget)/(np.mean(np.abs(initial),axis=(1,2))*area+np.array([1,1,1,1,3])*area)));ok=residual<=1e-10 and np.all(errors<=np.array([.03,.04,.04]))and qualification<1e-8 and trans<=1e-12 and rho.min()>1e-12 and p.min()>1e-12 and s['retry_count_total']==0
 return dict(test='T03',status='pass' if ok else 'fail',rho_L1=float(errors[0]),velocity_L1=float(errors[1]),pressure_L1=float(errors[2]),quadrature_16_32_L1=qualification,transverse_Dinf=trans,exact_root=q,boundary_budget_residual=residual)


def compare_runs(run,reference,suite='compare'):
 pa,pb=events(run),events(reference)
 if not pa or not pb:raise ValueError('missing comparison events')
 a,ma=assemble(pa[-1]);b,mb=assemble(pb[-1]);ca=ma['metadata']['config'];cb=mb['metadata']['config']
 if ma['time']!=mb['time']:raise ValueError('comparison times differ')
 ia={k:v for k,v in ca.items()if k not in ['block_shape','packs_per_rank']};ib={k:v for k,v in cb.items()if k not in ['block_shape','packs_per_rank']}
 if ia!=ib:raise ValueError('comparison physical/numerical/schedule configuration differs')
 if suite=='backend':
  backends={ma['metadata']['backend'],mb['metadata']['backend']}
  if backends!={'Serial','Cuda'}:raise ValueError('T05 requires actual Serial and Cuda backends')
 scale=[2,1,1,1,4]if ca['problem']=='khi_periodic_smooth_v1'else[1,1,1,1,3];n=norm(a,b,scale);ok=n['Dinf']<=1e-9 and n['D1']<=1e-10
 return dict(status='pass'if ok else'fail',**n,time=ma['time'],reference_time=mb['time'],backend_a=ma['metadata']['backend'],backend_b=mb['metadata']['backend'])

# Schema-3 production path. Schema-1/2 historical readers remain above.
from nd_metrics import is_schema3 as _nd3, audit as _nd_audit, assemble as _nd_assemble, events as _nd_events, entropy_error as _nd_entropy, compare as _nd_compare
_legacy_uniform,_legacy_smooth,_legacy_sod,_legacy_output=validate_uniform,smooth_error,validate_sod,output_diagnostics

def validate_uniform(run):
 if not _nd3(run):return _legacy_uniform(run)
 result=_nd_audit(run);ev=_nd_events(run);a=_nd_assemble(ev[0]);b=_nd_assemble(ev[-1]);err=float(np.max(np.abs(a['U']-b['U'])/np.maximum(1,np.abs(a['U']))))
 result.update(test='T01',Dinf=err,status='pass' if err<1e-12 else 'fail');return result

def smooth_error(run):
 if not _nd3(run):return _legacy_smooth(run)
 qualification=_nd_audit(run);result=_nd_entropy(run);result['conservation']=qualification['conservation_relative'];return result

def validate_sod(run):
 if not _nd3(run):return _legacy_sod(run)
 from exact_sod import cell_average
 result=_nd_audit(run);a=_nd_assemble(_nd_events(run)[-1]);c=a['metadata']['config'];d=1 if c['problem']=='sod_y' else 'xyz'.index(c['wave_direction']);t=a['metadata']['clock']['time'];n=c['global_shape'][d]
 if c['gamma']!=1.4:raise ValueError('exact Sod reference requires gamma=1.4')
 ref,_=cell_average(n,t,32);rho=a['U'][0];vel=a['U'][1+d]/rho;p=a['p'];axes=tuple(i for i in range(3) if i!=2-d);line=np.stack([rho,vel,p]).mean(axis=tuple(i+1 for i in axes));errors=np.mean(np.abs(line-ref),axis=1)
 result.update(test='T03',rho_L1=float(errors[0]),velocity_L1=float(errors[1]),pressure_L1=float(errors[2]),status='pass' if np.all(errors<np.array([.03,.04,.04])) else 'fail');return result

def output_diagnostics(run):
 if not _nd3(run):return _legacy_output(run)
 return _nd_audit(run)
