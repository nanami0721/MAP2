import sys,pathlib,subprocess,json
if '--manifest' in sys.argv:
 _path=pathlib.Path(sys.argv[sys.argv.index('--manifest')+1])
 if json.loads(_path.read_text()).get('schema_version') in (3,4):
  sys.exit(subprocess.call([sys.executable,str(pathlib.Path(__file__).with_name('plot_nd.py'))]+sys.argv[1:]))
import argparse,pathlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from metrics import assemble,primitive,sha
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output-dir',required=True);a=p.parse_args();u,m=assemble(a.manifest);c=m['metadata']['config'];rho,v,pressure=primitive(u,c['gamma']);nx,ny,_=c['global_shape'];dx=1/nx;dy=1/ny;omega=(np.roll(v[1],-1,1)-np.roll(v[1],1,1))/(2*dx)-(np.roll(v[0],-1,0)-np.roll(v[0],1,0))/(2*dy);out=pathlib.Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.size':11,'axes.titlesize':13,'figure.dpi':160});fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
for ax,data,label,cmap,limits in [(axes[0],rho,r'Density $\rho$','viridis',(1,2)),(axes[1],omega,r'Vorticity $\omega_z$','RdBu_r',(-25,25))]:
 im=ax.imshow(data,origin='lower',extent=(0,1,0,1),interpolation='nearest',cmap=cmap,vmin=limits[0],vmax=limits[1]);ax.set(xlabel='x',ylabel='y',title=label,aspect='equal');fig.colorbar(im,ax=ax,shrink=.86)
fig.suptitle(f'Periodic smooth KHI | {nx}×{ny} | t = {m["time"]:g} | Euler, FP64',fontsize=14)
for ext in ['png','pdf','svg']:fig.savefig(out/f'khi_density_vorticity.{ext}',dpi=180)
(out/'figure-source.json').write_text(json.dumps({'source_manifest':str(pathlib.Path(a.manifest).resolve()),'source_manifest_sha256':sha(a.manifest),'time':m['time'],'nstep':m['nstep'],'grid':[nx,ny],'density_limits':[1,2],'vorticity_limits':[-25,25],'vorticity_definition':'periodic centered differences from assembled cell-center v=m/rho; no RK ghosts','density_actual_range':[float(rho.min()),float(rho.max())],'vorticity_actual_range':[float(omega.min()),float(omega.max())],'note':'Color limits clip only visualization, never stored data.'},indent=2)+'\n')
