#!/usr/bin/env python3
"""Diagnostic density/pressure plot from schema-3/4 raw fields; 3D uses stated z slice."""
import argparse,json,pathlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nd_metrics import assemble,sha,set_table_override
p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--z-index',type=int);p.add_argument('--eos-table');a=p.parse_args();set_table_override(a.eos_table);raw=assemble(a.manifest);c=raw['metadata']['config'];d=c['ndim'];z=a.z_index if a.z_index is not None else c['global_shape'][2]//2
if not 0<=z<c['global_shape'][2]:raise ValueError('z slice outside field')
out=pathlib.Path(a.output_dir);out.mkdir(parents=True,exist_ok=True);fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,field,label in zip(axes,[raw['U'][0],raw['p']],['Density','Pressure']):
 if d==1:ax.plot(c['bounds'][0]+(np.arange(field.shape[-1])+.5)*raw['dx'][0],field[0,0]);ax.set(xlabel='x',ylabel=label)
 else:im=ax.imshow(field[z],origin='lower',extent=c['bounds'][:4],interpolation='nearest',aspect='equal');fig.colorbar(im,ax=ax,label=label);ax.set(xlabel='x',ylabel='y')
 ax.set_title(label)
fig.suptitle(f"{d}D{c['ncomp']}V {c['physics']} t={raw['metadata']['clock']['time']:g}"+(f' z-index={z}' if d==3 else ''))
for ext in ['png','pdf','svg']:fig.savefig(out/f'fields.{ext}',dpi=160)
(out/'figure-source.json').write_text(json.dumps(dict(manifest=str(pathlib.Path(a.manifest).resolve()),manifest_sha256=sha(a.manifest),z_index=z if d==3 else None,fields=['rho','pressure'],ndim=d,ncomp=c['ncomp']),indent=2)+'\n')
