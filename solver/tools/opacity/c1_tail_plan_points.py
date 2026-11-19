#!/usr/bin/env python3
"""Freeze exact cutoff pilot/full-check keys; read-only, never solve physics."""
import argparse,json,math
from pathlib import Path
from sources import sha256

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--training-input',type=Path,required=True);ap.add_argument('--training-input-sha256',required=True)
    ap.add_argument('--mode',choices=('pilot','full'),required=True);ap.add_argument('--raw-directory',type=Path);ap.add_argument('--raw-index-sha256')
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if sha256(a.training_input)!=a.training_input_sha256:raise ValueError('training input changed')
    if a.output.exists():raise ValueError('new immutable point-input path required')
    case=json.loads(a.training_input.read_text());x=case['logrho'];y=case['logT'];selections=[]
    if a.mode=='pilot':
        for j in (0,len(y)-1):
            nodes=sorted((n for n in case['nodes'] if n['j']==j),key=lambda n:n['i'])
            for n,reason in ((nodes[0],'physical density low endpoint'),(nodes[-1],'physical density high endpoint')):
                selections.append(dict(key=n['base_state_key'],i=n['i'],j=j,rho=math.exp(x[n['i']]),T=math.exp(y[j]),reason=reason))
        keys=[p['key'] for p in selections]
    else:
        if a.raw_directory is None or a.raw_index_sha256 is None:raise ValueError('full check selection needs completed raw index')
        ip=a.raw_directory/'index.json'
        if sha256(ip)!=a.raw_index_sha256:raise ValueError('raw index changed')
        index=json.loads(ip.read_text())
        if index['status']!='all_raw_states_and_mixed_jets_complete_not_opacity_table':raise ValueError('full raw source collection incomplete')
        groups={g['key']:g for g in index['completed']}
        for nominal in (1500,2000,4000,6000,8000,10080):
            j=min(range(len(y)),key=lambda j:(abs(y[j]-math.log(nominal)),j));g=groups[float(y[j]).hex()];rp=a.raw_directory/g['receipt']
            if sha256(rp)!=g['receipt_sha256']:raise ValueError('raw source receipt changed')
            receipt=json.loads(rp.read_text());raw=a.raw_directory/receipt['raw']
            if receipt['status']!='complete' or sha256(raw)!=receipt['raw_sha256']:raise ValueError('raw references incomplete')
            rows={tuple(r['state']['key']):r for r in map(json.loads,raw.open())};nodes=sorted((n for n in case['nodes'] if n['j']==j),key=lambda n:n['i']);chosen=[];seen=set()
            def add(node,reason):
                key=tuple(node['base_state_key'])
                if key in seen:return
                r=rows[key]
                if not r['controls']['passed']:raise ValueError('raw source reference control failed')
                seen.add(key);chosen.append(dict(key=list(key),i=node['i'],j=j,rho=r['state']['rho'],T=r['state']['T'],nominal_T=nominal,reason=reason,cached_temperature_derivatives=[d[1] for d in r['reference']['order4']['fine']['log_derivatives']]))
            add(nodes[0],'physical density low endpoint');add(nodes[-1],'physical density high endpoint')
            for mean,label in ((0,'largest remaining absolute Planck Fy'),(1,'largest remaining absolute Rosseland Fy')):
                ranking=sorted(nodes,key=lambda n:(-abs(rows[tuple(n['base_state_key'])]['reference']['order4']['fine']['log_derivatives'][mean][1]),n['i']))
                add(next(n for n in ranking if tuple(n['base_state_key']) not in seen),label)
            if len(chosen)!=4:raise ValueError('full cutoff column must have4distinct densities')
            selections.extend(chosen)
        keys=[s['key'] for s in case['states']]
    monolithic=[p['key'] for p in selections]
    if len({tuple(k) for k in monolithic})!=len(monolithic):raise ValueError('duplicate separate-monolithic cutoff key')
    out=dict(format='map.opacity.finite_cutoff_input.v1',status='proposed_pending_separate_parent_tail_release',mode=a.mode,training_input_sha256=a.training_input_sha256,raw_index_sha256=a.raw_index_sha256,baseline_x=[1e-8,100],extended_x=[1e-10,150],mean_cutoff_budget=1e-4,tail_quadrature_control=1e-6,monolithic_chunk_intervals=32768,state_keys=keys,separate_monolithic_same_backend_keys=monolithic,separate_monolithic_selection=selections,limits=dict(max_states=4,max_distinct_T=2,max_full_extended_checks=4,max_wall_seconds=120,max_RSS_bytes=4000000000,max_disk_bytes=100000000,workers=1) if a.mode=='pilot' else dict(max_states=len(keys),max_distinct_T=len({k[1] for k in keys}),max_full_extended_checks=24,max_wall_seconds=2700,max_RSS_bytes=4000000000,max_disk_bytes=1000000000,workers=1),selection_script_sha256=sha256(__file__),launch_condition='Do not execute while the original large collection runs; complete parent source audit and a separate exact-code/raw-index authorization are required.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n');print(str(a.output),sha256(a.output))

if __name__=='__main__':main()
