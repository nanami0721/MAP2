#!/usr/bin/env python3
"""Freeze new-only tail keys and genuinely new full-check points; no physics."""
import argparse,json
from pathlib import Path
from sources import sha256

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--new-source-input',type=Path,required=True);ap.add_argument('--new-source-input-sha256',required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if sha256(a.new_source_input)!=a.new_source_input_sha256:raise ValueError('new source input changed')
    if a.output.exists():raise ValueError('new immutable tail-point proposal path required')
    source=json.loads(a.new_source_input.read_text());keys=[s['key'] for s in source['states']];byT={}
    for n in source['nodes']:byT.setdefault(n['base_state_key'][1],[]).append(n)
    columns=sorted(byT,key=float.fromhex)
    if len(columns)<6:raise ValueError('need6distinct new-node T columns')
    positions=[round(k*(len(columns)-1)/5) for k in range(6)];selected=[]
    for position in positions:
        nodes=sorted(byT[columns[position]],key=lambda n:n['i']);ranks=[round(k*(len(nodes)-1)/3) for k in range(4)]
        for rank in ranks:
            n=nodes[rank];selected.append(dict(key=n['base_state_key'],i=n['i'],j=n['j'],new_T_column_quantile_index=position,density_rank=rank,reason='New-node T-column quantile and density quartile; no old endpoint or new source integral used'))
    checks=[s['key'] for s in selected]
    if len({tuple(k) for k in checks})!=24 or not {tuple(k) for k in checks}<={tuple(k) for k in keys}:raise ValueError('new-only full checks not24distinct source states')
    out=dict(format='map.opacity.finite_cutoff_input.v1',status='proposed_new_only_supplement_pending_completed_raw_and_release',mode='new_only_tail_supplement',training_input_sha256=a.new_source_input_sha256,raw_index_sha256=None,baseline_x=[1e-8,100],extended_x=[1e-10,150],mean_cutoff_budget=1e-4,tail_quadrature_control=1e-6,monolithic_chunk_intervals=32768,state_keys=keys,separate_monolithic_same_backend_keys=checks,separate_monolithic_selection=selected,limits=dict(max_states=len(keys),max_distinct_T=len({k[1] for k in keys}),max_full_extended_checks=24,max_wall_seconds=1800,max_RSS_bytes=4000000000,max_disk_bytes=500000000,workers=1),selection_script_sha256=sha256(__file__),scope='Only the new source generation: no old74545point coverage or old24check is relabelled. Original tail records remain separate provenance; final evidence joins disjoint exact-key sets after both jobs pass.',launch_condition='Complete new-only raw source and cached replay first; bind its final raw-index SHA in a separate execution release; no parallel large source job.')
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n');print(a.output,sha256(a.output))

if __name__=='__main__':main()
