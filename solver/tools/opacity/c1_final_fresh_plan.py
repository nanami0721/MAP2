#!/usr/bin/env python3
"""Prepare deterministic final C1 random points/cost/recipes; never solve sources.

Only NumPy random generation, frozen geometry and existing receipts are read.
No continuum, chemistry, derivative spectrum or native solver is imported.
"""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
NESTED_SHA='7ca49720cca9195f5b302dc717d9da9ba5581c684061e03b4f257a5b9306c91e'
PLAN_SHA='933df6db013af914484fe57fdb0a5e21989e9f801ae90d5442909522fcc5dd21'

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def read(path):return json.loads(Path(path).read_text())
def pin(path):return dict(path=str(Path(path).resolve()),sha256=sha(path))
def checked(path,digest):
    if sha(path)!=digest:raise ValueError('frozen file changed: '+str(path))
    return Path(path)
def write(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')

def point_key(x,y):return (float(x).hex(),float(y).hex())
def physical_key(rho,T):return (float(rho).hex(),float(T).hex())

def sample(nested,seed):
    """Frozen j/sample/shared-v/ascending-i-u consumption, with no redraws."""
    x=np.asarray(nested['logrho'],dtype=np.float64);y=np.asarray(nested['logT'],dtype=np.float64)
    mask=np.asarray(nested['valid_cell'],dtype=bool)
    if mask.shape!=(len(x)-1,len(y)-1) or np.any(np.diff(x)<=0) or np.any(np.diff(y)<=0):raise ValueError('invalid grid')
    if not np.array_equal(mask,np.asarray(nested['mask_reason_flags'])==0):raise ValueError('physical mask/reason mismatch')
    generator=np.random.Generator(np.random.PCG64(seed).jumped(1));initial=generator.bit_generator.state
    points=[];draws=0;seen=set();seen_physical=set();groups={}
    for j in range(len(y)-1):
        cells=np.flatnonzero(mask[:,j])
        if not len(cells):continue
        for sample_id in range(4):
            v=float(generator.uniform(.05,.95));draws+=1;yy=(1-v)*y[j]+v*y[j+1];T=float(np.exp(yy))
            if not .05<v<.95:raise ValueError('random v outside frozen open interval; no redraw allowed')
            for i in cells:
                u=float(generator.uniform(.05,.95));draws+=1;xx=(1-u)*x[i]+u*x[i+1];rho=float(np.exp(xx))
                if not .05<u<.95 or not x[i]<xx<x[i+1] or not y[j]<yy<y[j+1]:raise ValueError('point not strictly inside cell')
                key=point_key(xx,yy);pkey=physical_key(rho,T)
                if key in seen or pkey in seen_physical:raise ValueError('duplicate random point; no redraw allowed')
                seen.add(key);seen_physical.add(pkey)
                row=dict(state_id=len(points),i=int(i),j=j,sample=sample_id,u=u,v=v,key=list(key),x=float(xx),y=float(yy),rho=rho,T=T,
                    original_physical_cell=nested['physical_parent_cell'][int(i)][j])
                points.append(row);groups.setdefault(key[1],[]).append(row)
    return points,dict(seed=seed,bit_generator='PCG64',jump=1,numpy_version=np.__version__,initial_state=initial,
        final_state=generator.bit_generator.state,uniform_draws=draws,samples_per_valid_child_cell=4,
        traversal='ascending j; sample0..3; one v draw; ascending eligible i each draws u',
        coordinate_arithmetic='yy=(1-v)*y[j]+v*y[j+1]; xx=(1-u)*x[i]+u*x[i+1]; rho/T=float(numpy.exp(xx/yy))',
        no_forced_midpoint=True,no_rejection_resampling=True),groups

def excluded_keys(document,kind):
    if kind=='training':return {tuple(row['key']) for row in document['states']},{physical_key(row['rho'],row['T']) for row in document['states']}
    if kind=='holdout':return {tuple(row['key']) for row in document['points']},{physical_key(row['rho'],row['T']) for row in document['points']}
    if kind=='seam_centers':
        rows=[row for row in document['rows'] if 'rho' in row and 'T' in row]
        return {point_key(np.log(row['rho']),np.log(row['T'])) for row in rows},{physical_key(row['rho'],row['T']) for row in rows}
    raise ValueError('unknown exclusion kind')

def cost(groups,raw_index,raw_directory):
    """Nearest existing exact-T group timing, no new basis or EOS execution."""
    donors=[];pins=[];population_bytes=raw_bytes=training_states=0
    for entry in raw_index['completed']:
        path=raw_directory/entry['receipt'];checked(path,entry['receipt_sha256']);row=read(path)
        if row['status']!='complete' or row['identity']!=raw_index['identity'] or row['states']!=entry['states']:raise ValueError('timing donor identity/status changed')
        donors.append((float.fromhex(entry['key']),row));pins.append(pin(path));training_states+=row['states']
        population_bytes+=(raw_directory/row['populations']).stat().st_size;raw_bytes+=(raw_directory/row['raw']).stat().st_size
    donors.sort(key=lambda item:item[0]);donor_y=np.asarray([item[0] for item in donors]);timing=collections.defaultdict(float);donor_counts=collections.Counter()
    for key,points in groups.items():
        nearest=int(np.argmin(abs(donor_y-float.fromhex(key))));row=donors[nearest][1];scale=len(points)/row['states'];donor_counts[nearest]+=1
        for name,value in row['timing'].items():timing[name]+=value if name=='prepare_seconds' else value*scale
        timing['raw_IO_and_other_seconds']+=max(0.,row['elapsed_seconds']-sum(row['timing'].values()))*scale
    total=sum(timing.values());N=sum(map(len,groups.values()))
    return dict(method='nearest completed original exact-logT group; one prepare cost per new T and EOS/response/spectral/IO cost scaled by states; measured single-worker historical load, not a performance guarantee',
        estimated_seconds_by_phase=dict(timing),estimated_total_seconds=total,planning_range_seconds=[.75*total,1.75*total],
        timing_donor_groups=len(donors),timing_donor_states=training_states,distinct_donors_used=len(donor_counts),
        spectral_basis_builds_2_and_4=2*len(groups),forcing_response_solves=4*N,spectral_order_forcing_point_evaluations=4*N,
        spectral_basis_frequency_count='not computed: exact knot/interval construction would require source initialization; basis build count is exact, timings and memory are empirical estimates',
        projected_population_bytes=N*population_bytes/training_states,projected_raw_JSON_bytes=N*raw_bytes/training_states,
        historical_original_population_bytes=population_bytes,historical_original_raw_JSON_bytes=raw_bytes,
        historical_max_basis_bytes=max(row['peak_basis_bytes'] for _,row in donors),historical_peak_RSS_bytes=max(row['process_peak_RSS_bytes'] for _,row in donors),
        receipt_pins=pins)

def prepare(args):
    if args.out.exists():raise ValueError('fresh preparation destination required')
    checked(args.nested_input,NESTED_SHA);checked(args.execution_plan,PLAN_SHA);checked(args.parent_holdout,args.parent_holdout_sha256)
    nested=read(args.nested_input);plan=read(args.execution_plan);fresh=plan['qualification']['executor_fresh']
    if fresh['seed']!=2026111801 or fresh['samples_per_cell']!=4:raise ValueError('frozen seed/sample policy changed')
    parent=nested['parent_evidence'];global_path=checked(parent['input_path'],parent['input_sha256']);global_input=read(global_path)
    raw_index_path=checked(parent['raw_index_path'],parent['raw_index_sha256']);raw_index=read(raw_index_path)
    if raw_index['status']!='all_raw_states_and_mixed_jets_complete_not_opacity_table' or sum(group['states'] for group in raw_index['completed'])!=74545:raise ValueError('original source timing basis incomplete')
    cached_cfg=plan['qualification']['cached_direct_replay'];cached_path=checked(ROOT/cached_cfg['raw_path'],cached_cfg['raw_sha256'])
    points,stream,groups=sample(nested,fresh['seed']);N=len(points);mask=np.asarray(nested['valid_cell'],bool)
    if N!=30324 or int(mask.sum())!=7581 or len(groups)>504 or len(points)!=4*int(mask.sum()):raise ValueError('nested final fresh count/T mismatch')
    if len(global_input['states'])!=74545 or len(nested['states'])!=25668 or len(read(args.parent_holdout)['points'])!=1024:raise ValueError('frozen exclusion counts changed')
    exclusions=[('old_training_74545',global_path,'training'),('nested_new_training_25668',args.nested_input,'training'),('parent_1024_holdouts',args.parent_holdout,'holdout')]
    for path in args.seam_input:exclusions.append(('seam_input:'+path.name,path,'training'))
    for path in args.seam_centers:exclusions.append(('seam_centers:'+path.name,path,'seam_centers'))
    keys={tuple(p['key']) for p in points};pkeys={physical_key(p['rho'],p['T']) for p in points};overlaps={};frozen=[]
    for name,path,kind in exclusions:
        document=read(path);exclude,physical=excluded_keys(document,kind)
        overlaps[name]=dict(keys=len(exclude),logical_overlap=len(keys&exclude),physical_float64_overlap=len(pkeys&physical));frozen.append(pin(path))
        if keys&exclude or pkeys&physical:raise ValueError('fresh overlap with '+name+'; no redraw permitted')
    cached_keys=set();cached_physical=set()
    with cached_path.open() as source:
        for line in source:
            row=json.loads(line);x=row['logrho'];y=row['logT'];cached_keys.add(point_key(x,y));cached_physical.add(physical_key(np.exp(x),np.exp(y)))
    if len(cached_keys)!=22512 or keys&cached_keys or pkeys&cached_physical:raise ValueError('old cached reference count/overlap mismatch')
    overlaps['old_cached_22512']=dict(keys=len(cached_keys),logical_overlap=len(keys&cached_keys),physical_float64_overlap=len(pkeys&cached_physical))
    frozen.extend([pin(cached_path),pin(raw_index_path),pin(args.execution_plan)])
    estimates=cost(groups,raw_index,raw_index_path.parent)
    support=read(args.source_authorization_basis)
    for entry in support['generator_dependencies']:checked(ROOT/entry['path'],entry['sha256'])
    if support['eos_table_sha256']!=nested['identity']['EOS_table_sha256']:raise ValueError('EOS provenance mismatch')
    source_root=args.sources.resolve()
    for name,digest in support['source_sha256'].items():checked(source_root/name,digest)
    accepted=read(args.reference_acceptance)
    if accepted['status']!='parent_accepted_direct_derivative_reference':raise ValueError('reference not accepted')
    for field,name in [('derivative_helper_sha256','direct_derivatives.py'),('batched_helper_sha256','batched_derivatives.py')]:checked(ROOT/'solver/tools/opacity'/name,accepted[field])
    frozen.extend([pin(args.source_authorization_basis),pin(args.reference_acceptance),pin(__file__)])
    # All cases contain already frozen log coordinates, not future random draws.
    case=dict(format='map.opacity.final_fresh_random_source_input.v1',status='prepared_not_authorized_no_source_execution',
        identity=dict(nested['identity'],script_sha256=sha(__file__)),nested_geometry_identity=nested['identity'],shape=nested['shape'],logrho=nested['logrho'],logT=nested['logT'],
        valid_cell=nested['valid_cell'],mask_reason_flags=nested['mask_reason_flags'],nodes=[],states=points,
        sample_scope='executor final random interpolation qualification only; no mixed-jet retraining, targeted near-zero/seam qualification or physical trajectory coverage inferred',
        sampling=stream,training_exclusion=overlaps,counts=dict(valid_child_cells=int(mask.sum()),states=N,distinct_T=len(groups),basis_builds_2_and_4=2*len(groups)),
        frozen_input_pins=frozen)
    # Read-only planner writes no recognized parent authorization status.
    resource=plan['resource_budget'];old_used=sum(p.stat().st_size for p in args.shared_data_root.rglob('*') if p.is_file())
    new_bytes=estimates['projected_population_bytes']+estimates['projected_raw_JSON_bytes'];shared_projected=old_used+new_bytes
    first=sorted(groups,key=float.fromhex)[:4]
    auth=dict(status='DRAFT_NOT_AUTHORIZED_REQUIRES_PARENT_CACHED_PASS_AND_RELEASE',input_sha256=None,
        runner_sha256=sha(ROOT/'solver/tools/opacity/c1_collect_states.py'),mixed_certifier_sha256=sha(ROOT/'solver/tools/opacity/c1_mixed_certify.py'),
        execution_plan_sha256=PLAN_SHA,source_sha256=support['source_sha256'],eos_table_sha256=support['eos_table_sha256'],generator_dependencies=support['generator_dependencies'],
        first_batch_T_groups=4,first_batch_expected_states=sum(len(groups[k]) for k in first),first_batch_expected_certified_nodes=0,
        limits=dict(max_new_states=N,max_distinct_T=len(groups),max_wall_seconds=resource['fresh_executor_wall_seconds_cap'],max_RSS_bytes=resource['RSS_bytes_cap'],max_disk_bytes=min(8000000000,max(0,resource['disk_bytes_cap']-old_used)),workers=1),
        release_conditions=['complete nested new-only raw and all reused/new mixed certificates parent accepted','all 22512 original cached direct points replayed on final nested table; every mean/Fx/Fy gate passes, unchanged physical mask','parent review of exact random coordinates/dedup/cost/source identities and separately explicit fresh release; no concurrent heavy source/tail/native work','source/UV/spectral/forcing/KKT failure stops immediately; preserve partial/raw evidence; no mask changes, resampling or automatic budget extension'],
        scope='No spectral bases or chemistry executed by preparation; existing global collector runs nodes=[] and its legacy final status does not certify interpolation, seams, tails or production acceptance')
    controls=dict(source='exact frozen source files/EOS/atomic/abundance/energy zero and unchanged continuum physical model; native/source inputs never silently changed',
        equilibrium='unchanged Continuum.equilibrium physical/finite/population/element/charge/moment/chemical residual guards and saved solved populations',
        response='constrained KKT rho/T responses at h=2e-5 and1e-5; both log derivatives and all KKT raw diagnostics retained',
        direct_reference='order2/order4 exact spectral bases; both h forcing packets; mean refinement<=1e-4; derivative order/forcing discrepancy<=max(1e-5,.001*abs(Ddirect)); UV envelope<=1e-3; nonpositive/nonfinite absorption fails',
        interpolation='independent coefficient evaluation of actual final C1 HDF: both means relative<=1e-3, both Fx/Fy abs<=.01*max(abs(Ddirect),.1), all30324 cell/sample IDs exactly once; no direct failure reclassified as physical mask',
        cutoffs='normal collector base frequency band only; order2/4 agreement is not cutoff acceptance. Separate accepted finite-band/tail coverage with <=1e-4 cutoff/refinement budget and full source photon-support guards is mandatory. Fresh-population tail recipe requires separate point/input/raw-index SHA and authorization; old5787-tail acceptance alone is not claimed to cover30324fresh states.',
        targeted='near-zero derivative/extrema, actual source seams, same-polynomial C1 edge checks and physical knot-crossing trajectories remain separate mandatory gates',
        parent_holdouts='1024 parent points remain immutable, independently owned and excluded; executor points do not replace parent direct/reference integration')
    args.out.mkdir(parents=True);source_input=args.out/'fresh-source-input.json';write(source_input,case);auth['input_sha256']=sha(source_input)
    write(args.out/'authorization-DRAFT-NOT-RELEASED.json',auth)
    recipe=dict(status='prepared_not_executed_requires_parent_release',input=pin(source_input),source_runner_reuse='existing c1_collect_states.py unchanged; nodes=[]; exact-T batching/atomic receipts/controls/resume/guard unchanged',
        collection_argv=[sys.executable,str(ROOT/'solver/tools/opacity/c1_collect_states.py'),'--input',str(source_input.resolve()),'--input-sha256',sha(source_input),
            '--authorization','__PARENT_FRESH_RELEASE__','--authorization-sha256','__PARENT_FRESH_RELEASE_SHA256__','--sources',str(source_root),
            '--reference-acceptance',str(args.reference_acceptance.resolve()),'--output-directory','__FRESH_RAW_OUTPUT_NOT_EXISTING__'],
        continuation='Only after parent audits first4 exact-T groups, same unchanged runner with --resume and separately pinned --first-batch-release/--first-batch-release-sha256; no new RNG draws on resume',
        environment=dict(OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'),
        required_followup=['read-only original final-table coefficient/reference replay at exactly30324points, source raw/equilibrium/control receipts pinned','separate cutoff/tail input based on actual fresh populations and parent-reviewed coverage, streamed chunk recipe preferred; do not use original training input/keylist or infer cutoff pass from base quadrature','separate parent holdouts and targeted derivative/seam/coupled gates; external accepted-SHA ledger only after all'],controls=controls)
    write(args.out/'execution-recipe.json',recipe)
    summary=dict(status='coordinates_and_cost_prepared_no_source_or_native_execution',input=pin(source_input),nested_input=pin(args.nested_input),parent_holdout=pin(args.parent_holdout),
        point_records_sha256=hashlib.sha256(json.dumps(points,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
        states=N,valid_child_cells=int(mask.sum()),distinct_T=len(groups),basis_builds_2_and_4=2*len(groups),uniform_draws=stream['uniform_draws'],
        exclusions=overlaps,training_and_holdout_bytes_unmodified=True,cost=estimates,
        resources=dict(proposed_wall_seconds_cap=auth['limits']['max_wall_seconds'],proposed_RSS_bytes_cap=auth['limits']['max_RSS_bytes'],shared_disk_bytes_cap=resource['disk_bytes_cap'],
            actual_shared_data_bytes_at_planning=old_used,projected_additional_source_raw_bytes=new_bytes,projected_shared_bytes=shared_projected,
            projected_shared_within_cap=shared_projected<=resource['disk_bytes_cap'],proposed_fresh_output_disk_cap=auth['limits']['max_disk_bytes'],
            shared_disk_guard='Existing collector guards its own output only; parent must remeasure shared retained data before release and monitor global32GB. No claim of runner-enforced shared accounting.',future_tail_and_other_retained_outputs_not_included=True,
            estimate_within_existing_fresh_wall_cap=estimates['estimated_total_seconds']<=auth['limits']['max_wall_seconds']),
        budget_review=dict(original_fresh_count=22512,original_fresh_T_upper=380,original_fresh_wall_seconds_cap=resource['fresh_executor_wall_seconds_cap'],
            nested_workload_states=N,nested_workload_T=len(groups),parent_considering_new_wall_cap_seconds=14400,new_cap_status='technical budget proposal only; no signed execution release; original7200s remains recorded'),
        controls=controls,release_conditions=auth['release_conditions'],new_equilibrium_solves=0,new_spectral_basis_builds=0,native_runs=0,
        planner=pin(__file__),frozen_input_pins=frozen)
    # Detect a parent-owned holdout or other input mutation during preparation.
    for entry in frozen:checked(entry['path'],entry['sha256'])
    write(args.out/'PLAN_REPORT.json',summary)
    print(json.dumps({k:summary[k] for k in ['status','states','valid_child_cells','distinct_T','basis_builds_2_and_4','uniform_draws','exclusions','resources','new_equilibrium_solves','new_spectral_basis_builds','native_runs']}))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nested-input',type=Path,required=True);parser.add_argument('--execution-plan',type=Path,default=ROOT/'solver/data/opacity/c1-global-execution-plan-v1.json')
    parser.add_argument('--parent-holdout',type=Path,required=True);parser.add_argument('--parent-holdout-sha256',required=True)
    parser.add_argument('--seam-input',type=Path,action='append',default=[]);parser.add_argument('--seam-centers',type=Path,action='append',default=[])
    parser.add_argument('--source-authorization-basis',type=Path,required=True);parser.add_argument('--reference-acceptance',type=Path,required=True);parser.add_argument('--sources',type=Path,required=True)
    parser.add_argument('--shared-data-root',type=Path,default=ROOT/'build/rt-stage3-opacity-c1');parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if not args.seam_input:args.seam_input=[ROOT/'solver/data/opacity/c1-seam-probe-input-v1.json']
    prepare(args)

if __name__=='__main__':main()
