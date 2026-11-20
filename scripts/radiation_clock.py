"""Authenticate the driver's configured output-event clock snap, never a gap."""
import hashlib,json,math,pathlib,sys


def event_snap(run,summary,row,accepted_time):
    from nd_metrics import assemble
    def number(x):return type(x) in (int,float) and math.isfinite(x)
    if any(not number(x) for x in [row['time_start'],row['time_end'],row['dt_solver'],accepted_time]):
        raise ValueError('nonfinite event snap clock')
    if row['time_end']!=row['time_start']+row['dt_solver']:
        raise ValueError('event snap ledger is not actual pre-snap dt sum')
    schedule=summary['config']['output_times']
    if not isinstance(schedule,list) or any(not number(t) for t in schedule):raise ValueError('invalid output schedule')
    future=[(i,t) for i,t in enumerate(schedule) if t>row['time_start']]
    if not future or future[0][1]!=accepted_time:raise ValueError('clock gap is not the next configured output event')
    index,target=future[0]
    # Exact near() contract in core/config.hpp; only this verified event role
    # can use it. Ordinary row continuity and unsnapped clocks stay exact.
    if abs(row['time_end']-target)>32*sys.float_info.epsilon*max(1.,abs(target)):
        raise ValueError('configured output is outside driver snap contract')
    path=pathlib.Path(run)/f'event_{index:04d}'/'manifest.json'
    if not path.is_file():raise ValueError('clock snap has no committed output witness')
    m=json.loads(path.read_text());clock=m['clock']
    if (any(type(clock[k]) is not int for k in ['nstep','next_event','retries','rejected']) or
        not number(clock['time']) or not number(clock['dt']) or
        clock['nstep']!=row['step'] or clock['next_event']!=index+1 or
        clock['time']!=target or clock['dt']!=row['dt_solver']):
        raise ValueError('clock snap output version/cursor/dt mismatch')
    for key in ['config','build','source_sha256','dependency_sha256','binary_sha256','input_sha256']:
        if m[key]!=summary[key]:raise ValueError('clock snap output execution identity mismatch '+key)
    fields=assemble(path)
    energy=fields['U'][1+summary['config']['ncomp']]
    return dict(state_version=row['step'],pre_snap_time=row['time_end'],accepted_time=target,
                event_index=index,manifest=str(path),manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                energy_sha256=hashlib.sha256(energy.tobytes()).hexdigest(),
                policy='exact actual-dt sum; next configured event; committed matching version/cursor/dt/config/build/raw shards; source near() only')
