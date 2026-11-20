#!/usr/bin/env python3
import argparse,json,pathlib,sys
from nd_metrics import audit,compare,entropy_error,set_table_override
p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);p.add_argument('--suite',default='diagnostics');p.add_argument('--reference');p.add_argument('--initial-manifest');p.add_argument('--output');p.add_argument('--eos-table');a=p.parse_args();set_table_override(a.eos_table)
try:
 if a.suite in ['compare','backend','restart']:
  if not a.reference:raise ValueError('--reference required')
  result=compare(a.run_dir,a.reference,a.suite,a.initial_manifest)
 elif a.suite=='smooth':
  cases=[entropy_error(s) for s in a.run_dir.split(',')];cases.sort(key=lambda x:x['n'])
  if len(cases)<2:result=dict(status='metrics_only',cases=cases)
  else:
   import numpy as np
   orders=[float(np.log(x['rho_L1']/y['rho_L1'])/np.log(y['n']/x['n'])) for x,y in zip(cases,cases[1:])];result=dict(status='pass' if min(orders)>1.5 else 'fail',cases=cases,observed_orders=orders)
 elif a.suite=='performance':result=audit(a.run_dir,a.initial_manifest,performance=True)
 elif a.suite in ['basic','diagnostics']:result=audit(a.run_dir,a.initial_manifest)
 else:raise ValueError('schema3 suite requires its explicit evidence driver: '+a.suite)
 print(json.dumps(result,indent=2))
 if a.output:pathlib.Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
 sys.exit(0 if result['status']=='pass' else 3 if result['status']=='metrics_only' else 1)
except Exception as e:print(json.dumps(dict(status='fail',reason=str(e)),indent=2));sys.exit(1)
