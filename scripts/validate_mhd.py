#!/usr/bin/env python3
import sys,pathlib,subprocess
from nd_metrics import is_schema3
if '--run-dir' in sys.argv:
 _run=sys.argv[sys.argv.index('--run-dir')+1].split(',')[0]
 if is_schema3(_run):
  sys.exit(subprocess.call([sys.executable,str(pathlib.Path(__file__).with_name('validate_nd.py'))]+sys.argv[1:]))
"""Validate an existing MHD run without editing it."""
import argparse,json,pathlib,sys
from mhd_metrics import common
p=argparse.ArgumentParser();p.add_argument('--run-dir',required=True);p.add_argument('--initial-manifest');a=p.parse_args()
class Result:
 def __init__(self):self.results=[]
 def check(self,name,ok,**metrics):
  self.results.append(dict(name=name,status='pass' if ok else 'fail',**metrics))
  if not ok:raise ValueError(name+' failed')
r=Result();r.initial_manifest=a.initial_manifest
try:common(r,'MHD',pathlib.Path(a.run_dir));print(json.dumps(dict(status='pass',checks=r.results),indent=2))
except Exception as e:print(json.dumps(dict(status='fail',reason=str(e),checks=r.results),indent=2));sys.exit(1)
