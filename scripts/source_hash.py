import hashlib,pathlib,sys
root=pathlib.Path(sys.argv[1]);h=hashlib.sha256()
for p in sorted(root.rglob('*')):
 rel=p.relative_to(root)
 # Generated runtime tables have their own streamed SHA256, checked at load
 # and stored in checkpoints. Authored EOS/raw physical data remain hashed.
 if rel.parts[:3] in [('data','eos','generated'),('data','opacity','generated')] and (p.suffix in ['.h5','.hdf5'] or p.name.endswith('.table-manifest.json')):continue
 if p.is_file()and '__pycache__' not in rel.parts and p.suffix not in ['.pyc','.pyo'] and(rel.parts[0]in['src','tests','third_party','cmake','data','tools']or str(rel)in['CMakeLists.txt','CMakePresets.json','dependencies.lock']):
  h.update(str(rel).encode()+b'\0');h.update(p.read_bytes())
print(h.hexdigest())
