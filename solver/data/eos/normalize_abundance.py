#!/usr/bin/env python3
"""Mass normalize the frozen Asplund/MURaM abundance subset; no EOS generation."""
import hashlib,json,pathlib
root=pathlib.Path(__file__).resolve().parent
raw=root/'abundance.txt'; expected='f95fe22a5b0e072e390df88e70c1f567c8595ee679f423ff7bde789d1d6daaeb'
assert hashlib.sha256(raw.read_bytes()).hexdigest()==expected
# Conventional standard atomic weights in u, frozen here; these are mixture
# mass bookkeeping values, not ion-stage particle masses or ionization data.
species=[(1,'H',1.008),(2,'He',4.002602),(6,'C',12.011),(7,'N',14.007),(8,'O',15.999),(10,'Ne',20.1797),(11,'Na',22.98976928),(12,'Mg',24.305),(13,'Al',26.9815385),(14,'Si',28.085),(16,'S',32.06),(18,'Ar',39.948),(20,'Ca',40.078),(26,'Fe',55.845),(28,'Ni',58.6934)]
a={int(x.split()[0]):float(x.split()[1]) for x in raw.read_text().splitlines() if x.strip()}
rows=[dict(Z=z,symbol=s,atomic_weight_u=m,log_epsilon=a[z],number_per_H=10**(a[z]-12)) for z,s,m in species]
total=sum(x['atomic_weight_u']*x['number_per_H'] for x in rows)
for x in rows:x['mass_fraction']=x['atomic_weight_u']*x['number_per_H']/total
assert abs(sum(x['mass_fraction'] for x in rows)-1)<1e-15
out=dict(source_commit='c5edc583fd7f2bc17c493853c33184fba01385ab',source_sha256=expected,normalization='selected-subset mass sum=1',species=rows)
(root/'abundance_normalized.json').write_text(json.dumps(out,indent=2)+'\n')
