#!/usr/bin/env python3
"""Assemble attributed, audited source facts; never invent missing stages."""
import argparse,csv,hashlib,json,math,pathlib,re

p=argparse.ArgumentParser();p.add_argument('--sources',required=True);p.add_argument('--abundance',required=True);p.add_argument('--output',required=True);p.add_argument('--cutoff',type=float,default=.1);p.add_argument('--explicit-feni',action='store_true')
a=p.parse_args();src=pathlib.Path(a.sources);abundance=pathlib.Path(a.abundance)
rows=json.loads(abundance.read_text())['species'];cutoff=a.cutoff
report=[];files={}
def digest(path):
    files[str(path.relative_to(src))]=hashlib.sha256(path.read_bytes()).hexdigest();return files[str(path.relative_to(src))]
def clean(s):
    s=s.strip()
    if s.startswith('="') and s.endswith('"'):s=s[2:-1]
    return s.strip()
def readcsv(path):
    digest(path)
    with path.open() as f:return [{clean(k):clean(v or '') for k,v in row.items() if k} for row in csv.DictReader(f)]
def pchip(xs,ys,slopes=None,**extra):
    x=[math.log(v) for v in xs];y=[math.log(v) for v in ys]
    if slopes is None:
        sec=[(y[i+1]-y[i])/(x[i+1]-x[i]) for i in range(len(x)-1)]
        slopes=[sec[0]]
        for i in range(1,len(x)-1):
            h0=x[i]-x[i-1];h1=x[i+1]-x[i]
            slopes.append(0 if sec[i-1]*sec[i]<=0 else (3*(h0+h1))/((2*h1+h0)/sec[i-1]+(h1+2*h0)/sec[i]))
        slopes.append(sec[-1])
    return dict(kind='hermite_log',log_temperature=x,log_partition=y,slopes=slopes,**extra)
def feni(path):
    digest(path);tables={};stage=0;header=None
    for line in path.read_text().splitlines():
        if line.startswith('#Table'):
            stage=int(re.search(r'table(\d+)',line).group(1));tables[stage]=[];header=None
        elif line.startswith('recno\t'):header=line.split('\t')
        elif stage and header and line.strip() and not line.startswith('#'):
            vals=line.split('\t')
            try:
                row={k:float(v) for k,v in zip(header,vals)}
                tables[stage].append((row['T'],10**row[f'{cutoff:.3f}']))
            except ValueError:pass
    assert len(tables)==10 and all(len(t)==62 for t in tables.values())
    return {j:pchip([x[0] for x in t],[x[1] for x in t],bounded_high_extension=True) for j,t in tables.items()}
fe=feni(src/'feni_vizier_us.tsv');ni=feni(src/'ni_vizier_us.txt');elements=[]
for element in rows:
    symbol=element['symbol'];z=element['Z'];ions=readcsv(src/'nist'/f'{symbol}_ionization.csv')
    ions=[q for q in ions if q.get('Ion Charge','').lstrip('+').isdigit()]
    ions.sort(key=lambda q:int(q['Ion Charge']))
    if len(ions)!=z:raise ValueError('incomplete ionization chain '+symbol)
    thresholds=[float(q['Ionization Energy (eV)']) for q in ions]
    stage_levels=[];stage_reports=[]
    for j in range(z):
        path=src/'nist/levels'/f'{symbol}_{j+1}.csv';raw=readcsv(path)
        levels=[];skipped=[];seen=set()
        for row in raw:
            try:
                energy=float(row['Level (eV)']);g=float(row['g'])
                if not row.get('J') or not row.get('Term'):raise ValueError('unresolved/averaged record')
                if ',' in row['J'] or 'or' in row['J']:raise ValueError('ambiguous J')
                if not 0<=energy<=thresholds[j]-cutoff:raise ValueError('outside fixed bound cutoff')
                if not (g>0 and g.is_integer()):raise ValueError('invalid statistical weight')
                identity=(row.get('Configuration'),row.get('Term'),row.get('J'),energy)
                if identity in seen:raise ValueError('duplicate record')
                seen.add(identity);levels.append((energy,g))
            except (ValueError,KeyError):skipped.append(row)
        if not levels or min(x[0] for x in levels)>1e-7:raise ValueError(f'missing ground level {symbol}{j+1}')
        stage_levels.append(levels)
        stage_reports.append(dict(stage=j+1,raw_records=len(raw),retained_bound_levels=len(levels),rejected_records=len(skipped),rejected=skipped,source_sha256=files[str(path.relative_to(src))]))
    stages=[]
    for j in range(z):
        if symbol in ['Fe','Ni'] and j<10 and not a.explicit_feni:
            model=(fe if symbol=='Fe' else ni)[j+1];source=f'Halenka fixed LIE{cutoff:.3f}eV, cubic-log interpolation + named high-T continuation'
        else:
            n0=2 if z-j==1 else 6
            split=thresholds[j]-13.605693122994*(j+1)**2/n0**2
            core=stage_levels[j+1] if j+1<z else [(0.,1.)]
            gcore=sum(g for e,g in core if e<=1e-7)
            low=[q for q in stage_levels[j] if q[0]<=split]
            if not low:raise ValueError(f'no ground below disjoint tail split {symbol}{j+1}')
            model=dict(kind='cardona_fixed',levels_eV_g=low,binding_cutoff_eV=cutoff,effective_charge=j+1,tail_n0=n0,tail_weight_factor=2*gcore,ionization_eV=thresholds[j],split_eV=split)
            source='NIST ASD5.12 low levels + modified Cardona2005 fixed-binding/ground-core tail'
        stages.append(dict(partition=model,source=source,density_dependent=False))
    stages.append(dict(partition=dict(kind='levels',levels_eV_g=[[0.,1.]]),source='bare nucleus ground, nuclear spin normalized',density_dependent=False))
    elements.append(dict(element,ionization_eV=thresholds,stages=stages));report.append(dict(symbol=symbol,stages=stage_reports))
# PopovasTable25 equilibrium partition and Eint/RT, as printed in PDF text.
text=(src/'popovas2016.txt').read_text();digest(src/'popovas2016.txt')
section=text.split('Table 25. Thermodynamic properties of equilibrium H2 .')[1].split('Table 26.')[0]
h2=[]
for line in section.splitlines():
    try:
        vals=line.split();t,q,d=map(float,vals[:3])
        if 1500<=t<=20000:h2.append((t,q,d))
    except (ValueError,TypeError):pass
h2=sorted(set(h2));assert h2[0][0]==1500 and h2[-1][0]==20000
stancil=json.loads((src/'stancil_h2plus_table2.json').read_text());digest(src/'stancil_h2plus_table2.json')
hp=pchip(stancil['temperature_K'],stancil['partition_function'],bounded_high_extension=True,low_ground_extension=True,ground_partition=.5)
data=dict(model='ideal_dilute_LTE_fixed_partition_v1',binding_cutoff_eV=cutoff,elements=elements,Hminus=dict(electron_affinity_eV=.754195,partition=dict(kind='levels',levels_eV_g=[[0.,1.]])),H2=dict(dissociation_eV=4.478007,partition=pchip([q[0] for q in h2],[q[1] for q in h2],[q[2] for q in h2],bounded_high_extension=True)),H2plus=dict(dissociation_eV=2.650639,partition=hp),source_files=files,coverage_report=report,approximation='fixed remaining-binding cutoff, disjoint low levels and ground-core hydrogenic tail; FeNi fixedLIE; normalized nuclearspin; molecular continuation requires weighted sensitivity acceptance')
pathlib.Path(a.output).write_text(json.dumps(data,indent=2)+'\n')
