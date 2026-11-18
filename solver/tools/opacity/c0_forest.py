"""Host prototype of a balanced dyadic C0 log-bilinear opacity forest.

No production loader or large adaptive table is enabled here. A unique
canonical vertex pool and coarse-edge constraints give continuous log means.
"""
import bisect,json
from dataclasses import dataclass
from pathlib import Path
import numpy as np


class PilotLimit(RuntimeError):pass


@dataclass
class Node:
    i:int;j:int;level:int;ix:int;iy:int
    children:tuple|None=None


class Forest:
    def __init__(self,x,y):
        self.x=np.asarray(x,float);self.y=np.asarray(y,float);self.nodes=[];self.leaves=set();self.vertices={}
        self.roots=np.empty((len(x)-1,len(y)-1),np.int64);self.balance_splits=0;self.error_splits=0
        for i in range(len(x)-1):
            for j in range(len(y)-1):self.roots[i,j]=self._append(Node(i,j,0,0,0))

    @staticmethod
    def axis_key(base,numerator,exponent):
        if numerator==(1<<exponent):return (base+1,0,0)
        if numerator==0:return (base,0,0)
        while numerator%2==0:numerator//=2;exponent-=1
        return (base,numerator,exponent)

    def corner_keys(self,index):
        n=self.nodes[index];result=[]
        for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
            key=self.axis_key(n.i,n.ix+dx,n.level)+self.axis_key(n.j,n.iy+dy,n.level)
            if key not in self.vertices:
                def position(axis,k):return float(axis[k[0]]) if k[1]==0 else float(axis[k[0]]+np.ldexp(float(k[1]),-k[2])*(axis[k[0]+1]-axis[k[0]]))
                self.vertices[key]=(position(self.x,key[:3]),position(self.y,key[3:]))
            result.append(key)
        return result

    def bounds(self,index):
        keys=self.corner_keys(index);a=self.vertices[keys[0]];b=self.vertices[keys[3]]
        if not (b[0]>a[0] and b[1]>a[1]):raise ValueError('collapsed floating dyadic cell')
        return (a[0],b[0],a[1],b[1])

    def _append(self,node):
        index=len(self.nodes);self.nodes.append(node);self.leaves.add(index);self.corner_keys(index)
        return index

    def split(self,indices,max_leaves,max_depth,balance=False):
        indices=sorted(set(indices)&self.leaves)
        if len(self.leaves)+3*len(indices)>max_leaves:raise PilotLimit('leaf cap would be exceeded')
        if any(self.nodes[i].level>=max_depth for i in indices):raise PilotLimit('depth cap reached with unresolved numerical failures')
        for index in indices:
            n=self.nodes[index];children=[]
            for dx,dy in ((0,0),(1,0),(0,1),(1,1)):
                children.append(self._append(Node(n.i,n.j,n.level+1,2*n.ix+dx,2*n.iy+dy)))
            n.children=tuple(children);self.leaves.remove(index)
        if balance:self.balance_splits+=len(indices)
        else:self.error_splits+=len(indices)

    def edge_groups(self):
        groups={}
        for index in sorted(self.leaves):
            keys=self.corner_keys(index)
            for normal,side,a,b in ((0,-1,keys[0],keys[2]),(0,1,keys[1],keys[3]),(1,-1,keys[0],keys[1]),(1,1,keys[2],keys[3])):
                line=a[:3] if normal==0 else a[3:];tangent=1-normal
                e=(self.vertices[a][tangent],self.vertices[b][tangent],index,side,a,b)
                groups.setdefault((normal,line),[]).append(e)
        return groups

    def neighbors(self):
        result=[]
        for (normal,line),edges in self.edge_groups().items():
            lower=sorted((e for e in edges if e[3]==-1));upper=sorted((e for e in edges if e[3]==1))
            i=j=0
            while i<len(lower) and j<len(upper):
                a,b=lower[i],upper[j];lo=max(a[0],b[0]);hi=min(a[1],b[1])
                if hi>lo:result.append((normal,line,a,b,lo,hi))
                if a[1]<=b[1]:i+=1
                if b[1]<=a[1]:j+=1
        return result

    def balance(self,max_leaves,max_depth):
        while True:
            mark=set()
            for _,_,a,b,_,_ in self.neighbors():
                la=self.nodes[a[2]].level;lb=self.nodes[b[2]].level
                if abs(la-lb)>1:mark.add(a[2] if la<lb else b[2])
            if not mark:return
            self.split(mark,max_leaves,max_depth,True)

    def constrained_values(self,direct):
        active={key for index in self.leaves for key in self.corner_keys(index)}
        values={key:np.asarray(direct[key]['logkappa'],float).copy() for key in active};constraints={}
        for normal,line,a,b,lo,hi in self.neighbors():
            la=self.nodes[a[2]].level;lb=self.nodes[b[2]].level
            if la==lb:continue
            if abs(la-lb)>1:raise ValueError('unbalanced source of hanging constraints')
            coarse,fine=(a,b) if la<lb else (b,a)
            for key in fine[4:6]:
                coordinate=self.vertices[key][1-normal]
                if coarse[0]<coordinate<coarse[1]:
                    weight=(coordinate-coarse[0])/(coarse[1]-coarse[0])
                    constraint=(coarse[4],coarse[5],weight,coarse[2])
                    if key in constraints and constraints[key]!=constraint:raise ValueError('conflicting hanging constraints')
                    constraints[key]=constraint
        def birth(key):return max(key[2],key[5])
        for key,(a,b,w,owner) in sorted(constraints.items(),key=lambda item:birth(item[0])):
            if max(birth(a),birth(b))>=birth(key):raise ValueError('non-coarse-to-fine constraint graph')
            values[key]=(1-w)*values[a]+w*values[b]
        return values,constraints

    def evaluate_leaf(self,index,x,y,values):
        x0,x1,y0,y1=self.bounds(index);a=(x-x0)/(x1-x0);b=(y-y0)/(y1-y0)
        v=np.stack([values[k] for k in self.corner_keys(index)],axis=1)
        value=v@np.array([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b])
        dr=((1-b)*(v[:,1]-v[:,0])+b*(v[:,3]-v[:,2]))/(x1-x0)
        dt=((1-a)*(v[:,2]-v[:,0])+a*(v[:,3]-v[:,1]))/(y1-y0)
        return value,np.stack((dr,dt),axis=-1)

    def locate(self,x,y):
        if not (self.x[0]<=x<=self.x[-1] and self.y[0]<=y<=self.y[-1]):raise ValueError('outside prototype domain')
        i=min(bisect.bisect_right(self.x,x)-1,len(self.x)-2);j=min(bisect.bisect_right(self.y,y)-1,len(self.y)-2)
        index=int(self.roots[i,j])
        for _ in range(33):
            n=self.nodes[index]
            if n.children is None:return index
            middle=self.bounds(n.children[3]);dx=int(x>=middle[0]);dy=int(y>=middle[2]);index=n.children[dx+2*dy]
        raise ValueError('bad/cyclic/deep forest')

    def seam_points(self):
        result=[]
        for normal,line,a,b,lo,hi in self.neighbors():
            fixed=self.vertices[a[4]][normal]
            for f in (0.,.25,.5,.75,1.):
                t=(1-f)*lo+f*hi;point=(fixed,t) if normal==0 else (t,fixed)
                result.append((point,a[2],b[2]))
        return result

    def c0_report(self,values):
        maximum=0.;rows=[]
        for point,a,b in self.seam_points():
            va,da=self.evaluate_leaf(a,*point,values);vb,db=self.evaluate_leaf(b,*point,values)
            difference=float(np.max(abs(va-vb)));maximum=max(maximum,difference)
            rows.append(dict(point=list(point),leaves=[a,b],log_value_difference=difference,normal_derivative_jump=(da-db).tolist()))
        return dict(maximum_log_value_difference=maximum,passed=maximum<=5e-14,seam_sample_count=len(rows),rows=rows)

    def write_hdf5(self,path,values,direct,constraints,metadata,reasons=None):
        import h5py
        path=Path(path)
        if path.exists():raise ValueError('immutable prototype path exists')
        leaves=sorted(self.leaves);leaf_id={n:i for i,n in enumerate(leaves)};keys=sorted(values);vertex_id={k:i for i,k in enumerate(keys)}
        children=np.array([n.children if n.children is not None else (-1,-1,-1,-1) for n in self.nodes],dtype='<i8')
        indices=np.array([leaf_id.get(n,-1) for n in range(len(self.nodes))],dtype='<i8')
        bounds=np.array([self.bounds(n) for n in range(len(self.nodes))],dtype='<f8')
        addresses=np.array([[n.i*(len(self.y)-1)+n.j,n.level,n.ix,n.iy] for n in self.nodes],dtype='<i8')
        corners=np.array([[vertex_id[k] for k in self.corner_keys(n)] for n in leaves],dtype='<i8')
        vk=np.array([values[k] for k in keys],dtype='<f8').T;dk=np.array([direct[k]['logkappa'] for k in keys],dtype='<f8').T
        reason=np.array([0 if reasons is None else reasons.get(n,0) for n in leaves],dtype='<u2')
        metadata=dict(metadata,format='map_continuum_opacity_c0_forest_v1',qualification_status='prototype_only',
          coordinates='natural_log_rho_T',corner_order=['00','10','01','11'],max_depth=max(n.level for n in self.nodes),
          shape=[len(self.x),len(self.y)],counts=dict(nodes=len(self.nodes),leaves=len(leaves),vertices=len(keys),constraints=len(constraints)),
          units=dict(density='g cm^-3',temperature='K',mass_absorption='cm^2 g^-1'),means=['planck','rosseland'])
        path.parent.mkdir(parents=True,exist_ok=True)
        with h5py.File(path,'x') as f:
            for name,data in [('logrho',self.x.astype('<f8')),('logT',self.y.astype('<f8')),('root_index',self.roots.astype('<i8')),
                ('children',children),('leaf_index',indices),('bounds',bounds),('node_address',addresses),
                ('leaf_corner_vertex',corners),('vertex_coordinate',np.array([self.vertices[k] for k in keys],dtype='<f8')),
                ('direct_vertex_logkappa',dk),('constrained_vertex_logkappa',vk),('leaf_values',vk[:,corners]),
                ('valid_leaf',(reason==0).astype('u1')),('mask_reason_flags',reason)]:f.create_dataset(name,data=data)
            ck=sorted(constraints);f.create_dataset('constraint_vertex',data=np.array([vertex_id[k] for k in ck],dtype='<i8'))
            f.create_dataset('constraint_endpoints',data=np.array([[vertex_id[constraints[k][0]],vertex_id[constraints[k][1]]] for k in ck],dtype='<i8').reshape(-1,2))
            f.create_dataset('constraint_weight',data=np.array([constraints[k][2] for k in ck],dtype='<f8'))
            f.create_dataset('constraint_owner',data=np.array([constraints[k][3] for k in ck],dtype='<i8'))
            f.create_dataset('metadata',data=np.frombuffer(json.dumps(metadata,sort_keys=True,allow_nan=False).encode(),dtype='u1'))
        return metadata
