#!/usr/bin/env python3
"""Independent EOS coefficient reconstruction must not invent offset derivatives."""
import pathlib
import sys
ROOT=pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
from free_energy_reference import np,tensor_coefficients,polynomial_value,hermite_transform

for order in [2,3]:
    transform=hermite_transform(order);count=2*order
    constraint=np.zeros((count,count))
    for endpoint in [0,1]:
        for d in range(order):
            for power in range(d,count):
                factor=1
                for k in range(d):factor*=power-k
                constraint[endpoint*order+d,power]=factor*endpoint**(power-d)
    assert np.array_equal(constraint@transform,np.eye(count))

x=np.array([0.,.125]);y=np.array([0.,.25]);amplitude=2.**30
u=np.array([.31,.89]);v=np.array([.73,.99]);answers={}
for offset in [0.,2.**48]:
    jets=np.zeros((2,2,9))
    for i,X in enumerate(x):
        for j,Y in enumerate(y):
            jets[i,j]=[offset+amplitude*(X+2*Y+X*Y+X*X+Y*Y),amplitude*(2+X+2*Y),2*amplitude,amplitude*(1+Y+2*X),amplitude,0,2*amplitude,0,0]
    coefficients=np.repeat(tensor_coefficients(jets,x,y,3)[0,0][None,:,:],2,axis=0)
    for dx,dy in [(1,0),(0,1),(1,1),(2,0),(0,2)]:
        value=polynomial_value(coefficients,u,v,dx,dy)/(.125**dx*.25**dy)
        if offset==0:answers[dx,dy]=value
        else:assert np.array_equal(value,answers[dx,dy]),(dx,dy,value,answers[dx,dy])
print('independent Hermite constraints and large-offset derivative invariance passed')
