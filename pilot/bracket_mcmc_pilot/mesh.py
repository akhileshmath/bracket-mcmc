import os,sys
src=open('common.py').read().replace('n=64;','n=%s;'%sys.argv[1]); open('cm.py','w').write(src); sys.path.insert(0,'.')
from cm import *
rng=np.random.default_rng(5); r=[]
for _ in range(60):
    a=coef(rng.standard_normal(d)); w=weights(a); am=a.min(); x=np.zeros((m,m)); R=b.copy(); z=Pinv(R); rz=(R*z).sum(); g=1/am; e0=np.sqrt(g*rz); p=z.copy(); k=0
    while np.sqrt(g*rz)>1e-3*e0 and k<500:
        Ap=Amul(w,p); al=rz/(p*Ap).sum(); R-=al*Ap; z=Pinv(R); q=(R*z).sum(); de=q/rz; g=(g-al)/(am*(g-al)+de); rz=q; p=z+de*p; k+=1
    r.append(k)
print(sys.argv[1],'PCG its to cut the bound 1000x: median',np.median(r),'95%',np.quantile(r,.95))
