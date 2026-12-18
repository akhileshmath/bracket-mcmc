from mc2 import *
def DAg(mode,seed=1,exact=False):
    mc.its=0; r=np.random.default_rng(seed); t=tt.copy(); fs=lambda q:.5*np.sum(((y-K@net(q).ravel())/sig)**2); cs=fs(t); pro=0; dec=[]
    cur=phi(t) if exact else Primal(t)
    for i in range(NS):
        q=np.sqrt(1-beta**2)*t+beta*r.standard_normal(d); ns=fs(q); A=False
        if np.log(r.random())<cs-ns:
            pro+=1; l2=np.log(r.random())+(cs-ns)
            if exact: new=phi(q); A=l2<cur-new
            else:
                new=Primal(q);k=0
                while True:
                    if l2<cur.lo-new.hi: A=True;break
                    if l2>=cur.hi-new.lo: A=False;break
                    k+=1
                    if k>400: raise RuntimeError
                    (cur if cur.hi-cur.lo>new.hi-new.lo else new).refine()
        if A: t,cur,cs=q,new,ns
        dec.append(A)
    return np.array(dec),pro/NS,mc.its/NS
a,p,_=DAg(0,exact=True); g,_,it=DAg(0)
# bracket width vs PCG iterations, on states from the exact-DA chain region (short FE chain)
F=run('full'); th=F['chain'][::max(1,NS//200)]
Wd={}
for wm in (True,False):
    w=np.empty((len(th),16))
    for i,q in enumerate(th):
        z=Primal(q,wm)
        for k in range(16):
            w[i,k]=z.hi-z.lo; z.refine()
    Wd['warm' if wm else 'cold']=np.quantile(w,.5,axis=0).round(4).tolist()
# slack of the output constant
sl=[]
for q in th[:40]:
    wq=weights(coef(q)); AK=solve(wq,K.T.copy()); c=np.sqrt(np.linalg.eigvalsh(K@AK)[-1])/sig; sl.append(cP/np.sqrt(coef(q).min())/c)
print(json.dumps(dict(SS=SS,noise=rel,same=bool(np.array_equal(a,g)),promoted=p,acc=float(a.mean()),DAg_its=it,DA_fixed_its=p*np.mean([0]) if 0 else None,width=Wd,const_slack=float(np.median(sl)))))
