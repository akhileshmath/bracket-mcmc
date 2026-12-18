import mc, sys, json
from mc import *
def iact(x):
    x=x-x.mean(); N=len(x); f=np.fft.rfft(x,2*N); c=np.fft.irfft(f*np.conj(f))[:N]; c/=c[0]; t=1.0
    for k in range(1,N-1,2):
        s=c[k]+c[k+1]
        if s<0: break
        t+=2*s
    return t
def DA():
    r=np.random.default_rng(1); t=tt.copy(); fs=lambda q:.5*np.sum(((y-K@net(q).ravel())/sig)**2); c=phi(t); cs=fs(t); pro=acc=0; ch=[]
    for i in range(NS):
        q=np.sqrt(1-beta**2)*t+beta*r.standard_normal(d); ns=fs(q)
        if np.log(r.random())<cs-ns:
            pro+=1; new=phi(q)
            if np.log(r.random())<(c-new)-(cs-ns): t,c,cs=q,new,ns; acc+=1
        ch.append(t.copy())
    return pro/NS,acc/NS,np.array(ch)
R={}
t0=time.time(); F=run('full'); R['fe']=dict(acc=F['acc'],ms=1e3*(time.time()-t0)/NS)
R['iact_full']=float(np.median([iact(F['chain'][:,j]) for j in range(d)]))
s=run('sur'); sd=F['chain'].std(0); R['sur_shift_sd']=np.round(np.sort(abs(s['chain'].mean(0)-F['chain'].mean(0))/sd)[::-1][:3],2).tolist(); R['sur_acc']=s['acc']
for md in ['P_w','P_c','PD_w']:
    t0=time.time(); g=run(md); R[md]=dict(same=bool(np.array_equal(g['dec'],F['dec'])),its=g['its'],q95=float(np.quantile(g['per'],.95)),und0=g['und'],stall=g['viol'],ms=1e3*(time.time()-t0)/NS)
p,a,ch=DA(); R['DA']=dict(promoted=p,acc=a,iact=float(np.median([iact(ch[:,j]) for j in range(d)])))
th=F['chain'][::max(1,NS//300)]; A={k:[] for k in 'eff eps te del warm cold kap'.split()}; bad=0
for q in th:
    p=Primal(q); u=solve(p.w,b.ravel()).reshape(m,m)
    def tr(c): e=u-c.x; return np.sqrt(max((e*Amul(p.w,e)).sum(),0))
    A['eff'].append(np.sqrt(p.c.eta2())/tr(p.c)); A['eps'].append(p.eps); A['te'].append(np.linalg.norm(K@(u-p.c.x).ravel())/sig); A['del'].append(p.rr*p.eps+.5*p.eps**2)
    a=coef(q);A['kap'].append(a.max()/a.min())
    z=Primal(q);k=0
    while z.eps>.01 and k<400: z.refine();k+=1; bad+= np.sqrt(max(z.c.eta2(),0))<tr(z.c)*(1-1e-6)-1e-9
    A['warm'].append(k); z=Primal(q,False);k=0
    while z.eps>.01 and k<400: z.refine();k+=1
    A['cold'].append(k)
R.update({k:[float(np.quantile(v,x)) for x in(.05,.5,.95)] for k,v in A.items()}); R['warm_mean']=float(np.mean(A['warm']));R['cold_mean']=float(np.mean(A['cold']));R['bound_violations']=int(bad)
print(json.dumps(dict(SS=SS,noise=rel,beta=beta,NS=NS,**R)))
