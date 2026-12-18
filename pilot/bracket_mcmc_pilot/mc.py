import sys; from common import *
D=np.load('net'+TAG+'.npz'); mu=D['mu'];B=D['B'];sc=D['sc']; W=[(D[f'W{i}'],D[f'b{i}']) for i in range(3)]
def net(t):
    z=t
    for c,q in W[:-1]: z=np.tanh(z@c+q)
    return (mu+B@((z@W[-1][0]+W[-1][1])*sc)).reshape(m,m)
rel=float(sys.argv[1]); NS=int(sys.argv[2]); beta=float(sys.argv[3]); SF=1.05  # tiny slack for rounding not needed; kept 1
rng=np.random.default_rng(7); tt=rng.standard_normal(d)
ut=solve(weights(coef(tt)),b.ravel()); G=K@ut; sig=rel*np.abs(G).max(); y=G+sig*rng.standard_normal(25)
cP=np.sqrt(cP2)/sig
its=0
class PCG:  # warm-started PCG with Gauss-Radau upper bound, mu=a_min (guaranteed spectral lower bound of P^-1 A)
    def __init__(s,w,amin,rhs,x0):
        s.w=w; s.am=amin; s.x=x0.copy(); s.r=rhs-Amul(w,x0); s.z=Pinv(s.r); s.rz=(s.r*s.z).sum(); s.p=s.z.copy(); s.g=1/amin; s.k=0
    def eta2(s): return s.g*s.rz
    def step(s):
        global its; its+=1; s.k+=1
        if s.rz<1e-28: return
        Ap=Amul(s.w,s.p); al=s.rz/(s.p*Ap).sum(); s.x+=al*s.p; s.r-=al*Ap; s.z=Pinv(s.r); n2=(s.r*s.z).sum(); de=n2/s.rz
        s.g=(s.g-al)/(s.am*(s.g-al)+de); s.rz=n2; s.p=s.z+de*s.p
class Primal: # bracket from energy bound only
    def __init__(s,t,warm=True):
        a=coef(t); s.w=weights(a); s.am=a.min(); s.c=PCG(s.w,s.am,b,net(t) if warm else np.zeros((m,m))); s.C=cP/np.sqrt(s.am); s.br()
    def br(s):
        s.rr=np.linalg.norm(y-K@s.c.x.ravel())/sig; s.eps=s.C*np.sqrt(max(s.c.eta2(),0)); s.lo=.5*max(s.rr-s.eps,0)**2; s.hi=.5*(s.rr+s.eps)**2
    def refine(s): s.c.step(); s.br()
class PD(Primal): # one adjoint for the linearised misfit: width = eta_u*eta_z + eps^2/2
    def __init__(s,t,warm=True):
        s.a=None; super().__init__(t,warm)
    def br(s):
        super().br()
        if s.a is None and s.eps<3*max(s.rr,1): # start adjoint once primal is decent; goal frozen at the current iterate
            s.x0=s.c.x.copy(); s.res0=(y-K@s.x0.ravel())/sig; s.gl=-(K.T@s.res0).reshape(m,m)/sig
            s.a=PCG(s.w,s.am,s.gl,np.zeros((m,m)))
        if s.a is not None:
            # Phi(u)=1/2|res0|^2 + l(u-x0) + 1/2|Kg(u-x0)|^2 ; with v=current iterate, e=u-v
            v=s.c.x; dv=K@(v-s.x0).ravel()/sig
            # l(e) = <z,e>_A = <za, r> + <z-za,e>_A
            lin=(s.a.x*s.c.r).sum(); w1=np.sqrt(max(s.a.eta2()*s.c.eta2(),0))
            q=np.linalg.norm(dv); base=.5*(s.res0@s.res0)+(s.gl*(v-s.x0)).sum()+lin
            lo=base-w1+.5*max(q-s.eps,0)**2; hi=base+w1+.5*(q+s.eps)**2
            s.lo=max(s.lo,lo); s.hi=min(s.hi,hi)
    def refine(s):
        s.c.step()
        if s.a is not None: s.a.step()
        s.br()
def phi(t): u=solve(weights(coef(t)),b.ravel()); r=(y-K@u)/sig; return .5*r@r
def run(mode):
    global its; its=0; r=np.random.default_rng(1); acc=0; chain=[];dec=[];und=0;per=[];viol=0; W0=[]
    t=np.zeros(d); r0=np.random.default_rng(3)
    t=tt+0.0*r0.standard_normal(d)
    mk={'full':None,'P_w':lambda q:Primal(q),'P_c':lambda q:Primal(q,False),'PD_w':lambda q:PD(q),'PD_c':lambda q:PD(q,False)}.get(mode)
    cur=phi(t) if mode in('full','sur') else mk(t)
    if mode=='sur':
        fs=lambda q:.5*np.sum(((y-K@net(q).ravel())/sig)**2); cur=fs(t)
    for i in range(NS):
        q=np.sqrt(1-beta**2)*t+beta*r.standard_normal(d); lu=np.log(r.random())
        if mode in('full','sur'):
            new=phi(q) if mode=='full' else fs(q); A=lu<cur-new
        else:
            i0=its; new=mk(q); W0.append((cur.hi-cur.lo)+(new.hi-new.lo)); k=0
            while True:
                if lu<cur.lo-new.hi: A=True;break
                if lu>=cur.hi-new.lo: A=False;break
                k+=1
                if k>400: A=False; viol+=1; break
                (cur if cur.hi-cur.lo>new.hi-new.lo else new).refine()
            und+=k>0; per.append(its-i0)
        if A: t,cur=q,new; acc+=1
        dec.append(A); chain.append(t.copy())
    return dict(acc=acc/NS,dec=np.array(dec),chain=np.array(chain),und=und/NS,its=its/NS,per=np.array(per),W0=np.array(W0),viol=viol)
if __name__=='__main__':
    t0=time.time(); full=run('full'); print('noise',rel,'FE chain acc %.3f'%full['acc'],'t',round(time.time()-t0,1),flush=True)
    s=run('sur'); sd=full['chain'].std(0); print('surrogate-only: acc %.3f, max |mean shift|/sd %.2f (MC noise incl.)'%(s['acc'],(abs(s['chain'].mean(0)-full['chain'].mean(0))/sd).max()),flush=True)
    for md in ['P_w','P_c','PD_w','PD_c']:
        t0=time.time(); g=run(md); print(md,'identical decisions:',np.array_equal(g['dec'],full['dec']),'undecided at k=0 %.3f'%g['und'],'mean PCG its/step %.2f'%g['its'],'95%%: %d'%np.quantile(g['per'],.95),'stalled',g['viol'],'t',round(time.time()-t0,1),flush=True)
    # static bound under the posterior (the 16 Dec plan) and fixed-tolerance cost
    th=full['chain'][::max(1,NS//300)]; dl=[];ep=[];te=[];ef=[];fix=[];fixc=[]
    for q in th:
        p=Primal(q); u=solve(p.w,b.ravel()); e=(u-p.c.x.ravel()); em=e.reshape(m,m); en=np.sqrt((em*Amul(p.w,em)).sum())
        ef.append(np.sqrt(p.c.eta2())/en); ep.append(p.eps); te.append(np.linalg.norm(K@e)/sig); dl.append(p.rr*p.eps+.5*p.eps**2)
        for L,wm in((fix,True),(fixc,False)):
            z=Primal(q,wm); k=0
            while z.eps>0.01 and k<400: z.refine();k+=1
            L.append(k)
    print('k=0 effectivity eta/true median %.1f max %.1f'%(np.median(ef),max(ef)),'| eps bound median %.2f vs true %.3f'%(np.median(ep),np.median(te)),'| delta median %.2f 5%%-95%% %.2f-%.2f'%(np.median(dl),*np.quantile(dl,[.05,.95])))
    print('fixed-tol (eps<=0.01) PCG its: warm %.1f cold %.1f'%(np.mean(fix),np.mean(fixc)), 'contrast at posterior median %.0f'%np.median([coef(q).max()/coef(q).min() for q in th]))
