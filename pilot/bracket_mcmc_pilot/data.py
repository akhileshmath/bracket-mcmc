from common import *
rng=np.random.default_rng(0); N=6000
T=rng.standard_normal((N,d)); t=time.time()
U=np.empty((N,m*m),np.float32); c=[]
for i in range(N):
    a=coef(T[i]); c.append(a.max()/a.min()); U[i]=solve(weights(a),b.ravel())
print('s/solve',(time.time()-t)/N,'contrast median,95%',np.median(c),np.quantile(c,.95),'KL var expl',expl)
# operator sanity: A u = b ; spectral bounds
w=weights(a); u=U[-1].astype(float).reshape(m,m); u=solve(w,b.ravel()).reshape(m,m); print('resid',abs(Amul(w,u)-b).max()/h**2)
np.savez('data'+TAG+'.npz',T=T,U=U)
