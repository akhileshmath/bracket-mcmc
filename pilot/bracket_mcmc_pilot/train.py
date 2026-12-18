from common import *
from sklearn.neural_network import MLPRegressor
import warnings; warnings.filterwarnings('ignore')
D=np.load('data'+TAG+'.npz'); T=D['T']; U=D['U'].astype(float); Ntr=5000
# PCA-Net: energy-type (H1_0) POD basis + MLP on coefficients
mu=U[:Ntr].mean(0); X=(U[:Ntr]-mu)
L=np.stack([ (S@((S@x.reshape(m,m)@S)/np.sqrt(iL))@S).ravel() for x in X])  # Lap^{1/2} x
C=L@L.T; w,V=np.linalg.eigh(C); r=60; tr=np.trace(C); w=w[::-1][:r]; V=V[:,::-1][:,:r]
print('POD energy lost',1-w.sum()/np.trace(C))
B=(X.T@V)/np.sqrt(w)            # columns P-orthonormal
co=V*np.sqrt(w); sc=co[:,0].std()
net=MLPRegressor(hidden_layer_sizes=(384,384),activation='tanh',learning_rate_init=2e-3,batch_size=100,max_iter=80,alpha=1e-7,random_state=0,tol=0,n_iter_no_change=10**6,warm_start=True)
t=time.time()
for lr in [2e-3,1e-3,5e-4,2e-4,5e-5]:
    net.set_params(learning_rate_init=lr,max_iter=60); net.fit(T[:Ntr],co/sc); print(lr,net.loss_,time.time()-t,flush=True)
W=[(c,b0) for c,b0 in zip(net.coefs_,net.intercepts_)]
np.savez('net'+TAG+'.npz',mu=mu,B=B,sc=sc,**{f'W{i}':c for i,(c,_) in enumerate(W)},**{f'b{i}':q for i,(_,q) in enumerate(W)})
def f(t):
    z=t
    for c,q in W[:-1]: z=np.tanh(z@c+q)
    z=z@W[-1][0]+W[-1][1]; return mu+(z*sc)@B.T
e=[];o=[]
for i in range(Ntr,Ntr+500):
    wt=weights(coef(T[i])); du=(f(T[i])-U[i]).reshape(m,m); uu=U[i].reshape(m,m)
    e.append(np.sqrt((du*Amul(wt,du)).sum()/(uu*Amul(wt,uu)).sum())); o.append(np.linalg.norm(K@du.ravel())/np.linalg.norm(K@uu.ravel()))
print('rel energy err median/95%',np.median(e),np.quantile(e,.95),' rel obs err',np.median(o),np.quantile(o,.95))
