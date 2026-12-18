import numpy as np, time
from scipy.linalg import solveh_banded
n=64; m=n-1; h=1/n; d=16
def kl(ell=0.3,s=1.0):
    x=(np.arange(n)+.5)/n
    C=np.exp(-np.abs(x[:,None]-x[None])/ell)*h
    w,V=np.linalg.eigh(C); w=w[::-1]; V=V[:,::-1]/np.sqrt(h)
    L=np.outer(w,w); idx=np.argsort(-L.ravel())[:d]
    M=np.stack([np.sqrt(L.ravel()[k])*np.outer(V[:,k//n],V[:,k%n]).ravel() for k in idx],1)
    return s*M, L.ravel()[idx].sum()
import os; SS=float(os.environ.get("SS","1")); TAG=os.environ.get("SS","1")
M,expl=kl(s=SS)
def coef(t): return np.exp(M@t).reshape(n,n)
# P1 on right triangles, cellwise-constant a => 5-point stencil, edge weight = mean of the 2 adjacent cells
def weights(a):
    wx=.5*(a[:,:-1]+a[:,1:])   # edges along axis0 at interior col: cell rows n, interior cols m -> shape (n,m)
    wy=.5*(a[:-1,:]+a[1:,:])   # shape (m,n)
    return wx,wy
def Amul(w,u):
    wx,wy=w; U=np.zeros((n+1,n+1)); U[1:-1,1:-1]=u
    fx=wx*(U[1:,1:-1]-U[:-1,1:-1]); fy=wy*(U[1:-1,1:]-U[1:-1,:-1])
    return -(fx[1:]-fx[:-1])-(fy[:,1:]-fy[:,:-1])
def solve(w,B):   # B (m*m,k) ordering row-major
    wx,wy=w; D=(wx[1:]+wx[:-1]+wy[:,1:]+wy[:,:-1]).ravel()
    ab=np.zeros((m+1,m*m)); ab[0]=D
    e=-wy[:,1:].copy(); e[:,-1]=0; ab[1]=e.ravel()
    ab[m,:m*(m-1)]=-wx[1:-1].ravel()
    return solveh_banded(ab,B,lower=True,check_finite=False)
j=np.arange(1,m+1); S=np.sqrt(2/n)*np.sin(np.pi*np.outer(j,j)/n); lam=2-2*np.cos(np.pi*j/n); iL=1/(lam[:,None]+lam[None])
def Pinv(r): return S@((S@r@S)*iL)@S
b=np.full((m,m),h*h)
# 25 local averages over 0.1x0.1 patches
xs=np.arange(1,m+1)*h; K=[]
for cx in np.linspace(.15,.85,5):
    for cy in np.linspace(.15,.85,5):
        v=np.outer(np.abs(xs-cx)<=.05+1e-12,np.abs(xs-cy)<=.05+1e-12).astype(float); K.append((v/v.sum()).ravel())
K=np.array(K)      # G(u)=K u
PK=np.stack([Pinv(k.reshape(m,m)).ravel() for k in K]); cP2=np.linalg.eigvalsh(K@PK.T)[-1]
