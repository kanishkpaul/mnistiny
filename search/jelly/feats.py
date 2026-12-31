"""Batch ports of the Jelly feature pipelines. Every array is N x rows x cols."""
import sys,numpy as np,time
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/../../check')
from data import load
def smooth(X,n):            # Z+Ɲ$ n times: transpose, add neighbouring rows
    A=X.astype(np.float32)
    for _ in range(n): A=A.transpose(0,2,1);A=A[:,:-1]+A[:,1:]
    return A
def cgrad(A):               # _Ɲ æị I : row difference + i * column difference; where only one of the two exists Jelly keeps it as a real
    N,h,w=A.shape;z=np.zeros((N,h,w),np.complex64);r=A[:,:-1]-A[:,1:];g=np.diff(A,axis=2);z[:,:-1]=r;z[:,:-1,:-1]+=1j*g[:,:-1];z[:,-1,:-1]=g[:,-1];return z
def proj(M,ny,nx,div,f=np.sin,mul=1.):   # sine projections with frequencies 1..n over 1-based pixel index
    a=lambda k,n:f(np.outer(np.arange(1,k+1),np.arange(1,n+1))*mul/div).astype(np.float32)
    return np.einsum('pa,nab,qb->npq',a(ny,M.shape[1]),M,a(nx,M.shape[2]),optimize=True)
def flat(C): return np.stack([C.real,C.imag],-1).reshape(len(C),-1)
