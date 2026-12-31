"""makes F6.npy: features of the 60,000 training images and n-1 distorted copies of each (35 MB a copy), and T6.npy: the test images.
usage: features.py n   (13 was used)"""
import sys,time;sys.path[:0]=['.','../lambda-m']
import numpy as np
from lm import images
from feats import feats
from scipy.ndimage import map_coordinates,gaussian_filter
from multiprocessing import Pool
def job(a):
    c,s=a;X=images('train')[0].reshape(-1,28,28)[s*2500:(s+1)*2500]
    if c==0: return feats(X,nf=6).astype(np.float32)
    r=np.random.default_rng(1000*c+s);o=np.empty(X.shape,np.uint8);g=np.mgrid[:28,:28].astype(np.float32)
    for i,im in enumerate(X.astype(np.float32)):
        d=np.stack([gaussian_filter(r.uniform(-1,1,(28,28)).astype(np.float32),4,mode='constant') for _ in(0,1)])*r.uniform(3,12)
        t=np.radians(r.normal(0,6));z=np.exp(r.normal(0,.07,2));h=r.normal(0,.08);R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])@np.array([[z[0],0],[h,z[1]]])
        q=np.tensordot(R,g-13.5,1)+13.5+d+r.uniform(-.5,.5,2)[:,None,None];o[i]=np.clip(map_coordinates(im,q,order=1,mode='constant')*r.uniform(.95,1.15)+.5,0,255)
    o[o.sum((1,2))==0]=X[o.sum((1,2))==0];return feats(o,nf=6).astype(np.float32)
if __name__=='__main__':
    T=time.time();n=int(sys.argv[1])
    with Pool(8) as p: r=p.map(job,[(c,s) for c in range(n) for s in range(24)],chunksize=1)
    F=np.concatenate(r).reshape(n,60000,-1);np.save('F6.npy',F);print(F.shape,F.nbytes/1e6,'MB',round(time.time()-T),'s',np.isnan(F).sum())
    np.save('T6.npy',feats(images('test')[0].reshape(-1,28,28),nf=6))
