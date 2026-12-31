"""score table [candidate][image sorted by label], float32"""
import numpy as np, lib, sys
n=int(sys.argv[1]); N=lib.base(n); c,M,nf=lib.load()
F=np.fromfile(lib.W+'F.f32','<f4').reshape(-1,nf); y=np.fromfile(lib.W+'train.lab','u1'); o=np.argsort(y,kind='stable'); F=F[o]
w,b=lib.weights(np.arange(N))
with open(lib.W+f'T{n}.f32','wb') as f:
    for i in range(0,N,256): (w[i:i+256]@F.T.astype('f8')+b[i:i+256,None]).astype('<f4').tofile(f)
print(N)
