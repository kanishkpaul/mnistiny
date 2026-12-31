import lzma
from torch import*
D=lzma.open('w').read()
i=frombuffer(D,dtype=int8)
h=frombuffer(D,dtype=half,offset=4540272)
p=0
def g(n):global h;a=h[:n].float();h=h[n:];return a
for k,l in(3,b'23456789:;'),(5,b'2468:'),(7,b'369<'):
 x=tensor(X).view(-1,1,28,28)/127.5-1;c=1
 for n in[c*16-768for c in l]+[10]:
  if n<11:k=x.shape[3]
  m=n*c*k*k;x=conv2d(x if c<2 else x.relu(),(i[:m].view(n,-1).T*g(n)).T.reshape(n,c,k,k),g(n));i=i[m:];c=n
 p=p+x.view(-1,10).log_softmax(1)
p=p.argmax(1)