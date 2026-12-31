"""bits -> literal Jelly source, and exact scoring of that source with the original interpreter."""
import sys,os
from jl import *
CP=J.code_page
def enc(bits):
    """bijective base-250 digits, as in Jelly's “…’ integer literal"""
    n=int(''.join(map(str,bits)),2);d=[]
    while n>0: n,r=divmod(n-1,250);d.append(r)
    return ''.join(CP[r] for r in d[::-1])
def safe(bits):
    """the benchmark turns byte 127 (pilcrow) into a line break, which corrupts the weight literal"""
    return '¶' not in enc([int(c) for c in bits])
def program(bits,pre,tb,deslant=0): return ('14ŒRḋḋ⁸×ʋ:ȷ6⁸ṙ"' if deslant else '')+pre+tb+'ḋ€µ⁺Æiµ“'+enc(bits)+'’Bœs⁵ḋFM’'
def tobytes(src): return bytes(CP.index(c) for c in src)
def frombytes(b): return ''.join(CP[i] for i in b)
def _w(a):
    path,split,lo,hi=a;src=frombytes(open(path,'rb').read());X,Y=load(split);code=J.parse_code(src)[-1];ok=0;odd=0
    for x,y in zip(X[lo:hi],Y[lo:hi]): r=J.variadic_chain(code,[x.tolist()]);ok+=(r==[int(y)]);odd+=(len(r)!=1)
    return ok,odd,hi-lo
def exact(path,split='train',lo=0,hi=None,procs=int(os.environ.get('PROCS',8))):
    """scores the bytes on disk, nothing else"""
    from multiprocessing import Pool
    hi=hi or (60000 if split=='train' else 10000);e=np.linspace(lo,hi,procs*4+1).astype(int)
    with Pool(procs) as p: r=p.map(_w,[(path,split,a,b) for a,b in zip(e[:-1],e[1:])])
    return sum(a for a,_,_ in r),sum(b for _,b,_ in r),sum(c for _,_,c in r)
if __name__=='__main__':
    p=sys.argv[1];sp=sys.argv[2] if len(sys.argv)>2 else 'train';hi=int(sys.argv[3]) if len(sys.argv)>3 else None
    b=open(p,'rb').read();import hashlib;r=exact(p,sp,0,hi);print(len(b),'bytes',hashlib.sha256(b).hexdigest()[:16],sp,'%d/%d = %.3f%%'%(r[0],r[2],100*r[0]/r[2]),'ties',r[1])
