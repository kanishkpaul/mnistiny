"""features from the interpreter's own C code, exact float64 scoring, and scoring of real files by the real interpreter (logged)."""
import numpy as np,gzip,ctypes,os,subprocess,hashlib,json,time
H=os.path.dirname(os.path.abspath(__file__));D=H+'/../../data/'
rd=lambda f,o:np.frombuffer(gzip.open(D+f).read(),np.uint8,offset=o)
def images(sp):
    p={'train':'train','test':'t10k'}[sp];return rd(p+'-images-idx3-ubyte.gz',16).reshape(-1,784),rd(p+'-labels-idx1-ubyte.gz',8).astype(np.int32)
def features(X):
    L=ctypes.CDLL(H+'/feat.so');o=np.zeros((len(X),47),np.float32);X=np.ascontiguousarray(X);L.feats(X.ctypes.data_as(ctypes.c_void_p),o.ctypes.data_as(ctypes.c_void_p),ctypes.c_long(len(X)));return o
def train():
    f=H+'/F60k.npy'
    if not os.path.exists(f): np.save(f,features(images('train')[0]))
    return np.load(f),images('train')[1]
def coef(b):
    p=pow(b,11,1<<64);o=[]
    for k in range(10): o.append(-float((1<<64)-p) if p>>63 else float(p));p=p*b%(1<<64)
    return o
BOOK=np.array([coef(b) for b in range(32,127)])/2.0**63        # exact division; the lowest cost wins
def count(F,Y,w): 
    """w: 47 codes 0..94"""
    return int((np.argmin(F.astype(np.float64)@BOOK[np.asarray(w)],1)==Y).sum())
def code(b): return np.frombuffer(b[1:],np.uint8).astype(int)-32
def prog(w): return b'M'+bytes(int(z)+32 for z in w)
def run(path,X): return np.array(subprocess.run([H+'/../../check/cache/lambda-m/lambda-m','--batch',path],input=X.tobytes(),stdout=subprocess.PIPE,check=True).stdout.split(),int)
def score(path,test=True,note=''):
    b=open(path,'rb').read();X,Y=images('train');tr=int((run(path,X)==Y).sum());te=None
    if test: X,Y=images('test');te=int((run(path,X)==Y).sum())
    r=dict(time=time.strftime('%F %T'),file=os.path.relpath(path,H),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),train=tr,test=te,scorer='original interpreter bb0a6a6',note=note)
    if test: open(H+'/test_log.jsonl','a').write(json.dumps(r)+'\n')
    return r
