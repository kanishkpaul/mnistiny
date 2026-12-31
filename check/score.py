"""Runs a program from this repo on real images and counts right answers. The file on disk is run, by its real interpreter or compiler.

  python check/score.py programs/jelly/mnist77.jelly             one program, 10,000 MNIST test images
  python check/score.py --all                           every program, compared with results/expected.json
  python check/score.py --all --skip apl,rust           leave some out
  python check/score.py --set shifted programs/lambda-m/lambda48.lm   other sets: train, qmnist50k, shifted, mnist_c
  python check/score.py --first 500 programs/symbolic/full/inkfit.py     a quick look"""
import argparse,gzip,hashlib,json,os,platform,re,subprocess,sys,tempfile,time,warnings
os.environ.setdefault('PYTHONWARNINGS','ignore')
for v in('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(v,'1')
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import multiprocessing as mp,numpy as np
import data,interpreters
ROOT=data.ROOT;HERE=os.path.join(ROOT,'check');CPU=os.cpu_count() or 4
def build(cmd,name):
    d=tempfile.mkdtemp();exe=os.path.join(d,name);subprocess.run([exe if c=='@' else c for c in cmd],check=True);return exe
def digits(t,n):
    a=[int(s) if s.isdigit() and len(s)==1 else -1 for s in t.split()];return a if len(a)==n else [-1]*n
def stream(cmd):
    """program that reads raw images on stdin and prints one digit per image; images are shared out over the cores"""
    def go(X):
        k=max(1,-(-len(X)//CPU));P=[X[i:i+k] for i in range(0,len(X),k)]
        f=lambda x:digits(subprocess.run(cmd,input=x.tobytes(),stdout=subprocess.PIPE).stdout.decode('latin1'),len(x))
        with ThreadPoolExecutor(CPU) as e: return np.concatenate(list(e.map(f,P)))
    return go
def py_part(a):
    """X in, p out. one: X is a single 28x28 image. many: X is (n,28,28)"""
    path,mode,X=a;s=(gzip.open if path.endswith('.gz') else open)(path,'rb').read();warnings.simplefilter('ignore');c=compile(s,path,'exec');np.seterr(all='ignore')
    if b'torch' in s or path.endswith('.gz'): import torch;torch.set_num_threads(1)
    if mode=='many': g={'X':X.copy()};exec(c,g);return np.asarray(g['p']).ravel().astype(int)
    o=[]
    for x in X: g={'X':x.copy()};exec(c,g);o.append(int(g['p']))
    return np.array(o)
def python(path,mode,n):
    def go(X):
        with ProcessPoolExecutor(CPU,mp_context=mp.get_context('spawn')) as e: return np.concatenate(list(e.map(py_part,[(path,mode,X[i:i+n]) for i in range(0,len(X),n)])))
    return go
def jelly_part(a):
    path,X=a;sys.path.insert(0,interpreters.get('jellylanguage'));from jelly import interpreter as J
    src=''.join(J.code_page[b] for b in open(path,'rb').read()).replace('\u00b6','\n')      # as the benchmark loads it: byte 127 is a line break
    ch=J.parse_code(src)[-1];o=[]
    for x in X:
        try:
            r=J.variadic_chain(ch,[x.tolist()])
            while isinstance(r,list): r=r[0] if len(r)==1 else -1
            o.append(int(r))
        except Exception: o.append(-1)
    return np.array(o)
def jelly(path):
    interpreters.get('jellylanguage')
    def go(X):
        with ProcessPoolExecutor(CPU,mp_context=mp.get_context('spawn')) as e: return np.concatenate(list(e.map(jelly_part,[(path,X[i:i+100]) for i in range(0,len(X),100)])))
    return go
def empty(path,program):
    """0- and 1-byte programs: one fresh process per image"""
    exe=build(['cc','-Ofast','-w','-std=gnu89',path,'-o','@','-lm'],'interp');h=build(['cc','-O2',HERE+'/one_image.c','-o','@'],'one')
    def go(X):
        with tempfile.NamedTemporaryFile(suffix='.raw') as t:
            X.tofile(t.name);e=np.linspace(0,len(X),CPU+1).astype(int)
            with ThreadPoolExecutor(CPU) as p: r=''.join(p.map(lambda k:subprocess.run([h,exe,t.name,program,str(e[k]),str(e[k+1])],stdout=subprocess.PIPE,check=True).stdout.decode(),range(CPU)))
        return np.array([int(c) if c.isdigit() else -1 for c in r])
    return go
def apl(path):
    """needs Dyalog APL 21 (free for non-commercial use). Set DYALOG to its folder, the one with the file `dyalog` in it."""
    home=os.environ.get('DYALOG')
    if not home: return None
    def part(X):
        with tempfile.TemporaryDirectory() as d:
            X.tofile(d+'/x.raw');open(d+'/r.apl','w').write(f"F←⍎⎕AV[1+256|(83 ¯1 ⎕MAP'{path}')]\nX←256|{len(X)} 28 28⍴83 ¯1 ⎕MAP'{d}/x.raw'\n(⊂⍕F¨⊂⍤2⊢X)⎕NPUT'{d}/out' 1\n⎕←'ok'\n")
            subprocess.run([home+'/dyalog','-script',d+'/r.apl'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env={**os.environ,'HOME':d,'ENABLE_CEF':'0','MAXWS':'1G','DYALOG_LINEEDITOR_MODE':'1'})
            return digits(open(d+'/out').read(),len(X)) if os.path.exists(d+'/out') else [-1]*len(X)
    def go(X):
        with ThreadPoolExecutor(min(4,CPU)) as e: return np.concatenate(list(e.map(part,[X[i:i+500] for i in range(0,len(X),500)])))
    return go
def three(path):
    if not os.path.exists(os.path.dirname(path)+'/w'): return None
    def go(X):
        import torch;torch.set_num_threads(CPU);old=os.getcwd();os.chdir(os.path.dirname(path));s=open(path).read();o=[]
        dev='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'      # same program; only where the numbers are kept changes
        if dev!='cpu': s=s.replace('dtype=int8)',f"dtype=int8).to('{dev}')").replace('h[:n].float()',f"h[:n].float().to('{dev}')").replace('tensor(X)',f"tensor(X).float().to('{dev}')")
        for i in range(0,len(X),500): g={'X':X[i:i+500]};exec(s,g);o.append(g['p'].cpu().numpy())
        os.chdir(old);return np.concatenate(o)
    return go
PROGRAM={'interp290.c':'empty','interp293.c':'empty','interp293-for-1-byte.c':'one-for-293.bin','interp294-for-1-byte.c':'one-for-294.bin'}
def runner(rel):
    """function images -> answers for a program, or None if something it needs is missing"""
    rel,_,opt=rel.partition(':');p=os.path.join(ROOT,rel);b=os.path.basename(p);cat=rel.split('/')[1];arch='-mcpu=native' if platform.machine() in('arm64','aarch64') else '-march=native'
    if b=='three.py': return three(p)
    if b.endswith('.jelly'): return jelly(p)
    if b.endswith('.lm'): return stream([interpreters.get('lambda-m')+'/lambda-m','--batch',p])
    if b.endswith('.scr'): return stream([interpreters.get('scribble')+'/scribble',p])
    if b.endswith('.sbcs'): return apl(p)
    if b in PROGRAM: return empty(p,os.path.join(os.path.dirname(p),PROGRAM[b]))
    if b.endswith('.rs'): return stream([build(['rustc','-C','opt-level=3','-C','target-cpu=native','-A','warnings',p,'-o','@'],b[:-3])])
    if b.endswith('.c') and '/full/' in p: return stream([build(['cc','-std=c11','-O3','-w',*(['-DS1'] if opt=='S1' else []),p,'-o','@','-lm'],b[:-2])])
    if b.endswith('.c'): return stream([build(['cc','-std=gnu89','-Ofast',arch,'-w',p,'-o','@','-lm'],b[:-2])])
    if cat=='symbolic': return python(p,'many',250)
    if b.endswith(('.py','.py.gz')): return python(p,'one',250)
    raise SystemExit('do not know how to run '+rel)
def size(rel):
    f=rel.split(':')[0];n=os.path.getsize(os.path.join(ROOT,f));w=os.path.join(ROOT,os.path.dirname(f),'w')
    return n+(os.path.getsize(w) if f.endswith('three.py') and os.path.exists(w) else 0)
def main():
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);a.add_argument('files',nargs='*');a.add_argument('--all',action='store_true');a.add_argument('--set',default='test',choices=['test','train','qmnist50k','shifted','mnist_c'])
    a.add_argument('--first',type=int);a.add_argument('--skip',default='');a.add_argument('--save',metavar='JSON');a=a.parse_args();E=json.load(open(ROOT+'/results/expected.json'));F=[os.path.relpath(os.path.abspath(f),ROOT) for f in a.files] or (list(E) if a.all else [])
    F=[f if f.startswith('programs/') else 'programs/'+f if os.path.exists(os.path.join(ROOT,'programs',f.split(':')[0])) else f for f in F]
    if not F: raise SystemExit(__doc__)
    skip=[s for s in a.skip.split(',') if s];F=[f for f in F if not any(s in f for s in skip)];X,y=data.load(a.set);X,y=X[:a.first],y[:a.first];bad=0;R={}
    print(f'{"program":38} {"bytes":>9} {"right":>7} {"of":>7} {"score":>8}  {"expected":>8}   answers missing, seconds')
    for f in F:
        t=time.time();r=runner(f)
        if r is None: print(f'{f[9:]:38} not run: '+('make the file `w` first, see programs/highest-score' if 'three' in f else 'set DYALOG to run APL'));continue
        p=r(X);k=int((p==y).sum());e=E.get(f,{}).get(a.set) if a.first is None else None;note='' if e is None else 'same' if e==k else f'DIFFERENT by {k-e:+d}';bad+=note[:1]=='D';R[f]=dict(bytes=size(f),right=k,of=len(y))
        print(f'{f[9:] if f.startswith("programs/") else f:38} {size(f):9,} {k:7,} {len(y):7,} {100*k/len(y):7.2f}%  {"" if e is None else e:>8}  {note} {int((p<0).sum())}, {time.time()-t:.0f}',flush=True)
        if a.save: json.dump(R,open(a.save,'w'),indent=1)
    print('all as expected' if not bad else f'{bad} differ');return bad>0
if __name__=='__main__': sys.exit(main())
