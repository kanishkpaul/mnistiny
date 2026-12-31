"""asks the original interpreter for its features, its metric and its strokes, then writes the table search.c needs.   prepare.py 15"""
import os,subprocess,sys;H=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H+'/../../check')
import data,interpreters
W=H+'/work/';os.makedirs(W,exist_ok=True);S=interpreters.get('scribble')+'/scribble'
for n in('train','test'): x,y=data.load(n);x.tofile(W+n+'.raw');y.tofile(W+n+'.lab')
for a,i,o in((['--features'],'train.raw','F.f32'),(['--features'],'test.raw','Ft.f32'),(['--metric'],None,'metric.f32'),(['--strokes','0','8192'],None,'S.f32')):
    subprocess.run([S,*a],stdin=open(W+i,'rb') if i else subprocess.DEVNULL,stdout=open(W+o,'wb'),check=True)
subprocess.run([sys.executable,H+'/table.py',sys.argv[1]],check=True)
