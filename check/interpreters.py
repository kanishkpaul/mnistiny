"""Fetches the original interpreters at the exact commits used here and builds them, unchanged, into check/cache/.
They belong to their authors and are not part of this repo."""
import os,subprocess
C=os.path.join(os.path.dirname(os.path.abspath(__file__)),'cache')
REPOS={'jellylanguage':('https://github.com/DennisMitchell/jellylanguage','70c9fd93ab009c05dc396f8cc091f72b212fb188',None),
'lambda-m':('https://github.com/Gabfuwak/lambda-m','bb0a6a674c2f5fc9f206421bfd073004d4244909','cc -std=c11 -Os -ffp-contract=off lambda-m.c -lm -o lambda-m'),
'scribble':('https://github.com/Karaoki15/scribble','bea8ebf20f82124901677fe88523ce38270a720e','cc -O2 -std=c11 -ffp-contract=off scribble.c -lm -o scribble')}
def get(name):
    """folder of an interpreter, cloned and built if it is not there yet"""
    url,commit,build=REPOS[name];p=os.path.join(C,name)
    if not os.path.exists(p):
        os.makedirs(C,exist_ok=True);subprocess.run(['git','clone','-q',url,p],check=True);subprocess.run(['git','-C',p,'checkout','-q',commit],check=True)
        if build: subprocess.run(build,shell=True,cwd=p,check=True)
    have=subprocess.run(['git','-C',p,'rev-parse','HEAD'],stdout=subprocess.PIPE,text=True,check=True).stdout.strip()
    if have!=commit: raise SystemExit(f'{p} is at {have}, expected {commit}')
    return p
if __name__=='__main__':
    for n in REPOS: print(n,get(n))
