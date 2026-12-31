import json,hashlib;from build import *;from build2 import *
import build2
def new(ch,nf,p):
    s=src2(ch,nf).replace('+2\\','+Ɲ');b=bytes(J.code_page.index(x) for x in s);open(p,'wb').write(b);return len(b)
def old(w,nf,f,p):
    s=src(w,nf,f).replace('+2\\','+Ɲ');b=bytes(J.code_page.index(x) if x!='\n' else 127 for x in s);open(p,'wb').write(b);return len(b)
