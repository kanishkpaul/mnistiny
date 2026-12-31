import sys,numpy as np
sys.path[:0]=[__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/../../check'+'/cache/jellylanguage',__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/../../check']
from jelly import interpreter as J
from data import load
def run(src,x):
    """run a Jelly program (text) on one image with the original interpreter"""
    return J.variadic_chain(J.parse_code(src)[-1],[x.tolist()])
size=lambda s:len(s) if all(c in J.code_page for c in s) else None
