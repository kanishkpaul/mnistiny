"""writes the candidate with the highest training score as a Jelly file.   write.py pool.jsonl out.jelly [bytes]"""
import json,sys;from mk import new
D=[json.loads(l) for l in open(sys.argv[1])];D=[d for d in D if len(sys.argv)<4 or d['bytes']==int(sys.argv[3])]
d=max(D,key=lambda d:d['clean']);print(new(d['ch'],d['nf'],sys.argv[2]),'bytes, training %.2f%%'%d['clean'])
