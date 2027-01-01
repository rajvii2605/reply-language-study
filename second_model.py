import csv,sys,collections,re
sys.path[:0]=['.','CS-IF']
import run_study as S
R=list(csv.DictReader(open('replies_qwen.csv',encoding='utf-8-sig')))
print(len(R),len({r['id'] for r in R}),sum(not r['reply'].strip() for r in R),sum('<think>' in r['reply'] for r in R))
for name,rows in (('qwen',R),('llama',list(csv.DictReader(open('replies.csv',encoding='utf-8'))))):
    c=collections.Counter();fail=collections.Counter()
    for r in rows:
        res=[S.check_constraint(k,[(1,r['reply'])])[0] is not False for k in S.DATA[r['id']]['constraints']]
        ok=all(res);en=bool(S.check_output_language(r['reply'],'en')[0])
        c['rule']+=ok;c['en']+=en;c['both']+=ok and en;c['dev']+=bool(re.search('[\u0900-\u097f]',r['reply']))
        c['max']=max(c['max'],len(r['reply']))
    print(name,dict(c),{k:round(100*v/len(rows),1) for k,v in c.items() if k!='max'})

import numpy as np
P=S.PROMPTS
def arr(path):
    d={}
    for r in csv.DictReader(open(path,encoding='utf-8-sig')):
        ok=all(S.check_constraint(k,[(1,r['reply'])])[0] is not False for k in S.DATA[r['id']]['constraints'])
        d.setdefault(r['id'],[]).append((ok,ok and bool(S.check_output_language(r['reply'],'en')[0])))
    return np.array([np.mean(d[p['id']],0) for p in P])
q=arr('replies_qwen.csv');l=arr('replies.csv');rng=np.random.default_rng(0)
I=rng.integers(0,60,(10000,60))
for n,v in (('llama-qwen any',l[:,0]-q[:,0]),('qwen-llama english',q[:,1]-l[:,1]),('qwen gap',q[:,0]-q[:,1]),('llama gap',l[:,0]-l[:,1])):
    print(n,round(100*v.mean(),1),np.percentile(v[I].mean(1),[2.5,97.5])*100)
