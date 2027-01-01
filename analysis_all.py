import csv,glob,sys,random,collections,json
sys.path[:0]=['.','CS-IF']
import run_study as S, numpy as np
P=S.PROMPTS;txt={p['prompt'].strip():p['id'] for p in P}
K=['English','Hindi','Hindi and English mixed (Hinglish)','Any of these is fine']
D={}
for s in 'AB':
    R=list(csv.DictReader(open(glob.glob(f'/tmp/r/{s}/*.csv')[0],encoding='utf-8-sig')))
    cols=[c for c in R[0] if c.strip() in txt]
    D[s]=([txt[c.strip()] for c in cols],np.array([[K.index(r[c]) for c in cols] for r in R]),
          [r['Do you regularly type in mixed Hindi and English?'] for r in R])
info={}
for r in csv.DictReader(open('replies.csv',encoding='utf-8')):
    x=S.DATA[r['id']]
    ok=all(S.check_constraint(c,[(1,r['reply'])])[0] is not False for c in x['constraints'])
    info.setdefault(r['id'],[]).append((ok,bool(S.check_output_language(r['reply'],'en')[0])))
ids=D['A'][0]+D['B'][0]
pe=np.array([sum(o and e for o,e in info[i])/3 for i in ids]);po=np.array([sum(o and not e for o,e in info[i])/3 for i in ids])
def run(name,A,B):
    n=len(A)+len(B);allv=np.concatenate([A.ravel(),B.ravel()])
    C=np.vstack([[ (X==k).sum(0) for k in range(4)] and np.stack([(X==k).sum(0) for k in range(4)],1) for X in (A,B)])
    nn=np.r_[[len(A)]*30,[len(B)]*30]
    E=(C[:,0]+C[:,3])/nn;N=1-C[:,0]/nn
    agree=np.mean([((C[j]*(C[j]-1)).sum())/(nn[j]*(nn[j]-1)) for j in range(60)])
    print('==',name,len(A),len(B),'answers',len(allv))
    print(' counts',np.bincount(allv).tolist(),np.round(100*np.bincount(allv)/len(allv),1).tolist(),'agreement',round(100*agree,1))
    for t in (.3,.5,.7,.9):
        e=E>=t-1e-9;m=N>=t-1e-9
        print('  t',t,int(e.sum()),int(m.sum()),round(100*(pe*e+po*m).mean(),1))
    print('  english-only rate',round(100*pe.mean(),1),'weighted',round(100*(pe*E+po*N).mean(),1),'accept en/non',round(100*E.mean(),1),round(100*N.mean(),1))
    top=collections.Counter()
    for c in C:
        w=np.flatnonzero(c==c.max());top[int(w[0]) if len(w)==1 else 'tie']+=1
    print('  top',dict(top))
    return E,N,C
def boot(A,B,rng=np.random.default_rng(0)):
    out=[]
    for _ in range(10000):
        a=A[rng.integers(0,len(A),len(A))];b=B[rng.integers(0,len(B),len(B))];ip=rng.integers(0,60,60)
        E=np.r_[((a==0)|(a==3)).mean(0),((b==0)|(b==3)).mean(0)];N=np.r_[(a!=0).mean(0),(b!=0).mean(0)]
        out.append((((pe*(E>=.3)+po*(N>=.3))[ip]-pe[ip]).mean(),((pe*E+po*N)[ip]-pe[ip]).mean()))
    print('  CI',(100*np.percentile(out,[2.5,97.5],axis=0)).round(1).tolist())
def perm(A,B,N=2000):
    rng=np.random.default_rng(1)
    def v(X): return sum((((X==k).sum(0)-(X==k).sum()/30)**2).sum() for k in range(4))
    obs=v(A)+v(B)
    print('  perm p prompt-dependence',np.mean([v(rng.permuted(A,axis=1))+v(rng.permuted(B,axis=1))>=obs for _ in range(N)]))
a,b=D['A'][1],D['B'][1]
for name,x,y in (('all',a,b),('first20',a[:10],b[:10]),('later',a[10:],b[10:])):
    E,N,C=run(name,x,y);boot(x,y);perm(x,y)
for s in 'AB':
    print(s,collections.Counter(D[s][2]))
    X=D[s][1];print(' straight',collections.Counter(int(r[0]) for r in X if len(set(r))==1))
for h in ('Yes','Sometimes','No'):
    v=np.concatenate([D[s][1][np.array(D[s][2])==h].ravel() for s in 'AB']);print(h,len(v),round(100*(v==0).mean(),1))
ph={p['id']:p['has_english_phrase_to_copy'] for p in P}
E,N,C=run('again',a,b)
for g in ('yes','no'):
    m=np.array([ph[i]==g for i in ids]);print(g,E[m].mean(),int(m.sum()),100*(pe[m]).mean(),100*(pe*(E>=.3)+po*(N>=.3))[m].mean())
cls=np.array([S.DATA[i]['constraint_class'] for i in ids])
for g in sorted(set(cls)): m=cls==g;print(g,int(m.sum()),E[m].mean(),100*pe[m].mean(),100*(pe*(E>=.3)+po*(N>=.3))[m].mean())
print('counts by prompt'); 
for i,c in zip(ids,C): print(i[-4:],*c.tolist(),end='; ')

print('--- without non-mixers')
x,y=[D[s][1][np.array(D[s][2])!='No'] for s in 'AB']
run('mixers',x,y)
