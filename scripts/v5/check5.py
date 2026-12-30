"""Independent recomputation of the new results with other code: plain pandas and scikit-learn, participant resampling by index lists with another random seed. Compares with the CSV files."""
import numpy as np,pandas as pd,json,sys;from sklearn.metrics import balanced_accuracy_score as BA,accuracy_score as AC
W='';R2,R5=W+'runs2/',W+'runs5/';k=np.load(W+'data/k.npy');rng=np.random.default_rng(99);bad=0
meta={'kp':pd.DataFrame(dict(s=k[:,0],e=k[:,1]//3,c=k[:,1]%3))}
for d in('ph','gx'):K=np.load(W+f'data/{d}.npz')['K'];meta[d]=pd.DataFrame(dict(s=K[:,0],e=K[:,1],c=K[:,2]))
nc=dict(kp=3,ph=2,gx=4);ne=dict(kp=3,ph=2,gx=2);folds=dict(kp=['subject_independent_fold%d'%i for i in range(5)],ph=['g%d'%i for i in range(5)],gx=['g%d'%i for i in range(5)])
def prob(d,P):
    a=ne[d];binary=P[:,a:a+2]/P[:,a:a+2].sum(1)[:,None];flat=P[:,P.shape[1]-a*nc[d]:];flat=flat/flat.sum(1)[:,None];ok=sum(flat[:,e*nc[d]] for e in range(a));return .5*binary[:,1]+.5*(1-ok)
def frame(d,files,how):
    L=[]
    for f in files:
        z=np.load(f)
        if how=='tree':p=1-z['p'][:,[i for i,c in enumerate(z['cls']) if c%nc[d]==0]].sum(1)
        else:
            t=[z['pte']]+([z['pst']] if 'pst' in z.files else []);x=None
            if how in('exc','avg'):x=([z['ptx']]+([z['pst']] if 'pst' in z.files else [])) if 'ptx' in z.files else [np.load(f.replace('runs2/gx_','runs5/exc_gx_'))['p']]
            a=prob(d,sum(t)/len(t));p=a if how=='rec' else prob(d,sum(x)/len(x)) if how=='exc' else prob(d,(sum(t)/len(t)+sum(x)/len(x))/2)
        L.append(pd.DataFrame(dict(i=z['te'],p=p)))
    f=pd.concat(L).set_index('i').sort_index();assert f.index.is_unique;m=meta[d].loc[f.index];return f.assign(s=m.s,e=m.e,y=(m.c>0).astype(int),h=(f.p>.5).astype(int))
def runs(d,cfg,root,how='rec',sp=None):return [frame(d,[root+(f'trees_{d}_{q}__s{s}.npz' if how=='tree' else f'{d}_{q}__{cfg}__s{s}.npz') for q in(sp or folds[d])],how) for s in(1,2,3)]
ba=lambda F:100*np.mean([BA(f.y,f.h) for f in F])
def ci(A,B,n=1500):
    ids=A[0].s.unique();loc=[{u:np.flatnonzero(f.s.values==u) for u in ids} for f in A+B];Y=[(f.y.values,f.h.values) for f in A+B];o=[]
    def b(j,pick):
        ix=np.concatenate([loc[j][u] for u in pick]);y,h=Y[j][0][ix],Y[j][1][ix];return 50*(h[y==1].mean()+1-h[y==0].mean())
    for _ in range(n):pick=rng.choice(ids,len(ids));o.append(np.mean([b(j,pick) for j in range(len(A))])-np.mean([b(len(A)+j,pick) for j in range(len(B))]))
    return np.percentile(o,[2.5,97.5])
def cmp(name,got,want,tol):
    global bad;ok=abs(got-want)<=tol;bad+=not ok;print(f'{"ok " if ok else "BAD"} {name}: {got:.3f} against {want:.3f}')
SY='sym+noctx+dual';part=sys.argv[1:] or ['1','2','3','4','7']
if '1' in part:
    t=pd.read_csv('results_v5/e1_trees.csv')
    for d in('kp','ph','gx'):
        r=t[(t.ds==d)&(t.kind=='single')].iloc[0];a,b=runs(d,SY,R2),runs(d,'','x','tree') if 0 else runs(d,'',R5,'tree');cmp(d+' E1 net',ba(a),r.sym_BA,.01);cmp(d+' E1 trees',ba(b),r.tree_BA,.01);l=ci(a,b);cmp(d+' E1 low',l[0],r.lo,.4);cmp(d+' E1 high',l[1],r.hi,.4)
if '2' in part:
    t=pd.read_csv('results_v5/e2_strengthened.csv');t=t[t.kind=='single'];a=runs('kp',SY,R2)
    for _,r in t.iloc[1:].iterrows():b=runs('kp',r.cfg,R5,'avg');cmp('E2 '+r.cfg,ba(b),r.BA,.01);l=ci(a,b);cmp('E2 low',l[0],r.lo,.4);cmp('E2 high',l[1],r.hi,.4)
if '3' in part:
    t=pd.read_csv('results_v5/e3_separate_invariant.csv')
    for d in('kp','ph','gx'):r=t[(t.ds==d)&(t.kind=='single')].iloc[0];a,b=runs(d,SY,R2),runs(d,SY+'+noshared+sepinv',R5);cmp(d+' E3',ba(b),r.sep_BA,.01);l=ci(a,b);cmp(d+' E3 low',l[0],r.lo,.4);cmp(d+' E3 high',l[1],r.hi,.4)
if '4' in part:
    for _,r in pd.read_csv('results_v5/e4_no_forefoot.csv').iterrows():a,b=runs('gx',r.arm+'+notoe',R5),runs('gx',r.arm+'+notoe',R5,'exc');cmp('E4 rec '+r.arm,ba(a),r.rec,.01);cmp('E4 exc '+r.arm,ba(b),r.exc,.01);cmp('E4 with unit exc '+r.arm,ba(runs('gx',r.arm,R2,'exc')),r.with_unit_exc,.01)
if '7' in part:
    t=pd.read_csv('results_v5/e7_one_patient_out.csv');r=t[(t.kind=='single')].iloc[0];sp=['p%d'%i for i in range(1,32)];a,b=runs('kp',SY,R5,sp=sp),runs('kp','',R5,'tree',sp);cmp('E7 net',ba(a),r.a_BA,.01);cmp('E7 trees',ba(b),r.b_BA,.01);l=ci(a,b);cmp('E7 low',l[0],r.lo,.4);cmp('E7 high',l[1],r.hi,.4)
print('differences:',bad)
