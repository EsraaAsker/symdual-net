"""Round 5: every trained arm with seeds 1-3 (FROZEN4.json). '<arm>' = mean probability of three seeds, '<arm> seed s' = single network, '<arm> single' in bootstrap.csv = mean over seeds of the paired difference. -> out5/"""
import sys;sys.path.insert(0,'./scripts');from final4 import *;O=W+'out5/';PUBN=['fcn','unitcnn','cnnbilstm','gru','tf'];R=[]
def add(tab,d,arm,sp,i,p):R.append(dict(table=tab,ds=d,arm=arm,split=sp,**met(d,i,p)))
S3=(1,2,3);ARM={}
def reg(tab,d,arm,sp,f):
    try:q=f()
    except FileNotFoundError as e:print('missing',tab,d,arm,sp);return
    ARM.setdefault((tab,d,arm),{})[sp]=q;add(tab,d,arm,sp,*q)
BS=[s for s in(1,2,3)]
def bs(sp):return seeds(lambda s:base(sp,s),[s for s in BS if os.path.exists(RR+f'runs/{sp}__base__s{s}.npz')])
for tab,L in(('new',SUB),('known',SDS)):
    for sp in L:
        n=lambda pt:seeds(lambda s:load('kp',sp,FULL,s,pt),S3)
        reg(tab,'kp','SymDual-Net',sp,lambda:n('full'));reg(tab,'kp','temporal path',sp,lambda:n('temporal'));reg(tab,'kp','distribution path',sp,lambda:n('distribution'));reg(tab,'kp','trees',sp,lambda:trees(sp));reg(tab,'kp','SymDual-Net + trees',sp,lambda:mix(n('full'),trees(sp)))
        reg(tab,'kp','MS-CNN-Transformer',sp,lambda:bs(sp));reg(tab,'kp','SymDual-Net + trees + MS-CNN-Transformer',sp,lambda:mix(mix(n('full'),trees(sp)),bs(sp),2/3))
        for s in S3:reg(tab,'kp',f'SymDual-Net seed {s}',sp,lambda:load('kp',sp,FULL,s));reg(tab,'kp',f'MS-CNN-Transformer seed {s}',sp,lambda:base(sp,s))
        for m in PUBN:
            reg(tab,'kp',m,sp,lambda:seeds(lambda s:load('kp',sp,m,s),S3))
            for s in S3:reg(tab,'kp',f'{m} seed {s}',sp,lambda:load('kp',sp,m,s))
for d in('ph','gx'):
    for sp in G:
        n=lambda pt:seeds(lambda s:load(d,sp,FULL,s,pt),S3)
        reg('new',d,'SymDual-Net',sp,lambda:n('full'));reg('new',d,'temporal path',sp,lambda:n('temporal'));reg('new',d,'distribution path',sp,lambda:n('distribution'))
        for s in S3:reg('new',d,f'SymDual-Net seed {s}',sp,lambda:load(d,sp,FULL,s))
        for m in PUBN:
            reg('new',d,m,sp,lambda:seeds(lambda s:load(d,sp,m,s),S3))
            for s in S3:reg('new',d,f'{m} seed {s}',sp,lambda:load(d,sp,m,s))
AB=(('noinv+noflip','no invariance'),('noshared','no weight sharing'),('noodd','no between-leg difference'),('notilt','no posture signals'),('noemg','inertial only'),('noimu','sEMG only'))
for s in S3:
    for d,L in(('kp',SUB),('ph',G),('gx',G)):
        for sp in L:
            for m in PUBN:reg('new',d,f'{m}+mirror seed {s}',sp,lambda:load(d,sp,m+'+mirror',s))
            reg('ablation',d,f'full seed {s}',sp,lambda:load(d,sp,FULL,s));reg('ablation',d,f'temporal path only seed {s}',sp,lambda:load(d,sp,FULL,s,'temporal'));reg('ablation',d,f'distribution path only seed {s}',sp,lambda:load(d,sp,FULL,s,'distribution'))
            for c,a in AB[:6 if d=='kp' else 1]:reg('ablation',d,f'{a} seed {s}',sp,lambda:load(d,sp,FULL+'+'+c,s))
    for i in range(19):reg('loso','gx',f'SymDual-Net seed {s}',f'l{i}',lambda:load('gx',f'l{i}',FULL,s))
    for i in range(5):reg('repetition','gx',f'SymDual-Net seed {s}',f'r{i}',lambda:load('gx',f'r{i}',FULL,s))
D=pd.DataFrame(R);D.to_csv(O+'all_metrics.csv',index=False)
def counts(d,A,B,mask):
    s,e,c,m,ne=LAB[d];(i,p),(j,q)=pooled([A[k] for k in sorted(A)]),pooled([B[k] for k in sorted(B)]);assert (i==j).all();w=c[i]>0;x=(wrong(d,i,p)>.5)==w;y=(wrong(d,i,q)>.5)==w;u=s[i];k=np.ones(len(i),bool) if mask is None else e[i]==mask;us=np.unique(u[k])
    return np.array([[ (w&v).sum(),(~w&v).sum(),(x&w&v).sum(),(x&~w&v).sum(),(y&w&v).sum(),(y&~w&v).sum()] for v in [(u==z)&k for z in us]],float)
def bootS(d,P,mask=None,n=2000):          # P: list of (arm A, arm B) per seed; same resampled people for every seed
    T=np.stack([counts(d,a,b,mask) for a,b in P]);h=lambda t:50*((t[...,2]-t[...,4])/t[...,0]+(t[...,3]-t[...,5])/t[...,1]);g=np.random.default_rng(0).integers(T.shape[1],size=(n,T.shape[1]));b=h(T[:,g].sum(2)).mean(0)
    return h(T.sum(1)).mean(),*np.nanpercentile(b,[2.5,97.5])
B=[];single=lambda tab,d,a:[ARM.get((tab,d,f'{a} seed {s}')) for s in S3]
def add_b(tab,d,a,b,P):
    if any(x is None or y is None or len(x)!=len(y) for x,y in P):print('incomplete',tab,d,a,b);return
    for mk in(None,0,1):
        if tab=='known':B.append((tab,d,a,b,mk,*np.mean([bootS(d,[({q:x[q]},{q:y[q]}) for x,y in P],mk,500) for q in sorted(P[0][0])],0).round(2)))
        else:B.append((tab,d,a,b,mk,*np.round(bootS(d,P,mk),2)))
E_=lambda tab,d,a,b:add_b(tab,d,a,b,[(ARM.get((tab,d,a)),ARM.get((tab,d,b)))]);S_=lambda tab,d,a,b:add_b(tab,d,a+' single',b+' single',list(zip(single(tab,d,a),single(tab,d,b))))
for d in('kp','ph','gx'):
    for x in PUBN:S_('new',d,'SymDual-Net',x);S_('new',d,'SymDual-Net',x+'+mirror');S_('new',d,x+'+mirror',x);E_('new',d,'SymDual-Net',x)
    for x in('temporal path','distribution path'):E_('new',d,'SymDual-Net',x)
    for x in ['no invariance']+(['no weight sharing','no between-leg difference','no posture signals','inertial only','sEMG only'] if d=='kp' else [])+['temporal path only','distribution path only']:S_('ablation',d,'full',x)
S_('new','kp','SymDual-Net','MS-CNN-Transformer');E_('new','kp','SymDual-Net','MS-CNN-Transformer')
for x in PUBN+['MS-CNN-Transformer','SymDual-Net','trees']:E_('new','kp','SymDual-Net + trees',x)
for x in PUBN+['MS-CNN-Transformer']:E_('known','kp','SymDual-Net',x);S_('known','kp','SymDual-Net',x)
E_('known','kp','SymDual-Net + trees + MS-CNN-Transformer','MS-CNN-Transformer')
pd.DataFrame(B,columns='table ds model comparator exercise dBA lo hi'.split()).to_csv(O+'bootstrap.csv',index=False)
pd.set_option('display.width',250);pd.set_option('display.max_rows',500);pd.set_option('display.max_columns',30)
c=['acc_all','F1_all','BA_all','acc_e0','acc_e1','BA_e0','BA_e1','L3_BA','flat_acc','flat_F1','L1','F1cls_e0','F1cls_e1'];(lambda X:print(X.groupby(['table','ds','arm'],sort=False)[c].mean().round(1).to_string()))(D.assign(arm=D.arm.str.replace(r' seed \d','(s)',regex=True)))

# pooled confusion matrices, participants, calibration
import pickle;CM={};PP=[];CA=[]
for (tab,d,a) in [('new','kp','SymDual-Net'),('new','kp','SymDual-Net + trees'),('new','kp','MS-CNN-Transformer'),('new','ph','SymDual-Net'),('new','gx','SymDual-Net'),*[('loso','gx',f'SymDual-Net seed {s}') for s in S3],*[('repetition','gx',f'SymDual-Net seed {s}') for s in S3],*[('new',d,f'{m} seed {s}') for d in('ph','gx') for m in PUBN for s in S3],('known','kp','SymDual-Net + trees + MS-CNN-Transformer'),('known','kp','SymDual-Net')]:
    A=ARM.get((tab,d,a))
    if not A:continue
    i,P=pooled(list(A.values()));s,e,c,m,ne=LAB[d];y=e[i]*m+c[i];f=P[:,-ne*m:].argmax(1);M=np.zeros((ne*m,)*2,int);np.add.at(M,(y,f),1);CM[tab,d,a]=M;q=wrong(d,i,P);w=c[i]>0;ok=(q>.5)==w;r=dict(table=tab,ds=d,arm=a);cf=np.maximum(q,1-q);b=np.minimum(((cf-.5)*30).astype(int),14);r['ece']=100*sum(abs(ok[b==k].mean()-cf[b==k].mean())*(b==k).mean() for k in range(15) if (b==k).any());r['conf']=100*cf.mean();r['acc']=100*ok.mean();[r.__setitem__(f'cls_F1_e{k}',f1(c[i][e[i]==k],P[e[i]==k][:,-ne*m:][:,k*m:k*m+m].argmax(1),range(m))) for k in range(ne)];CA.append(r)
    if tab!='known':
        for u in np.unique(s[i]):
            for k in range(ne):
                j=(s[i]==u)&(e[i]==k)
                if j.any():PP.append(dict(table=tab,ds=d,arm=a,participant=u,exercise=k,n=j.sum(),acc=100*ok[j].mean()))
pickle.dump(CM,open(O+'confusion.pkl','wb'));pd.DataFrame(PP).to_csv(O+'participants.csv',index=False);pd.DataFrame(CA).to_csv(O+'calibration.csv',index=False)
