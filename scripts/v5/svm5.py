"""E6. Support vector machines on simple window statistics (Garcia-de-Villa et al. 2022), on PHYTMO: 3-s windows and our repetitions."""
import sys,glob,re,os;sys.path.insert(0,'scripts');import numpy as np,pandas as pd;from joblib import Parallel,delayed
from sklearn.svm import SVC;from sklearn.pipeline import make_pipeline as mp;from sklearn.preprocessing import StandardScaler as SS
R='ext/phytmo/inertial/lower/';W=300
def load(f):
    g,b=f.split('/')[-3],os.path.basename(f)[:-4];S=[]
    for s in('Lthigh','Lshin','Rthigh','Rshin'):
        q=f'{R}{g}/{s}/{b}.csv'
        if not os.path.exists(q):return None
        d=pd.read_csv(q).dropna().to_numpy()[:,:7];d[:,0]-=d[0,0];S.append(d)
    n=min(len(x) for x in S)
    if n<W:return None
    x=np.concatenate([a[:n,1:] for a in S],1);m=re.match(r'([A-E]\d\d)(KFE|SQT)([LR]?)(\d)_(\d)',b).groups();o=[]
    for i in range(0,n-W+1,W//2):w=x[i:i+W];o.append(np.r_[w.mean(0),w.std(0),w.max(0),w.min(0)])
    return np.array(o),m[0],m[1]+m[2],int(m[3])
def rep():
    z=np.load('data/ph.npz');X=z['X'].reshape(-1,24,256);K=z['K'];f=np.concatenate([X.mean(-1),X.std(-1),X.max(-1),X.min(-1)],1);side=K[:,7];return f,K[:,0],np.where(K[:,1]==0,'SQT',np.where(side==0,'KFEL','KFER')),K[:,2],K
mk={'linear':lambda:SVC(kernel='linear',C=1,cache_size=500),'quadratic':lambda:SVC(kernel='poly',degree=2,coef0=1,C=1,cache_size=500),'gaussian':lambda:SVC(kernel='rbf',C=1,cache_size=500)}
def one(F,s,y,te,k):
    tr=~te;m=mp(SS(),mk[k]()).fit(F[tr],y[tr]);return m.predict(F[te])
if __name__=='__main__':
    L=[r for r in Parallel(2)(delayed(load)(f) for f in sorted(glob.glob(R+'*/Lthigh/*.csv')) if re.search('KFE[LR]|SQT',f)) if r];F=np.concatenate([l[0] for l in L]);n=[len(l[0]) for l in L];S=np.repeat([l[1] for l in L],n);E=np.repeat([l[2] for l in L],n);Y=(np.repeat([l[3] for l in L],n)>0)*1
    Fr,sr,er,yr,K=rep();yr=(yr>0)*1;out=[];u=np.random.default_rng(2026).permutation(np.unique(sr));P={}
    print('windows',len(F),'series',len(L),'repetitions',len(Fr),flush=True)
    for unit,(f,s,e,y) in {'3-s windows':(F,S,E,Y),'repetitions':(Fr,sr,er,yr)}.items():
        for x in('SQT','KFEL','KFER'):
            j=np.flatnonzero(e==x);T={'one volunteer out':[s[j]==a for a in np.unique(s[j])]}
            if unit=='repetitions':T['five folds']=[np.isin(s[j],u[i::5]) for i in range(5)]
            for prot,M in T.items():
                for k in mk:
                    p=np.zeros(len(j),int)
                    for m,q in zip(M,Parallel(2)(delayed(one)(f[j],s[j],y[j],m,k) for m in M)):p[m]=q
                    ok=p==y[j];per=np.array([ok[s[j]==a].mean() for a in np.unique(s[j])]);ba=50*(ok[y[j]==1].mean()+ok[y[j]==0].mean());out.append((unit,x,prot,k,len(j),100*ok.mean(),100*per.mean(),ba));P[unit,x,prot,k]=(j,p);print(*out[-1][:5],*[round(v,1) for v in out[-1][5:]],flush=True)
    pd.DataFrame(out,columns='unit exercise protocol kernel n acc_pooled acc_mean_participants BA'.split()).to_csv('results_v5/svm_phytmo.csv',index=False);import pickle;pickle.dump(P,open('results_v5/svm_pred.pkl','wb'))
