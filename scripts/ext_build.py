"""Repetition caches for GAITEX and PHYTMO: X n,2 legs,S segments,6,256 (gravity/acceleration, turn rate), trunk/unpaired U n,St,6,256, K table."""
import sys,glob,re,os,numpy as np,pandas as pd;from scipy.signal import butter,sosfiltfilt,find_peaks,resample;from joblib import Parallel,delayed
R='./ext/';O='./data/'
lp=lambda x,fc,ax=0:sosfiltfilt(butter(4,fc,fs=100,output='sos'),x,axis=ax)
rs=lambda x:np.stack([np.interp(np.linspace(0,len(x)-1,256),np.arange(len(x)),c) for c in x.T])
def gx(u,e):
    d=f'{R}gaitex/data/{u}/{e}/';q=pd.read_csv(glob.glob(d+'xsens*')[0]);t=q.iloc[:,0].to_numpy();n=[c[:-3] for c in q.columns if c.endswith('_QX')];tib='XSens_LowerLeg_Right' if 'XSens_LowerLeg_Right' in n else 'XSens_Prop1'
    def ch(s):
        x,y,z,w=q[[f'{s}_Q{a}' for a in 'XYZW']].to_numpy().T;Q=np.stack([w,x,y,z],1);Q/=np.linalg.norm(Q,axis=1,keepdims=True);sg=np.sign((Q[1:]*Q[:-1]).sum(1));sg[sg==0]=1;Q[1:]*=np.cumprod(sg)[:,None];w,x,y,z=Q.T
        g=-np.stack([2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],1)       # R^T (0,-1,0): the registered world frame is y-up
        a,b=Q[:-1],Q[1:];v=a[:,:1]*b[:,1:]-b[:,:1]*a[:,1:]-np.cross(a[:,1:],b[:,1:])   # vec(q_t* q_t+1): body-frame rate
        o=2*v*100;return np.c_[lp(g,10),lp(np.r_[o,o[-1:]],10)]
    A={s:ch(s) for s in ['XSens_Foot_Left','XSens_LowerLeg_Left','XSens_UpperLeg_Left','XSens_Foot_Right',tib,'XSens_UpperLeg_Right','XSens_Pelvis','XSens_Sternum','XSens_Hand_Right']};A=list(A.values());o=[]
    for r in pd.read_csv(glob.glob(d+'timestamps*')[0]).itertuples(index=False):
        i=np.searchsorted(t,r[1]);j=np.searchsorted(t,r[2]);c={'correct':0,'toes':1,'pronation':2,'supination':3,'flexion':1,'abduction':2,'stork':3}[r[0].split('_')[1]]
        if j-i<50:continue
        Z=np.stack([rs(a[i:j]) for a in A]);o.append((Z,(int(e=='rgs'),c,j-i)))
    return o
def ph(key):
    g,b=key;S=[]
    for s in('Lthigh','Lshin','Rthigh','Rshin'):
        f=f'{R}phytmo/inertial/lower/{g}/{s}/{b}.csv'
        if not os.path.exists(f):return key,None,'missing sensor'
        d=pd.read_csv(f).dropna();d=d.to_numpy()[:,:7];d[:,0]-=d[0,0];S.append(d)      # each unit has its own clock; the published rows start together, so relative time is used
    t0=0;t1=min(x[-1,0] for x in S)
    if t1-t0<5:return key,None,'no common time'
    t=np.arange(t0,t1,.01);A=[]
    for x in S:
        o=np.argsort(x[:,0]);x=x[o];v=np.stack([np.interp(t,x[:,0],x[:,c]) for c in(4,5,6,1,2,3)],1);v[:,3:]*=np.pi/180;A.append(lp(v,20))
    m=re.match(r'([A-E]\d\d)(KFE|SQT)([LR]?)(\d)_(\d)',b).groups()
    G=np.concatenate([a[:,3:] for a in A],1);G=G-G.mean(0);w=np.linalg.svd(G[::4],full_matrices=False)[2][0];p=G@w;an=sosfiltfilt(butter(2,[.08,1.5],btype='band',fs=100,output='sos'),np.cumsum(p)*.01)
    F=np.abs(np.fft.rfft(an*np.hanning(len(an)),2**15));fr=np.fft.rfftfreq(2**15,.01);k=(fr>.1)&(fr<1.2);T=1/fr[k][F[k].argmax()]
    if -an.min()>an.max():an=-an                                 # working phase positive
    pk,_=find_peaks(an,distance=int(60*T),prominence=.45*np.percentile(an,95));ed=[]
    if len(pk)<4:return key,None,'segmentation'
    md=[pk[i]+an[pk[i]:pk[i+1]].argmin() for i in range(len(pk)-1)];h=int(np.median(np.diff(pk))/2);bd=[max(0,pk[0]-h)]+md+[min(len(an),pk[-1]+h)];o=[]
    for r,(i,j) in enumerate(zip(bd[:-1],bd[1:])):
        if 60<=j-i<=1000:o.append((np.stack([rs(a[i:j]) for a in A]),(int(m[1]=='KFE'),int(m[3]),j-i,int(m[4]),r,'LR'.find(m[2]) if m[2] else -1)))
    return key,o,len(o)
if __name__=='__main__':
    if sys.argv[1]=='gx':
        us=sorted(os.listdir(R+'gaitex/data'));J=[(i,u,e) for i,u in enumerate(us) for e in('rd','rgs') if glob.glob(f'{R}gaitex/data/{u}/{e}/xsens*')];r=Parallel(2)(delayed(gx)(u,e) for _,u,e in J);Z=[];K=[]
        for (i,u,e),o in zip(J,r):
            for n,(z,k) in enumerate(o):Z.append(z);K.append((i,)+k+(n,))
        Z=np.array(Z,'f4');np.savez(O+'gx.npz',X=Z[:,:6].reshape(-1,2,3,6,256),U=Z[:,6:],K=np.array(K));print(Z.shape,len(us))
    else:
        ks=sorted({(f.split('/')[-3],os.path.basename(f)[:-4]) for f in glob.glob(R+'phytmo/inertial/lower/*/*/*.csv') if re.search('KFE[LR]|SQT',f)});r=Parallel(3)(delayed(ph)(k) for k in ks);Z=[];K=[];us=sorted({k[1][:3] for k in ks})
        bad=[(k[1],w) for k,o,w in r if o is None];print('series',len(ks),'excluded',len(bad),bad);n=[w for k,o,w in r if o is not None];print('reps per series',np.percentile(n,[0,5,25,50,75,95,100]))
        for si,(k,o,w) in enumerate(r):
            for z,q in o or []:Z.append(z);K.append((us.index(k[1][:3]),)+q[:3]+(si,)+q[3:])
        Z=np.array(Z,'f4');np.savez(O+'ph.npz',X=Z.reshape(-1,2,2,6,256),K=np.array(K));print(Z.shape,len(us))
