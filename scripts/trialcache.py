import numpy as np,glob,re
from scipy.signal import butter,sosfiltfilt,resample
from joblib import Parallel,delayed
from feats import P
def one(f):
    k=[int(x) for x in re.findall(r'Subject_(\d+)/(\d+)/Trial_(\d+)',f)[0]]
    a=np.load(f);e=np.load(f.replace('imu.npy','emg.npy'))
    if a.ndim<2 or a.shape[1]<50:return None
    af=sosfiltfilt(butter(4,20,fs=148.148,output='sos'),a,axis=1)
    ef=sosfiltfilt(butter(4,[20,450],btype='band',fs=1259.26,output='sos'),e,axis=1)
    env=np.log(np.maximum(sosfiltfilt(butter(4,10,fs=1259.26,output='sos'),abs(ef),axis=1),1e-4))
    T=256;g=lambda x:np.stack([np.interp(np.linspace(0,x.shape[1]-1,T),np.arange(x.shape[1]),c) for c in x])
    return k+[a.shape[1]],np.concatenate([g(af).reshape(2,4,6,T),g(env).reshape(2,4,1,T)],2).astype('f4')
fs=sorted(glob.glob(P+'Subject_*/*/Trial_*/imu.npy'))
r=[x for x in Parallel(4)(delayed(one)(f) for f in fs) if x]
assert (np.array([x[0] for x in r])==np.load('./data/k.npy')).all()
np.save('./data/trial256.npy',np.stack([x[1] for x in r]));print(len(r),r[0][1].shape)
