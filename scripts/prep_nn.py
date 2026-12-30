"""Corrected signal cache. One entry per trial, raw (unnormalised), fixed L/R layout.
imu: 20 Hz low-pass, 4 windows at 50% overlap as in the original, 200 samples each (orig: 593 then avg-pool 3 = 197)
emg: 20-450 Hz band-pass at the native rate, RECTIFIED FIRST, 20 Hz envelope, log, then resampled to 200."""
import numpy as np,glob,re
from scipy.signal import butter,sosfiltfilt,resample
from joblib import Parallel,delayed
P='./raw/dataset/'
def win(a,n,kw=4):
    L=a.shape[1];w=L/(1+(kw-1)*.5);st=w*.5
    return np.stack([resample(a[:,int(round(k*st)):int(round(k*st+w))],n,axis=1) for k in range(kw)])
def one(f):
    k=[int(x) for x in re.findall(r'Subject_(\d+)/(\d+)/Trial_(\d+)',f)[0]]
    a=np.load(f);e=np.load(f.replace('imu.npy','emg.npy'))
    if a.ndim<2 or a.shape[1]<50:return None
    o_i=win(a,593);o_e=win(e,5037)              # original path, signed pooling by 3 and 8
    o_i=o_i[...,:591].reshape(4,48,197,3).mean(-1);o_e=o_e[...,:5032].reshape(4,8,629,8).mean(-1)
    af=sosfiltfilt(butter(4,20,fs=148.148,output='sos'),a,axis=1)
    ef=sosfiltfilt(butter(4,[20,450],btype='band',fs=1259.26,output='sos'),e,axis=1)
    env=np.log(np.maximum(sosfiltfilt(butter(4,20,fs=1259.26,output='sos'),abs(ef),axis=1),1e-4))
    return k+[a.shape[1]],o_i.astype('f4'),o_e.astype('f4'),win(af,200).astype('f4'),win(env,200).astype('f4')
fs=sorted(glob.glob(P+'Subject_*/*/Trial_*/imu.npy'))
r=[x for x in Parallel(4)(delayed(one)(f) for f in fs) if x]
D='./data/'
np.save(D+'k.npy',np.array([x[0] for x in r]))
for i,n in enumerate(['o_imu','o_emg','n_imu','n_emg'],1):np.save(D+n+'.npy',np.stack([x[i] for x in r]));print(n,r[0][i].shape)
