import numpy as np,glob,re,sys
from scipy.signal import butter,sosfiltfilt,resample
from scipy.stats import skew
from joblib import Parallel,delayed
P='./raw/dataset/'
LEG=dict(zip(range(1,32),'L L L R R L R R R R R R R R R L L L R L R R R L R R L R R L R'.split()))
F=np.array([-1,1,1,1,-1,-1.])   # reflection: polar acc flips x, axial gyro flips y,z
def one(f):
    u,l,t=[int(x) for x in re.findall(r'Subject_(\d+)/(\d+)/Trial_(\d+)',f)[0]]
    a=np.load(f);e=np.load(f.replace('imu.npy','emg.npy'))
    if a.ndim<2 or a.shape[1]<50:return None
    a=sosfiltfilt(butter(4,20,fs=148.148,output='sos'),a,axis=1)
    e=sosfiltfilt(butter(4,[20,450],btype='band',fs=1259.26,output='sos'),e,axis=1)
    env=np.maximum(sosfiltfilt(butter(4,6,fs=1259.26,output='sos'),np.abs(e),axis=1),1e-7)
    A=a.reshape(2,4,6,-1).copy();A[1]*=F[None,:,None]    # left leg mirrored into right-leg frame
    E=env.reshape(2,4,-1)
    def d(x):   # x: (...,T)
        z=resample(x,16,axis=-1) if 0 else np.stack([s.mean(-1) for s in np.array_split(x,16,-1)],-1)
        q=np.percentile(x,[5,25,50,75,95],axis=-1)
        return np.concatenate([x.mean(-1)[...,None],x.std(-1)[...,None],np.moveaxis(q,0,-1),skew(x,axis=-1)[...,None],z],-1)
    di=d(A);de=d(np.log(E))
    return (u,l,t,a.shape[1]),di.astype('f4'),de.astype('f4')
if __name__=='__main__':
    fs=sorted(glob.glob(P+'Subject_*/*/Trial_*/imu.npy'))
    r=[x for x in Parallel(4)(delayed(one)(f) for f in fs) if x]
    np.savez('./data/lat.npz',k=np.array([x[0] for x in r]),I=np.stack([x[1] for x in r]),E=np.stack([x[2] for x in r]))
    print(len(r),r[0][1].shape,r[0][2].shape)
