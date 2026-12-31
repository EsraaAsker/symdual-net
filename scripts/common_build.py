"""Common representation for transfer between the datasets -> data/cm.npz. Per leg: thigh and shin unit; per unit: direction of gravity
(accelerometer smoothed with a 0.15 s Gaussian, unit length; GAITEX: gravity from the released orientation, same smoothing) and angular rate (rad/s, 0.03 s
Gaussian), rotated to one limb frame: 0 up along the limb, 1 forward, 2 = cross product axis (right-handed). KneE-PAD: rectus femoris and tibialis anterior units."""
import numpy as np;from scipy.ndimage import gaussian_filter1d as g;from joblib import Parallel,delayed
D='./data/';M=dict(kp=[[0,-1,0],[0,0,1],[-1,0,0]],ph=[[1,0,0],[0,0,1],[0,-1,0]],gx=[[0,-1,0],[-1,0,0],[0,0,-1]])
def one(x,T,m,r):      # x 2,2,6,256
    x=np.asarray(x,'f8');u=g(x[:,:,:3],.15/(T/256),axis=-1);u/=np.linalg.norm(u,axis=2,keepdims=True);w=g(x[:,:,3:6]*r,.03/(T/256),axis=-1);return np.concatenate([m@u,m@w],2).astype('f4')
k=np.load(D+'k.npy');A=np.load(D+'trial256.npy')[:,:,[0,2],:6];p=np.load(D+'ph.npz');q=np.load(D+'gx.npz');X=[];K=[]
for d,(n,x,T,s,e,c) in enumerate([('kp',A,k[:,3]/148.148,k[:,0],k[:,1]//3,k[:,1]%3),('ph',p['X'],p['K'][:,3]/100,p['K'][:,0],p['K'][:,1],p['K'][:,2]),('gx',q['X'][:,:,[2,1]],q['K'][:,3]/100,q['K'][:,0],q['K'][:,1],q['K'][:,2])]):
    m=np.array(M[n],'f8');assert np.isclose(np.linalg.det(m),1);z=np.stack(Parallel(4)(delayed(one)(a,t,m,np.pi/180 if n=='kp' else 1) for a,t in zip(x,T)));X.append(z);K.append(np.c_[np.full(len(z),d),s,e,c,T,np.arange(len(z))])
    for j in range(2):print(n,j,'e0 start L',np.median(z[e==0][:,0,j,:3,:15].mean(-1),0).round(2),'mid',np.median(z[e==0][:,0,j,:3,115:140].mean(-1),0).round(2),'e1 mid',np.median(z[e==1][:,0,j,:3,115:140].mean(-1),0).round(2),'rate sd',z[:,0,j,3:].std((0,2)).round(2))
X=np.concatenate(X);K=np.concatenate(K);np.savez(D+'cm.npz',X=X,K=K)
# KneE-PAD stores the right leg first, PHYTMO and GAITEX the left leg. cm2.npz has the left leg first in all three.
m=K[:,0]==0;X=X.copy();X[m]=X[m][:,::-1];np.savez(D+'cm2.npz',X=X,K=K);print(X.shape)
# GAITEX supplies gravity (down); an accelerometer at rest reads up. This needs a change of sign, but the matrix above is a rotation, which gives a mirror image.
# cm3.npz has the three affected channels of GAITEX with the opposite sign. The reported transfer results use it.
m=K[:,0]==2;X=X.copy();X[m]*=np.array([1,1,-1,-1,-1,1],'f4')[:,None];np.savez(D+'cm3.npz',X=X,K=K)
