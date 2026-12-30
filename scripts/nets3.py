from nets import *
class Limb2(nn.Module):
    """Limb encoder with optional within-trial posture channels: low-frequency change of the accelerometer from the start of the
    trial (tilt) and the detrended time integral of the gyroscope (rotation)."""
    def __init__(s,d=64,p=.1,emg=True,tilt=0):
        super().__init__();s.emg=emg;s.tilt=tilt
        s.i=Block(24,d,9,2,p);s.e=Block(4,d//2,9,2,p) if emg else None;s.t=Block(24,d//2,9,2,p) if tilt else None
        s.f=nn.Conv1d(d+(d//2 if emg else 0)+(d//2 if tilt else 0),d,1);s.b=nn.Sequential(Block(d,d,5,2,p),Block(d,d,5,2,p))
        if tilt:s.bn=nn.BatchNorm1d(24)
    def forward(s,x):
        h=s.i(x[:,:,:6].flatten(1,2))
        if s.emg:h=torch.cat([h,s.e(x[:,:,6])],1)
        if s.tilt:
            a=Fn.avg_pool1d(x[:,:,:3].flatten(1,2),9,1,4,count_include_pad=False);a=a-a[...,:20].mean(-1,keepdim=True)
            g=x[:,:,3:6].flatten(1,2);g=torch.cumsum(g-g.mean(-1,keepdim=True),-1)/16;h=torch.cat([h,s.t(s.bn(torch.cat([a,g],1)))],1)
        return s.b(s.f(h))
class Lateral2(Lateral):
    def __init__(s,d=64,p=.2,emg=True,shared=True,contrast=True,taskatt=True,ref=False,tilt=0,inj=0,pid=0):
        super().__init__(d,p,emg,shared,contrast,taskatt,ref);s.L=Limb2(d,.1,emg,tilt);s.R=s.L if shared else Limb2(d,.1,emg,tilt);s.inj=nn.Parameter(torch.zeros(1,d,1)) if inj else None
        q=2*2*d+1;s.pe=nn.Embedding(31,32) if pid else None
        if pid:s.pj=nn.ModuleList([nn.Sequential(nn.Linear(q+32,64),nn.GELU(),nn.Dropout(p),nn.Linear(64,n)) for n in(3,2,2,9)])
    def embed(s,x,dur,side=None):
        a,b=s.L(x[:,0]),s.R(x[:,1])
        if s.inj is not None:a=a+s.inj*side[:,0,None,None];b=b+s.inj*side[:,1,None,None]
        z=s.mix(torch.cat([a,b]+([a-b] if s.contrast else []),1));w=torch.softmax(s.att(z),-1);w=w if s.taskatt else w.expand(-1,4,-1)
        m=torch.einsum('bkt,bdt->bkd',w,z);sd=torch.sqrt(torch.einsum('bkt,bdt->bkd',w,z**2).sub(m**2).clamp_min(1e-5));s.last=w
        return s.nm(torch.cat([m,sd,dur[:,None,None].expand(-1,4,1)],-1))
    def forward(s,x,dur,r=None,side=None,pid=None):
        e=s.embed(x,dur,side);h=torch.cat([e,e-r],-1) if s.ref else e;o=[f(h[:,i]) for i,f in enumerate(s.h)]
        if s.pe is not None:u=s.pe(pid);o=[v+f(torch.cat([e[:,i],u],-1)) for i,(v,f) in enumerate(zip(o,s.pj))]
        return o
