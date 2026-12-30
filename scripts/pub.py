"""Architectures published for these datasets, rebuilt from the papers' descriptions; input B,C,256 (all channels stacked)."""
import torch;from torch import nn;import torch.nn.functional as Fn
class Heads(nn.Module):
    def __init__(s,q,outs,p=.2):super().__init__();s.h=nn.ModuleList([nn.Sequential(nn.Dropout(p),nn.Linear(q,n)) for n in outs])
    def forward(s,z):return [f(z) for f in s.h]
class FCN(nn.Module):                       # Chukwu et al. 2026, KneE-PAD: 128/256/128 filters, kernels 8/5/3, global average pooling
    def __init__(s,c,S,outs):
        super().__init__();s.f=nn.Sequential(*[m for a,b,k in((c,128,8),(128,256,5),(256,128,3)) for m in(nn.Conv1d(a,b,k,padding='same'),nn.BatchNorm1d(b),nn.ReLU())]);s.h=Heads(128,outs)
    def forward(s,x):return s.h(s.f(x).mean(-1))
class UnitCNN(nn.Module):                   # Spilz et al. 2026, GAITEX: per-unit channel convolution, then temporal convolution, dense 64
    def __init__(s,c,S,outs):
        super().__init__();s.g=c//S;s.a=nn.Sequential(nn.Conv2d(1,32,(s.g,1),(s.g,1)),nn.BatchNorm2d(32),nn.ReLU(),nn.Conv2d(32,64,(1,8),(1,6)),nn.BatchNorm2d(64),nn.ReLU(),nn.Flatten())
        s.d=nn.Sequential(nn.Linear(64*S*42,64),nn.ReLU());s.h=Heads(64,outs)
    def forward(s,x):return s.h(s.d(s.a(x[:,None])))
class CNNBiLSTM(nn.Module):                 # Baigarayeva et al. 2026, PHYTMO family: convolutions + bidirectional LSTM
    def __init__(s,c,S,outs):
        super().__init__();s.f=nn.Sequential(nn.Conv1d(c,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(2),nn.Conv1d(64,128,5,padding=2),nn.BatchNorm1d(128),nn.ReLU(),nn.MaxPool1d(2));s.r=nn.LSTM(128,64,batch_first=True,bidirectional=True);s.h=Heads(128,outs)
    def forward(s,x):return s.h(s.r(s.f(x).transpose(1,2))[0].mean(1))
class GRU(nn.Module):                       # Baigarayeva et al. 2026: causal GRU read at the last step
    def __init__(s,c,S,outs):super().__init__();s.p=nn.Conv1d(c,64,4,4);s.r=nn.GRU(64,128,2,batch_first=True,dropout=.2);s.h=Heads(128,outs)
    def forward(s,x):return s.h(s.r(s.p(x).transpose(1,2))[0][:,-1])
class TF(nn.Module):                        # Baigarayeva et al. 2026: Transformer encoder on patch tokens
    def __init__(s,c,S,outs):
        super().__init__();s.p=nn.Conv1d(c,96,8,4,2);s.e=nn.Parameter(torch.randn(1,64,96)*.02);s.t=nn.TransformerEncoder(nn.TransformerEncoderLayer(96,4,192,.1,batch_first=True,norm_first=True),2,enable_nested_tensor=False);s.n=nn.LayerNorm(96);s.h=Heads(96,outs)
    def forward(s,x):return s.h(s.n(s.t(s.p(x).transpose(1,2)+s.e)).mean(1))
PUB=dict(fcn=FCN,unitcnn=UnitCNN,cnnbilstm=CNNBiLSTM,gru=GRU,tf=TF)
if __name__=='__main__':
    for n,f in PUB.items():
        m=f(56,8,(3,2,2,9));o=m(torch.randn(4,56,256));print(n,[q.shape[1] for q in o],sum(p.numel() for p in m.parameters()))
