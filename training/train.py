"""Trains the forecaster used by the page: a small GRU that reads 26 weekly changes and returns,
for 4, 12 and 26 weeks ahead, an expected change and how uncertain it is.
Training uses US series up to 2009. Aramco is never used in training or model selection."""
import json, os, numpy as np, pandas as pd, torch, torch.nn as nn
import bokeh_sampledata, arch.data.sp500, arch.data.nasdaq, arch.data.wti
torch.set_num_threads(2)
H=[4,12,26]; W=26; LONG=52
s=pd.read_csv(os.path.dirname(bokeh_sampledata.__file__)+'/_data/stocks.csv.gz',parse_dates=['Date'])
D={t:g.set_index('Date')['Adj Close'] for t,g in s.groupby('Ticker') if t!='FB'}
for n,m in(('SP500',arch.data.sp500),('NASDAQ',arch.data.nasdaq)): D[n]=m.load()['Adj Close']
w=arch.data.wti.load(); D['WTI']=w.iloc[:,0].dropna()
A=pd.read_csv('aramco_weekly.csv',parse_dates=['Date']).set_index('Date')['Close']
def windows(p,dates):
    r=np.diff(np.log(p)); X=[];Y=[];S=[];T=[];C=[]
    for i in range(LONG,len(p)-max(H)):
        sd=max(r[i-LONG:i].std(),1e-3); X.append(r[i-W:i]/sd); Y.append([np.log(p[i+h]/p[i])/sd for h in H]); S.append(sd); T.append(dates[i+max(H)]); C.append(dates[i])
    return map(np.array,(X,Y,S,T,C))
def stack(D,off):
    out=[]
    for k,q in D.items():
        q=q[q>0].dropna()
        for o in off: v=q.iloc[o::5]; out.append(tuple(windows(v.values.astype(float),v.index.values)))
    return [np.concatenate([o[j] for o in out]) for j in range(5)]
X,Y,S,T,C=stack(D,range(5)); d=lambda x:np.datetime64(x)
tr=T<d('2009-01-01'); va=(C>=d('2009-01-01'))&(T<d('2011-01-01')); te=C>=d('2011-01-01'); print('train',tr.sum(),'val',va.sum(),'test',te.sum())
class Net(nn.Module):
    def __init__(s,h=12): super().__init__(); s.g=nn.GRU(3,h,batch_first=True); s.o=nn.Linear(h,6); nn.init.zeros_(s.o.weight); s.o.bias.data=torch.tensor([0.,0,0]+[float(np.log(np.sqrt(k))) for k in H])
    def forward(s,x):
        f=torch.stack([x,x.abs()-.8,(x**2).clamp(max=9)/3-.33],-1); return s.o(s.g(f)[0][:,-1])
def nll(o,y): ls=o[:,3:]; return (ls+.5*((y-o[:,:3])/ls.exp())**2).mean()
t=lambda a:torch.tensor(a,dtype=torch.float32)
best=None
for seed in range(4):
    torch.manual_seed(seed); m=Net(); op=torch.optim.AdamW(m.parameters(),3e-3,weight_decay=2e-2); xt,yt=t(X[tr]),t(Y[tr]); xv,yv=t(X[va]),t(Y[va]); b=(9e9,None); bad=0
    for ep in range(60):
        for i in torch.randperm(len(xt)).split(256): op.zero_grad(); l=nll(m(xt[i]+.15*torch.randn_like(xt[i])),yt[i]); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),1); op.step()
        with torch.no_grad(): v=nll(m(xv),yv).item()
        if v<b[0]: b=(v,{k:z.clone() for k,z in m.state_dict().items()}); bad=0
        else: bad+=1
        if bad>8: break
    print('seed',seed,'val',round(b[0],4))
    if best is None or b[0]<best[0]: best=b
m=Net(); m.load_state_dict(best[1]); Z=1.2816
def report(n,x,y,s):
    with torch.no_grad(): o=m(t(x)).numpy()
    for k,h in enumerate(H):
        r=y[:,k]*s; mu=o[:,k]*s; sg=np.exp(o[:,3+k])*s; c=np.sqrt(h)*s
        sc=lambda lo,hi:np.mean((hi-lo)+10*np.maximum(lo-r,0)+10*np.maximum(r-hi,0))
        print(f'{n:8} h{h:2} n{len(r):5} MAE model {np.abs(np.expm1(r)-np.expm1(mu)).mean()*100:5.2f} naive {np.abs(np.expm1(r)).mean()*100:5.2f} | in80 model {np.mean(np.abs(r-mu)<Z*sg)*100:4.0f} simple {np.mean(np.abs(r)<Z*c)*100:4.0f} | interval score model {sc(mu-Z*sg,mu+Z*sg):.3f} simple {sc(-Z*c,Z*c):.3f}')
report('US test',X[te],Y[te],S[te]); a=list(windows(A.values,A.index.values)); report('Aramco',a[0],a[1],a[2])
sd=m.state_dict(); json.dump({'H':H,'W':W,'LONG':LONG,**{k:np.round(v.numpy(),5).tolist() for k,v in sd.items()},'check':{'x':a[0][0].tolist(),'o':m(t(a[0][:1])).tolist()[0]}},open('weights.json','w')); print(os.path.getsize('weights.json'))
