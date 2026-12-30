"""Learns how wide the likely price range should be, 4, 12 and 26 weeks ahead.
The centre of the range is the last known price: in our tests no model beat "no change" on the price itself,
including two neural networks (GRU), which were also worse than this model on the range for Saudi companies.
The range is learned from how much the price moved in the last 4, 13, 26 and 52 weeks, across US and Saudi series.
One version per year, each trained only on outcomes known before that year. The design was chosen on 2010-2012 (US)
and 2021-2022 (Saudi), then tested once on 2023-2025.
Usage: python train.py <Kaggle historical_data.csv>"""
import json, os, sys, numpy as np, pandas as pd, torch, torch.nn as nn
import bokeh_sampledata, arch.data.sp500, arch.data.nasdaq, arch.data.wti
torch.set_num_threads(2); H=[4,12,26]; W=26; LONG=52; Z=1.2816; d=np.datetime64; YEAR=np.timedelta64(365,'D')
def us():
    s=pd.read_csv(os.path.dirname(bokeh_sampledata.__file__)+'/_data/stocks.csv.gz',parse_dates=['Date']); D={t:g.set_index('Date')['Adj Close'] for t,g in s.groupby('Ticker') if t!='FB'}
    for n,m in(('SP500',arch.data.sp500),('NASDAQ',arch.data.nasdaq)): D[n]=m.load()['Adj Close']
    D['WTI']=arch.data.wti.load().iloc[:,0].dropna(); return D
def saudi(path):
    r=pd.read_csv(path); r['Date']=pd.to_datetime(r.date,format='%m/%d/%Y'); r['s']=r.ticker.str.replace('.SR','',regex=False); D={}
    for k,g in r.drop_duplicates(['s','Date'],keep='last').groupby('s'):
        p=g.set_index('Date').close.sort_index(); up=p/p.shift(1)-1; back=p.shift(-1)/p-1
        bad=(up.abs()>.25)&(back.abs()>.25)&(up*back<0)          # a one-day spike that reverses is a data error
        if bad.any(): print('fixed',k,[str(x.date()) for x in p.index[bad]]); p[bad]=np.nan; p=p.ffill()
        D[k]=p
    return D,r.groupby('s').company.first().to_dict()
def windows(p,dates):
    r=np.diff(np.log(p)); o=[]
    for i in range(LONG,len(p)-max(H)):
        sd=max(r[i-LONG:i].std(),1e-3); o.append((r[i-W:i]/sd,[np.log(p[i+h]/p[i])/sd for h in H],sd,dates[i],dates[i+max(H)]))
    return [np.array(x) for x in zip(*o)] if o else None
def stack(D,off=range(5)):
    out=[w for q in D.values() for o in off for w in [windows(q[q>0].dropna().iloc[o::5].values.astype(float),q[q>0].dropna().index.values[o::5])] if w]; return [np.concatenate([w[j] for w in out]) for j in range(5)]
def feats(X,S):
    v=lambda n:np.sqrt((X[:,-n:]**2).mean(1)+.02); return np.stack([np.ones(len(X)),np.log(v(4)),np.log(v(13)),np.log(v(26)),np.log(S/.035)],1)
t=lambda a:torch.tensor(np.asarray(a),dtype=torch.float32); W0=np.log(np.sqrt(H)*Z)
def fit(X,Y,S):
    "Minimises the interval score: narrow ranges are good, but a price that escapes costs ten times the gap."
    f,y=t(feats(X,S)),t(Y); w=torch.zeros(5,3,requires_grad=True); op=torch.optim.Adam([w],.02)
    for _ in range(400):
        op.zero_grad(); b=(f@w+t(W0)).exp(); (((2*b+10*(y.abs()-b).clamp(min=0))/t(np.sqrt(H))).mean()+.01*(w[1:]**2).sum()).backward(); op.step()
    return w.detach().numpy()+np.vstack([W0,np.zeros((4,3))])
if __name__=='__main__':
    U=us(); K,names=saudi(sys.argv[1]); X,Y,S,C,T=stack({**U,**K}); end=max(p.index[-1] for p in K.values()); V=[]
    for y in [*range(2004,2015),*range(2022,end.year+1)]: V.append((f'{y}-01-01',fit(*[a[T<d(f'{y}-01-01')] for a in (X,Y,S)])))
    V.append((str((end+pd.Timedelta(days=1)).date()),fit(X,Y,S)))
    json.dump({'H':H,'W':W,'LONG':LONG,'versions':[{'until':u,'w':np.round(w,4).tolist()} for u,w in V]},open('weights.json','w'),separators=(',',':'))
    def th(p): q=p.copy(); q.index=q.index+pd.to_timedelta((3-q.index.dayofweek)%7,unit='D'); q=q.groupby(level=0).last(); return q.reindex(pd.date_range(q.index[0],q.index[-1],freq='7D')).ffill()
    json.dump({k:{'start':str(th(p).index[0].date()),'p':[round(float(x),2) for x in th(p)]} for k,p in K.items()},open('saudi_weekly.json','w'),separators=(',',':'))
    x,y,s,c,_=stack({'2222':K['2222']}); m=c>=d('2023-01-01'); print('Aramco test samples',m.sum()); np.save('/tmp/chk.npy',(x[-1],s[-1]),allow_pickle=True) if False else None
    b=np.exp(feats(x[-1:],s[-1:])@V[-1][1]); json.dump({'x':(x[-1]*s[-1]).tolist(),'s':float(s[-1]),'b':b[0].tolist()},open('/tmp/chk.json','w'))
