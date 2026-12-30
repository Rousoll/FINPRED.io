"""Collects weekly closing prices of Saudi companies into training/data/saudi_weekly.csv.
1. Kaggle: abdulmalekx/saudi-stocks-prediction-data-tadawul-2020-2026 (Apache 2.0).
2. SAHMK API, only if the repository secret SAHMK_API_KEY exists: price history when the plan
   includes it, otherwise the latest delayed price is added week by week."""
import io, os, sys, zipfile, datetime as dt
import pandas as pd, requests
OUT = os.path.join(os.path.dirname(__file__), 'data', 'saudi_weekly.csv')
KAGGLE = 'https://www.kaggle.com/api/v1/datasets/download/abdulmalekx/saudi-stocks-prediction-data-tadawul-2020-2026/historical_data.csv'

def week_end(d):
    "Thursday that closes the Saudi trading week (Sunday to Thursday)."
    return d + pd.to_timedelta((3 - d.dt.dayofweek) % 7, unit='D')

def weekly(df):
    df = df.dropna().query('Close > 0').sort_values('Date'); df['Week'] = week_end(df['Date'])
    return df.groupby(['Symbol', 'Week'], as_index=False).last()[['Symbol', 'Name', 'Week', 'Close']].rename(columns={'Week': 'Date'})

def kaggle():
    r = requests.get(KAGGLE, timeout=90); r.raise_for_status(); b = r.content
    if b[:2] == b'PK': z = zipfile.ZipFile(io.BytesIO(b)); b = z.read(z.namelist()[0])
    raw = pd.read_csv(io.BytesIO(b)); print('kaggle columns:', list(raw.columns)); print(raw.head(3).to_string()); print(raw.tail(2).to_string())
    c = {k.lower().strip().replace('_', ' '): k for k in raw.columns}
    pick = lambda *n: next(c[x] for x in n if x in c)
    df = pd.DataFrame({'Symbol': raw[pick('ticker', 'symbol')].astype(str).str.replace('.SR', '', regex=False), 'Name': raw[pick('company name', 'company', 'name')],
                       'Date': pd.to_datetime(raw[pick('date')], utc=True, format='mixed').dt.tz_localize(None).dt.normalize(), 'Close': pd.to_numeric(raw[pick('close', 'close price', 'price')], errors='coerce')})
    return weekly(df)

def sahmk(names, last):
    key = os.environ.get('SAHMK_API_KEY'); rows = []
    if not key: print('no SAHMK key'); return pd.DataFrame(columns=['Symbol', 'Name', 'Date', 'Close'])
    s = requests.Session(); s.headers['X-API-Key'] = key; base = 'https://api.sahmk.sa/api/v1'; today = dt.date.today()
    for sym, name in names.items():
        r = s.get(f'{base}/historical/{sym}/', params={'from': str(last - dt.timedelta(days=14)), 'to': str(today), 'interval': '1d', 'limit': 2000}, timeout=30)
        if r.ok:
            j = r.json(); items = j.get('data') or j.get('results') or j.get('historical') or []
            rows += [(sym, name, i.get('date') or i.get('timestamp'), i['close']) for i in items]
        elif r.status_code == 403:
            q = s.get(f'{base}/quote/{sym}/', timeout=30)
            if q.ok: rows.append((sym, name, str(today), q.json()['price']))
        else: print('SAHMK', sym, r.status_code)
    df = pd.DataFrame(rows, columns=['Symbol', 'Name', 'Date', 'Close']); print('SAHMK rows', len(df))
    if df.empty: return df
    df['Date'] = pd.to_datetime(df['Date'], utc=True).dt.tz_localize(None).dt.normalize(); return weekly(df)

old = pd.read_csv(OUT, parse_dates=['Date'], dtype={'Symbol': str}) if os.path.exists(OUT) else None
try: k = kaggle()
except Exception as e:
    print('kaggle failed:', type(e).__name__, e)
    if old is None: sys.exit(1)
    k = old.iloc[:0]
have = pd.concat([x for x in (old, k) if x is not None])
new = sahmk(dict(zip(have.Symbol, have.Name)), have.Date.max().date())
# the newest source wins when a week appears twice
all_ = pd.concat([x for x in (old, k, new) if x is not None and len(x)]).drop_duplicates(['Symbol', 'Date'], keep='last').sort_values(['Symbol', 'Date'])
os.makedirs(os.path.dirname(OUT), exist_ok=True); all_['Close'] = all_['Close'].round(3); all_.to_csv(OUT, index=False)
print(all_.groupby(['Symbol', 'Name']).Date.agg(['min', 'max', 'count']).to_string())
