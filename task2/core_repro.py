# -*- coding: utf-8 -*-
"""选题二核心复现：NDBC 44013 / 2024 / WVHT 三分类与高阶马尔可夫对照"""
import gzip, os, urllib.request
import numpy as np
import pandas as pd

SEED, ALPHA = 20241231, 0.5
HERE = os.path.dirname(os.path.abspath(__file__))
GZ = os.path.join(HERE, '44013h2024.txt.gz')
TXT = os.path.join(HERE, '44013h2024.txt')
URL = 'https://www.ndbc.noaa.gov/data/historical/stdmet/44013h2024.txt.gz'
if not os.path.exists(TXT):
    if not os.path.exists(GZ):
        urllib.request.urlretrieve(URL, GZ)
    with gzip.open(GZ, 'rb') as fi, open(TXT, 'wb') as fo:
        fo.write(fi.read())

COLS = ['YY','MM','DD','hh','mm','WDIR','WSPD','GST','WVHT','DPD','APD',
        'MWD','PRES','ATMP','WTMP','DEWP','VIS','TIDE']
df = pd.read_csv(TXT, sep=r'\s+', comment='#', header=None, names=COLS)
ts = pd.to_datetime(dict(year=df.YY, month=df.MM, day=df.DD, hour=df.hh, minute=df.mm))
w = pd.to_numeric(df.WVHT, errors='coerce')
ok = (w >= 0) & (w < 99)                       # 99.00 为缺测哨兵
hourly = pd.Series(w[ok].values, index=ts[ok]).sort_index().resample('h').mean()
N = len(hourly)
tr, va = int(0.70 * N), int(0.70 * N) + int(0.15 * N)

# 三分位点仅在训练集拟合
q1, q2 = np.quantile(hourly.iloc[:tr].dropna().values, [1/3, 2/3])
v = hourly.values
states = np.where(v < q1, 0, np.where(v < q2, 1, 2)).astype(int)
states[np.isnan(v)] = -1

def entropy(p):
    p = np.asarray(p, float); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def pairs(a, b, K, prior=True):
    out = []
    for t in range(a, b):
        if states[t] < 0 or t - K < (0 if prior else a):
            continue
        h = states[t-K:t]
        if np.any(h < 0):
            continue
        out.append((tuple(h.tolist()), int(states[t])))
    return out

def fit(ps):
    c = {}
    for ctx, y in ps:
        c.setdefault(ctx, np.zeros(3, np.int64))[y] += 1
    return c

def prob(c, ctx, y):
    a = c.get(ctx)
    return 1/3 if a is None else (a[y] + ALPHA) / (a.sum() + 3*ALPHA)

def eval_(c, ps):
    ce = np.mean([-np.log2(prob(c, x, y)) for x, y in ps])
    acc = np.mean([int(np.argmax(c.get(x, np.full(3, ALPHA))) == y) for x, y in ps])
    return float(ce), float(acc)

print('gzip sha256:', __import__('hashlib').sha256(open(GZ,'rb').read()).hexdigest())
print('hourly bins:', N, 'valid:', int(hourly.notna().sum()), 'q1=%.2f q2=%.2f' % (q1, q2))
tr_v = states[:tr][states[:tr] >= 0]
print('H(X)=%.4f bits' % entropy(np.bincount(tr_v, minlength=3)/len(tr_v)))

for K in [0, 1, 2, 3, 4]:
    c = fit(pairs(0, tr, K, prior=False))
    print('K=%d | val CE=%.4f acc=%.4f | test CE=%.4f acc=%.4f | contexts=%d'
          % ((K,) + eval_(c, pairs(tr, va, K)) + eval_(c, pairs(va, N, K)) + (len(c),)))

K = 4
rng = np.random.default_rng(SEED)
perm = tr_v[rng.permutation(len(tr_v))]
sp = [(tuple(perm[t-K:t].tolist()), int(perm[t])) for t in range(K, len(perm))]
print('shuffle(K=4) test CE=%.4f acc=%.4f' % eval_(fit(sp), pairs(va, N, K)))

# 条件熵与互信息（训练集 plug-in，无平滑）
c1 = fit(pairs(0, tr, 1, prior=False))
C = np.array(list(c1.values()))
P = C / C.sum(axis=1, keepdims=True)
H1 = float(-(C * np.log2(np.maximum(P, 1e-300))).sum() / C.sum())
print('H(X_t|X_{t-1})=%.4f bits | I=%.4f bits' %
      (H1, entropy(np.bincount(tr_v, minlength=3)/len(tr_v)) - H1))

# AEP：测试集上 1 阶模型分块平均负对数概率的标准差
m1, pos = fit(pairs(0, tr, 1, prior=False)), np.where((states >= 0) & (np.arange(N) >= va))[0]
for n in [12, 24, 48, 72, 168, 336]:
    stride, vals = max(1, n // 4), []
    for st in range(0, len(pos) - n, stride):
        p = pos[st:st+n]
        if np.any(p[1:] - p[:-1] != 1):
            continue
        vals.append(np.mean([-np.log2(prob(m1, (int(states[t-1]),), int(states[t]))) for t in p]))
    print('AEP n=%3d | blocks=%3d | mean=%.4f | std=%.4f' %
          (n, len(vals), np.mean(vals), np.std(vals, ddof=1)))
