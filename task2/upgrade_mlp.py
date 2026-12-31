# -*- coding: utf-8 -*-
"""
选题二「优化升级」续：信息集升级的受控对照
诊断依据：三分位点离散化只保留 I(W_t;W_{t-1}) 约 1/3 的信息。
因此保持目标（三分类）、划分、种子、训练协议不变，仅升级输入信息集，
检验连续波高携带的信息是否可被模型实际利用。
  M1: 12 维 one-hot 历史（原 ai_experiment.py 口径）
  M2: 4 维标准化连续 WVHT 历史
  M3: 4 维连续 WVHT + 4 维昼夜/季节正弦余弦编码
  M4: M1 + M2 + M3 混合（20 维）
并用移动块自助法给出 M2/M4 相对 M1 的交叉熵差置信区间。
"""
import os
import json
import numpy as np
import pandas as pd

SEED, ALPHA, K, LAMBDA = 20241231, 0.5, 4, 1e-4
BASE = os.path.dirname(os.path.abspath(__file__))
TXT = os.path.join(BASE, 'data', '44013h2024.txt')
COLS = ['YY','MM','DD','hh','mm','WDIR','WSPD','GST','WVHT','DPD','APD',
        'MWD','PRES','ATMP','WTMP','DEWP','VIS','TIDE']
df = pd.read_csv(TXT, sep=r'\s+', comment='#', header=None, names=COLS)
ts = pd.to_datetime(dict(year=df.YY, month=df.MM, day=df.DD, hour=df.hh, minute=df.mm))
w = pd.to_numeric(df.WVHT, errors='coerce')
ok = (w >= 0) & (w < 99)
hourly = pd.Series(w[ok].values, index=ts[ok]).sort_index().resample('h').mean()
idx = hourly.index
N = len(hourly)
tr, va = int(0.70 * N), int(0.70 * N) + int(0.15 * N)
q1, q2 = np.quantile(hourly.iloc[:tr].dropna().values, [1/3, 2/3])
v = hourly.values
states = np.full(N, -1, dtype=int)
states[(v >= 0) & (v < q1)] = 0
states[(v >= q1) & (v < q2)] = 1
states[v >= q2] = 2

# 标准化参数仅在训练集拟合
mu = float(np.nanmean(v[:tr]))
sd = float(np.nanstd(v[:tr]))
vc = (v - mu) / sd                      # 缺失小时仍为 NaN
hour = idx.hour.values.astype(float)
month = idx.month.values.astype(float)
F_time = np.column_stack([
    np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
    np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)])

def valid_idx(a, b):
    lo = max(a, K)          # 禁止负索引回绕；训练段历史不跨划分点之前
    return np.array([t for t in range(lo, b)
                     if states[t] >= 0 and np.all(states[t-K:t] >= 0)
                     and np.all(np.isfinite(vc[t-K:t]))], dtype=int)

ITR, IVA, ITE = valid_idx(0, tr), valid_idx(tr, va), valid_idx(va, N)

def features(mode, ix):
    cols = []
    if mode in ('M1', 'M4'):
        oh = np.zeros((len(ix), 3 * K))
        for r, t in enumerate(ix):
            for j in range(K):
                oh[r, 3 * j + states[t - K + j]] = 1.0
        cols.append(oh)
    if mode in ('M2', 'M3', 'M4'):
        cols.append(np.array([vc[t-K:t] for t in ix]))
    if mode in ('M3', 'M4'):
        cols.append(F_time[ix])
    return np.hstack(cols).astype(np.float64)

class Adam:
    def __init__(self, params, lr=0.01):
        self.params, self.lr = params, lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)

def train(mode, d=8, epochs=400, bs=128, patience=25, lr=0.01):
    Xtr, Xva, Xte = features(mode, ITR), features(mode, IVA), features(mode, ITE)
    Ytr, Yva, Yte = states[ITR], states[IVA], states[ITE]
    Oh = np.eye(3)[Ytr]
    din = Xtr.shape[1]
    rng = np.random.default_rng(SEED + d)
    W1 = rng.normal(0, np.sqrt(2.0 / (din + d)), (d, din)); b1 = np.zeros(d)
    W2 = rng.normal(0, np.sqrt(2.0 / (3 + d)), (3, d));      b2 = np.zeros(3)
    opt = Adam([W1, b1, W2, b2], lr=lr)
    def fwd(X):
        hp = X @ W1.T + b1
        h = np.tanh(hp)
        lg = h @ W2.T + b2
        lg -= lg.max(1, keepdims=True)
        e = np.exp(lg); p = e / e.sum(1, keepdims=True)
        return hp, h, p
    def score(X, Y):
        _, _, p = fwd(X)
        ce = -np.log2(np.maximum(p[np.arange(len(Y)), Y], 1e-12))
        return float(ce.mean()), float(np.mean(np.argmax(p, 1) == Y)), ce
    best, state, wait, ep = 1e9, None, 0, 0
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), bs):
            ix = perm[s:s+bs]
            Xb, Ob = Xtr[ix], Oh[ix]
            hp, h, p = fwd(Xb)
            dlog = (p - Ob) / len(ix)
            dW2 = dlog.T @ h + LAMBDA * W2; db2 = dlog.sum(0)
            dh = (dlog @ W2) * (1 - np.tanh(hp) ** 2)
            dW1 = dh.T @ Xb + LAMBDA * W1; db1 = dh.sum(0)
            opt.step([dW1, db1, dW2, db2])
        vce, _, _ = score(Xva, Yva)
        if vce < best - 1e-5:
            best, state, wait = vce, (W1.copy(), b1.copy(), W2.copy(), b2.copy()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    W1, b1, W2, b2 = state
    vce, vacc, _ = score(Xva, Yva)
    tce, tacc, t_nll = score(Xte, Yte)
    return dict(mode=mode, din=din, d=d, ep=ep, val_ce=vce, val_acc=vacc,
                test_ce=tce, test_acc=tacc), np.array(ITR), np.array(ITE), t_nll

def mbb_ci(diff, L=48, B=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(diff)
    ext = np.concatenate([diff, diff[:L - 1]])
    means = np.empty(B)
    for b in range(B):
        starts = rng.integers(0, n, size=int(np.ceil(n / L)))
        means[b] = np.concatenate([ext[s:s+L] for s in starts])[:n].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

rows, nlls = {}, {}
for mode in ['M1', 'M2', 'M3', 'M4']:
    r, _, _, nll = train(mode)
    rows[mode] = r
    nlls[mode] = nll
    print('%s (din=%2d) | ep=%3d | val CE=%.4f acc=%.4f | test CE=%.4f acc=%.4f'
          % (mode, r['din'], r['ep'], r['val_ce'], r['val_acc'], r['test_ce'], r['test_acc']))

boot = {}
for other in ['M2', 'M3', 'M4']:
    diff = nlls[other] - nlls['M1']
    boot[other + '_vs_M1'] = {}
    for L in [12, 24, 48, 72, 96]:
        m, lo, hi = mbb_ci(diff, L=L)
        boot[other + '_vs_M1']['L%d' % L] = dict(mean=m, ci95=[lo, hi], significant=(hi < 0 or lo > 0))
    m, lo, hi = boot[other + '_vs_M1']['L48']['mean'], boot[other + '_vs_M1']['L48']['ci95'][0], boot[other + '_vs_M1']['L48']['ci95'][1]
    print('MBB %s vs M1 | mean=%+.4f | 95%% CI [%+.4f, %+.4f] | sig=%s'
          % (other, m, lo, hi, boot[other + '_vs_M1']['L48']['significant']))

with open(os.path.join(BASE, 'upgrade_mlp_results.json'), 'w', encoding='utf-8') as f:
    json.dump(dict(mu=mu, sd=sd, n_train=len(ITR), n_val=len(IVA), n_test=len(ITE),
                   rows=rows, bootstrap=boot), f, indent=2, ensure_ascii=False)
print('Saved upgrade_mlp_results.json')
