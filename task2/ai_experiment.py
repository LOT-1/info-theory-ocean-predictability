# -*- coding: utf-8 -*-
"""选题二 AI 扩展：JEPA 式潜在表征预测（小型 MLP）+ 信息瓶颈 DPI 检验"""
import os, gzip, json
import numpy as np
import pandas as pd

SEED, ALPHA, K, LAMBDA = 20241231, 0.5, 4, 1e-4
HERE = os.path.dirname(os.path.abspath(__file__))
TXT = os.path.join(HERE, 'data', '44013h2024.txt')
COLS = ['YY','MM','DD','hh','mm','WDIR','WSPD','GST','WVHT','DPD','APD',
        'MWD','PRES','ATMP','WTMP','DEWP','VIS','TIDE']
df = pd.read_csv(TXT, sep=r'\s+', comment='#', header=None, names=COLS)
ts = pd.to_datetime(dict(year=df.YY, month=df.MM, day=df.DD, hour=df.hh, minute=df.mm))
w = pd.to_numeric(df.WVHT, errors='coerce')
ok = (w >= 0) & (w < 99)
hourly = pd.Series(w[ok].values, index=ts[ok]).sort_index().resample('h').mean()
N = len(hourly)
tr, va = int(0.70 * N), int(0.70 * N) + int(0.15 * N)
q1, q2 = np.quantile(hourly.iloc[:tr].dropna().values, [1/3, 2/3])
v = hourly.values
states = np.where(v < q1, 0, np.where(v < q2, 1, 2)).astype(int)
states[np.isnan(v)] = -1

def pairs(a, b, prior=True):
    out = []
    for t in range(a, b):
        if states[t] < 0 or t - K < (0 if prior else a):
            continue
        h = states[t-K:t]
        if np.any(h < 0):
            continue
        out.append((tuple(h.tolist()), int(states[t])))
    return out

def onehot(ctx):
    x = np.zeros(3 * K, dtype=np.float64)
    for i, c in enumerate(ctx):
        x[3*i + c] = 1.0
    return x

def build(ps):
    X = np.stack([onehot(c) for c, _ in ps])
    C = np.array([sum(c[i] * 3**(K-1-i) for i in range(K)) for c, _ in ps])
    Y = np.array([y for _, y in ps], dtype=np.int64)
    return X, C, Y

Xtr, Ctr, Ytr = build(pairs(0, tr, prior=False))
Xva, Cva, Yva = build(pairs(tr, va))
Xte, Cte, Yte = build(pairs(va, N))
Ytr_oh = np.eye(3)[Ytr]

# 参考：K=4 马尔可夫表（同一训练对，Laplace α=0.5）
cnt = {}
for c, y in pairs(0, tr, prior=False):
    cnt.setdefault(c, np.zeros(3))[y] += 1

def markov_ce_acc(ps):
    ce, acc = 0.0, 0
    for c, y in ps:
        a = cnt.get(c, np.zeros(3)) + ALPHA
        p = a / a.sum()
        ce += -np.log2(p[y]); acc += int(np.argmax(p) == y)
    return ce / len(ps), acc / len(ps)

print('=' * 72)
print('K=4 Markov reference | val CE=%.4f acc=%.4f | test CE=%.4f acc=%.4f'
      % (markov_ce_acc(pairs(tr, va)) + markov_ce_acc(pairs(va, N))))

def entropy(p):
    p = np.asarray(p, float); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def mi_from_joint(J):
    """J: 联合计数矩阵，返回互信息 (bits)"""
    pxy = J / J.sum()
    px = pxy.sum(axis=1); py = pxy.sum(axis=0)
    Hx, Hy = entropy(px), entropy(py)
    Hxy = entropy(pxy[pxy > 0])
    return Hx + Hy - Hxy

def flatten_codes(a):
    a = np.asarray(a)
    if a.ndim == 1:
        return a
    return a.dot(1 << np.arange(a.shape[1]))

def mi_discrete(a, b):
    a, b = flatten_codes(a), flatten_codes(b)
    ua, ib_vals = np.unique(a, return_inverse=True)
    ub, jb_vals = np.unique(b, return_inverse=True)
    J = np.zeros((len(ua), len(ub)))
    np.add.at(J, (ib_vals, jb_vals), 1)
    return mi_from_joint(J)

class Adam:
    def __init__(self, params, lr=0.01):
        self.params, self.lr = params, lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
    def step(self, grads):  # grads 与 self.params 顺序一致
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9**self.t)
            vh = self.v[i] / (1 - 0.999**self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)

def train_mlp(d, epochs=400, bs=128, patience=25, lr=0.01):
    rng = np.random.default_rng(SEED + d)
    din = 3 * K
    W1 = rng.normal(0, np.sqrt(2.0/(din+d)), (d, din))
    b1 = np.zeros(d)
    W2 = rng.normal(0, np.sqrt(2.0/(3+d)), (3, d))
    b2 = np.zeros(3)
    opt = Adam([W1, b1, W2, b2], lr=lr)
    def fwd(X):
        h_pre = X @ W1.T + b1
        h = np.tanh(h_pre)
        logits = h @ W2.T + b2
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits); p = e / e.sum(axis=1, keepdims=True)
        return h_pre, h, p
    best_va, best_state, wait = 1e9, None, 0
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), bs):
            ix = perm[s:s+bs]
            Xb, Yb, Oh = Xtr[ix], Ytr[ix], Ytr_oh[ix]
            h_pre, h, p = fwd(Xb)
            dlog = (p - Oh) / len(ix)
            dW2 = dlog.T @ h + LAMBDA * W2
            db2 = dlog.sum(axis=0)
            dh = (dlog @ W2) * (1 - np.tanh(h_pre)**2)
            dW1 = dh.T @ Xb + LAMBDA * W1
            db1 = dh.sum(axis=0)
            opt.step([dW1, db1, dW2, db2])
        _, _, pv = fwd(Xva)
        vce = float(-np.log2(np.maximum(pv[np.arange(len(Yva)), Yva], 1e-12)).mean())
        if vce < best_va - 1e-5:
            best_va = vce
            best_state = (W1.copy(), b1.copy(), W2.copy(), b2.copy())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    W1, b1, W2, b2 = best_state
    def out(X):
        h_pre = X @ W1.T + b1
        h = np.tanh(h_pre)
        logits = h @ W2.T + b2
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits); p = e / e.sum(axis=1, keepdims=True)
        return h, p
    def score(X, Y):
        _, p = out(X)
        ce = float(-np.log2(np.maximum(p[np.arange(len(Y)), Y], 1e-12)).mean())
        return ce, float(np.mean(np.argmax(p, axis=1) == Y))
    return out, score, best_va, ep

rows = []
for d in [2, 4, 8]:
    out, score, best_va, ep = train_mlp(d)
    vce, vacc = score(Xva, Yva)
    tce, tacc = score(Xte, Yte)
    # 离散潜在 Z = 符号二值化 h>0，全部在训练集上观察
    Htr, _ = out(Xtr)
    Ztr = (Htr > 0).astype(np.int64)
    hz = entropy(np.bincount(Ztr.dot(1 << np.arange(d)), minlength=2**d) /
                 len(Ztr))
    izc = mi_discrete(Ztr, Ctr)
    izy = mi_discrete(Ztr, Ytr)
    icy = mi_discrete(Ctr, Ytr)
    rows.append(dict(d=d, epochs=ep, val_ce=vce, val_acc=vacc, test_ce=tce,
                     test_acc=tacc, H_Z=hz, I_Z_C=izc, I_Z_Y=izy, I_C_Y=icy))
    print('MLP d=%d | ep=%3d | val CE=%.4f acc=%.4f | test CE=%.4f acc=%.4f'
          % (d, ep, vce, vacc, tce, tacc))
    print('        H(Z)=%.4f | I(Z;C)=%.4f | I(Z;X_t)=%.4f | I(C;X_t)=%.4f bits'
          % (hz, izc, izy, icy))
print('DPI check: I(Z;X_t) <= I(C;X_t) and I(Z;X_t) <= I(Z;C) for all d:',
      all(r['I_Z_Y'] <= r['I_C_Y'] + 1e-9 and r['I_Z_Y'] <= r['I_Z_C'] + 1e-9 for r in rows))
with open(os.path.join(HERE, 'ai_results.json'), 'w', encoding='utf-8') as f:
    json.dump(rows, f, indent=2, default=float)
