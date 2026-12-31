# -*- coding: utf-8 -*-
"""选题二 JEPA 扩展：按 LeCun(2022) / I-JEPA(2023) 的最小结构实现
上下文编码器 + EMA 目标编码器(stop-gradient) + 表征空间预测 + VICReg 防坍塌
"""
import os, json
import numpy as np
import pandas as pd

SEED, K, D = 20241231, 4, 8
TAU, LAM_V, LAM_C, LR, WD = 0.99, 2.0, 2.0, 0.005, 1e-4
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

# 4 槽窗口，每槽 = one-hot(3) + mask 位 = 4 维，共 16 维
def slot(y, mask):
    z = np.zeros(4)
    if mask:
        z[y] = 1.0; z[3] = 1.0
    return z

def sample(t):
    hist = states[t-K:t]
    if np.any(hist < 0) or states[t] < 0:
        return None
    ctx = np.concatenate([slot(int(hist[i]), True) for i in range(K)])
    tgt = np.concatenate([slot(int(states[t]), True)] +
                         [slot(0, False) for _ in range(K-1)])
    return ctx, tgt, int(states[t])

def collect(a, b, prior=True):
    lo = 0 if prior else a
    out = []
    for t in range(a, b):
        if t - K < lo:
            continue
        r = sample(t)
        if r is not None:
            out.append(r)
    return out

tr_s, va_s, te_s = collect(0, tr, False), collect(tr, va), collect(va, N)
CX = np.stack([r[0] for r in tr_s]); TY = np.stack([r[1] for r in tr_s])
Ytr = np.array([r[2] for r in tr_s], dtype=np.int64)
CXva = np.stack([r[0] for r in va_s]); Yva = np.array([r[2] for r in va_s])
CXte = np.stack([r[0] for r in te_s]); Yte = np.array([r[2] for r in te_s])
Yoh = np.eye(3)[Ytr]

def entropy(p):
    p = np.asarray(p, float); p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def mi_discrete(a, b):
    a = np.asarray(a); b = np.asarray(b)
    a = a if a.ndim == 1 else a.dot(1 << np.arange(a.shape[1]))
    b = b if b.ndim == 1 else b.dot(1 << np.arange(b.shape[1]))
    ua, ia = np.unique(a, return_inverse=True)
    ub, jb = np.unique(b, return_inverse=True)
    J = np.zeros((len(ua), len(ub)))
    np.add.at(J, (ia, jb), 1)
    pxy = J / J.sum()
    return entropy(pxy.sum(1)) + entropy(pxy.sum(0)) - entropy(pxy[pxy > 0])

class Adam:
    def __init__(self, params, lr=LR):
        self.params, self.lr = params, lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = 0.9*self.m[i] + 0.1*g
            self.v[i] = 0.999*self.v[i] + 0.001*g*g
            p -= self.lr * (self.m[i]/(1-0.9**self.t)) / (np.sqrt(self.v[i]/(1-0.999**self.t)) + 1e-8)

def enc_init(rng):
    return [rng.normal(0, np.sqrt(2/(16+D)), (D, 16)), np.zeros(D),
            rng.normal(0, np.sqrt(2/(D+D)), (D, D)), np.zeros(D)]

def enc_fwd(params, U):
    W1, b1, W2, b2 = params
    h = np.tanh(U @ W1.T + b1)
    return np.tanh(h @ W2.T + b2)

def lin_probe(S, Y, epochs=300, lr=0.05):
    """仅在给定表征上训练线性分类器，返回 score 函数"""
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, (3, S.shape[1])); b = np.zeros(3)
    opt = Adam([W, b], lr=lr)
    for _ in range(epochs):
        lg = S @ W.T + b; lg -= lg.max(1, keepdims=True)
        e = np.exp(lg); p = e / e.sum(1, keepdims=True)
        dlog = (p - np.eye(3)[Y]) / len(Y)
        opt.step([dlog.T @ S + WD*W, dlog.sum(0)])
    def score(Sx, Yx):
        lg = Sx @ W.T + b; lg -= lg.max(1, keepdims=True)
        e = np.exp(lg); p = e / e.sum(1, keepdims=True)
        return float(-np.log2(np.maximum(p[np.arange(len(Yx)), Yx], 1e-12)).mean()), \
               float(np.mean(np.argmax(p, axis=1) == Yx))
    return score

rng = np.random.default_rng(SEED)
e_theta, e_phi = enc_init(rng), enc_init(rng)
e_phi = [p.copy() for p in e_theta]
P1 = rng.normal(0, np.sqrt(2/(D+D)), (D, D)); p1 = np.zeros(D)
P2 = rng.normal(0, np.sqrt(2/(D+D)), (D, D)); p2 = np.zeros(D)
opt = Adam([P1, p1, P2, p2] + e_theta)

def pred_fwd(U):
    h = np.tanh(U @ P1.T + p1)
    return np.tanh(h @ P2.T + p2)

best_va, best_state, wait, best_ep = 1e9, None, 0, 0
for ep in range(1, 301):
    perm = rng.permutation(len(CX))
    for s in range(0, len(CX), 128):
        ix = perm[s:s+128]
        sx = enc_fwd(e_theta, CX[ix])          # 上下文表征，接收梯度
        sy = enc_fwd(e_phi, TY[ix])            # 目标表征，EMA + stop-gradient
        sy_hat = pred_fwd(sx)
        pred_loss = ((sy_hat - sy)**2).mean()
        # VICReg 方差/协方差正则，防止 s_x 坍塌
        sc = sx - sx.mean(0)
        var = sc.var(0)
        v_loss = ((var - 1.0)**2).mean()
        cov = (sc.T @ sc) / len(ix)
        c_loss = (cov**2).sum() - np.diag(cov).dot(np.diag(cov))
        loss = pred_loss + LAM_V*v_loss + LAM_C*c_loss
        B = len(ix)
        dhat = 2*(sy_hat - sy) / (B*D)   # 均方损失对 B×D 个元素取均值
        h1 = np.tanh(sx @ P1.T + p1)
        a2 = h1 @ P2.T + p2
        g2 = dhat * (1 - np.tanh(a2)**2)             # dL/d(a2)，dhat 已是对 sy_hat 的梯度
        dP2 = g2.T @ h1 + WD*P2; dp2 = g2.sum(0)
        a1 = sx @ P1.T + p1
        g1 = (g2 @ P2) * (1 - np.tanh(a1)**2)        # dL/d(a1)
        dP1 = g1.T @ sx + WD*P1; dp1 = g1.sum(0)
        dsx_pred = g1 @ P1                            # 预测项反传至 s_x
        dv = (4.0*(var - 1.0)/D) * sc / B
        dc = (4.0/B) * (sc @ cov - np.diag(cov)[None, :]*sc)
        dsx = dsx_pred + LAM_V*dv + LAM_C*dc
        W1, b1, W2, b2 = e_theta
        h0 = np.tanh(CX[ix] @ W1.T + b1)
        a0 = h0 @ W2.T + b2
        gout = dsx * (1 - np.tanh(a0)**2)
        gW2 = gout.T @ h0 + WD*W2; gb2 = gout.sum(0)
        gh0 = (gout @ W2) * (1 - h0**2)
        gW1 = gh0.T @ CX[ix] + WD*W1; gb1 = gh0.sum(0)
        opt.step([dP1, dp1, dP2, dp2, gW1, gb1, gW2, gb2])
        for j in range(4):
            e_phi[j] = TAU*e_phi[j] + (1-TAU)*e_theta[j]
    Sva = enc_fwd(e_theta, CXva)
    probe = lin_probe(enc_fwd(e_theta, CX), Ytr, epochs=150)
    vce, vacc = probe(Sva, Yva)
    if vce < best_va - 1e-5:
        best_va, best_ep, wait = vce, ep, 0
        best_state = [p.copy() for p in e_theta] + [P1.copy(), p1.copy(), P2.copy(), p2.copy()]
    else:
        wait += 1
        if wait >= 30:
            break

e_theta = best_state[:4]
Ptr = lin_probe(enc_fwd(e_theta, CX), Ytr, epochs=300)
vce, vacc = Ptr(enc_fwd(e_theta, CXva), Yva)
tce, tacc = Ptr(enc_fwd(e_theta, CXte), Yte)
Str = enc_fwd(e_theta, CX)
Ztr = (Str > 0).astype(np.int64)
Ccode = np.array([sum(int(np.argmax(r[0][4*i:4*i+3]))*3**(K-1-i) for i in range(K))
                  for r in tr_s])
print('=' * 72)
print('JEPA (LeCun 2022 / I-JEPA minimal) | epochs=%d | dim=%d' % (best_ep, D))
print('  linear probe | val CE=%.4f acc=%.4f | test CE=%.4f acc=%.4f'
      % (vce, vacc, tce, tacc))
print('  collapse check: per-dim std =', np.round(Str.std(0), 3))
print('  H(Z)=%.4f | I(Z;C)=%.4f | I(Z;X_t)=%.4f | I(C;X_t)=%.4f bits'
      % (entropy(np.bincount(Ztr.dot(1 << np.arange(D)), minlength=2**D)/len(Ztr)),
         mi_discrete(Ztr, Ccode), mi_discrete(Ztr, Ytr), mi_discrete(Ccode, Ytr)))
with open(os.path.join(HERE, 'jepa_results.json'), 'w', encoding='utf-8') as f:
    json.dump(dict(epochs=best_ep, val_ce=vce, val_acc=vacc, test_ce=tce,
                   test_acc=tacc, dim_std=Str.std(0).tolist()), f, indent=2)
