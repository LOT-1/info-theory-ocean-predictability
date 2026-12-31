# -*- coding: utf-8 -*-
"""校对补充：连续输入 MLP 的时间打乱对照、输入消融、MBB 全块长与块符号翻转检验"""
import os, json
import numpy as np
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'upgrade_mlp.py'), encoding='utf-8').read().split('rows, nlls = {}, {}')[0])

def train_custom(Xtr, Ytr, Xva, Yva, Xte, Yte, d=8, seed=None, epochs=400,
                 bs=128, patience=25, lr=0.01):
    Oh = np.eye(3)[Ytr]
    din = Xtr.shape[1]
    rng = np.random.default_rng(SEED + d if seed is None else seed)
    W1 = rng.normal(0, np.sqrt(2.0/(din+d)), (d, din)); b1 = np.zeros(d)
    W2 = rng.normal(0, np.sqrt(2.0/(3+d)), (3, d));      b2 = np.zeros(3)
    opt = Adam([W1, b1, W2, b2], lr=lr)
    def fwd(X):
        hp = X @ W1.T + b1; h = np.tanh(hp)
        lg = h @ W2.T + b2; lg -= lg.max(1, keepdims=True)
        e = np.exp(lg)
        return hp, h, e/e.sum(1, keepdims=True)
    def score(X, Y):
        _, _, p = fwd(X)
        ce = -np.log2(np.maximum(p[np.arange(len(Y)), Y], 1e-12))
        return float(ce.mean()), float(np.mean(np.argmax(p, 1) == Y)), ce
    best, state, wait, ep = 1e9, None, 0, 0
    for ep in range(1, epochs+1):
        perm = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), bs):
            ix = perm[s:s+bs]
            Xb, Ob = Xtr[ix], Oh[ix]
            hp, h, p = fwd(Xb)
            dlog = (p-Ob)/len(ix)
            dW2 = dlog.T@h + LAMBDA*W2; db2 = dlog.sum(0)
            dh = (dlog@W2)*(1-np.tanh(hp)**2)
            dW1 = dh.T@Xb + LAMBDA*W1; db1 = dh.sum(0)
            opt.step([dW1, db1, dW2, db2])
        vce = score(Xva, Yva)[0]
        if vce < best-1e-5:
            best, state, wait = vce, [p.copy() for p in (W1,b1,W2,b2)], 0
        else:
            wait += 1
            if wait >= patience: break
    W1,b1,W2,b2 = state
    vce,vacc,_ = score(Xva,Yva); tce,tacc,t_nll = score(Xte,Yte)
    return dict(ep=ep, val_ce=vce, val_acc=vacc, test_ce=tce,
                test_acc=tacc), t_nll

Xtr, Xva, Xte = features('M2', ITR), features('M2', IVA), features('M2', ITE)
Ytr, Yva, Yte = states[ITR], states[IVA], states[ITE]
res, nll = {}, {}
res['M2_full'], nll['M2_full'] = train_custom(Xtr, Ytr, Xva, Yva, Xte, Yte)

# 打乱训练集 (X,Y) 行的顺序：保留 (x_{t-4:t-1}, y_t) 的联合分布，破坏时间排列
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(Xtr))
res['M2_shuffle'], nll['M2_shuffle'] = train_custom(Xtr[perm], Ytr[perm], Xva, Yva, Xte, Yte)

# 仅用最近 1 小时连续波高
res['M2_last1'], nll['M2_last1'] = train_custom(
    Xtr[:, -1:], Ytr, Xva[:, -1:], Yva, Xte[:, -1:], Yte)
# 去掉最近 1 小时，仅用 t-4..t-2
res['M2_nolast'], nll['M2_nolast'] = train_custom(
    Xtr[:, :-1], Ytr, Xva[:, :-1], Yva, Xte[:, :-1], Yte)

# 与 M1 基线对齐
_, _, _, nll_m1 = train('M1')
res['M1_ref'] = dict(test_ce=float(nll_m1.mean()))

for k, r in res.items():
    print('%-12s | ep=%3d | val CE=%.4f | test CE=%.4f acc=%.4f'
          % (k, r.get('ep', 0), r.get('val_ce', 0), r.get('test_ce', 0), r.get('test_acc', 0)))

print('--- MBB 全块长：M2_full vs M1 ---')
d = nll['M2_full'] - nll_m1
boot = {}
for L in [12, 24, 48, 72, 96]:
    m, lo, hi = mbb_ci(d, L=L)
    boot['L%d' % L] = dict(mean=m, ci95=[lo, hi], significant=(hi < 0 or lo > 0))
    print('L=%2d mean=%+.4f CI [%+.4f,%+.4f] sig=%s' % (L, m, lo, hi, boot['L%d' % L]['significant']))

print('--- 块符号翻转检验（B=2000, L=48）---')
rng = np.random.default_rng(SEED)
L, B = 48, 2000
n = len(d)
nblk = int(np.ceil(n / L))
obs = d.mean()
cnt = 0
for b in range(B):
    signs = rng.choice([-1.0, 1.0], size=nblk)
    samp = np.concatenate([signs[j] * d[j*L:(j+1)*L] for j in range(nblk)])[:n]
    if abs(samp.mean()) >= abs(obs) - 1e-15:
        cnt += 1
p = (cnt + 1) / (B + 1)
print('sign-flip block test: mean=%+.4f | p=%.4f' % (obs, p))

with open(os.path.join(BASE, 'audit_mlp_controls.json'), 'w', encoding='utf-8') as f:
    json.dump(dict(rows=res, bootstrap=boot, signflip_p=p), f, indent=2, ensure_ascii=False)
print('Saved audit_mlp_controls.json')
