# -*- coding: utf-8 -*-
"""
选题二「全面升级」：信息源组合、概率校准与季节分解
理论动机：
  - 时间打乱对照已证明 M2 连续输入 MLP 的增益来自静态幅度信息，而 WB K=4
    计数表提供的是时间转移信息；二者信息来源互补，可用对数线性 opinion pool
    组合：log p_ens = w*log p_M2 + (1-w)*log p_WB，权重仅用验证集选择。
  - 交叉熵是严格正则评分，温度缩放 T 仅用验证集选择，检验概率校准的收益。
  - 逐月交叉熵剖面把"季节漂移导致测试误差升高"的论断落实为直接证据。
协议：目标（三分类）、70/15/15 时间划分、种子 20241231、训练协议与
upgrade_mlp.py 完全一致；所有组合/校准超参数仅用验证集选择。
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
mu = float(np.nanmean(v[:tr]))
sd = float(np.nanstd(v[:tr]))
vc = (v - mu) / sd

def valid_idx(a, b):
    lo = max(a, K)
    return np.array([t for t in range(lo, b)
                     if states[t] >= 0 and np.all(states[t-K:t] >= 0)
                     and np.all(np.isfinite(vc[t-K:t]))], dtype=int)

ITR, IVA, ITE = valid_idx(0, tr), valid_idx(tr, va), valid_idx(va, N)

# ---------------- 1. M2 连续输入 MLP（与 upgrade_mlp.py 逐行一致） ----------------
def features_m2(ix):
    return np.array([vc[t-K:t] for t in ix]).astype(np.float64)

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

def train_m2(d=8, epochs=400, bs=128, patience=25, lr=0.01):
    Xtr, Xva, Xte = features_m2(ITR), features_m2(IVA), features_m2(ITE)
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
    best, state, wait, ep = 1e9, None, 0, 0
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), bs):
            ix = perm[s:s+bs]
            hp, h, p = fwd(Xtr[ix])
            dlog = (p - Oh[ix]) / len(ix)
            dW2 = dlog.T @ h + LAMBDA * W2; db2 = dlog.sum(0)
            dh = (dlog @ W2) * (1 - np.tanh(hp) ** 2)
            dW1 = dh.T @ Xtr[ix] + LAMBDA * W1; db1 = dh.sum(0)
            opt.step([dW1, db1, dW2, db2])
        _, _, pv = fwd(Xva)
        vce = float(-np.log2(np.maximum(pv[np.arange(len(Yva)), Yva], 1e-12)).mean())
        if vce < best - 1e-5:
            best, state, wait = vce, (W1.copy(), b1.copy(), W2.copy(), b2.copy()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    W1, b1, W2, b2 = state
    def prob(X):
        _, _, p = fwd(X)
        return p
    return prob, (Xva, Yva), (Xte, Yte)

prob_m2, (Xva, Yva), (Xte, Yte) = train_m2()
P_m2_va, P_m2_te = prob_m2(Xva), prob_m2(Xte)
ce_m2_va = float(-np.log2(np.maximum(P_m2_va[np.arange(len(Yva)), Yva], 1e-12)).mean())
ce_m2_te = float(-np.log2(np.maximum(P_m2_te[np.arange(len(Yte)), Yte], 1e-12)).mean())
print('M2 check | val CE=%.6f test CE=%.6f (expect 0.282262/0.257645)' % (ce_m2_va, ce_m2_te))
assert abs(ce_m2_te - 0.257645) < 5e-4, 'M2 test CE mismatch with published value'

# ---------------- 2. WB K=4 回溯退避（与 upgrade_experiment.py 逐行一致） ----------------
def pairs_list(a, b, kk, prior=False):
    lo = 0 if prior else a
    return [(tuple(states[t-kk:t].tolist()), int(states[t])) for t in range(a, b)
            if states[t] >= 0 and t - kk >= lo and np.all(states[t-kk:t] >= 0)]

def fit_counts(ps):
    c = {}
    for ctx, y in ps:
        if ctx not in c:
            c[ctx] = np.zeros(3, np.float64)
        c[ctx][y] += 1
    return c

counts_by_k = {kk: fit_counts(pairs_list(0, tr, kk)) for kk in range(0, K + 1)}

def wb_prob(ctx, y):
    def P(k, c, yy):
        if k == 0:
            a = counts_by_k[0].get((), np.zeros(3))
            return (a[yy] + ALPHA) / (a.sum() + 3 * ALPHA)
        cc = counts_by_k[k].get(c)
        if cc is None or cc.sum() == 0:
            return P(k - 1, c[1:], yy)
        nc = cc.sum()
        T = float((cc > 0).sum())
        return cc[yy] / (nc + T) + (T / (nc + T)) * P(k - 1, c[1:], yy)
    return P(len(ctx), tuple(ctx), y)

def wb_vec(ix):
    out = np.empty((len(ix), 3))
    for r, t in enumerate(ix):
        ctx = tuple(states[t-K:t].tolist())
        for y in range(3):
            out[r, y] = wb_prob(ctx, y)
    return out

P_wb_va, P_wb_te = wb_vec(IVA), wb_vec(ITE)
ce_wb_va = float(-np.log2(np.maximum(P_wb_va[np.arange(len(Yva)), Yva], 1e-12)).mean())
ce_wb_te = float(-np.log2(np.maximum(P_wb_te[np.arange(len(Yte)), Yte], 1e-12)).mean())
print('WB K=4 check | val CE=%.6f test CE=%.6f (expect 0.418771/0.462470)' % (ce_wb_va, ce_wb_te))
assert abs(ce_wb_te - 0.462470) < 5e-4, 'WB test CE mismatch with published value'

# ---------------- 3. 对数线性 opinion pool 与线性混合（权重仅用验证集） ----------------
def pool_loglin(wt):
    def apply(Pa, Pb):
        lg = wt * np.log(np.maximum(Pa, 1e-12)) + (1 - wt) * np.log(np.maximum(Pb, 1e-12))
        lg -= lg.max(1, keepdims=True)
        e = np.exp(lg)
        return e / e.sum(1, keepdims=True)
    return apply

def pool_lin(wt):
    def apply(Pa, Pb):
        P = wt * Pa + (1 - wt) * Pb
        return P / P.sum(1, keepdims=True)
    return apply

def ce_of(P, Y):
    return -np.log2(np.maximum(P[np.arange(len(Y)), Y], 1e-12))

grid = np.round(np.arange(0, 1.001, 0.05), 3)
scan = {}
best = None
for fam, fn in [('loglin', pool_loglin), ('linear', pool_lin)]:
    for wt in grid:
        ce_va = float(ce_of(fn(wt)(P_m2_va, P_wb_va), Yva).mean())
        ce_te = float(ce_of(fn(wt)(P_m2_te, P_wb_te), Yte).mean())
        acc_te = float(np.mean(np.argmax(fn(wt)(P_m2_te, P_wb_te), 1) == Yte))
        scan['%s_%.2f' % (fam, wt)] = dict(family=fam, w=float(wt), val_ce=ce_va,
                                           test_ce=ce_te, test_acc=acc_te)
        if best is None or ce_va < best['val_ce'] - 1e-12:
            best = scan['%s_%.2f' % (fam, wt)]
print('pool best | %s w=%.2f | val CE=%.6f test CE=%.6f acc=%.4f'
      % (best['family'], best['w'], best['val_ce'], best['test_ce'], best['test_acc']))

fn = pool_loglin if best['family'] == 'loglin' else pool_lin
P_ens_va, P_ens_te = fn(best['w'])(P_m2_va, P_wb_va), fn(best['w'])(P_m2_te, P_wb_te)
nll_ens, nll_m2, nll_wb = ce_of(P_ens_te, Yte), ce_of(P_m2_te, Yte), ce_of(P_wb_te, Yte)

def mbb_ci(diff, L=48, B=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(diff)
    ext = np.concatenate([diff, diff[:L - 1]])
    means = np.empty(B)
    for b in range(B):
        starts = rng.integers(0, n, size=int(np.ceil(n / L)))
        means[b] = np.concatenate([ext[s:s+L] for s in starts])[:n].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

boot = {}
for name, d in [('ens_vs_WB', nll_ens - nll_wb), ('ens_vs_M2', nll_ens - nll_m2)]:
    row = {}
    for Lb in [12, 24, 48, 72, 96]:
        m, lo, hi = mbb_ci(d, L=Lb)
        row['L%d' % Lb] = dict(mean=m, ci95=[lo, hi], significant=(hi < 0 or lo > 0))
    boot[name] = row
    m, lo, hi = row['L48']['mean'], row['L48']['ci95'][0], row['L48']['ci95'][1]
    print('MBB %-9s | mean=%+.4f | 95%% CI [%+.4f, %+.4f] | sig=%s'
          % (name, m, lo, hi, row['L48']['significant']))

# ---------------- 4. 温度缩放校准（T 仅用验证集） ----------------
tscan = {}
tbest = None
for T in np.round(np.arange(0.6, 1.61, 0.05), 2):
    lg = np.log2(np.maximum(P_m2_va, 1e-12)) / T
    lg -= lg.max(1, keepdims=True)
    e = np.exp(lg); Pv = e / e.sum(1, keepdims=True)
    ce_va = float(ce_of(Pv, Yva).mean())
    tscan['T=%.2f' % T] = dict(T=float(T), val_ce=ce_va)
    if tbest is None or ce_va < tbest['val_ce'] - 1e-12:
        tbest = dict(T=float(T), val_ce=ce_va)
lg = np.log2(np.maximum(P_m2_te, 1e-12)) / tbest['T']
lg -= lg.max(1, keepdims=True)
e = np.exp(lg); P_te_T = e / e.sum(1, keepdims=True)
ce_m2_T = float(ce_of(P_te_T, Yte).mean())
print('temperature | T*=%.2f | val CE=%.6f | M2 test CE %.6f -> %.6f'
      % (tbest['T'], tbest['val_ce'], ce_m2_te, ce_m2_T))

# ---------------- 5. 逐月交叉熵剖面（固定训练集一阶模型，全年评估） ----------------
c1 = counts_by_k[1]
def k1_prob(a, y):
    row = c1.get((a,), np.zeros(3))
    return (row[y] + ALPHA) / (row.sum() + 3 * ALPHA)

monthly = []
for m in range(1, 13):
    ts_m = [t for t in range(1, N)
            if idx.month[t] == m and states[t] >= 0 and states[t-1] >= 0]
    nll = np.array([-np.log2(k1_prob(int(states[t-1]), int(states[t]))) for t in ts_m])
    monthly.append(dict(month=m, n=len(ts_m), ce=float(nll.mean())))
    print('month %2d | n=%4d | K=1 CE=%.4f' % (m, len(ts_m), nll.mean()))

# 口径核验：同一模型在测试段（含 K=1 上下文有效性）应复现已发布的 K=1 测试 CE
ts_te = [t for t in range(va, N) if states[t] >= 0 and states[t-1] >= 0]
ce_k1_te = float(np.mean([-np.log2(k1_prob(int(states[t-1]), int(states[t]))) for t in ts_te]))
print('K=1 test-seg CE check: %.6f (expect 0.479568)' % ce_k1_te)
assert abs(ce_k1_te - 0.479568) < 5e-4, 'K=1 monthly-model CE mismatch with published value'

# ---------------- 6. 混淆矩阵与逐类交叉熵（测试集对齐 1299 样本） ----------------
def confusion(P, Y):
    cm = np.zeros((3, 3), dtype=int)
    per = [[] for _ in range(3)]
    for r, y in enumerate(Y):
        cm[y, int(np.argmax(P[r]))] += 1
        per[y].append(-np.log2(max(P[r, y], 1e-12)))
    return cm.tolist(), [float(np.mean(x)) if x else None for x in per]

cm_m2, per_m2 = confusion(P_m2_te, Yte)
cm_ens, per_ens = confusion(P_ens_te, Yte)

# ---------------- 7. 输出与图 ----------------
out = dict(seed=SEED, alpha=ALPHA, n_train=len(ITR), n_val=len(IVA), n_test=len(ITE),
           m2=dict(val_ce=ce_m2_va, test_ce=ce_m2_te,
                   val_acc=float(np.mean(np.argmax(P_m2_va, 1) == Yva)),
                   test_acc=float(np.mean(np.argmax(P_m2_te, 1) == Yte))),
           wb_k4=dict(val_ce=ce_wb_va, test_ce=ce_wb_te,
                      val_acc=float(np.mean(np.argmax(P_wb_va, 1) == Yva)),
                      test_acc=float(np.mean(np.argmax(P_wb_te, 1) == Yte))),
           pool_scan=scan, pool_best=best, bootstrap=boot,
           temperature=dict(scan=tscan, best=tbest, m2_test_ce_T=ce_m2_T),
           monthly_k1=monthly, confusion_m2=dict(cm=cm_m2, per_class_ce=per_m2),
           confusion_ens=dict(cm=cm_ens, per_class_ce=per_ens))
with open(os.path.join(BASE, 'ensemble_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

cand = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC',
        'WenQuanYi Zen Hei', 'PingFang SC']
have = {f.name for f in font_manager.fontManager.ttflist}
CJK = next((c for c in cand if c in have), None)
if CJK:
    plt.rcParams['font.sans-serif'] = [CJK, 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
ws = [scan[k]['w'] for k in scan if scan[k]['family'] == 'loglin']
ws.sort()
axes[0].plot(ws, [scan['loglin_%.2f' % wt]['val_ce'] for wt in ws], 'o-',
             color='#1f77b4', label='验证集')
axes[0].plot(ws, [scan['loglin_%.2f' % wt]['test_ce'] for wt in ws], 's-',
             color='0.15', label='测试集')
axes[0].axvline(best['w'], color='#d62728', ls='--', lw=1.2,
                label='验证集最优 $w^*=%.2f$' % best['w'])
axes[0].set_xlabel('组合权重 $w$（$w$=1 即纯 M2）')
axes[0].set_ylabel('交叉熵 (bits/小时)')
axes[0].set_title('对数线性组合的交叉熵')
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

ms = [r['month'] for r in monthly]
axes[1].bar(ms, [r['ce'] for r in monthly], color=['0.55' if r['month'] <= 9 else '#d62728'
                                                   for r in monthly])
axes[1].axhline(0.3950, color='#444444', ls='--', lw=1.1, label='训练集条件熵 0.3950')
axes[1].set_xticks(ms)
axes[1].set_xlabel('月份（灰=训练段 1–9 月，红=验证/测试段 10–12 月）')
axes[1].set_ylabel('一阶模型交叉熵 (bits/小时)')
axes[1].set_title('逐月可预测性剖面（固定训练集一阶模型）')
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, axis='y')

cmv = np.array(cm_m2)
axes[2].imshow(cmv, cmap='Greys')
for i in range(3):
    for j in range(3):
        axes[2].text(j, i, str(cmv[i, j]), ha='center', va='center',
                     color='white' if cmv[i, j] > cmv.max() / 2 else 'black', fontsize=11)
axes[2].set_xticks(range(3)); axes[2].set_yticks(range(3))
axes[2].set_xlabel('预测类别'); axes[2].set_ylabel('真实类别')
axes[2].set_title('混淆矩阵（M2 连续输入 MLP，测试集）')
plt.tight_layout()
plt.savefig(os.path.join(BASE, 'figs', 'fig5_ensemble.png'), dpi=150)
plt.close()
print('Saved ensemble_results.json and figs/fig5_ensemble.png')
