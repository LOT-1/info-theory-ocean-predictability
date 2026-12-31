# -*- coding: utf-8 -*-
"""
《信息论》期末开放报告 —— 选题二「优化升级」扩展实验
在已核验的第二题基线上，针对三类已识别误差来源做升级：
  A) 回溯退避高阶马尔可夫（Witten-Bell / 绝对折扣），解决 3^K 上下文稀疏
  B) 非平稳性建模：滚动自适应转移 + 月份条件转移（严格因果，仅用 t 之前观测）
  C) 移动块自助法（moving block bootstrap）给出模型差异的 95% 置信区间
  D) 连续域互信息估计（多分辨率分箱 + KSG kNN），量化离散化造成的信息损失
口径与 experiment.py 完全一致：SEED=20241231, ALPHA=0.5, 70/15/15 时间划分，
三分位点仅在训练集拟合，验证集选超参，测试集仅作最终评估。
"""
import os
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.spatial import cKDTree
from scipy.special import digamma

SEED = 20241231
ALPHA = 0.5
BASE = os.path.dirname(os.path.abspath(__file__))
TXT = os.path.join(BASE, 'data', '44013h2024.txt')
GZ = os.path.join(BASE, 'data', '44013h2024.txt.gz')
FIG_DIR = os.path.join(BASE, 'figs')
os.makedirs(FIG_DIR, exist_ok=True)

def pick_font():
    cand = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC',
            'WenQuanYi Zen Hei', 'PingFang SC']
    have = {f.name for f in font_manager.fontManager.ttflist}
    return next((c for c in cand if c in have), None)

CJK = pick_font()
if CJK:
    plt.rcParams['font.sans-serif'] = [CJK, 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    L = dict(a='回溯退避高阶马尔可夫（测试集交叉熵）', ka='历史阶数 K',
             ce='测试集交叉熵 (bits/小时)',
             b='滚动自适应一阶马尔可夫', kw='窗口长度 W (小时)',
             c='离散化损失：一步互信息', kb='等频分箱数',
             mi='互信息 $I(W_t; W_{t-1})$ (bits)',
             raw='plug-in（有偏）', corr='Miller--Madow 校正',
             knn='KSG kNN 连续估计（训练集, $k$=5）', disc='三类离散化')
else:
    L = dict(a='Backoff high-order Markov (test CE)', ka='History order K',
             ce='Test cross-entropy (bits/hour)',
             b='Rolling adaptive first-order Markov', kw='Window length W (hours)',
             c='Discretization loss: mutual information', kb='Number of equal-frequency bins',
             mi='Mutual information I(W_t; W_{t-1}) (bits)',
             raw='Plug-in (biased)', corr='Miller-Madow corrected',
             knn='KSG kNN continuous estimate', disc='3-class discretization')

# ---------------- 1. 数据（与 experiment.py 逐行一致） ----------------
COLS = ['YY','MM','DD','hh','mm','WDIR','WSPD','GST','WVHT','DPD','APD',
        'MWD','PRES','ATMP','WTMP','DEWP','VIS','TIDE']
df = pd.read_csv(TXT, sep=r'\s+', comment='#', header=None, names=COLS)
ts = pd.to_datetime(dict(year=df.YY, month=df.MM, day=df.DD, hour=df.hh, minute=df.mm))
w = pd.to_numeric(df.WVHT, errors='coerce')
ok = (w >= 0) & (w < 99)
s = pd.Series(w[ok].values, index=ts[ok]).sort_index()
s = s[~s.index.duplicated(keep='first')]
hourly = s.resample('h').mean()
idx = hourly.index
N = len(hourly)
tr, va = int(0.70 * N), int(0.70 * N) + int(0.15 * N)
q1, q2 = np.quantile(hourly.iloc[:tr].dropna().values, [1/3, 2/3])
v = hourly.values
states = np.full(N, -1, dtype=int)
states[(v >= 0) & (v < q1)] = 0
states[(v >= q1) & (v < q2)] = 1
states[v >= q2] = 2
sha = hashlib.sha256(open(GZ, 'rb').read()).hexdigest()

def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def pairs(a, b, K, prior=True):
    lo = 0 if prior else a
    return [(tuple(states[t-K:t].tolist()), int(states[t])) for t in range(a, b)
            if states[t] >= 0 and t - K >= lo and np.all(states[t-K:t] >= 0)]

def fit_counts(ps):
    c = {}
    for ctx, y in ps:
        if ctx not in c:
            c[ctx] = np.zeros(3, np.float64)
        c[ctx][y] += 1
    return c

def eval_dist(p_fn, ps):
    ce = np.array([-np.log2(max(p_fn(ctx, y), 1e-12)) for ctx, y in ps])
    acc = np.mean([int(np.argmax([p_fn(ctx, j) for j in range(3)]) == y)
                   for ctx, y in ps])
    return float(ce.mean()), float(acc), ce

# ---------------- 2. 基线：原始计数表（与 experiment.py 一致） ----------------
def make_flat(c, alpha=ALPHA):
    def p(ctx, y):
        a = c.get(ctx)
        if a is None:
            return 1.0 / 3.0
        return (a[y] + alpha) / (a.sum() + 3 * alpha)
    return p

base_rows = {}
for K in range(0, 13):
    c = fit_counts(pairs(0, tr, K, prior=False))
    pf = make_flat(c)
    vce, vacc, _ = eval_dist(pf, pairs(tr, va, K))
    tce, tacc, t_nll = eval_dist(pf, pairs(va, N, K))
    base_rows[K] = dict(val_ce=vce, val_acc=vacc, test_ce=tce, test_acc=tacc,
                        n_test=len(t_nll), contexts=len(c))

# ---------------- 3. A. 回溯退避高阶马尔可夫 ----------------
# 统一记号：c_K = (x_{t-K}, ..., x_{t-1})，预测 x_t；后缀 c_{K-1} = (x_{t-K+1}, ..., x_{t-1})
def make_backoff(counts_by_k, K, mode='wb', D=0.5, alpha=ALPHA):
    """counts_by_k[k] 为长度 k 的上下文计数表（k=0 为边缘计数）。递归返回 P(y|c_K)。"""
    def P(k, ctx, y):
        if k == 0:
            a = counts_by_k[0].get((), np.zeros(3))
            return (a[y] + alpha) / (a.sum() + 3 * alpha)
        if len(ctx) != k:
            return P(0, (), y)
        c = counts_by_k[k].get(ctx)
        if c is None or c.sum() == 0:
            return P(k - 1, ctx[1:], y)
        nc = c.sum()
        T = float((c > 0).sum())           # 出现过的不同后续类别数 (1..3)
        p_low = P(k - 1, ctx[1:], y)
        if mode == 'wb':
            # Witten-Bell: P(y|c) = N(c,y)/(N(c)+T) + T/(N(c)+T) * P(y|c')
            lam = T / (nc + T)
            return c[y] / (nc + T) + lam * p_low
        elif mode == 'abs':
            # 绝对折扣：P(y|c) = max(N(c,y)-D,0)/N(c) + lam(c)*P(y|c')
            # lam(c) = D*T(c)/N(c)，保证归一化
            lam = min(D * T / nc, 1.0 - 1e-12)
            return max(c[y] - D, 0.0) / nc + lam * p_low
        raise ValueError(mode)
    def p_fn(ctx, y):
        return P(K, tuple(ctx), y)
    return p_fn

counts_all = {k: fit_counts(pairs(0, tr, k, prior=False)) for k in range(0, 13)}
backoff_rows = {}
for mode in ['wb', 'abs']:
    for D in ([0.5] if mode == 'wb' else [0.3, 0.5, 0.7]):
        key = mode if mode == 'wb' else '%s_D%.1f' % (mode, D)
        rows = []
        for K in range(1, 13):
            pf = make_backoff(counts_all, K, mode=mode, D=D)
            vce, vacc, _ = eval_dist(pf, pairs(tr, va, K))
            tce, tacc, t_nll = eval_dist(pf, pairs(va, N, K))
            rows.append(dict(K=K, val_ce=vce, val_acc=vacc, test_ce=tce,
                             test_acc=tacc, n_test=len(t_nll)))
        backoff_rows[key] = rows
        bv = min(rows, key=lambda r: r['val_ce'])
        print('BACKOFF %-9s | best val K=%2d CE=%.4f | test CE=%.4f acc=%.4f'
              % (key, bv['K'], bv['val_ce'], bv['test_ce'], bv['test_acc']))

# ---------------- 4. B1. 滚动自适应一阶马尔可夫（严格因果） ----------------
# 累积 3x3 转移计数：M[t] 记录 (states[t-1] -> states[t])，t=1..N-1
M = np.zeros((N, 3, 3), dtype=np.float64)
for t in range(1, N):
    if states[t-1] >= 0 and states[t] >= 0:
        M[t, states[t-1], states[t]] = 1.0
C = np.cumsum(M, axis=0)                      # C[t] = sum_{i<=t} M[i]

c_global = counts_all[1]
P_global = np.zeros((3, 3))
for a in range(3):
    aa = c_global.get((a,), np.zeros(3)) + ALPHA
    P_global[a] = aa / aa.sum()

def rolling_nll(W, beta, a, b):
    """对 t in [a,b) 计算严格因果的滚动转移模型逐样本 NLL。窗口只含 t 之前的转移。"""
    out, ys = [], []
    for t in range(a, b):
        x = states[t - 1]
        y = states[t]
        if x < 0 or y < 0:
            continue
        lo = max(0, t - W - 1)
        hi = t - 1
        Nw = C[hi] - (C[lo] if lo >= 0 else 0)
        row = Nw[x] + beta * P_global[x] + ALPHA
        p = row / row.sum()
        out.append(-np.log2(p[y]))
        ys.append(y)
    return np.array(out), np.array(ys)

rolling_grid = []
for W in [168, 336, 720, 1440, 2160, 4320]:
    for beta in [0, 50, 200, 500]:
        nll_v, yv = rolling_nll(W, beta, tr, va)
        nll_t, yt = rolling_nll(W, beta, va, N)
        # 准确率需重算 argmax，直接从 NLL 无法得 argmax，单独算
        acc_t = 0
        for t in range(va, N):
            x, y = states[t-1], states[t]
            if x < 0 or y < 0: continue
            lo = max(0, t - W - 1)
            Nw = C[t-1] - (C[lo] if lo >= 0 else 0)
            row = Nw[x] + beta * P_global[x] + ALPHA
            if int(np.argmax(row)) == y: acc_t += 1
        acc_t /= len(yt)
        rolling_grid.append(dict(W=W, beta=beta, val_ce=float(nll_v.mean()),
                                 test_ce=float(nll_t.mean()), test_acc=float(acc_t),
                                 n_test=len(yt), nll_test=nll_t.tolist()))
        print('ROLLING W=%4d beta=%3d | val CE=%.4f | test CE=%.4f acc=%.4f'
              % (W, beta, nll_v.mean(), nll_t.mean(), acc_t))
best_roll = min(rolling_grid, key=lambda r: r['val_ce'])
print('ROLLING BEST by val: W=%d beta=%d | test CE=%.4f'
      % (best_roll['W'], best_roll['beta'], best_roll['test_ce']))

# ---------------- 5. B2. 月份条件一阶马尔可夫（层级退避到全局转移） ----------------
months = idx.month.values
c_mon = {}
for t in range(1, tr):
    if states[t-1] >= 0 and states[t] >= 0:
        k = (months[t], states[t-1])
        if k not in c_mon: c_mon[k] = np.zeros(3)
        c_mon[k][states[t]] += 1

def month_cond_nll(beta, a, b):
    out, ys = [], []
    for t in range(a, b):
        x, y = states[t-1], states[t]
        if x < 0 or y < 0: continue
        cm = c_mon.get((months[t], x), np.zeros(3))
        row = cm + beta * P_global[x] + ALPHA
        p = row / row.sum()
        out.append(-np.log2(p[y])); ys.append(y)
    return np.array(out), np.array(ys)

month_grid = []
for beta in [0, 10, 30, 100, 300]:
    nv, yv = month_cond_nll(beta, tr, va)
    nt, yt = month_cond_nll(beta, va, N)
    month_grid.append(dict(beta=beta, val_ce=float(nv.mean()),
                           test_ce=float(nt.mean()), n_test=len(yt)))
    print('MONTH-COND beta=%3d | val CE=%.4f | test CE=%.4f' % (beta, nv.mean(), nt.mean()))
best_mon = min(month_grid, key=lambda r: r['val_ce'])

# ---------------- 6. C. 移动块自助法（Moving Block Bootstrap） ----------------
def mbb_ci(d, L=24, B=2000, seed=SEED):
    """d: 逐样本 NLL 差 (A - B)。返回均值差与 95% 百分位置信区间。"""
    rng = np.random.default_rng(seed)
    n = len(d)
    d_ext = np.concatenate([d, d[:L - 1]])
    means = np.empty(B)
    nblk = int(np.ceil(n / L))
    for b in range(B):
        starts = rng.integers(0, n, size=nblk)
        samp = np.concatenate([d_ext[s:s + L] for s in starts])[:n]
        means[b] = samp.mean()
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))

# 逐样本对齐的 NLL（只用测试集中 states[t-1],states[t],states[t-2],states[t-3] 均有效的样本）
valid_t = np.array([t for t in range(va, N)
                    if states[t] >= 0 and np.all(states[t-4:t] >= 0)], dtype=int)
def aligned_nll(p_fn, K):
    return np.array([-np.log2(max(p_fn(tuple(states[t-K:t].tolist()), int(states[t])), 1e-12))
                     for t in valid_t])

nll_k1 = aligned_nll(make_flat(counts_all[1]), 1)
nll_k4 = aligned_nll(make_flat(counts_all[4]), 4)
bv_wb = min(backoff_rows['wb'], key=lambda r: r['val_ce'])['K']
bv_abs = min(backoff_rows['abs_D0.5'], key=lambda r: r['val_ce'])['K']
nll_wb = aligned_nll(make_backoff(counts_all, bv_wb, 'wb'), bv_wb)
nll_abs = aligned_nll(make_backoff(counts_all, bv_abs, 'abs', D=0.5), bv_abs)

# 滚动模型在相同 valid_t 上的 NLL
W_b, beta_b = best_roll['W'], best_roll['beta']
def rolling_prob(t, W, beta):
    lo = max(0, t - W - 1)
    Nw = C[t-1] - (C[lo] if lo >= 0 else 0)
    row = Nw[states[t-1]] + beta * P_global[states[t-1]] + ALPHA
    return row / row.sum()

nll_roll = np.array([-np.log2(rolling_prob(t, W_b, beta_b)[states[t]])
                     for t in valid_t])

boot = {}
pairs_cmp = {
    'WB_vs_K1': (nll_wb - nll_k1),
    'WB_vs_K4': (nll_wb - nll_k4),
    'ABS_vs_K4': (nll_abs - nll_k4),
    'ROLL_vs_K1': (nll_roll - nll_k1),
    'ROLL_vs_K4': (nll_roll - nll_k4),
}
for name, d in pairs_cmp.items():
    row = {}
    for blk in [12, 24, 48, 72, 96]:
        mean, lo, hi = mbb_ci(d, L=blk)
        row['L%d' % blk] = dict(mean=mean, ci95=[lo, hi], significant=(hi < 0 or lo > 0))
    boot[name] = row
    m, lo, hi = row['L48']['mean'], row['L48']['ci95'][0], row['L48']['ci95'][1]
    print('MBB %-12s | mean=%+.4f | 95%% CI [%+.4f, %+.4f] | sig=%s'
          % (name, m, lo, hi, row['L48']['significant']))

# 统一对齐子集（n=1299）上的全部模型 CE，避免与全样本口径混用
nll_mon = np.array([-np.log2((c_mon.get((months[t], states[t-1]), np.zeros(3))
                              + best_mon['beta'] * P_global[states[t-1]] + ALPHA)[states[t]] /
                             (c_mon.get((months[t], states[t-1]), np.zeros(3))
                              + best_mon['beta'] * P_global[states[t-1]] + ALPHA).sum())
                    for t in valid_t])
aligned = dict(n=len(valid_t),
               K0=float(aligned_nll(make_flat(counts_all[0]), 0).mean()),
               K1=float(nll_k1.mean()), K3=float(aligned_nll(make_flat(counts_all[3]), 3).mean()),
               K4=float(nll_k4.mean()), WB_K4=float(nll_wb.mean()),
               ABS_K4=float(nll_abs.mean()), ROLL=float(nll_roll.mean()),
               MONTH=float(nll_mon.mean()))
print('ALIGNED n=%d | ' % len(valid_t) +
      ' | '.join('%s=%.4f' % (k, val) for k, val in aligned.items() if k != 'n'))

# ---------------- 7. D. 连续域互信息：多分辨率分箱 + KSG kNN ----------------
v_all = v
pair_mask = np.array([(t >= 1 and np.isfinite(v_all[t]) and np.isfinite(v_all[t-1]))
                      for t in range(N)])
x_cont = v_all[np.where(pair_mask)[0] - 1]
y_cont = v_all[np.where(pair_mask)[0]]
tr_mask = np.where(pair_mask)[0] < tr

def binned_mi(x, y, nbins, edges=None):
    if edges is None:
        edges = np.quantile(x, np.linspace(0, 1, nbins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
    bx = np.clip(np.searchsorted(edges[1:-1], x, side='right'), 0, nbins - 1)
    by = np.clip(np.searchsorted(edges[1:-1], y, side='right'), 0, nbins - 1)
    J = np.zeros((nbins, nbins), dtype=np.float64)
    np.add.at(J, (bx, by), 1)
    p = J / J.sum()
    px, py = p.sum(1), p.sum(0)
    mi = float(entropy(px) + entropy(py) - entropy(p[p > 0]))
    S = int((J > 0).sum()); m = int((J.sum(1) > 0).sum()) + int((J.sum(0) > 0).sum()) - 1
    mi_mm = mi - (S - m) / (2 * J.sum() * np.log(2))
    return mi, mi_mm, edges

bin_rows = []
for nb in [3, 6, 12, 24, 48]:
    mi_tr, mm_tr, edges = binned_mi(x_cont[tr_mask], y_cont[tr_mask], nb)
    mi_te, mm_te, _ = binned_mi(x_cont[~tr_mask], y_cont[~tr_mask], nb, edges=edges)
    bin_rows.append(dict(bins=nb, mi_train=mi_tr, mi_train_mm=mm_tr,
                         mi_test=mi_te, mi_test_mm=mm_te))
    print('BIN b=%2d | train MI=%.4f (MM %.4f) | test MI=%.4f (MM %.4f)'
          % (nb, mi_tr, mm_tr, mi_te, mm_te))

def ksg_mi_1d(x, y, k=5):
    """Kraskov-Stögbauer-Grassberger 一阶 kNN 互信息估计（单位 bit）。"""
    X = np.asarray(x, float)[:, None]
    Y = np.asarray(y, float)[:, None]
    XY = np.hstack([X, Y])
    n = len(XY)
    tree_xy = cKDTree(XY)
    dists, _ = tree_xy.query(XY, k=k + 1, p=np.inf)
    eps = dists[:, -1]                      # 到第 k 个邻居的 Chebyshev 距离（排除自身）
    tree_x = cKDTree(X); tree_y = cKDTree(Y)
    nx = tree_x.query_ball_point(X, r=eps - 1e-12, p=np.inf, return_length=True)
    ny = tree_y.query_ball_point(Y, r=eps - 1e-12, p=np.inf, return_length=True)
    mi_nats = digamma(k) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1))
    return float(mi_nats / np.log(2))

ksg_rows = []
for k in [3, 5, 10, 20]:
    m_tr = ksg_mi_1d(x_cont[tr_mask], y_cont[tr_mask], k=k)
    m_te = ksg_mi_1d(x_cont[~tr_mask], y_cont[~tr_mask], k=k)
    ksg_rows.append(dict(k=k, mi_train=m_tr, mi_test=m_te))
    print('KSG k=%2d | train MI=%.4f | test MI=%.4f bits' % (k, m_tr, m_te))

H0 = entropy(np.bincount(states[:tr][states[:tr] >= 0], minlength=3) / np.sum(states[:tr] >= 0))
c1 = counts_all[1]
C1 = np.array([c1[(a,)] for a in range(3)])
P1 = C1 / C1.sum(1, keepdims=True)
H1_train = float(-(C1 * np.log2(np.maximum(P1, 1e-300))).sum() / C1.sum())
I_disc = float(H0 - H1_train)

# ---------------- 8. 输出 ----------------
out = dict(seed=SEED, alpha=ALPHA, sha256=sha, q1=float(q1), q2=float(q2),
           H0=H0, H1_train=H1_train, I_disc_3class=I_disc,
           baseline=base_rows, backoff=backoff_rows,
           rolling=dict(grid=[{k: v for k, v in r.items() if k != 'nll_test'} for r in rolling_grid],
                        best=dict(W=best_roll['W'], beta=best_roll['beta'],
                                  val_ce=best_roll['val_ce'], test_ce=best_roll['test_ce'],
                                  test_acc=best_roll['test_acc'])),
           month_cond=dict(grid=month_grid, best=best_mon),
           bootstrap=boot, aligned=aligned, binned_mi=bin_rows, ksg_mi=ksg_rows)
with open(os.path.join(BASE, 'upgrade_results.json'), 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

# 图
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))
ks = list(range(1, 13))
axes[0].plot(ks, [base_rows[k]['test_ce'] for k in ks], 'o--', color='#999999', label='原始计数表')
axes[0].plot(ks, [r['test_ce'] for r in backoff_rows['wb']], 's-', color='#1f77b4', label='Witten--Bell 回溯退避')
axes[0].plot(ks, [r['test_ce'] for r in backoff_rows['abs_D0.5']], '^-', color='#d62728', label='绝对折扣 D=0.5')
axes[0].set_title(L['a']); axes[0].set_xlabel(L['ka']); axes[0].set_ylabel(L['ce'])
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

Ws = sorted(set(r['W'] for r in rolling_grid))
for beta, col in [(0, '#1f77b4'), (50, '#ff7f0e'), (200, '#2ca02c'), (500, '#d62728')]:
    ys = [next(r['test_ce'] for r in rolling_grid if r['W'] == W and r['beta'] == beta) for W in Ws]
    axes[1].plot(Ws, ys, 'o-', color=col, label='$\\beta$=%d' % beta)
axes[1].axhline(base_rows[1]['test_ce'], color='#999999', ls='--', label='静态 K=1')
axes[1].axhline(base_rows[4]['test_ce'], color='#444444', ls='-.', label='静态 K=4')
axes[1].set_title(L['b']); axes[1].set_xlabel(L['kw']); axes[1].set_ylabel(L['ce'])
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

axes[2].plot([r['bins'] for r in bin_rows], [r['mi_train'] for r in bin_rows], 'o-',
             color='#1f77b4', label=L['raw'])
axes[2].plot([r['bins'] for r in bin_rows], [r['mi_train_mm'] for r in bin_rows], 's-',
             color='#2ca02c', label=L['corr'])
axes[2].axhline(next(r['mi_train'] for r in ksg_rows if r['k'] == 5),
                color='#d62728', ls='--', label=L['knn'])
axes[2].axhline(I_disc, color='#999999', ls=':', label=L['disc'])
axes[2].set_title(L['c']); axes[2].set_xlabel(L['kb']); axes[2].set_ylabel(L['mi'])
axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, 'fig4_upgrade.png'), dpi=150)
plt.close()
print('Saved upgrade_results.json and figs/fig4_upgrade.png')
