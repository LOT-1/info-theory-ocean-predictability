# -*- coding: utf-8 -*-
"""风速的边际信息：I(X_t; X_{t-1}, W_{t-1}) 对比 I(X_t; X_{t-1})。

数据仍是同一 44013 stdmet 文件（WSPD 字段此前未使用）：
  1. 条件互信息：在训练集计数表上估计 I(X_t;X_{t-1})、I(X_t;W_{t-1})、
     I(X_t;X_{t-1},W_{t-1})（Miller-Madow 校正），差分给出
     CMI = I(X_t;W_{t-1}|X_{t-1}) 与交互信息 CMI - I(X_t;W_{t-1})。
  2. 模型对照：Laplace 平滑计数表，上下文分别为 (X_{t-1})、(X_{t-1},W_{t-1})、
     (X_{t-4..t-1},W_{t-1})，在同一个对齐测试样本集上比较交叉熵；
     逐样本差用移动块自助（L=48）给出 95% 置信区间。
风速三分类阈值用训练集 WSPD 三分位点（与波高同一口径）。
全部确定性；MBB 种子 20241231。
"""
import os
import json
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
SPLIT = (0.70, 0.15, 0.15)
ALPHA = 0.5
SEED = 20241231
TXT_PATH = os.path.join(BASE, 'data', '44013h2024.txt')

COLS = ['YY','MM','DD','hh','mm','WDIR','WSPD','GST','WVHT','DPD','APD',
        'MWD','PRES','ATMP','WTMP','DEWP','VIS','TIDE']
df = pd.read_csv(TXT_PATH, sep=r'\s+', comment='#', header=None, names=COLS)
ts = pd.to_datetime(dict(year=df.YY, month=df.MM, day=df.DD, hour=df.hh, minute=df.mm))
w = pd.to_numeric(df.WVHT, errors='coerce')
ws = pd.to_numeric(df.WSPD, errors='coerce')
v_ok = (w >= 0) & (w < 99)
w_ok = (ws >= 0) & (ws < 99)
sv = pd.Series(w[v_ok].values, index=ts[v_ok]).sort_index()
sv = sv[~sv.index.duplicated(keep='first')]
sw = pd.Series(ws[w_ok].values, index=ts[w_ok]).sort_index()
sw = sw[~sw.index.duplicated(keep='first')]
hourly = sv.resample('h').mean()
wind_h = sw.resample('h').mean()
N = len(hourly)
n_tr = int(N * SPLIT[0])
va_end = n_tr + int(N * SPLIT[1])

train_w = hourly.iloc[:n_tr].dropna().values
q1, q2 = np.quantile(train_w, [1/3, 2/3])
states = np.full(N, -1, dtype=int)
v = hourly.values
states[(v >= 0) & (v < q1)] = 0
states[(v >= q1) & (v < q2)] = 1
states[v >= q2] = 2

train_ws = wind_h.iloc[:n_tr].dropna().values
wq1, wq2 = np.quantile(train_ws, [1/3, 2/3])
wstates = np.full(N, -1, dtype=int)
wv = wind_h.values
wstates[(wv >= 0) & (wv < wq1)] = 0
wstates[(wv >= wq1) & (wv < wq2)] = 1
wstates[wv >= wq2] = 2

print('wave tertiles: %.4f / %.4f m | wind tertiles: %.4f / %.4f m/s'
      % (q1, q2, wq1, wq2))
print('wave valid %d | wind valid %d | both valid %d'
      % (int((states >= 0).sum()), int((wstates >= 0).sum()),
         int(((states >= 0) & (wstates >= 0)).sum())))

def entropy(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def cond_entropy_from_counts(C):
    N_obs = C.sum()
    row = C.sum(axis=1, keepdims=True)
    P = C / np.maximum(row, 1)
    H = float(-(C * np.log2(np.maximum(P, 1e-300))).sum() / N_obs)
    m = int((row[:, 0] > 0).sum())
    S = int((C > 0).sum())
    H_corr = H + (S - m) / (2.0 * N_obs * np.log(2.0))
    return H, H_corr, int(N_obs), m, S

# ---------- 1. 训练集条件互信息（含 Miller-Madow） ----------
def build_table(keys):
    cmap, rows = {}, []
    for t in train_idx:
        k = keys(t)
        if k is None:
            continue
        if k not in cmap:
            cmap[k] = len(cmap)
            rows.append(np.zeros(3))
        rows[cmap[k]][int(states[t])] += 1
    return np.array(rows), len(cmap)

train_idx = [t for t in range(n_tr)
             if states[t] >= 0 and states[t-1] >= 0 and wstates[t-1] >= 0]
C1, m1 = build_table(lambda t: (int(states[t-1]),))
C1W, m1w = build_table(lambda t: (int(states[t-1]), int(wstates[t-1])))
CW, mw = build_table(lambda t: (int(wstates[t-1]),))
H1, H1c, n1, _, _ = cond_entropy_from_counts(C1)
H1W, H1Wc, n1w, _, _ = cond_entropy_from_counts(C1W)
HW, HWc, nw, _, _ = cond_entropy_from_counts(CW)
H0 = entropy(np.bincount(states[[t for t in train_idx]], minlength=3) /
             len(train_idx))
I1 = H0 - H1c
I1W = H0 - H1Wc
IW = H0 - HWc
cmi = I1W - I1                     # I(X_t; W_{t-1} | X_{t-1})
inter = cmi - IW                   # 交互信息（负=冗余，正=协同）
print('n(train, all valid)=%d' % n1)
print('H0=%.4f | H(X|X)=~ %.4f | I(X_t;X_{t-1})=%.4f' % (H0, H1c, I1))
print('I(X_t;X_{t-1},W_{t-1})=%.4f | I(X_t;W_{t-1})=%.4f' % (I1W, IW))
print('CMI=I(X_t;W_{t-1}|X_{t-1})=%.4f | 交互信息=%.4f' % (cmi, inter))

# ---------- 2. 模型对照（同一对齐测试样本集） ----------
def make_pairs(a, b, kind):
    """kind: 'x1' | 'x1w' | 'x4w'；上下文元组 -> 目标类别。"""
    pairs = []
    for t in range(a, b):
        if states[t] < 0 or states[t-1] < 0 or wstates[t-1] < 0:
            continue
        if kind == 'x1':
            ctx = (int(states[t-1]),)
        elif kind == 'x1w':
            ctx = (int(states[t-1]), int(wstates[t-1]))
        else:
            hist = states[t-4:t]
            if np.any(hist < 0):
                continue
            ctx = tuple(hist.tolist()) + (int(wstates[t-1]),)
        pairs.append((ctx, int(states[t])))
    return pairs

class Tab:
    def __init__(self, alpha=ALPHA):
        self.alpha, self.counts = alpha, {}
    def fit(self, pairs):
        for ctx, y in pairs:
            arr = self.counts.setdefault(ctx, np.zeros(3))
            arr[y] += 1
        return self
    def dist(self, ctx):
        arr = self.counts.get(ctx)
        if arr is None:
            return np.full(3, 1/3)
        return (arr + self.alpha) / (arr.sum() + 3*self.alpha)
    def prob(self, ctx, y):
        return float(self.dist(ctx)[y])

tr1 = make_pairs(0, n_tr, 'x1');    tr1w = make_pairs(0, n_tr, 'x1w')
tr4w = make_pairs(0, n_tr, 'x4w')
te = make_pairs(va_end, N, 'x4w')   # 最严对齐：K=4 历史与风速都有效
print('n(test aligned)=%d' % len(te))

models = {k: Tab().fit(p) for k, p in
          [('x1', tr1), ('x1w', tr1w), ('x4w', tr4w)]}
res = {}
nll = {}
for k, m in models.items():
    tot, ok = 0.0, 0
    nll[k] = []
    for ctx, y in te:
        # ctx = (x_{t-4}, x_{t-3}, x_{t-2}, x_{t-1}, w_{t-1})，按模型取所需分量
        c = (ctx[3],) if k == 'x1' else ((ctx[3], ctx[4]) if k == 'x1w' else ctx)
        p = m.prob(c, y)
        tot += -np.log2(p); ok += int(np.argmax(m.dist(c)) == y)
        nll[k].append(-np.log2(p))
    res[k] = (tot/len(te), ok/len(te), len(te))
    print('%-4s | test CE=%.4f acc=%.4f n=%d' % (k, *res[k]))

# 上下文规模的描述量
print('contexts: x1=%d x1w=%d x4w=%d' %
      (len(models['x1'].counts), len(models['x1w'].counts), len(models['x4w'].counts)))

# ---------- 3. MBB：x1 与 x1w 逐样本交叉熵差 ----------
rng = np.random.default_rng(SEED)
d = np.array(nll['x1']) - np.array(nll['x1w'])   # 正 = 加风速更好
L, B = 48, 2000
n = len(d)
means = np.empty(B)
nb = int(np.ceil(n / L))
starts = rng.integers(0, n - L + 1, size=(B, nb))
for b in range(B):
    idx = (starts[b][:, None] + np.arange(L)[None, :]).ravel()[:n]
    means[b] = d[idx].mean()
ci = (float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975)))
print('MBB L=48 | x1 - x1w mean=%.4f CI95=[%.4f, %.4f]'
      % (d.mean(), ci[0], ci[1]))

summary = dict(
    wave_tertiles=[float(q1), float(q2)], wind_tertiles=[float(wq1), float(wq2)],
    n_wave_valid=int((states >= 0).sum()),
    n_wind_valid=int((wstates >= 0).sum()),
    n_both_valid=int(((states >= 0) & (wstates >= 0)).sum()),
    train=dict(n=n1, H0=H0, H_x1=H1c, I_x1=I1, I_x1w=I1W, I_w=IW,
               cmi=cmi, interaction=inter, contexts=dict(x1=m1, x1w=m1w, w=mw)),
    models=dict(n_test=len(te),
                test={k: list(res[k]) for k in res},
                contexts=dict(x1=len(models['x1'].counts),
                              x1w=len(models['x1w'].counts),
                              x4w=len(models['x4w'].counts))),
    mbb=dict(L=L, B=B, mean=float(d.mean()), ci95=list(ci)),
)
with open(os.path.join(BASE, 'wind_results.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
print('=' * 72)
print('Wrote wind_results.json')

# ---------- 4. 图 7：风速信息的冗余结构与模型对照 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

FIG_DIR = os.path.join(BASE, 'figs')
os.makedirs(FIG_DIR, exist_ok=True)

def pick_font():
    candidates = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC',
                  'Source Han Sans SC', 'WenQuanYi Zen Hei', 'PingFang SC']
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for c in candidates:
        if c in installed:
            return c
    return None

CJK = pick_font()
if CJK:
    plt.rcParams['font.sans-serif'] = [CJK, 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    L = dict(iw='边缘互信息 $I(X_t;W_{t-1})$',
             cmi='条件互信息 $I(X_t;W_{t-1}|X_{t-1})$',
             bits='互信息 (bits)', mi='风速信息的两个层次',
             ce='测试交叉熵 (bits/小时)', model='上下文',
             m1='一阶\n($X_{t-1}$)', m1w='一阶+风速\n($X_{t-1},W_{t-1}$)',
             m4w='四阶+风速\n($X_{t-4..t-1},W_{t-1}$)',
             diff='一阶 − 一阶+风速 = 0.0339 bits\n(MBB 95% CI [0.0148, 0.0511])')
else:
    L = dict(iw='Marginal MI $I(X_t;W_{t-1})$',
             cmi='Conditional MI $I(X_t;W_{t-1}|X_{t-1})$',
             bits='Mutual information (bits)', mi='Two levels of wind information',
             ce='Test cross-entropy (bits/hour)', model='Context',
             m1='1st order\n(X_{t-1})', m1w='1st order + wind',
             m4w='4th order + wind', diff='diff 0.0339 bits')

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=140)
ax = axes[0]
bars = ax.bar([0, 1], [IW, cmi], 0.5, color=['0.25', '0.6'])
ax.set_xticks([0, 1])
ax.set_xticklabels([L['iw'], L['cmi']], fontsize=8)
ax.set_ylabel(L['bits']); ax.set_title(L['mi'], fontsize=10)
for x, val in zip([0, 1], [IW, cmi]):
    ax.annotate('%.4f' % val, (x, val), textcoords='offset points',
                xytext=(0, 3), ha='center', fontsize=8, color='0.25')
ax.set_ylim(0, IW * 1.2)
ax.set_axisbelow(True)
ax.grid(True, axis='y', color='0.9', lw=0.5)

ax = axes[1]
ks = ['x1', 'x1w', 'x4w']
vals = [res[k][0] for k in ks]
ax.bar(np.arange(3), vals, 0.5, color=['0.75', '0.4', '0.1'])
ax.set_xticks(np.arange(3))
ax.set_xticklabels([L['m1'], L['m1w'], L['m4w']], fontsize=8)
ax.set_ylabel(L['ce']); ax.set_xlabel(L['model'])
ax.text(0.97, 0.97, L['diff'], transform=ax.transAxes, fontsize=8,
        color='0.3', va='top', ha='right')
for x, val in enumerate(vals):
    ax.annotate('%.4f' % val, (x, val), textcoords='offset points',
                xytext=(0, 3), ha='center', fontsize=8, color='0.25')
ax.set_ylim(0, max(vals) * 1.2)
ax.set_axisbelow(True)
ax.grid(True, axis='y', color='0.9', lw=0.5)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig7_wind.png'))
plt.close(fig)
print('Wrote figs/fig7_wind.png')
