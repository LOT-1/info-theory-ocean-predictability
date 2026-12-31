# -*- coding: utf-8 -*-
"""
《信息论》期末开放报告 —— 选题二：海洋世界的未来有多难预测
数据：NOAA NDBC 44013 浮标 2024 年 WVHT（有效波高）
仅使用 CPU；固定随机种子；所有变换仅在训练集拟合。
"""
import os
import gzip
import json
import hashlib
import urllib.request
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

SEED = 20241231
ALPHA = 0.5          # 所有条件模型统一使用的 Laplace 平滑系数
SPLIT = (0.70, 0.15, 0.15)
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
FIG_DIR = os.path.join(BASE, 'figs')
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

URL = 'https://www.ndbc.noaa.gov/data/historical/stdmet/44013h2024.txt.gz'
GZ_PATH = os.path.join(DATA_DIR, '44013h2024.txt.gz')
TXT_PATH = os.path.join(DATA_DIR, '44013h2024.txt')

# ---------- 字体鲁棒处理：有中文字体用中文，否则用英文 ----------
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
    L = dict(title='NDBC 44013 浮标：WVHT 小时序列与海况划分',
             wvht='有效波高 WVHT (m)', time='时间 (UTC)',
             quarter='季度', prop='样本占比',
             ce='测试集交叉熵 (bits/小时)', acc='预测准确率',
             k='历史阶数 K', model='模型对照',
             ent='条件熵及其偏差校正 (bits)',
             aep='AEP：分块平均负对数概率的标准差',
             blk='分块长度 n (小时)', std='块间标准差 (bits/小时)',
             base='边缘分布基线', shuffle='时间打乱对照',
             train='训练集', val='验证集', test='测试集',
             cond='条件熵', mi='互信息', corr='偏差校正后条件熵')
else:
    L = dict(title='NDBC 44013 Buoy: Hourly WVHT and Sea-State Discretization',
             wvht='Significant wave height WVHT (m)', time='Time (UTC)',
             quarter='Quarter', prop='Share',
             ce='Test cross-entropy (bits/hour)', acc='Prediction accuracy',
             k='History order K', model='Model comparison',
             ent='Conditional entropy and its bias correction (bits)',
             aep='AEP: Std of block-averaged negative log-probability',
             blk='Block length n (hours)', std='Between-block std (bits/hour)',
             base='Marginal baseline', shuffle='Time-shuffled control',
             train='Train', val='Validation', test='Test',
             cond='Conditional entropy', mi='Mutual information',
             corr='Bias-corrected conditional entropy')

# ---------- 1. 数据获取与核验 ----------
if not os.path.exists(TXT_PATH):
    if not os.path.exists(GZ_PATH):
        print('Downloading', URL)
        urllib.request.urlretrieve(URL, GZ_PATH)
    with gzip.open(GZ_PATH, 'rb') as fin, open(TXT_PATH, 'wb') as fout:
        fout.write(fin.read())
with open(GZ_PATH, 'rb') as f:
    sha256 = hashlib.sha256(f.read()).hexdigest()

COLS = ['YY','MM','DD','hh','mm','WDIR','WSPD','GST','WVHT','DPD','APD',
        'MWD','PRES','ATMP','WTMP','DEWP','VIS','TIDE']
df = pd.read_csv(TXT_PATH, sep=r'\s+', comment='#', header=None, names=COLS)
ts = pd.to_datetime(dict(year=df.YY, month=df.MM, day=df.DD,
                         hour=df.hh, minute=df.mm))
w = pd.to_numeric(df.WVHT, errors='coerce')
valid = (w >= 0) & (w < 99)          # 99.00 为 NDBC 缺测哨兵值
s = pd.Series(w[valid].values, index=ts[valid]).sort_index()
s = s[~s.index.duplicated(keep='first')]
hourly = s.resample('h').mean()      # 每小时均值；无插补，缺失小时保留 NaN
idx = hourly.index
N = len(hourly)
n_tr = int(N * SPLIT[0])
n_va = int(N * SPLIT[1])
tr_end, va_end, te_end = n_tr, n_tr + n_va, N

print('=' * 72)
print('DATA PROVENANCE')
print('  URL            :', URL)
print('  gzip sha256    :', sha256)
print('  raw rows       :', len(df), '| 10-min sampling |', ts.min(), '->', ts.max())
print('  valid WVHT rows:', int(valid.sum()), '| minutes:',
      df.loc[valid, 'mm'].value_counts().sort_index().to_dict())
print('  hourly bins    :', N, '| valid:', int(hourly.notna().sum()),
      '| missing:', int(hourly.isna().sum()))
print('  time split     : train', idx[0].date(), '->', idx[tr_end-1].date(),
      '| val', idx[tr_end].date(), '->', idx[va_end-1].date(),
      '| test', idx[va_end].date(), '->', idx[te_end-1].date())

def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

# ---------- 2. 离散化：三分位数仅用训练集拟合 ----------
train_w = hourly.iloc[:tr_end].dropna().values
q1, q2 = np.quantile(train_w, [1/3, 2/3])
states = np.full(N, -1, dtype=int)
v = hourly.values
states[(v >= 0) & (v < q1)] = 0
states[(v >= q1) & (v < q2)] = 1
states[v >= q2] = 2
print('  train tertiles : q1=%.4f m, q2=%.4f m' % (q1, q2))
for name, a, b in [('train', 0, tr_end), ('val', tr_end, va_end), ('test', va_end, te_end)]:
    seg = states[a:b]
    seg = seg[seg >= 0]
    print('  %-6s n=%4d | class share=%s | H=%0.4f bits' %
          (name, len(seg), np.round(np.bincount(seg, minlength=3)/len(seg), 4),
           entropy(np.bincount(seg, minlength=3)/len(seg))))

# ---------- 3. 信息论工具函数 ----------
def cond_entropy_from_counts(C):
    """C: (contexts x 3) 计数矩阵，返回 plug-in 条件熵、偏差校正值、样本数、上下文数、非零单元数"""
    N_obs = C.sum()
    row = C.sum(axis=1, keepdims=True)
    P = C / np.maximum(row, 1)
    H = float(-(C * np.log2(np.maximum(P, 1e-300))).sum() / N_obs)
    m = int((row[:, 0] > 0).sum())
    S = int((C > 0).sum())
    H_corr = H + (S - m) / (2.0 * N_obs * np.log(2.0))   # Miller-Madow 稀疏列联表形式
    return H, H_corr, int(N_obs), m, S

class OrderKModel:
    """K 阶马尔可夫模型；K=0 即边缘分布模型。上下文 = (x_{t-K},...,x_{t-1})"""
    def __init__(self, K, alpha=ALPHA):
        self.K, self.alpha = K, alpha
        self.counts = {}

    def fit_pairs(self, pairs):
        for ctx, y in pairs:
            arr = self.counts.get(ctx)
            if arr is None:
                arr = np.zeros(3, dtype=np.int64)
                self.counts[ctx] = arr
            arr[y] += 1
        return self

    def prob(self, ctx, y):
        arr = self.counts.get(ctx)
        if arr is None:
            return 1.0 / 3.0
        return (arr[y] + self.alpha) / (arr.sum() + 3.0 * self.alpha)

    def predict_dist(self, ctx):
        arr = self.counts.get(ctx)
        if arr is None:
            return np.full(3, 1.0 / 3.0)
        return (arr + self.alpha) / (arr.sum() + 3.0 * self.alpha)

def make_pairs(states, a, b, K, allow_prior=True):
    """目标时刻 t ∈ [a,b)，历史 t-K..t-1；allow_prior=True 时历史可取划分点之前"""
    lo = 0 if allow_prior else a
    pairs = []
    for t in range(a, b):
        if states[t] < 0:
            continue
        if t - K < lo:
            continue
        hist = states[t-K:t]
        if np.any(hist < 0):
            continue
        pairs.append((tuple(hist.tolist()), int(states[t])))
    return pairs

def evaluate(model, pairs):
    nll, ok = 0.0, 0
    for ctx, y in pairs:
        p = model.prob(ctx, y)
        nll += -np.log2(p)
        ok += int(np.argmax(model.predict_dist(ctx)) == y)
    return nll / len(pairs), ok / len(pairs), len(pairs)

# ---------- 4. 训练、验证集选阶、测试集评估 ----------
K_LIST = [0, 1, 2, 3, 4, 6, 8, 12]
models, results = {}, {}
for K in K_LIST:
    tr_pairs = make_pairs(states, 0, tr_end, K, allow_prior=False)
    va_pairs = make_pairs(states, tr_end, va_end, K, allow_prior=True)
    te_pairs = make_pairs(states, va_end, te_end, K, allow_prior=True)
    m = OrderKModel(K).fit_pairs(tr_pairs)
    models[K] = m
    results[K] = {
        'train': evaluate(m, tr_pairs), 'val': evaluate(m, va_pairs),
        'test': evaluate(m, te_pairs),
    }
    print('  K=%2d | contexts=%5d | train CE=%.4f | val CE=%.4f acc=%.4f | test CE=%.4f acc=%.4f'
          % (K, len(m.counts), results[K]['train'][0], results[K]['val'][0],
             results[K]['val'][1], results[K]['test'][0], results[K]['test'][1]))

best_K = min(K_LIST, key=lambda k: results[k]['val'][0])
print('  best K selected on validation:', best_K)

# 时间打乱对照：保持训练集边缘分布，破坏时间依赖
rng = np.random.default_rng(SEED)
tr_valid = states[:tr_end][states[:tr_end] >= 0]
perm = tr_valid[rng.permutation(len(tr_valid))]
shuffle_pairs = [(tuple(perm[t-best_K:t].tolist()), int(perm[t]))
                 for t in range(best_K, len(perm))]
shuf_model = OrderKModel(best_K).fit_pairs(shuffle_pairs)
shuf_te = evaluate(shuf_model, make_pairs(states, va_end, te_end, best_K, allow_prior=True))
print('  SHUFFLE control (K=%d) | test CE=%.4f acc=%.4f' % (best_K, shuf_te[0], shuf_te[1]))

# 滚动边缘分布对照：仅用过去 720 小时（30 天）估计边缘分布，隔离季节性漂移
W = 720
roll_nll, roll_ok, roll_n = 0.0, 0, 0
for t in range(va_end, te_end):
    if states[t] < 0:
        continue
    hist = states[max(0, t-W):t]
    hist = hist[hist >= 0]
    if len(hist) < 24:
        continue
    c = np.bincount(hist, minlength=3).astype(float) + ALPHA
    p = c / c.sum()
    roll_nll += -np.log2(p[states[t]])
    roll_ok += int(np.argmax(p) == states[t])
    roll_n += 1
roll_te = (roll_nll/roll_n, roll_ok/roll_n, roll_n)
print('  ROLLING marginal (W=%d) | test CE=%.4f acc=%.4f' % (W, roll_te[0], roll_te[1]))

# ---------- 5. 条件熵、互信息、熵率与偏差校正 ----------
H0 = entropy(np.bincount(tr_valid, minlength=3) / len(tr_valid))
ent_rows = []
for K in [1, 2, 3, 4, 6, 8]:
    pairs = make_pairs(states, 0, tr_end, K, allow_prior=False)
    C = np.zeros((3**K, 3))
    cmap = {}
    for ctx, y in pairs:
        if ctx not in cmap:
            cmap[ctx] = len(cmap)
        C[cmap[ctx], y] += 1
    C = C[:len(cmap)]
    H, Hc, Nobs, m, S = cond_entropy_from_counts(C)
    ent_rows.append((K, H, Hc, Nobs, m, S, H0 - H, H0 - Hc))
    print('  H(X_t|hist K=%d)=%.4f | Miller-Madow=%.4f | N=%d m=%d S=%d | I=%.4f'
          % (K, H, Hc, Nobs, m, S, H0 - H))

# ---------- 6. 平稳性检验：按季度 ----------
qtr = {}
for q in range(1, 5):
    mask = (hourly.index.quarter == q) & hourly.notna().values
    seq = states[mask]
    h0 = entropy(np.bincount(seq, minlength=3)/len(seq))
    # 相邻有效小时的条件熵
    idx_q = np.where(mask)[0]
    pairs_q = [(tuple(states[t-1:t].tolist()), int(states[t]))
               for t in idx_q if t > 0 and states[t-1] >= 0 and states[t] >= 0]
    Cq = np.zeros((3, 3))
    for c, y in pairs_q:
        Cq[c[0], y] += 1
    h1, _, _, _, _ = cond_entropy_from_counts(Cq)
    p_q = np.bincount(seq, minlength=3)/len(seq)
    qtr[q] = (len(seq), p_q, h0, h1)
    print('  Q%d n=%4d | shares=%s | H=%.4f | H(X_t|X_{t-1})=%.4f'
          % (q, len(seq), np.round(p_q, 4), h0, h1))
p_all = np.bincount(tr_valid, minlength=3)/len(tr_valid)
tv = {q: 0.5*np.abs(qtr[q][1]-p_all).sum() for q in qtr}
print('  TV distance of quarterly shares vs train:', {q: round(x, 4) for q, x in tv.items()})

# ---------- 7. AEP：分块平均负对数概率的稳定性 ----------
m1 = models[1]
aep_rows = []
seq_pos = np.where((states >= 0) & (np.arange(N) >= va_end))[0]
for n in [12, 24, 48, 72, 168, 336]:
    vals = []
    stride = max(1, n // 4)      # 重叠滑动窗口，增大长块的样本量
    for start in range(0, len(seq_pos) - n, stride):
        pos = seq_pos[start:start+n]
        if np.any(pos[1:] - pos[:-1] != 1):   # 块内必须连续小时
            continue
        tot = 0.0
        for t in pos:
            tot += -np.log2(m1.prob((int(states[t-1]),), int(states[t])))
        vals.append(tot / n)
    vals = np.array(vals)
    sd = float(vals.std(ddof=1)) if len(vals) > 1 else float('nan')
    aep_rows.append((n, len(vals), float(vals.mean()), sd))
    print('  AEP n=%3d | blocks=%4d | mean=%.4f | std=%.4f bits/hour'
          % (n, len(vals), vals.mean(), sd))

# ---------- 8. 预测时域衰减（补充证据） ----------
horizon_rows = []
for h in [1, 2, 3, 6, 12, 24, 48]:
    # 仅用 t-h 时刻单点作为条件，考察预测时域 h 的影响
    tr_h = [( (int(states[t-h]),), int(states[t]) )
            for t in range(tr_end) if t-h >= 0 and states[t] >= 0 and states[t-h] >= 0]
    te_h = [( (int(states[t-h]),), int(states[t]) )
            for t in range(va_end, te_end) if states[t] >= 0 and states[t-h] >= 0]
    mh = OrderKModel(1).fit_pairs(tr_h)
    ce, acc, _ = evaluate(mh, te_h)
    horizon_rows.append((h, ce, acc))
    print('  horizon h=%2d | test CE=%.4f acc=%.4f' % (h, ce, acc))

# ---------- 9. 图表 ----------
fig, axes = plt.subplots(2, 1, figsize=(10, 7), dpi=140)
ax = axes[0]
ax.plot(hourly.index, hourly.values, color='0.75', lw=0.5, label='hourly WVHT')
ax.plot(hourly.index, hourly.rolling(24*7, min_periods=1).mean(), color='0.15', lw=1.4,
        label='7-day rolling mean')
for b in [tr_end, va_end]:
    ax.axvline(idx[b], color='0.35', ls='--', lw=1)
ax.axhline(q1, color='0.4', ls=':', lw=1)
ax.axhline(q2, color='0.4', ls=':', lw=1)
ax.set_title(L['title']); ax.set_ylabel(L['wvht']); ax.legend(fontsize=8)
ax = axes[1]
qs = np.array([qtr[q][1] for q in range(1, 5)])
ax.bar(np.arange(1, 5), qs[:, 0], 0.6, label='class 0 (<%.2f m)' % q1, color='0.25')
ax.bar(np.arange(1, 5), qs[:, 1], 0.6, bottom=qs[:, 0], label='class 1', color='0.55')
ax.bar(np.arange(1, 5), qs[:, 2], 0.6, bottom=qs[:, 0]+qs[:, 1],
       label='class 2 (>=%.2f m)' % q2, color='0.85')
ax.set_xticks(np.arange(1, 5)); ax.set_xlabel(L['quarter']); ax.set_ylabel(L['prop'])
ax.set_ylim(0, 1); ax.legend(fontsize=8, ncol=3)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, 'fig1_data.png')); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=140)
ks = np.array(K_LIST)
ce_te = np.array([results[k]['test'][0] for k in K_LIST])
ce_va = np.array([results[k]['val'][0] for k in K_LIST])
acc_te = np.array([results[k]['test'][1] for k in K_LIST])
base_ce = results[0]['test'][0]
axes[0].plot(ks, ce_va, 'o-', color='0.45', lw=1, ms=4, label=L['val'])
axes[0].plot(ks, ce_te, 's-', color='0.1', lw=1.5, ms=5, label=L['test'])
axes[0].axhline(base_ce, color='0.45', ls='--', lw=1, label=L['base'])
axes[0].axhline(shuf_te[0], color='0.7', ls=':', lw=1.5, label=L['shuffle'])
axes[0].set_xlabel(L['k']); axes[0].set_ylabel(L['ce']); axes[0].legend(fontsize=8)
axes[1].plot(ks, acc_te, 's-', color='0.1', lw=1.5, ms=5)
axes[1].axhline(results[0]['test'][1], color='0.45', ls='--', lw=1, label=L['base'])
axes[1].axhline(shuf_te[1], color='0.7', ls=':', lw=1.5, label=L['shuffle'])
axes[1].set_xlabel(L['k']); axes[1].set_ylabel(L['acc']); axes[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, 'fig2_models.png')); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=140)
ek = np.array([r[0] for r in ent_rows])
axes[0].plot(ek, [r[1] for r in ent_rows], 'o-', color='0.15', lw=1.4, label=L['cond'])
axes[0].plot(ek, [r[2] for r in ent_rows], 's--', color='0.45', lw=1.1, label=L['corr'])
axes[0].axhline(H0, color='0.6', ls=':', lw=1.2, label='H(X)')
axes[0].set_xlabel(L['k']); axes[0].set_ylabel(L['ent']); axes[0].legend(fontsize=8)
ns = np.array([r[0] for r in aep_rows]); sds = np.array([r[3] for r in aep_rows])
axes[1].loglog(ns, sds, 'o-', color='0.15', lw=1.4)
axes[1].set_xticks(ns); axes[1].set_xticklabels([str(int(n)) for n in ns])
axes[1].minorticks_off()
axes[1].set_xlabel(L['blk']); axes[1].set_ylabel(L['std'])
axes[1].grid(True, which='both', color='0.9', lw=0.5)
fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, 'fig3_it.png')); plt.close(fig)

summary = dict(seed=SEED, alpha=ALPHA, sha256=sha256,
               q1=q1, q2=q2, best_K=best_K, H0=H0,
               results={str(k): dict(train=results[k]['train'], val=results[k]['val'],
                                     test=results[k]['test']) for k in K_LIST},
               shuffle_test=shuf_te, rolling_marginal=roll_te,
               entropy_rows=ent_rows,
               quarterly={str(q): [qtr[q][0], qtr[q][1].tolist(), qtr[q][2], qtr[q][3]]
                          for q in qtr},
               aep=aep_rows, horizon=horizon_rows)
with open(os.path.join(BASE, 'results.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
print('=' * 72)
print('Wrote results.json and 3 figures to', FIG_DIR)
