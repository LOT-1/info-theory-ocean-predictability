# -*- coding: utf-8 -*-
"""跨年复现与泛化实验：NDBC 44013 浮标 2023 年数据。

回答三个问题：
  A. 2024 年训练的计数表模型直接迁移到 2023 年，交叉熵退化多少？
  B. 在 2023 年内部重做主对照（三分位离散化、70/15/15、K=0~4、打乱对照），
     一阶依赖主导的结构性结论是否复现？
  C. 一阶互信息 I(X_t;X_{t-1}) 跨年是否稳定？

口径与 experiment.py 完全一致：Laplace alpha=0.5，上下文缺失回退均匀 1/3，
迁移评估使用 2024 年训练集（前 70%）拟合的参数。
"""
import gzip
import hashlib
import json
import os
import urllib.request

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

SEED = 20241231
ALPHA = 0.5
SPLIT = (0.70, 0.15, 0.15)
BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
FIG_DIR = os.path.join(BASE, 'figs')
YEARS = (2024, 2023)
# 44013h20YY.txt.gz 的 SHA-256（与 get_data.py 一致）
EXPECT_SHA = {
    2024: '0a1fe23e42e9ae50d40ad6cc0f79c6646f4ebedfde34111e3251b74bb73c998a',
    2023: 'fb7ce1cc21b4dc718ec6500eacb7ad5153ec0b4a50434ae1cfb1815e12c68cd8',
}


def ensure_data(year):
    gz = os.path.join(DATA_DIR, '44013h%d.txt.gz' % year)
    txt = os.path.join(DATA_DIR, '44013h%d.txt' % year)
    if not os.path.exists(gz):
        url = 'https://www.ndbc.noaa.gov/data/historical/stdmet/44013h%d.txt.gz' % year
        print('downloading', url)
        urllib.request.urlretrieve(url, gz)
    sha = hashlib.sha256(open(gz, 'rb').read()).hexdigest()
    assert sha == EXPECT_SHA[year], (year, sha)
    if not os.path.exists(txt):
        with gzip.open(gz, 'rb') as f:
            open(txt, 'wb').write(f.read())
    return sha


def load_hourly(year):
    txt = os.path.join(DATA_DIR, '44013h%d.txt' % year)
    cols = ['YY','MM','DD','hh','mm','WDIR','WSPD','GST','WVHT','DPD','APD',
            'MWD','PRES','ATMP','WTMP','DEWP','VIS','TIDE']
    df = pd.read_csv(txt, sep=r'\s+', comment='#', header=None, names=cols)
    ts = pd.to_datetime(dict(year=df.YY, month=df.MM, day=df.DD,
                             hour=df.hh, minute=df.mm))
    w = pd.to_numeric(df.WVHT, errors='coerce')
    valid = (w >= 0) & (w < 99)
    s = pd.Series(w[valid].values, index=ts[valid]).sort_index()
    s = s[~s.index.duplicated(keep='first')]
    return s.resample('h').mean(), int(valid.sum()), len(df)


def entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def discretize(hourly, q1, q2):
    v = hourly.values
    st = np.full(len(v), -1, dtype=int)
    st[(v >= 0) & (v < q1)] = 0
    st[(v >= q1) & (v < q2)] = 1
    st[v >= q2] = 2
    return st


class OrderKModel:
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

    def dist(self, ctx):
        arr = self.counts.get(ctx)
        if arr is None:
            return np.full(3, 1.0 / 3.0)
        return (arr + self.alpha) / (arr.sum() + 3.0 * self.alpha)


def make_pairs(states, a, b, K):
    lo = 0
    pairs, pos = [], []
    for t in range(a, b):
        if states[t] < 0 or t - K < lo:
            continue
        hist = states[t - K:t]
        if np.any(hist < 0):
            continue
        pairs.append((tuple(hist.tolist()), int(states[t])))
        pos.append(t)
    return pairs, pos


def evaluate_positions(model, pairs):
    nll, ok = 0.0, 0
    per = np.empty(len(pairs))
    for i, (ctx, y) in enumerate(pairs):
        p = model.prob(ctx, y)
        nll += -np.log2(p)
        ok += int(np.argmax(model.dist(ctx)) == y)
        per[i] = -np.log2(p)
    return nll / len(pairs), ok / len(pairs), per


def mbb_ci(diff, block=72, reps=1000, seed=SEED):
    """移动块自助：时间序列成对差值的 95% CI。diff 按时间顺序排列。"""
    rng = np.random.default_rng(seed)
    n = len(diff)
    nb = int(np.ceil(n / block))
    stats = np.empty(reps)
    for r in range(reps):
        starts = rng.integers(0, n - block + 1, size=nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
        stats[r] = diff[idx].mean()
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


# ---------- 0. 数据 ----------
sha = {}
for y in YEARS:
    sha[y] = ensure_data(y)

hourly = {}
raw_valid = {}
for y in YEARS:
    hourly[y], raw_valid[y], raw_rows = load_hourly(y)
    print('%d: hourly bins=%d valid=%d missing=%d (raw rows %d)'
          % (y, len(hourly[y]), int(hourly[y].notna().sum()),
             int(hourly[y].isna().sum()), raw_rows))

# ---------- 1. 2024 年侧：重建训练集参数（口径与 experiment.py 一致） ----------
n24 = len(hourly[2024])
tr24 = int(n24 * SPLIT[0])
q1_24, q2_24 = (0.49, 0.87)
st24 = discretize(hourly[2024], q1_24, q2_24)
# 复核阈值（浮点截断后与 experiment.py 的一致性）
tr_w = hourly[2024].iloc[:tr24].dropna().values
qq = np.quantile(tr_w, [1/3, 2/3])
assert abs(qq[0] - q1_24) < 1e-6 and abs(qq[1] - q2_24) < 1e-6, qq

models24 = {}
for K in (0, 1, 4):
    pairs, _ = make_pairs(st24, 0, tr24, K)
    models24[K] = OrderKModel(K).fit_pairs(pairs)
    print('2024 train K=%d: contexts=%d pairs=%d' % (K, len(models24[K].counts), len(pairs)))

# ---------- 2. 2023 年侧 ----------
n23 = len(hourly[2023])
tr23 = int(n23 * SPLIT[0])
va23 = tr23 + int(n23 * SPLIT[1])
tr_w23 = hourly[2023].iloc[:tr23].dropna().values
q1_23, q2_23 = np.quantile(tr_w23, [1/3, 2/3])
st23 = discretize(hourly[2023], q1_23, q2_23)
print('2023 train tertiles: q1=%.4f q2=%.4f' % (q1_23, q2_23))

# 2023 全年有效位置（供迁移评估）
all_pairs23, all_pos23 = make_pairs(st23, 0, n23, 0)   # K=0 定位所有有效时刻
valid_pos23 = set(all_pos23)

# 2a. 迁移：2024 模型 -> 2023 全年
transfer = {}
per_t = {}
for K in (0, 1, 4):
    pairs, pos = make_pairs(st23, 0, n23, K)
    ce, acc, per = evaluate_positions(models24[K], pairs)
    transfer[K] = dict(ce=ce, acc=acc, n=len(pairs))
    per_t[K] = (pos, per)
    print('transfer 2024->2023 K=%d | CE=%.4f acc=%.4f n=%d' % (K, ce, acc, len(pairs)))

# 2b. 2023 内部主对照
internal = {}
models23 = {}
for K in (0, 1, 2, 3, 4, 6, 8, 12):
    tr_p, _ = make_pairs(st23, 0, tr23, K)
    va_p, _ = make_pairs(st23, tr23, va23, K)
    te_p, _ = make_pairs(st23, va23, n23, K)
    m = OrderKModel(K).fit_pairs(tr_p)
    models23[K] = m
    va_ce = evaluate_positions(m, va_p)[0]
    te_ce, te_acc, _ = evaluate_positions(m, te_p)
    internal[K] = dict(train_n=len(tr_p), val_ce=va_ce, test_ce=te_ce, test_acc=te_acc)
    print('2023 internal K=%2d | val CE=%.4f | test CE=%.4f acc=%.4f n=%d'
          % (K, va_ce, te_ce, te_acc, len(te_p)))

best_K23 = min(internal, key=lambda k: internal[k]['val_ce'])
print('2023 best K on validation:', best_K23)

# 2c. 2023 打乱对照（用 2023 最佳 K）
rng = np.random.default_rng(SEED)
tr_valid23 = st23[:tr23][st23[:tr23] >= 0]
perm23 = tr_valid23[rng.permutation(len(tr_valid23))]
sp = [(tuple(perm23[t - best_K23:t].tolist()), int(perm23[t]))
      for t in range(best_K23, len(perm23))]
shuf_model = OrderKModel(best_K23).fit_pairs(sp)
te_p23, _ = make_pairs(st23, va23, n23, best_K23)
shuf_ce23 = evaluate_positions(shuf_model, te_p23)[0]
print('2023 shuffle control (K=%d) test CE=%.4f' % (best_K23, shuf_ce23))

# 2d. 2023 内部一阶互信息（训练段 plug-in + H0）
cnt01 = np.zeros((3, 3), dtype=np.int64)
tr_seq23 = st23[:tr23][st23[:tr23] >= 0]
for a, b in zip(tr_seq23[:-1], tr_seq23[1:]):
    cnt01[a, b] += 1
H0_23 = entropy(np.bincount(tr_seq23, minlength=3) / len(tr_seq23))
P01 = cnt01 / np.maximum(cnt01.sum(axis=1, keepdims=True), 1)
H1_23 = float(-(cnt01 * np.log2(np.maximum(P01, 1e-300))).sum() / cnt01.sum())
MI_23 = H0_23 - H1_23
print('2023 train: H0=%.4f H1=%.4f I=%.4f (n=%d)' % (H0_23, H1_23, MI_23, cnt01.sum()))

# 2e. 同位置成对比较：迁移模型 vs 2023 自训模型（全年有效位置，配对差 + MBB CI）
paired = {}
for K in (1, 4):
    pairs, pos = make_pairs(st23, 0, n23, K)
    _, _, per_tr = evaluate_positions(models24[K], pairs)
    _, _, per_self = evaluate_positions(models23[K], pairs)
    d = per_tr - per_self
    lo, hi = mbb_ci(d)
    paired[K] = dict(mean=float(d.mean()), ci=[lo, hi], n=len(d))
    print('paired gap K=%d | transfer-self mean=%.4f | MBB 95%% CI [%.4f, %.4f]'
          % (K, d.mean(), lo, hi))

# ---------- 3. 图 fig8 ----------
CJK = None
installed = {f.name for f in font_manager.fontManager.ttflist}
for c in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'WenQuanYi Zen Hei']:
    if c in installed:
        CJK = c
        break
if CJK:
    plt.rcParams['font.sans-serif'] = [CJK, 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    L = dict(y='交叉熵 (bits/小时)', x='历史阶数 K',
             a='2024 测试集', b='2024→2023 迁移', c='2023 测试集（自训）',
             title='跨年复现与泛化：2023 年数据上的对照')
else:
    L = dict(y='Cross-entropy (bits/hour)', x='History order K',
             a='2024 test', b='2024->2023 transfer', c='2023 test (self-trained)',
             title='Cross-year replication and generalization')

fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=200)
ks = [0, 1, 4]
va24 = [json.load(open(os.path.join(BASE, 'results.json')))['results'][str(k)]['test'][0]
        for k in ks]
vb = [transfer[k]['ce'] for k in ks]
vc = [internal[k]['test_ce'] for k in ks]
x = np.arange(3)
w_ = 0.26
ax.bar(x - w_, va24, w_, label=L['a'], color='0.75')
ax.bar(x, vb, w_, label=L['b'], color='0.35')
ax.bar(x + w_, vc, w_, label=L['c'], color='0.1')
for xi, vals in zip(x, zip(va24, vb, vc)):
    for dx, v in zip((-w_, 0, w_), vals):
        ax.annotate('%.3f' % v, (xi + dx, v), textcoords='offset points',
                    xytext=(0, 3), ha='center', fontsize=7, color='0.25')
ax.set_xticks(x)
ax.set_xticklabels(['K=%d' % k for k in ks])
ax.set_ylabel(L['y'])
ax.set_xlabel(L['x'])
ax.set_ylim(0, 1.85)
ax.legend(frameon=False, fontsize=8, loc='upper right')
ax.grid(True, axis='y', color='0.9', lw=0.5, zorder=0)
ax.set_axisbelow(True)
ax.set_title(L['title'], fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig8_crossyear.png'), bbox_inches='tight')
plt.close(fig)

# ---------- 4. 输出 ----------
summary = dict(
    seed=SEED, alpha=ALPHA,
    sha256={str(k): v for k, v in sha.items()},
    y2024=dict(n_bins=n24, valid=int(hourly[2024].notna().sum()),
               missing=int(hourly[2024].isna().sum()), q1=q1_24, q2=q2_24),
    y2023=dict(n_bins=n23, valid=int(hourly[2023].notna().sum()),
               missing=int(hourly[2023].isna().sum()),
               q1=float(q1_23), q2=float(q2_23),
               class_share_with_2024_thresholds=np.round(
                   np.bincount(st23[st23 >= 0], minlength=3)
                   / int((st23 >= 0).sum()), 4).tolist()),
    transfer_2024_to_2023={str(k): transfer[k] for k in transfer},
    internal_2023={str(k): internal[k] for k in internal},
    best_K_2023=int(best_K23),
    shuffle_2023=dict(K=int(best_K23), ce=shuf_ce23, n=len(te_p23)),
    mi_2023=dict(H0=H0_23, H1=H1_23, I=MI_23, n=int(cnt01.sum())),
    paired_gap={str(k): paired[k] for k in paired},
)
with open(os.path.join(BASE, 'cross_year_results.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
print('=' * 72)
print('Wrote cross_year_results.json')
