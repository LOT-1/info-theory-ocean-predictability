# -*- coding: utf-8 -*-
"""跨站泛化实验：NDBC 46006（东北太平洋）对照 44013（马萨诸塞湾）。

两个站分属太平洋与大西洋，海况量级差异巨大（46006 训练段三分位约
1.755/3.06 m，44013 为 0.49/0.87 m），是比跨年更严格的泛化检验。
回答三个问题：
  A. 结构复现：46006 内部重做主对照（自有三分位、70/15/15、K=0~12、
     打乱对照），"一阶主导、四阶内饱和、打乱后接近 log2(3)" 是否跨海域成立？
  B. 零适配迁移：把 44013 的模型参数与类别定义（0.49/0.87 m 绝对阈值）
     视为一体直接用于 46006，交叉熵退化多少？
  C. 参数失配的隔离：在相同观测位置与相同类别定义（44013 阈值）下，
     比较 44013 模型与 46006 本地重训模型的逐样本码长配对差（MBB 95% CI），
     从而把"类别定义失配"与"转移结构失配"分开。

口径与 experiment.py / cross_year_experiment.py 一致：Laplace alpha=0.5，
上下文缺失回退均匀 1/3，随机种子 20241231。
"""
import gzip
import hashlib
import json
import os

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
# 46006h2024.txt.gz 的 SHA-256（下载自 NDBC 历史档案）
EXPECT_SHA_46006 = '67c1528ad560d868fce81fce9fa617238873d8faaacbd9428a1da93fa325c57a'


def ensure_data_46006():
    gz = os.path.join(DATA_DIR, '46006h2024.txt.gz')
    txt = os.path.join(DATA_DIR, '46006h2024.txt')
    if not os.path.exists(gz):
        url = 'https://www.ndbc.noaa.gov/data/historical/stdmet/46006h2024.txt.gz'
        print('downloading', url)
        import urllib.request
        urllib.request.urlretrieve(url, gz)
    sha = hashlib.sha256(open(gz, 'rb').read()).hexdigest()
    assert sha == EXPECT_SHA_46006, sha
    if not os.path.exists(txt):
        with gzip.open(gz, 'rb') as f:
            open(txt, 'wb').write(f.read())
    return sha


def load_hourly(path):
    cols = ['YY','MM','DD','hh','mm','WDIR','WSPD','GST','WVHT','DPD','APD',
            'MWD','PRES','ATMP','WTMP','DEWP','VIS','TIDE']
    df = pd.read_csv(path, sep=r'\s+', comment='#', header=None, names=cols)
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
    pairs, pos = [], []
    for t in range(a, b):
        if states[t] < 0 or t - K < 0:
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
sha46006 = ensure_data_46006()
hourly46, raw_valid46, raw_rows46 = load_hourly(os.path.join(DATA_DIR, '46006h2024.txt'))
n46 = len(hourly46)
print('46006: raw rows=%d valid=%d | hourly bins=%d valid=%d missing=%d'
      % (raw_rows46, raw_valid46, n46, int(hourly46.notna().sum()),
         int(hourly46.isna().sum())))

# 2024 年 44013 侧（口径与 experiment.py 一致）
hourly13, _, _ = load_hourly(os.path.join(DATA_DIR, '44013h2024.txt'))
n13 = len(hourly13)
tr13 = int(n13 * SPLIT[0])
q1_13, q2_13 = 0.49, 0.87
st13 = discretize(hourly13, q1_13, q2_13)
models13 = {}
for K in (0, 1, 4):
    pairs, _ = make_pairs(st13, 0, tr13, K)
    models13[K] = OrderKModel(K).fit_pairs(pairs)
    print('44013 train K=%d: contexts=%d pairs=%d'
          % (K, len(models13[K].counts), len(pairs)))

# ---------- 1. A: 46006 内部主对照（自有三分位） ----------
tr46 = int(n46 * SPLIT[0])
va46 = tr46 + int(n46 * SPLIT[1])
tr_w46 = hourly46.iloc[:tr46].dropna().values
q1_46, q2_46 = np.quantile(tr_w46, [1 / 3, 2 / 3])
st46 = discretize(hourly46, q1_46, q2_46)
print('46006 train tertiles: q1=%.4f q2=%.4f (n_train_bins=%d)'
      % (q1_46, q2_46, tr46))

internal = {}
models46 = {}
for K in (0, 1, 2, 3, 4, 6, 8, 12):
    tr_p, _ = make_pairs(st46, 0, tr46, K)
    va_p, _ = make_pairs(st46, tr46, va46, K)
    te_p, _ = make_pairs(st46, va46, n46, K)
    m = OrderKModel(K).fit_pairs(tr_p)
    models46[K] = m
    va_ce = evaluate_positions(m, va_p)[0]
    te_ce, te_acc, _ = evaluate_positions(m, te_p)
    internal[K] = dict(train_n=len(tr_p), val_ce=va_ce,
                       test_ce=te_ce, test_acc=te_acc, n_test=len(te_p))
    print('46006 internal K=%2d | val CE=%.4f | test CE=%.4f acc=%.4f n=%d'
          % (K, va_ce, te_ce, te_acc, len(te_p)))

best_K46 = min(internal, key=lambda k: internal[k]['val_ce'])
print('46006 best K on validation:', best_K46)

# 46006 训练段一阶互信息
cnt01 = np.zeros((3, 3), dtype=np.int64)
tr_seq46 = st46[:tr46][st46[:tr46] >= 0]
for a, b in zip(tr_seq46[:-1], tr_seq46[1:]):
    cnt01[a, b] += 1
H0_46 = entropy(np.bincount(tr_seq46, minlength=3) / len(tr_seq46))
P01 = cnt01 / np.maximum(cnt01.sum(axis=1, keepdims=True), 1)
H1_46 = float(-(cnt01 * np.log2(np.maximum(P01, 1e-300))).sum() / cnt01.sum())
MI_46 = H0_46 - H1_46
print('46006 train: H0=%.4f H1=%.4f I=%.4f (n=%d)'
      % (H0_46, H1_46, MI_46, cnt01.sum()))

# 46006 打乱对照（验证集最优阶）
rng = np.random.default_rng(SEED)
perm46 = tr_seq46[rng.permutation(len(tr_seq46))]
sp = [(tuple(perm46[t - best_K46:t].tolist()), int(perm46[t]))
      for t in range(best_K46, len(perm46))]
shuf_model = OrderKModel(best_K46).fit_pairs(sp)
te_p46, _ = make_pairs(st46, va46, n46, best_K46)
shuf_ce46 = evaluate_positions(shuf_model, te_p46)[0]
print('46006 shuffle control (K=%d) test CE=%.4f' % (best_K46, shuf_ce46))

# ---------- 2. B: 零适配迁移（44013 模型 + 44013 阈值 -> 46006 序列） ----------
st46_by13 = discretize(hourly46, q1_13, q2_13)
share13 = np.bincount(st46_by13[st46_by13 >= 0], minlength=3) / int((st46_by13 >= 0).sum())
H_edge_46006_by13 = entropy(share13)
print('46006 wave heights under 44013 thresholds class share:', share13.round(4).tolist())
print('46006 edge entropy under 44013 thresholds: %.4f bits (vs own-tertile %.4f)'
      % (H_edge_46006_by13, H0_46))

transfer = {}
for K in (0, 1, 4):
    pairs, pos = make_pairs(st46_by13, 0, n46, K)
    ce, acc, per = evaluate_positions(models13[K], pairs)
    transfer[K] = dict(ce=ce, acc=acc, n=len(pairs))
    print('zero-adapt transfer 44013->46006 K=%d | CE=%.4f acc=%.4f n=%d'
          % (K, ce, acc, len(pairs)))

# ---------- 3. C: 参数失配隔离（相同位置、相同 44013 类别定义） ----------
local_models = {}
for K in (0, 1, 4):
    pairs, _ = make_pairs(st46_by13, 0, tr46, K)
    local_models[K] = OrderKModel(K).fit_pairs(pairs)

paired = {}
for K in (0, 1, 4):
    pairs, pos = make_pairs(st46_by13, va46, n46, K)   # 46006 测试段位置
    _, _, per_m = evaluate_positions(models13[K], pairs)
    _, _, per_l = evaluate_positions(local_models[K], pairs)
    d = per_m - per_l
    if K in (1, 4):
        lo, hi = mbb_ci(d)
        ci = [lo, hi]
        # 基率退化口径下逐样本差方差近零，报告差值标准差以说明 CI 塌缩
        diff_std = float(d.std())
    else:
        ci, diff_std = None, float(d.std())
    paired[K] = dict(mean=float(d.mean()), ci=ci, diff_std=diff_std, n=len(d),
                     local_ce=float(per_l.mean()), transfer_ce=float(per_m.mean()))
    print('paired (44013-threshold, 46006 test segment) K=%d | '
          'transfer=%.4f local=%.4f mean_gap=%.4f | MBB 95%% CI %s | diff_std=%.5f | n=%d'
          % (K, per_m.mean(), per_l.mean(), d.mean(), ci, diff_std, len(d)))

# ---------- 4. 图 fig10 ----------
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
             a='46006 测试段（自训）', b='46006 打乱对照',
             t='46006 测试段（自训）', s='打乱对照',
             title_a='结构复现：46006 内部主对照（自有三分位）',
             title_b='零适配迁移与参数失配（44013 阈值口径，46006 测试段）',
             la='44013 模型直接迁移', lb='46006 本地重训',
             ld='配对差')
else:
    L = dict(title_a='Structure replication on 46006 (own tertiles)',
             title_b='Zero-adapt transfer and parameter mismatch',
             la='44013 model transferred', lb='46006 locally retrained',
             ld='paired gap')

fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), dpi=200)
ax = axes[0]
ks = [0, 1, 2, 3, 4, 6, 8, 12]
ces = [internal[k]['test_ce'] for k in ks]
ax.plot(ks, ces, 'o-', color='0.1', lw=1.2, ms=4, label=L['t'])
ax.axhline(shuf_ce46, color='0.5', ls='--', lw=0.9, label=L['s'])
ax.axhline(np.log2(3), color='0.75', ls=':', lw=0.8)
ax.annotate('$\\log_2 3$', (ks[-1], np.log2(3)), textcoords='offset points',
            xytext=(0, -9), fontsize=8, color='0.55', ha='right')
ax.set_xscale('symlog', linthresh=2)
ax.set_xticks(ks)
ax.set_xticklabels([str(k) for k in ks])
ax.set_xlabel(L['x']); ax.set_ylabel(L['y'])
ax.set_title(L['title_a'], fontsize=9)
ax.legend(frameon=False, fontsize=8)
ax.grid(True, color='0.9', lw=0.5, zorder=0)
ax.set_axisbelow(True)

ax = axes[1]
groups = [(0, 'K=0'), (1, 'K=1'), (4, 'K=4')]
x = np.arange(3)
v_t = [paired[k]['transfer_ce'] for k, _ in groups]
v_l = [paired[k]['local_ce'] for k, _ in groups]
bars1 = ax.bar(x - 0.18, v_t, 0.34, color='0.35', label=L['la'])
bars2 = ax.bar(x + 0.18, v_l, 0.34, color='0.75', label=L['lb'])
for xi, (bt, bl) in enumerate(zip(bars1, bars2)):
    ax.annotate('%.3f' % bt.get_height(), (xi - 0.18, bt.get_height()),
                textcoords='offset points', xytext=(0, 3), ha='center',
                fontsize=7.5, color='0.2')
    ax.annotate('%.3f' % bl.get_height(), (xi + 0.18, bl.get_height()),
                textcoords='offset points', xytext=(0, 3), ha='center',
                fontsize=7.5, color='0.35')
ax.set_xticks(x)
ax.set_xticklabels(['K=%d' % k for k, _ in groups])
ax.set_ylabel(L['y'])
ax.set_title(L['title_b'], fontsize=9)
ax.legend(frameon=False, fontsize=8)
ax.grid(True, axis='y', color='0.9', lw=0.5, zorder=0)
ax.set_axisbelow(True)
ax.set_ylim(0, max(max(v_t), max(v_l)) * 1.18)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig10_crossstation.png'), bbox_inches='tight')
plt.close(fig)

# ---------- 5. 输出 ----------
summary = dict(
    seed=SEED, alpha=ALPHA,
    sha256_46006=sha46006,
    station_46006=dict(
        raw_rows=raw_rows46, raw_valid=raw_valid46,
        n_bins=n46, valid=int(hourly46.notna().sum()),
        missing=int(hourly46.isna().sum()),
        q1=float(q1_46), q2=float(q2_46)),
    internal_46006={str(k): internal[k] for k in internal},
    best_K_46006=int(best_K46),
    shuffle_46006=dict(K=int(best_K46), ce=shuf_ce46, n=len(te_p46)),
    mi_46006=dict(H0=H0_46, H1=H1_46, I=MI_46, n=int(cnt01.sum())),
    class_share_46006_under_44013_thresholds=share13.tolist(),
    edge_entropy_46006_under_44013_thresholds=H_edge_46006_by13,
    zero_adapt_transfer={str(k): transfer[k] for k in transfer},
    paired_gap_44013_thresholds={str(k): paired[k] for k in paired},
)
with open(os.path.join(BASE, 'cross_station_results.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
print('=' * 72)
print('Wrote cross_station_results.json')
