# -*- coding: utf-8 -*-
"""稳健性升级：正面处理报告 §8 的两个口径限制。

Part 1  风速结论的跨年稳定性：在 2023 年数据上重复风速 CMI 分解与
        模型对照（口径与 wind_experiment.py 一致），检验"约九成冗余"
        是否为 2024 年特有。
Part 2  分箱限制：三分类 CMI 0.0257 bits 可能掩盖连续风速信息。
        以 upgrade_mlp.py 口径训练 M2（4 维连续波高）与 M5（M2 + 1 维
        连续风速），共同样本集上对照，另附 M5 的时间打乱对照与 MBB CI。
Part 3  熵率的跨年稳定性：CTW（复用 universal_entropy.py 实现，D=0
        与解析 KT 逐位一致自检）在 2023 年全序列上估计熵率。

全部确定性；种子 20241231；MBB 块长 L=48、B=2000。
"""
import gzip
import hashlib
import json
import math
import os
import urllib.request

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

SEED, ALPHA, K, LAMBDA = 20241231, 0.5, 4, 1e-4
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, 'data')
FIGS = os.path.join(BASE, 'figs')
COLS = ['YY', 'MM', 'DD', 'hh', 'mm', 'WDIR', 'WSPD', 'GST', 'WVHT', 'DPD',
        'APD', 'MWD', 'PRES', 'ATMP', 'WTMP', 'DEWP', 'VIS', 'TIDE']
SHA = {
    2024: ('0a1fe23e42e9ae50d40ad6cc0f79c6646f4ebedfde34111e3251b74bb73c998a',
           'https://www.ndbc.noaa.gov/data/historical/stdmet/44013h2024.txt.gz'),
    2023: ('fb7ce1cc21b4dc718ec6500eacb7ad5153ec0b4a50434ae1cfb1815e12c68cd8',
           'https://www.ndbc.noaa.gov/data/historical/stdmet/44013h2023.txt.gz'),
}


def ensure_txt(year):
    gz = os.path.join(DATA, '44013h%d.txt.gz' % year)
    txt = os.path.join(DATA, '44013h%d.txt' % year)
    if not os.path.exists(gz):
        urllib.request.urlretrieve(SHA[year][1], gz)
    got = hashlib.sha256(open(gz, 'rb').read()).hexdigest()
    assert got == SHA[year][0], (year, got)
    if not os.path.exists(txt):
        with gzip.open(gz, 'rb') as f:
            open(txt, 'wb').write(f.read())
    return txt


def load_year(year):
    txt = ensure_txt(year)
    df = pd.read_csv(txt, sep=r'\s+', comment='#', header=None, names=COLS)
    ts = pd.to_datetime(dict(year=df.YY, month=df.MM, day=df.DD,
                             hour=df.hh, minute=df.mm))
    w = pd.to_numeric(df.WVHT, errors='coerce')
    ws = pd.to_numeric(df.WSPD, errors='coerce')
    v_ok = (w >= 0) & (w < 99)
    w_ok = (ws >= 0) & (ws < 99)
    sv = pd.Series(w[v_ok].values, index=ts[v_ok]).sort_index()
    sv = sv[~sv.index.duplicated(keep='first')]
    sw = pd.Series(ws[w_ok].values, index=ts[w_ok]).sort_index()
    sw = sw[~sw.index.duplicated(keep='first')]
    return sv.resample('h').mean(), sw.resample('h').mean()


def discretize(h, q1, q2):
    v = h.values
    st = np.full(len(v), -1, dtype=int)
    st[(v >= 0) & (v < q1)] = 0
    st[(v >= q1) & (v < q2)] = 1
    st[v >= q2] = 2
    return st


def entropy(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def cond_entropy_counts(C):
    n = C.sum()
    row = C.sum(axis=1, keepdims=True)
    P = C / np.maximum(row, 1)
    H = float(-(C * np.log2(np.maximum(P, 1e-300))).sum() / n)
    m = int((row[:, 0] > 0).sum())
    S = int((C > 0).sum())
    return H, H + (S - m) / (2.0 * n * math.log(2)), int(n), m, S


class OrderK:
    def __init__(self, alpha=ALPHA):
        self.alpha = alpha
        self.counts = {}

    def fit(self, pairs):
        for ctx, y in pairs:
            a = self.counts.get(ctx)
            if a is None:
                a = np.zeros(3, dtype=np.int64)
                self.counts[ctx] = a
            a[y] += 1
        return self

    def prob(self, ctx, y):
        a = self.counts.get(ctx)
        if a is None:
            return 1.0 / 3.0
        return (a[y] + self.alpha) / (a.sum() + 3.0 * self.alpha)

    def dist(self, ctx):
        a = self.counts.get(ctx)
        if a is None:
            return np.full(3, 1.0 / 3.0)
        return (a + self.alpha) / (a.sum() + 3.0 * self.alpha)


def evaluate(model, pairs):
    nll = ok = 0
    per = np.empty(len(pairs))
    for i, (ctx, y) in enumerate(pairs):
        p = model.prob(ctx, y)
        nll += -math.log2(p)
        ok += int(np.argmax(model.dist(ctx)) == y)
        per[i] = -math.log2(p)
    return nll / len(pairs), ok / len(pairs), per


def mbb_ci(diff, L=48, B=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(diff)
    ext = np.concatenate([diff, diff[:L - 1]])
    means = np.empty(B)
    for b in range(B):
        starts = rng.integers(0, n, size=int(np.ceil(n / L)))
        means[b] = np.concatenate([ext[s:s + L] for s in starts])[:n].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ========== Part 1：2023 年风速 CMI 分解与模型对照 ==========
print('=' * 72)
print('Part 1: wind CMI decomposition on 2023')
h23, w23h = load_year(2023)
N23 = len(h23)
tr23 = int(0.70 * N23)
va23 = tr23 + int(0.15 * N23)
q1w, q2w = np.quantile(h23.iloc[:tr23].dropna().values, [1 / 3, 2 / 3])
st23 = discretize(h23, q1w, q2w)
wq1_23, wq2_23 = np.quantile(w23h.iloc[:tr23].dropna().values, [1 / 3, 2 / 3])
wv = w23h.values
wst23 = np.full(N23, -1, dtype=int)
wst23[(wv >= 0) & (wv < wq1_23)] = 0
wst23[(wv >= wq1_23) & (wv < wq2_23)] = 1
wst23[wv >= wq2_23] = 2
print('2023 wave tertiles %.4f/%.4f m | wind tertiles %.4f/%.4f m/s'
      % (q1w, q2w, wq1_23, wq2_23))

train_idx = [t for t in range(tr23)
             if st23[t] >= 0 and st23[t - 1] >= 0 and wst23[t - 1] >= 0]


def build_table(keys):
    cmap, rows = {}, []
    for t in train_idx:
        k = keys(t)
        if k is None:
            continue
        if k not in cmap:
            cmap[k] = len(cmap)
            rows.append(np.zeros(3))
        rows[cmap[k]][int(st23[t])] += 1
    return np.array(rows)


C1 = build_table(lambda t: (int(st23[t - 1]),))
C1W = build_table(lambda t: (int(st23[t - 1]), int(wst23[t - 1])))
CW = build_table(lambda t: (int(wst23[t - 1]),))
_, H1c, _, _, _ = cond_entropy_counts(C1)
_, H1Wc, _, _, _ = cond_entropy_counts(C1W)
_, HWc, _, _, _ = cond_entropy_counts(CW)
H0_23 = entropy(np.bincount(st23[train_idx], minlength=3) / len(train_idx))
I1 = H0_23 - H1c
I1W = H0_23 - H1Wc
IW = H0_23 - HWc
cmi = I1W - I1
inter = cmi - IW
print('2023 train: H0=%.4f I(X;X1)=%.4f I(X;X1W)=%.4f I(X;W)=%.4f CMI=%.4f inter=%.4f'
      % (H0_23, I1, I1W, IW, cmi, inter))

te_pairs_x1, te_pairs_x1w, te_pos = [], [], []
for t in range(va23, N23):
    if st23[t] < 0 or st23[t - 1] < 0 or wst23[t - 1] < 0:
        continue
    te_pairs_x1.append(((int(st23[t - 1]),), int(st23[t])))
    te_pairs_x1w.append(((int(st23[t - 1]), int(wst23[t - 1])), int(st23[t])))
    te_pos.append(t)
tr_x1 = [((int(st23[t - 1]),), int(st23[t])) for t in train_idx]
tr_x1w = [((int(st23[t - 1]), int(wst23[t - 1])), int(st23[t])) for t in train_idx]
m_x1 = OrderK().fit(tr_x1)
m_x1w = OrderK().fit(tr_x1w)
ce_x1, acc_x1, per_x1 = evaluate(m_x1, te_pairs_x1)
ce_x1w, acc_x1w, per_x1w = evaluate(m_x1w, te_pairs_x1w)
mbb_wind = mbb_ci(per_x1w - per_x1)
print('2023 test n=%d | x1 CE=%.4f acc=%.4f | x1w CE=%.4f acc=%.4f'
      % (len(te_pairs_x1), ce_x1, acc_x1, ce_x1w, acc_x1w))
print('2023 MBB x1w-x1: mean=%+.4f CI [%+.4f, %+.4f]' % mbb_wind)

# ========== Part 2：连续风速消融（2024，upgrade_mlp 口径） ==========
print('=' * 72)
print('Part 2: continuous wind-speed ablation M2 vs M5 (2024)')
h24, w24h = load_year(2024)
N = len(h24)
tr = int(0.70 * N)
va = tr + int(0.15 * N)
q1, q2 = np.quantile(h24.iloc[:tr].dropna().values, [1 / 3, 2 / 3])
st = discretize(h24, q1, q2)
v = h24.values
mu, sd = float(np.nanmean(v[:tr])), float(np.nanstd(v[:tr]))
vc = (v - mu) / sd
wv24 = w24h.values
mu_w, sd_w = float(np.nanmean(wv24[:tr])), float(np.nanstd(wv24[:tr]))
wc = (wv24 - mu_w) / sd_w

# M2/M5 共同样本集：波高上下文与最近一小时风速均有效
def common_idx(a, b):
    return np.array([t for t in range(max(a, K), b)
                     if st[t] >= 0 and np.all(st[t - K:t] >= 0)
                     and np.all(np.isfinite(vc[t - K:t]))
                     and np.isfinite(wc[t - 1])], dtype=int)


ITR5, IVA5, ITE5 = common_idx(0, tr), common_idx(tr, va), common_idx(va, N)
print('aligned samples: train %d | val %d | test %d（与 upgrade_mlp 的 ITE 完全一致，'
      '2024 年风速缺失位置与波高缺失重叠）'
      % (len(ITR5), len(IVA5), len(ITE5)))
X2 = lambda ix: np.array([vc[t - K:t] for t in ix])
X5 = lambda ix: np.hstack([np.array([vc[t - K:t] for t in ix]),
                           wc[ix - 1][:, None]])
Y = lambda ix: st[ix]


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


def train_nn(Xtr, Ytr, Xva, Yva, Xte, Yte, d=8, epochs=400, bs=128,
             patience=25, lr=0.01, seed=SEED + 8):
    Oh = np.eye(3)[Ytr]
    din = Xtr.shape[1]
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2.0 / (din + d)), (d, din)); b1 = np.zeros(d)
    W2 = rng.normal(0, np.sqrt(2.0 / (3 + d)), (3, d)); b2 = np.zeros(3)
    opt = Adam([W1, b1, W2, b2], lr=lr)

    def fwd(X):
        hp = X @ W1.T + b1
        h = np.tanh(hp)
        lg = h @ W2.T + b2
        lg -= lg.max(1, keepdims=True)
        e = np.exp(lg)
        return hp, h, e / e.sum(1, keepdims=True)

    def score(X, Y):
        _, _, p = fwd(X)
        ce = -np.log2(np.maximum(p[np.arange(len(Y)), Y], 1e-12))
        return float(ce.mean()), float(np.mean(np.argmax(p, 1) == Y)), ce

    best, state, wait, ep = 1e9, None, 0, 0
    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), bs):
            ix = perm[s:s + bs]
            Xb, Ob = Xtr[ix], Oh[ix]
            hp, h, p = fwd(Xb)
            dlog = (p - Ob) / len(ix)
            dW2 = dlog.T @ h + LAMBDA * W2
            db2 = dlog.sum(0)
            dh = (dlog @ W2) * (1 - np.tanh(hp) ** 2)
            dW1 = dh.T @ Xb + LAMBDA * W1
            db1 = dh.sum(0)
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
    tce, tacc, tnll = score(Xte, Yte)
    return dict(din=din, ep=ep, val_ce=vce, val_acc=vacc,
                test_ce=tce, test_acc=tacc), tnll


rows_mlp = {}
r, nll2 = train_nn(X2(ITR5), Y(ITR5), X2(IVA5), Y(IVA5), X2(ITE5), Y(ITE5))
rows_mlp['M2_aligned'] = r
r, nll5 = train_nn(X5(ITR5), Y(ITR5), X5(IVA5), Y(IVA5), X5(ITE5), Y(ITE5))
rows_mlp['M5'] = r
rng_sh = np.random.default_rng(SEED + 100)
perm = rng_sh.permutation(len(ITR5))
r, _ = train_nn(X5(ITR5)[perm], Y(ITR5)[perm], X5(IVA5), Y(IVA5), X5(ITE5), Y(ITE5))
rows_mlp['M5_shuffle'] = r
for k_, r_ in rows_mlp.items():
    print('%-10s din=%d ep=%3d | test CE=%.4f acc=%.4f'
          % (k_, r_['din'], r_['ep'], r_['test_ce'], r_['test_acc']))
mbb_m5 = mbb_ci(nll5 - nll2)
print('MBB M5-M2: mean=%+.4f CI [%+.4f, %+.4f]' % mbb_m5)

# ========== Part 3：2023 年 CTW 熵率 ==========
print('=' * 72)
print('Part 3: CTW entropy rate on 2023')
src = open(os.path.join(BASE, 'universal_entropy.py'), encoding='utf-8').read()
exec(compile(src.split('# ---------- 1.')[0], 'universal_head', 'exec'))

seq23_full = st23[st23 >= 0].tolist()
seq23 = st23[:tr23][st23[:tr23] >= 0].tolist()
print('2023 valid symbols: train %d | full-year %d' % (len(seq23), len(seq23_full)))


def run_ctw_bits(seq, D):
    ctw = CTW(D)
    hist, tot = [], 0.0
    for sym in seq:
        for bit in bits_of(sym):
            lp = ctw.predict_logr(hist, bit)
            tot += -lp / math.log(2)
            ctw.update(hist, bit)
            hist.append(bit)
    return tot


# D=0 自检：应与解析 KT 逐位一致
kt = 0.0
a = b = 0
for sym in seq23:
    for bit in bits_of(sym):
        p = ((a + 0.5) if bit == 1 else (b + 0.5)) / (a + b + 1)
        kt += -math.log2(p)
        if bit:
            a += 1
        else:
            b += 1
ctw0 = run_ctw_bits(seq23, 0)
assert abs(ctw0 - kt) < 1e-6, (ctw0, kt)
print('KT self-check ok (%.4f bits)' % kt)

ctw23 = {}
for D in (16, 24):
    per = run_ctw_bits(seq23, D) / len(seq23)
    ctw23[str(D)] = dict(train_per_symbol=per,
                         full_per_symbol=run_ctw_bits(seq23_full, D) / len(seq23_full))
    print('2023 CTW D=%d: train %.4f | full-year %.4f bits/符号'
          % (D, per, ctw23[str(D)]['full_per_symbol']))

# ---------- 图 fig9 ----------
installed = {f.name for f in font_manager.fontManager.ttflist}
CJK = next((c for c in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC',
                        'WenQuanYi Zen Hei'] if c in installed), None)
if CJK:
    plt.rcParams['font.sans-serif'] = [CJK, 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

# 2024 参考值（wind_results.json）
wd24 = json.load(open(os.path.join(BASE, 'wind_results.json')))
IW24, CMI24 = wd24['train']['I_w'], wd24['train']['cmi']

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), dpi=200)
ax = axes[0]
xg = np.arange(2)
w_ = 0.34
ax.bar(xg - w_ / 2, [IW24, IW], w_, label='2024', color='0.75')
ax.bar(xg + w_ / 2, [CMI24, cmi], w_, label='2023', color='0.15')
for xi, vals in zip(xg, zip([IW24, IW], [CMI24, cmi])):
    for dx, val in zip((-w_ / 2, w_ / 2), vals):
        ax.annotate('%.4f' % val, (xi + dx, val), textcoords='offset points',
                    xytext=(0, 3), ha='center', fontsize=8, color='0.25')
ax.set_xticks(xg)
ax.set_xticklabels(['边缘互信息\n$I(X_t;W_{t-1})$', '条件互信息\n$I(X_t;W_{t-1}|X_{t-1})$'],
                   fontsize=9)
ax.set_ylabel('互信息 (bits)')
ax.set_ylim(0, max(IW24, IW) * 1.25)
ax.legend(frameon=False, fontsize=9)
ax.grid(True, axis='y', color='0.9', lw=0.5)
ax.set_axisbelow(True)
ax.set_title('风速信息的跨年分解', fontsize=10)

ax = axes[1]
ks = ['M2_aligned', 'M5', 'M5_shuffle']
vals = [rows_mlp[k_]['test_ce'] for k_ in ks]
labels = ['M2\n连续波高×4', 'M5\nM2+连续风速', 'M5 打乱\n样本顺序']
ax.bar(np.arange(3), vals, 0.5, color=['0.75', '0.35', '0.6'])
for x_, val in enumerate(vals):
    ax.annotate('%.4f' % val, (x_, val), textcoords='offset points',
                xytext=(0, 3), ha='center', fontsize=8, color='0.25')
ax.set_xticks(np.arange(3))
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel('测试交叉熵 (bits/小时)')
ax.set_ylim(0, max(vals) * 1.25)
ax.grid(True, axis='y', color='0.9', lw=0.5)
ax.set_axisbelow(True)
ax.set_title('连续风速的模型层检验（共同样本集）', fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, 'fig9_robustness.png'), bbox_inches='tight')
plt.close(fig)

# ---------- 输出 ----------
summary = dict(
    seed=SEED,
    y2023_wind=dict(wave_q=[float(q1w), float(q2w)],
                    wind_q=[float(wq1_23), float(wq2_23)],
                    H0=H0_23, I_x1=I1, I_x1w=I1W, I_w=IW,
                    cmi=cmi, interaction=inter,
                    test_n=len(te_pairs_x1),
                    x1=dict(ce=ce_x1, acc=acc_x1),
                    x1w=dict(ce=ce_x1w, acc=acc_x1w),
                    mbb=dict(mean=mbb_wind[0], ci95=[mbb_wind[1], mbb_wind[2]])),
    mlp=dict(mu=mu, sd=sd, mu_wind=mu_w, sd_wind=sd_w,
             n_train=len(ITR5), n_val=len(IVA5), n_test=len(ITE5),
             rows=rows_mlp,
             mbb_m5_vs_m2=dict(mean=mbb_m5[0], ci95=[mbb_m5[1], mbb_m5[2]])),
    ctw_2023=dict(n_train=len(seq23), n_full=len(seq23_full), per_symbol=ctw23,
                  kt_check=dict(kt_bits=kt, ctw0_bits=ctw0)),
)
with open(os.path.join(BASE, 'robustness_results.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
print('=' * 72)
print('Wrote robustness_results.json')
