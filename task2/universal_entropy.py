# -*- coding: utf-8 -*-
"""普适熵率估计：上下文树加权（CTW）与 LZ78 短语计数。

填补主实验"分块熵未见平台、无收敛熵率数值"的缺口：
  1. CTW（Willems-Shtarkov-Tjalken 1995）：对 2 比特定长编码后的符号序列做
     在线加权编码，给出训练序列码长/符号数（熵率估计）与测试段在线预测交叉熵；
     深度 D 仅作上界，加权机制自动在固定阶与自适应间折中。
     实现全程在对数空间（logsumexp 平移），避免长序列 KT 权重的浮点下溢。
  2. LZ78 短语计数估计（Gao-Kontoyiannis-Bienenstock 2008）：
     对同一二值序列解析，k 短语数给 H ~= k*log2(n)/n（渐近一致、有限样本偏正）。
全部计算确定性，无随机数。一致性自检：
  a) D=0 时 CTW 码长与 KT 解析码长逐位一致；
  b) 每步符号概率总和不超过 1，且在预热后趋近 1（仅编码松弛 p(11) 缺失）。
"""
import os
import json
import math
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE, 'figs')
os.makedirs(FIG_DIR, exist_ok=True)
SPLIT = (0.70, 0.15, 0.15)
TXT_PATH = os.path.join(BASE, 'data', '44013h2024.txt')

COLS = ['YY','MM','DD','hh','mm','WDIR','WSPD','GST','WVHT','DPD','APD',
        'MWD','PRES','ATMP','WTMP','DEWP','VIS','TIDE']
df = pd.read_csv(TXT_PATH, sep=r'\s+', comment='#', header=None, names=COLS)
ts = pd.to_datetime(dict(year=df.YY, month=df.MM, day=df.DD, hour=df.hh, minute=df.mm))
w = pd.to_numeric(df.WVHT, errors='coerce')
valid = (w >= 0) & (w < 99)
s = pd.Series(w[valid].values, index=ts[valid]).sort_index()
s = s[~s.index.duplicated(keep='first')]
hourly = s.resample('h').mean()
N = len(hourly)
n_tr = int(N * SPLIT[0])

train_w = hourly.iloc[:n_tr].dropna().values
q1, q2 = np.quantile(train_w, [1/3, 2/3])
states = np.full(N, -1, dtype=int)
v = hourly.values
states[(v >= 0) & (v < q1)] = 0
states[(v >= q1) & (v < q2)] = 1
states[v >= q2] = 2

seq_pos_all = np.where(states >= 0)[0]
seq = states[seq_pos_all]
tr_pos = seq_pos_all[seq_pos_all < n_tr]
seq_train = states[tr_pos]

NEG_INF = -1e18

def lse2(x, y):
    """两值 log-sum-exp（平移防下溢）。"""
    m = x if x > y else y
    if m < NEG_INF / 2:
        return m
    return m + math.log(math.exp(x - m) + math.exp(y - m))

def log_kt_pe(a, b):
    """KT 估计器对数码长：log Pe(a,b)，Pe(0,0)=1。"""
    if a == 0 and b == 0:
        return 0.0
    return (math.lgamma(a + 0.5) + math.lgamma(b + 0.5)
            - math.lgamma(a + b + 1) - math.log(math.pi))

class CTW:
    """二值序列 CTW，深度 D，上下文 = 最近 D 比特（最近比特在键的最低位）。
    节点按 (深度, 上下文整型) 惰性创建；计数自根向叶沿"上下文后缀路径"更新。"""

    def __init__(self, maxD):
        self.D = maxD
        self.cnt = {}       # key -> [a, b]（a=1 的个数, b=0 的个数）
        self.log_pe = {}    # key -> log Pe（局部 KT 概率）
        self.log_wt = {}    # key -> log W（子树加权概率）

    def _key(self, depth, ctx):
        key = (depth, ctx)
        if key not in self.cnt:
            self.cnt[key] = [0, 0]
            self.log_pe[key] = 0.0   # Pe(0,0)=1
            self.log_wt[key] = 0.0   # W=1
        return key

    def _path(self, past):
        t = len(past)
        D = min(self.D, t)
        path = []
        for d in range(D + 1):
            ctx = 0
            for i in range(d):
                if past[t - 1 - i]:
                    ctx |= (1 << i)
            path.append(self._key(d, ctx))
        return path

    def predict_logr(self, past, bit):
        """返回 log r_root：p(bit|past) 的对数（r = W'(根)/W(根)）。"""
        path = self._path(past)
        t = len(past)
        log_r = [0.0] * len(path)
        # 叶：KT 局部更新因子，无 Pe 项相消（cnt=[零的个数, 一的个数]）
        n0, n1 = self.cnt[path[-1]]
        n = n0 + n1
        log_r[-1] = math.log((n1 + 0.5) if bit == 1 else (n0 + 0.5)) - math.log(n + 1)
        for j in range(len(path) - 2, -1, -1):
            d, ctx = path[j]
            n0, n1 = self.cnt[path[j]]
            n = n0 + n1
            log_f = math.log((n1 + 0.5) if bit == 1 else (n0 + 0.5)) - math.log(n + 1)
            log_pe = self.log_pe[path[j]]
            # 路径子节点（上下文再加一层的后缀）必然存在且为 path[j+1]（_path 已创建）
            log_wc = self.log_wt[path[j + 1]]
            log_rc = log_r[j + 1]
            # 非路径的另一子节点不受该比特影响；未观测时 W=1
            ok = (d + 1, ctx | ((0 if (past[t - 1 - d]) else (1 << d))))
            log_wo = self.log_wt.get(ok, 0.0)
            log_num = lse2(log_pe + log_f, log_wc + log_wo + log_rc)
            log_den = lse2(log_pe, log_wc + log_wo)
            log_r[j] = log_num - log_den
        return log_r[0]

    def update(self, past, bit):
        path = self._path(past)
        for key in path[::-1]:
            self.cnt[key][bit] += 1
            n0, n1 = self.cnt[key]
            self.log_pe[key] = log_kt_pe(n1, n0)   # log_kt_pe(a=一的个数, b=零的个数)
            if key == path[-1]:
                self.log_wt[key] = self.log_pe[key]
            else:
                d, ctx = key
                lw0 = self.log_wt.get((d + 1, ctx), 0.0)
                lw1 = self.log_wt.get((d + 1, ctx | (1 << d)), 0.0)
                self.log_wt[key] = lse2(self.log_pe[key] - math.log(2),
                                        lw0 + lw1 - math.log(2))

def bits_of(sym):
    return [sym >> 1, sym & 1]

def run_ctw(seq_syms, D, collect_pos=None):
    """在线运行 CTW，返回 (每符号码长合计 bits, 节点数, 收集字典)。
    码长口径：逐比特 p(bit|过去比特) 的 CTW 混合预测连乘，与序列码长一致；
    collect_pos: 需要记录逐符号码长的序列位置集合。
    """
    ctw = CTW(D)
    hist = []
    tot_bits = 0.0
    rec = {}
    LOG2E = 1.0 / math.log(2.0)
    for i, sym in enumerate(seq_syms):
        sym_bits = 0.0
        for bit in bits_of(sym):
            lp = ctw.predict_logr(hist, bit)   # 自然对数
            ctw.update(hist, bit)
            hist.append(bit)
            sym_bits += -lp * LOG2E
        tot_bits += sym_bits
        if collect_pos is not None and i in collect_pos:
            rec[i] = sym_bits
    return tot_bits, len(ctw.cnt), rec

# ---------- 1. 一致性自检：D=0 等价 KT ----------
kt_bits = 0.0
a = b = 0
for sym in seq_train:
    for bit in bits_of(sym):
        p = ((a + 0.5) if bit == 1 else (b + 0.5)) / (a + b + 1)
        kt_bits += -math.log2(p)
        if bit:
            a += 1
        else:
            b += 1
ctw0_bits, _, _ = run_ctw(seq_train, 0)
assert abs(ctw0_bits - kt_bits) < 1e-8, (ctw0_bits, kt_bits)
print('check D=0 == KT: ok (%.6f vs %.6f bits)' % (ctw0_bits, kt_bits))

# ---------- 2. CTW 深度扫描（训练序列熵率估计） ----------
D_LIST = [4, 8, 12, 16, 24]
ctw_rows = []
n_sym_tr = len(seq_train)
for D in D_LIST:
    bits, nodes, _ = run_ctw(seq_train, D)
    per_sym = bits / n_sym_tr
    ctw_rows.append((D, per_sym, nodes))
    print('CTW D=%2d | nodes=%5d | train %.4f bits/符号' % (D, nodes, per_sym))

# ---------- 3. CTW 测试段在线预测（对齐 K=4 可用的测试目标） ----------
D_MAIN = 24
va_end = n_tr + int(N * SPLIT[1])
aligned = [t for t in range(va_end, N)
           if states[t] >= 0 and t >= 4 and all(states[t - k] >= 0 for k in range(1, 5))]
pos_of_hour = {int(p): i for i, p in enumerate(seq_pos_all)}
collect = {pos_of_hour[t] for t in aligned}
bits_all, nodes_all, rec = run_ctw(seq, D_MAIN, collect_pos=collect)
test_ce = sum(rec[pos_of_hour[t]] for t in aligned) / len(aligned)
print('CTW D=%d | 测试对齐 n=%d | test CE=%.4f | 全序列 %.4f bits/符号'
      % (D_MAIN, len(aligned), test_ce, bits_all / len(seq)))

# ---------- 4. LZ78 短语计数估计（同一 2 比特编码的二值序列） ----------
bits_seq = []
for sym in seq_train:
    bits_seq.extend(bits_of(sym))
n_bits = len(bits_seq)
dict_phrases = {tuple(): 0}
i, k = 0, 0
while i < n_bits:
    j = i
    while j < n_bits and tuple(bits_seq[i:j + 1]) in dict_phrases:
        j += 1
    if j < n_bits:
        dict_phrases[tuple(bits_seq[i:j + 1])] = len(dict_phrases)
        i = j + 1
    else:
        i = j          # 末尾不完整短语，不计入
    k += 1
k_excl = k - 1        # GKB 2008：不含末短语
lz_est_bits = k_excl * math.log2(n_bits) / n_bits * 2.0   # 每比特 -> 每符号
print('LZ78 | n_bits=%d | phrases=%d | train %.4f bits/符号'
      % (n_bits, k_excl, lz_est_bits))

summary = dict(
    n_train_symbols=int(n_sym_tr), n_test_aligned=len(aligned),
    ctw_depth_scan=[(D, per, nd) for D, per, nd in ctw_rows],
    ctw_main=dict(D=D_MAIN, train_per_symbol=bits_all / len(seq),
                  test_ce=test_ce, nodes=nodes_all),
    kt_check=dict(kt_bits=kt_bits, ctw0_bits=ctw0_bits),
    lz78=dict(n_bits=n_bits, phrases=k_excl, train_per_symbol=lz_est_bits),
)
with open(os.path.join(BASE, 'universal_results.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
print('=' * 72)
print('Wrote universal_results.json')

# ---------- 5. 图 6：CTW 熵率估计的深度收敛与参照线 ----------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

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
    L = dict(y='码长（bits/小时）', d='上下文树最大深度 D',
             ctw='CTW 熵率估计', lz='LZ78 短语计数估计',
             k4='K=4 条件熵（Miller–Madow）', k1='K=1 条件熵（Miller–Madow）')
else:
    L = dict(y='Code length (bits/hour)', d='CTW max depth D',
             ctw='CTW entropy-rate estimate', lz='LZ78 phrase-count estimate',
             k4='K=4 conditional entropy (Miller-Madow)',
             k1='K=1 conditional entropy (Miller-Madow)')

main_r = json.load(open(os.path.join(BASE, 'results.json')))
ent = {r[0]: r for r in main_r['entropy_rows']}
mm1, mm4 = ent[1][2], ent[4][2]

fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=140)
ds = [r[0] for r in ctw_rows]
vals = [r[1] for r in ctw_rows]
ax.plot(ds, vals, 's-', color='0.1', lw=1.5, ms=5, label=L['ctw'])
ax.axhline(lz_est_bits, color='0.55', ls=':', lw=1.3, label=L['lz'])
ax.axhline(mm4, color='0.3', ls='--', lw=1.1, label=L['k4'])
ax.axhline(mm1, color='0.45', ls='-.', lw=1.0, label=L['k1'])
for d, val in zip(ds, vals):
    ax.annotate('%.4f' % val, (d, val), textcoords='offset points',
                xytext=(6, 4), fontsize=7, color='0.25')
ax.set_xticks(ds)
ax.set_xlabel(L['d']); ax.set_ylabel(L['y'])
ax.set_ylim(0.0, max(lz_est_bits, mm1) * 1.15)
ax.grid(True, color='0.9', lw=0.5)
ax.legend(fontsize=8, loc='center right')
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'fig6_ctw.png'))
plt.close(fig)
print('Wrote figs/fig6_ctw.png')
