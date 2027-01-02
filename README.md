# 海洋波高可预测性的信息论分析

[![Reproducibility CI](https://github.com/LOT-1/info-theory-ocean-predictability/actions/workflows/ci.yml/badge.svg)](https://github.com/LOT-1/info-theory-ocean-predictability/actions/workflows/ci.yml)

上海大学《信息论》课程期末报告（第二题："海洋世界的未来有多难预测"）。

以 NOAA NDBC 44013 浮标 2024 年逐小时有效波高（WVHT）为对象，用条件熵、交叉熵、
互信息、Miller–Madow 校正、渐近等分性（AEP）与数据处理不等式，量化三类海况的可预测性
及其来源，并以监督 MLP 与 JEPA 式自监督表征预测作对照（全部实验仅用 CPU）。

## 主要结果

| 模型 | 测试 CE（bits/小时） | 说明 |
|---|---|---|
| 边缘分布 K=0 | 1.5814 | 无信息基线 |
| 一阶马尔可夫 K=1 | 0.4796 | 增益几乎全部来自一阶依赖 |
| Witten–Bell 回溯退避 K=4 | 0.4625 | MBB 显著 |
| JEPA 最小实现 + 线性探针 | 0.4785 | 保留历史互信息 99.72%，未优于监督模型 |
| 连续输入 MLP（M2） | 0.2576 | 打乱样本顺序后 0.2555：增益来自静态幅度信息 |
| 四阶 + 前一小时风速 | 0.4466 | 风速信息约 91% 与波高一阶依赖冗余（CMI 0.0257 bits） |
| CTW 普适预测器（D=24，在线） | 0.5123 | 混合冗余的代价；训练熵率估计收敛于 0.4454 bits/小时 |
| 2024 模型迁移 2023 全年（K=1） | 0.4703 | 同位配对差仅 0.0036 bits（2023 年自训 0.3939，年际更易预测） |
| 连续风速消融（M5 vs M2） | 0.2511 | 增益 0.0065 bits 不显著（CI 含 0）：三分类 CMI 的量级判断在连续口径下成立 |
| 跨站泛化（太平洋 46006，自训 K=4） | 0.2356 | 一阶主导/四阶内饱和跨海域复现；零适配迁移"低 CE"是类别失配致边缘熵塌缩至 0.059 bits 的假象 |

负面结果均有对照支撑：滚动/月份条件自适应未优于静态高阶模型；两路概率组合与温度缩放
校准无增益；LZ78 短语计数熵率估计 1.2056 bits/小时明显偏正（有限样本偏差主导）；
逐月剖面显示 12 月为全年最难预测月份（月际 CE 极差 0.2246 bits）；
跨年复现（2023 年同站）确认一阶主导结构、打乱对照与四阶内饱和，迁移损失不足 0.011 bits；
跨站泛化（太平洋 46006）确认结构性结论跨海域成立（一阶互信息 1.2685 bits），但模型参数与类别定义不可跨站迁移；
风速冗余结论跨年成立（2023 年 CMI 0.0205 bits，约 89%），2023 年熵率区间 [0.4635, 0.5288]
与 2024 年 [0.3766, 0.4454] 不重叠——熵率存在真实年际差异，宜以区间报告。

## 仓库结构

```
report/    课程报告（main.pdf、LaTeX 源文件、图表）
task2/     全部实验代码、结果 JSON、运行日志与基线快照
  experiment.py          主对照：K=0~12 计数表、时间打乱、滚动边缘、季度、AEP、时域
  core_repro.py          核心数值独立复现
  ai_experiment.py       监督瓶颈 MLP（d=2/4/8）
  jepa_experiment.py     JEPA 最小实现（EMA 目标编码器 + stop-gradient + VICReg 正则）
  upgrade_experiment.py  Witten–Bell/绝对折扣回溯退避、滚动/月份自适应、分箱与 KSG 互信息、MBB
  upgrade_mlp.py         连续输入信息集替换（M1~M4）
  audit_mlp_controls.py  M2 时间打乱对照与输入消融
  upgrade_ensemble.py    信息源组合、温度缩放、逐月剖面、混淆矩阵
  universal_entropy.py   CTW 与 LZ78 普适熵率估计（对数空间实现，KT 自检）
  wind_experiment.py     风速条件互信息与计数表对照（WSPD 字段）
  cross_year_experiment.py  2023 年跨年复现与迁移评估（MBB 配对差）
  robustness_experiment.py  风速跨年分解、连续风速消融 M5、2023 年 CTW
  cross_station_experiment.py  太平洋 46006 跨站泛化与零适配迁移诊断
  get_data.py            数据下载与 SHA-256 校验（--check 只校验）
  verify_report.py       自动核对报告引用的全部数值（251 项）
  run_all.py             一键复现：顺序跑 13 个脚本并与基线容差比对
  data/44013h2024.txt.gz 原始数据（SHA-256 见报告 §2）
```

## 复现

- 环境：Python 3.13.14，依赖见 `task2/requirements.txt`（numpy 2.5.5 / pandas 3.1.1 / matplotlib 3.11.2 / scipy 1.18.1，仅 CPU）
- **一键复现**：`cd task2 && python run_all.py`
  按依赖顺序运行全部 13 个实验脚本（约 10 分钟），随后将 12 个结果 JSON
  与 `_baseline/` 快照做数值比对（容差 1e-6，覆盖跨平台浮点尾数噪声），
  任何超出容差的不一致即报错退出。
  加 `--check` 可只做比对、不重跑。
- **报告数值核验**：`cd task2 && python verify_report.py`
  自动核对报告正文与全部表格引用的 251 个数值及其派生差值，全部通过时退出码 0。
- **从零取数**：`cd task2 && python get_data.py`（从 NDBC 官方档下载并校验 SHA-256 后解压）
- 随机种子统一为 20241231；当前快照下全部结果重跑逐位一致
- 每次推送到 main 均由 GitHub Actions 自动执行完整复现链（数据校验 → 全量重跑 → 报告数值核验），见顶部徽章
- 报告编译：`xelatex → bibtex → xelatex ×2`

数据来自 NOAA 国家浮标数据中心（公共领域）。
