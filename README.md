# 海洋波高可预测性的信息论分析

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

负面结果均有对照支撑：滚动/月份条件自适应未优于静态高阶模型；两路概率组合与温度缩放
校准无增益；逐月剖面显示 12 月为全年最难预测月份（月际 CE 极差 0.2246 bits）。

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
  data/44013h2024.txt.gz 原始数据（SHA-256 见报告 §2）
```

## 复现

- 环境：Python 3.13.14，依赖见 `task2/requirements.txt`（numpy 2.5.5 / pandas 3.1.1 / matplotlib 3.11.2 / scipy 1.18.1，仅 CPU）
- **一键复现**：`cd task2 && python run_all.py`
  按依赖顺序运行全部 8 个实验脚本（约 10 分钟），随后将 7 个结果 JSON
  与 `_baseline/` 快照逐位比对，任何不一致即报错退出。
  加 `--check` 可只做比对、不重跑。
- 随机种子统一为 20241231；当前快照下全部结果重跑逐位一致
- 报告编译：`xelatex → bibtex → xelatex ×2`

数据来自 NOAA 国家浮标数据中心（公共领域）。
