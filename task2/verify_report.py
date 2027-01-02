# -*- coding: utf-8 -*-
"""自动核验报告《海洋波高的可预测性分析》中引用的全部数值。

对 main.pdf 正文引用的每一个关键数值，从实验结果 JSON 中读取原始值，
按报告的四位小数舍入口径逐一比对；同时反算正文出现的派生差值与比例。
全部通过时退出码为 0，任何不一致即退出码 1。

用法：
    python verify_report.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOL = 5e-4  # 报告统一保留四位小数，比对容差 5e-4

FAILS = []
N_CHECK = 0


def ck(name, got, expect):
    """got: JSON 原始值；expect: 报告中引用的（四位小数）数值。"""
    global N_CHECK
    N_CHECK += 1
    ok = got is not None and abs(got - expect) < TOL
    if not ok:
        FAILS.append(name)
        print(f"FAIL {name}: json={got} report={expect}")
    else:
        print(f"ok   {name}: {expect}")


def ck_ratio(name, num, den, expect_pct):
    global N_CHECK
    N_CHECK += 1
    if den is None or den == 0:
        FAILS.append(name)
        print(f"FAIL {name}: denominator missing")
        return
    pct = 100.0 * num / den
    if abs(pct - expect_pct) > 0.5:
        FAILS.append(name)
        print(f"FAIL {name}: {num}/{den}={pct:.1f}% report={expect_pct}%")
    else:
        print(f"ok   {name}: {expect_pct}%")


def main():
    global N_CHECK
    main_r = json.load(open(HERE / "results.json"))
    ai = json.load(open(HERE / "ai_results.json"))
    jepa = json.load(open(HERE / "jepa_results.json"))
    up = json.load(open(HERE / "upgrade_results.json"))
    mlp = json.load(open(HERE / "upgrade_mlp_results.json"))
    ens = json.load(open(HERE / "ensemble_results.json"))
    aud = json.load(open(HERE / "audit_mlp_controls.json"))

    print("== 主表（表 2，autoref tab:main）==")
    res = main_r["results"]
    ck("K=0 val CE", res["0"]["val"][0], 1.5822)
    ck("K=0 val Acc", res["0"]["val"][1], 0.4798)
    ck("K=0 test CE", res["0"]["test"][0], 1.5814)
    ck("K=0 test Acc", res["0"]["test"][1], 0.4973)
    ck("K=1 val CE", res["1"]["val"][0], 0.4457)
    ck("K=1 test CE", res["1"]["test"][0], 0.4796)
    ck("K=1 test Acc", res["1"]["test"][1], 0.9100)
    ck("K=2 test CE", res["2"]["test"][0], 0.4739)
    ck("K=3 test CE", res["3"]["test"][0], 0.4642)
    ck("K=4 val CE", res["4"]["val"][0], 0.4225)
    ck("K=4 test CE", res["4"]["test"][0], 0.4667)
    ck("K=6 test CE", res["6"]["test"][0], 0.4777)
    ck("K=8 test CE", res["8"]["test"][0], 0.5085)
    ck("K=12 test CE", res["12"]["test"][0], 0.6100)
    ck("时间打乱 test CE", main_r["shuffle_test"][0], 1.5874)
    rm = main_r["rolling_marginal"]
    rm_ce = rm[0] if isinstance(rm, list) else rm["test_ce"]
    ck("滚动边缘 test CE", rm_ce, 1.4507)
    ck("滚动边缘 test Acc", rm[1] if isinstance(rm, list) else rm["test_acc"], 0.4243)

    print("== 熵与互信息表（表 3）==")
    ent = {r[0]: r for r in main_r["entropy_rows"]}
    for k, h, hmm, i in [(1, 0.3950, 0.3956, 1.1899), (2, 0.3847, 0.3859, 1.2002),
                         (3, 0.3772, 0.3795, 1.2077), (4, 0.3723, 0.3766, 1.2126),
                         (6, 0.3573, 0.3655, 1.2276), (8, 0.3396, 0.3508, 1.2454)]:
        ck(f"K={k} H", ent[k][1], h)
        ck(f"K={k} H_MM", ent[k][2], hmm)
        ck(f"K={k} I", ent[k][6], i)
    ck("训练集边缘熵 H0", main_r["H0"], 1.5849)
    ck("q1", main_r["q1"], 0.49)
    ck("q2", main_r["q2"], 0.87)

    print("== AEP 表（表 4）==")
    aep = {r[0]: r for r in main_r["aep"]}
    for n, nblk, mean, sd in [(12, 421, 0.4820, 0.4437), (24, 201, 0.4920, 0.3593),
                              (48, 92, 0.5039, 0.2843), (72, 57, 0.5124, 0.2412),
                              (168, 16, 0.5217, 0.1573), (336, 4, 0.4864, 0.0678)]:
        ck(f"AEP n={n} 块数", aep[n][1], nblk)
        ck(f"AEP n={n} 均值", aep[n][2], mean)
        ck(f"AEP n={n} 标准差", aep[n][3], sd)

    print("== 预测时域 ==")
    hz = {r[0]: r for r in main_r["horizon"]}
    ck("h=12 CE", hz[12][1], 1.2933)
    ck("h=24 CE", hz[24][1], 1.5301)
    ck("h=48 CE", hz[48][1], 1.6380)
    ck("h=48 Acc", hz[48][2], 0.3760)

    print("== 季度非平稳 ==")
    ver = json.load(open(HERE / "verification.json"))
    tvd = ver["offline_verified_values"]["quarterly_total_variation_distance_to_train"]
    for k in ["Q1", "Q2", "Q3", "Q4"]:
        ck(f"季度 {k} TVD", tvd[k], {"Q1": 0.281, "Q2": 0.065, "Q3": 0.2088, "Q4": 0.1888}[k])
    qh = [main_r["quarterly"][k][3] for k in main_r["quarterly"]]
    N_CHECK += 1
    if abs(min(qh) - 0.3515) > TOL or abs(max(qh) - 0.4759) > TOL:
        FAILS.append("季度一阶条件熵范围")
        print(f"FAIL 季度条件熵范围: [{min(qh):.4f},{max(qh):.4f}] vs [0.3515,0.4759]")
    else:
        print("ok   季度一阶条件熵范围 [0.3515, 0.4759]")

    print("== AI 表（表 5）==")
    d = {r["d"]: r for r in ai}
    for k, vce, tce, acc, hz_, iz in [(2, 0.4246, 0.4632, 0.9092, 1.5849, 1.1894),
                                      (4, 0.4185, 0.4591, 0.9092, 1.9005, 1.2003),
                                      (8, 0.4158, 0.4529, 0.9107, 2.4279, 1.2062)]:
        ck(f"MLP d={k} val CE", d[k]["val_ce"], vce)
        ck(f"MLP d={k} test CE", d[k]["test_ce"], tce)
        ck(f"MLP d={k} test Acc", d[k]["test_acc"], acc)
        ck(f"MLP d={k} H(Z)", d[k]["H_Z"], hz_)
        ck(f"MLP d={k} I(Z;X)", d[k]["I_Z_Y"], iz)
    ck("JEPA test CE", jepa["test_ce"], 0.4785)
    jv = ver["offline_verified_values"]["jepa_no_regularization_ablation"]
    ck("JEPA 消融 test CE", jv["test_ce"], 0.4949)
    ck("JEPA 消融 H(Z)", jv["H_Z"], 1.9028)
    ck("JEPA 消融 I(Z;X)", jv["I_Z_Y"], 1.0733)
    ck("JEPA 消融 维数标准差下界", jv["dim_std_range"][0], 0.062)
    # JEPA 带正则的 H(Z)/I(Z;X) 记录在运行日志中
    import re
    log = (HERE / "jepa_run_log.txt").read_text(encoding="utf-8")
    m = re.search(r"H\(Z\)=(\d+\.\d+) \| I\(Z;C\)=\d+\.\d+ \| I\(Z;X_t\)=(\d+\.\d+)", log)
    N_CHECK += 1
    if not m:
        FAILS.append("JEPA 日志解析")
        print("FAIL JEPA 日志解析: 未找到 H(Z)/I(Z;X_t) 行")
    else:
        ck("JEPA H(Z)", float(m.group(1)), 2.6709)
        ck("JEPA I(Z;X)", float(m.group(2)), 1.2092)
        ck_ratio("JEPA 保留比", float(m.group(2)), 1.2126, 99.72)

    print("== 对齐排行榜（表 6，n=1299）==")
    al = up["aligned"]
    ck("aligned n", al["n"], 1299)
    ck("aligned K1", al["K1"], 0.4831)
    ck("aligned K3", al["K3"], 0.4654)
    ck("aligned K4", al["K4"], 0.4667)
    ck("aligned WB_K4", al["WB_K4"], 0.4625)
    ck("aligned ABS_K4", al["ABS_K4"], 0.4642)
    ck("aligned ROLL", al["ROLL"], 0.4839)
    ck("aligned MONTH", al["MONTH"], 0.4837)

    print("== 分箱 / KSG 互信息 ==")
    bins = {e["bins"]: e for e in up["binned_mi"]}
    ck("3 箱 MI（=一阶）", bins[3]["mi_train"], 1.1899)
    ck("48 箱 plug-in MI", bins[48]["mi_train"], 2.8574)
    ck("48 箱 Miller-Madow MI", bins[48]["mi_train_mm"], 2.8059)
    ksg = {r["k"]: r for r in up["ksg_mi"]}
    ck("KSG k=5 train", ksg[5]["mi_train"], 4.3079)
    ck("KSG k=5 test", ksg[5]["mi_test"], 3.4375)
    ck_ratio("离散化保留比（vs 48 箱 MM）", 1.1899, 2.8059, 42)
    ck_ratio("离散化保留比（vs KSG k=5）", 1.1899, 4.3079, 28)

    print("== M1~M4 与消融 ==")
    rows = mlp["rows"]
    ck("M1 test CE", rows["M1"]["test_ce"], 0.4529)
    ck("M2 val CE", rows["M2"]["val_ce"], 0.2823)
    ck("M2 test CE", rows["M2"]["test_ce"], 0.257645)
    ck("M2 test Acc", rows["M2"]["test_acc"], 0.9207)
    ck("M3 test CE", rows["M3"]["test_ce"], 0.2616)
    ck("M4 test CE", rows["M4"]["test_ce"], 0.2888)
    ck("M2 仅最近 1 小时", rows.get("M2_last1", {}).get("test_ce", aud["rows"]["M2_last1"]["test_ce"]), 0.2895)
    ck("M2 去掉最近 1 小时", aud["rows"]["M2_nolast"]["test_ce"], 0.4507)
    ck("M2 打乱 test CE", aud["rows"]["M2_shuffle"]["test_ce"], 0.2555)
    ck("M2-M1 差（bootstrap mean）", aud["bootstrap"]["L48"]["mean"], -0.1953)
    N_CHECK += 1
    lo, hi = aud["bootstrap"]["L48"]["ci95"]
    if not (abs(lo - (-0.2395)) < 1e-3 and abs(hi - (-0.1506)) < 1e-3):
        FAILS.append("M2-M1 L48 置信区间")
        print(f"FAIL M2-M1 L48 CI: [{lo:.4f},{hi:.4f}] vs [-0.2395,-0.1506]")
    else:
        print("ok   M2-M1 L48 CI [-0.2395, -0.1506]")
    ck("符号翻转检验 p", aud["signflip_p"], 0.0005)
    ck("标准化 mu", mlp["mu"], 0.8851)
    ck("标准化 sigma", mlp["sd"], 0.7398)

    print("== 组合 / 校准 / 逐月 / 混淆矩阵 ==")
    ck("M2 复验 val CE", ens["m2"]["val_ce"], 0.282262)
    ck("M2 复验 test CE", ens["m2"]["test_ce"], 0.257645)
    ck("WB K=4 复验 test CE", ens["wb_k4"]["test_ce"], 0.462470)
    pb = ens["pool_best"]
    N_CHECK += 1
    if not (pb["family"] == "loglin" and abs(pb["w"] - 0.95) < 1e-9):
        FAILS.append("pool_best")
        print(f"FAIL pool_best: {pb}")
    else:
        print("ok   pool_best = loglin w=0.95")
    ck("loglin w=0.95 val CE", ens["pool_scan"]["loglin_0.95"]["val_ce"], 0.2818)
    ck("loglin w=0.95 test CE", ens["pool_scan"]["loglin_0.95"]["test_ce"], 0.2603)
    ck("组合 vs M2 逐样本差", ens["bootstrap"]["ens_vs_M2"]["L48"]["mean"], 0.0027)
    lo, hi = ens["bootstrap"]["ens_vs_M2"]["L48"]["ci95"]
    N_CHECK += 1
    if not (abs(lo - 0.0009) < 1e-3 and abs(hi - 0.0045) < 1e-3):
        FAILS.append("组合 L48 置信区间")
        print(f"FAIL 组合 L48 CI: [{lo:.4f},{hi:.4f}] vs [0.0009,0.0045]")
    else:
        print("ok   组合 vs M2 L48 CI [0.0009, 0.0045]")
    ck("温度缩放 T*", ens["temperature"]["best"]["T"], 1.45)
    ck("温度缩放后 test CE", ens["temperature"]["m2_test_ce_T"], 0.257605)
    mon = {m["month"]: m for m in ens["monthly_k1"]}
    ck("7 月 CE（全年最低）", mon[7]["ce"], 0.2976)
    ck("12 月 CE（全年最高）", mon[12]["ce"], 0.5222)
    cm = ens["confusion_m2"]["cm"]
    N_CHECK += 1
    if sum(sum(r) for r in cm) != 1299:
        FAILS.append("混淆矩阵总和")
        print("FAIL 混淆矩阵总和 != 1299")
    else:
        print("ok   混淆矩阵总和 = 1299")
    n_adj = cm[0][1] + cm[1][0] + cm[1][2] + cm[2][1]
    n_far = cm[0][2] + cm[2][0]
    N_CHECK += 1
    if n_adj != 103 or n_far != 0:
        FAILS.append("混淆矩阵相邻/跨级错判")
        print(f"FAIL 相邻错判 {n_adj}（46+57=103）、跨级 {n_far}，应为 103/0")
    else:
        print("ok   相邻错判 46+57=103，跨级 0")
    for k, v in enumerate(ens["confusion_m2"]["per_class_ce"]):
        ck(f"逐类 CE 类{k}", v, [0.3876, 0.3796, 0.1323][k])

    print("== CTW / LZ78 普适熵率估计 ==")
    uni = json.load(open(HERE / "universal_results.json"))
    scan = {r[0]: r for r in uni["ctw_depth_scan"]}
    for D, val in [(4, 0.4578), (8, 0.4490), (12, 0.4462), (16, 0.4455), (24, 0.4454)]:
        ck(f"CTW D={D} 熵率估计", scan[D][1], val)
    ck("CTW 测试 CE", uni["ctw_main"]["test_ce"], 0.5123)
    ck("LZ78 熵率估计", uni["lz78"]["train_per_symbol"], 1.2056)
    N_CHECK += 1
    kc = uni["kt_check"]
    if abs(kc["kt_bits"] - kc["ctw0_bits"]) > 1e-6:
        FAILS.append("KT 一致性自检")
        print("FAIL KT 一致性自检: %.6f vs %.6f" % (kc["kt_bits"], kc["ctw0_bits"]))
    else:
        print("ok   KT 一致性自检（D=0 与解析 KT 逐位一致）")

    print("== 风速边际信息 ==")
    wd = json.load(open(HERE / "wind_results.json"))
    wtr = wd["train"]
    ck("风速三分位 q1", wd["wind_tertiles"][0], 3.6)
    ck("风速三分位 q2", wd["wind_tertiles"][1], 5.8333)
    ck("同口径 I(X_t;X_{t-1})", wtr["I_x1"], 1.1894)
    ck("I(X_t;X_{t-1},W_{t-1})", wtr["I_x1w"], 1.2151)
    ck("I(X_t;W_{t-1})", wtr["I_w"], 0.2753)
    ck("CMI", wtr["cmi"], 0.0257)
    ck("交互信息", wtr["interaction"], -0.2496)
    wte = wd["models"]["test"]
    ck("风速 x1 test CE", wte["x1"][0], 0.4831)
    ck("风速 x1w test CE", wte["x1w"][0], 0.4493)
    ck("风速 x4w test CE", wte["x4w"][0], 0.4466)
    ck("风速 x4w test Acc", wte["x4w"][1], 0.9099)
    ck("风速 MBB mean", wd["mbb"]["mean"], 0.0339)
    lo, hi = wd["mbb"]["ci95"]
    N_CHECK += 1
    if not (abs(lo - 0.0148) < 1e-3 and abs(hi - 0.0511) < 1e-3):
        FAILS.append("风速 MBB 置信区间")
        print(f"FAIL 风速 MBB CI: [{lo:.4f},{hi:.4f}] vs [0.0148,0.0511]")
    else:
        print("ok   风速 MBB CI [0.0148, 0.0511]")

    print("== 跨年复现（2023）==")
    cy = json.load(open(HERE / "cross_year_results.json"))
    ck("2023 小时桶数", cy["y2023"]["n_bins"], 8760)
    ck("2023 有效小时", cy["y2023"]["valid"], 8723)
    ck("2023 缺失小时", cy["y2023"]["missing"], 37)
    ck("2023 三分位 q1", cy["y2023"]["q1"], 0.55)
    ck("2023 三分位 q2", cy["y2023"]["q2"], 0.895)
    for k, vals in [(0, 1.5841), (1, 0.4703), (4, 0.4544)]:
        ck(f"迁移 K={k} CE", cy["transfer_2024_to_2023"][str(k)]["ce"], vals)
    ck("迁移 K=1 Acc", cy["transfer_2024_to_2023"]["1"]["acc"], 0.9117)
    for k, vals in [(0, 1.5825), (1, 0.3939), (2, 0.3852), (3, 0.3868), (4, 0.3901), (12, 0.5343)]:
        ck(f"2023 内部 K={k} 测试 CE", cy["internal_2023"][str(k)]["test_ce"], vals)
    ck("2023 内部 K=1 Acc", cy["internal_2023"]["1"]["test_acc"], 0.9285)
    ck("2023 最佳 K", cy["best_K_2023"], 3)
    ck("2023 打乱对照 CE", cy["shuffle_2023"]["ce"], 1.6300)
    ck("2023 H0", cy["mi_2023"]["H0"], 1.5848)
    ck("2023 H1", cy["mi_2023"]["H1"], 0.4794)
    ck("2023 一阶互信息", cy["mi_2023"]["I"], 1.1054)
    pg1, pg4 = cy["paired_gap"]["1"], cy["paired_gap"]["4"]
    ck("同位差 K=1 均值", pg1["mean"], 0.0036)
    ck("同位差 K=4 均值", pg4["mean"], 0.0106)
    lo1, hi1 = pg1["ci"]
    lo4, hi4 = pg4["ci"]
    N_CHECK += 1
    if not (abs(lo1 - 0.0004) < 1e-3 and abs(hi1 - 0.0073) < 1e-3
            and abs(lo4 - 0.0056) < 1e-3 and abs(hi4 - 0.0157) < 1e-3):
        FAILS.append("跨年 MBB 置信区间")
        print(f"FAIL 跨年 MBB CI: K=1 [{lo1:.4f},{hi1:.4f}] K=4 [{lo4:.4f},{hi4:.4f}]")
    else:
        print("ok   跨年 MBB CI K=1 [0.0004,0.0073]、K=4 [0.0056,0.0157]")

    print("== 稳健性：风速跨年 / 连续风速消融 / 2023 CTW ==")
    rb = json.load(open(HERE / "robustness_results.json"))
    w23 = rb["y2023_wind"]
    ck("2023 风速三分位 q1", w23["wind_q"][0], 3.1833)
    ck("2023 风速三分位 q2", w23["wind_q"][1], 5.0500)
    ck("2023 风速 H0", w23["H0"], 1.5227)
    ck("2023 I(X;X1)", w23["I_x1"], 1.0592)
    ck("2023 I(X;W)", w23["I_w"], 0.1880)
    ck("2023 CMI", w23["cmi"], 0.0205)
    ck("2023 交互信息", w23["interaction"], -0.1676)
    ck("2023 风速 test n", w23["test_n"], 1314)
    ck("2023 x1 test CE", w23["x1"]["ce"], 0.4008)
    ck("2023 x1w test CE", w23["x1w"]["ce"], 0.3778)
    ck("2023 风速 MBB mean", w23["mbb"]["mean"], -0.0230)
    lo23, hi23 = w23["mbb"]["ci95"]
    N_CHECK += 1
    if not (abs(lo23 + 0.0369) < 1e-3 and abs(hi23 + 0.0101) < 1e-3):
        FAILS.append("2023 风速 MBB CI")
        print(f"FAIL 2023 风速 MBB CI: [{lo23:.4f},{hi23:.4f}]")
    else:
        print("ok   2023 风速 MBB CI [-0.0369, -0.0101]")
    ck_ratio("2023 风速冗余比（CMI/IW）", w23["cmi"], w23["I_w"], 10.9)
    ml = rb["mlp"]
    ck("消融 n_train", ml["n_train"], 6125)
    ck("消融 n_val", ml["n_val"], 1307)
    ck("消融 n_test", ml["n_test"], 1299)
    ck("M2_aligned test CE", ml["rows"]["M2_aligned"]["test_ce"], 0.2576)
    ck("M5 test CE", ml["rows"]["M5"]["test_ce"], 0.2511)
    ck("M5_shuffle test CE", ml["rows"]["M5_shuffle"]["test_ce"], 0.2502)
    ck("MBB M5-M2 mean", ml["mbb_m5_vs_m2"]["mean"], -0.0065)
    lo5, hi5 = ml["mbb_m5_vs_m2"]["ci95"]
    N_CHECK += 1
    if not (abs(lo5 + 0.0158) < 1e-3 and abs(hi5 - 0.0021) < 1e-3):
        FAILS.append("M5 MBB CI")
        print(f"FAIL M5 MBB CI: [{lo5:.4f},{hi5:.4f}]")
    else:
        print("ok   M5-M2 MBB CI [-0.0158, +0.0021]")
    c23 = rb["ctw_2023"]
    ck("2023 CTW D=16 训练段", c23["per_symbol"]["16"]["train_per_symbol"], 0.5314)
    ck("2023 CTW D=24 训练段", c23["per_symbol"]["24"]["train_per_symbol"], 0.5288)
    ck("2023 CTW D=24 全年", c23["per_symbol"]["24"]["full_per_symbol"], 0.5073)
    N_CHECK += 1
    kc23 = c23["kt_check"]
    if abs(kc23["kt_bits"] - kc23["ctw0_bits"]) > 1e-6:
        FAILS.append("2023 KT 一致性自检")
        print("FAIL 2023 KT 自检")
    else:
        print("ok   2023 KT 一致性自检")

    print("== 派生差值反算（正文引用）==")
    ck("1.1018 = 1.5814-0.4796", res["0"]["test"][0] - res["1"]["test"][0], 1.1018)
    ck("0.1307 = 1.5814-1.4507", res["0"]["test"][0] - rm_ce, 0.1307)
    ck("0.0154 = 0.4796-0.4642", res["1"]["test"][0] - res["3"]["test"][0], 0.0154)
    ck("0.0042 = 0.4667-0.4625", al["K4"] - al["WB_K4"], 0.0042)
    ck("0.1953 = 0.4529-0.2576", rows["M1"]["test_ce"] - rows["M2"]["test_ce"], 0.1953)
    ck("0.2246 = 0.5222-0.2976", mon[12]["ce"] - mon[7]["ce"], 0.2246)
    ck("0.0138 = 0.4667-0.4529", al["K4"] - rows["M1"]["test_ce"], 0.0138)
    izj = jepa.get("probe_I_ZX") or jepa.get("probe_i_zx") or jepa.get("I_ZX")
    if izj is not None:
        ck("JEPA I(Z;X)", izj, 1.2092)
        ck_ratio("JEPA 保留比", izj, 1.2126, 99.72)
    else:
        print("note  JEPA I(Z;X) 已在运行日志段核验，此处跳过")
    ck("0.1359 = 1.2092-1.0733", 1.2092 - jv["I_Z_Y"], 0.1359)
    ck("0.0034 = 1.2126-1.2092", 1.2126 - 1.2092, 0.0034)
    ck("0.0339 = 0.4831-0.4493", wte["x1"][0] - wte["x1w"][0], 0.0339)
    ck("0.0257 = 1.2151-1.1894", wtr["I_x1w"] - wtr["I_x1"], 0.0257)
    ent4mm = ent[4][2]
    ck("0.0688 = 0.4454-0.3766", scan[24][1] - ent4mm, 0.0688)
    ck_ratio("风速信息保留比（CMI/IW）", wtr["cmi"], wtr["I_w"], 9.3)
    ck("0.0845 = 1.1899-1.1054", 1.1899 - cy["mi_2023"]["I"], 0.0845)
    ck("0.0230 = 0.4008-0.3778", w23["x1"]["ce"] - w23["x1w"]["ce"], 0.0230)
    ck("0.0065 = 0.2576-0.2511", ml["rows"]["M2_aligned"]["test_ce"] - ml["rows"]["M5"]["test_ce"], 0.0065)
    ck("0.0834 = 0.5288-0.4454", 0.5288 - 0.4454, 0.0834)
    ck("0.0653 = 0.5288-0.4635", 0.5288 - (w23["H0"] - w23["I_x1"]), 0.0653)

    # ---------- 跨站泛化（46006，§7.7） ----------
    print("== 跨站泛化（46006）==")
    cs = json.load(open(HERE / "cross_station_results.json", encoding="utf-8"))
    st46 = cs["station_46006"]
    ck("46006 小时箱", st46["n_bins"], 8784)
    ck("46006 有效箱", st46["valid"], 8776)
    ck("46006 缺失箱", st46["missing"], 8)
    ck("46006 训练三分位 q1", st46["q1"], 1.5900)
    ck("46006 训练三分位 q2", st46["q2"], 2.7200)
    ci46 = cs["internal_46006"]
    ck("46006 K=0 test CE", ci46["0"]["test_ce"], 1.5792)
    ck("46006 K=1 test CE", ci46["1"]["test_ce"], 0.3214)
    ck("46006 K=3 test CE", ci46["3"]["test_ce"], 0.2404)
    ck("46006 K=4 test CE", ci46["4"]["test_ce"], 0.2356)
    ck("46006 K=4 val CE", ci46["4"]["val_ce"], 0.4245)
    ck("46006 K=6 test CE", ci46["6"]["test_ce"], 0.2539)
    ck("46006 K=8 test CE", ci46["8"]["test_ce"], 0.2775)
    ck("46006 K=12 test CE", ci46["12"]["test_ce"], 0.3208)
    ck("46006 一阶互信息", cs["mi_46006"]["I"], 1.2685)
    ck("46006 打乱对照", cs["shuffle_46006"]["ce"], 1.4330)
    ck("46006 最优 K", float(cs["best_K_46006"]), 4)
    ck("46006 在 44013 阈值下边缘熵", cs["edge_entropy_46006_under_44013_thresholds"], 0.0590)
    N_CHECK += 1
    _share2 = cs["class_share_46006_under_44013_thresholds"][2] * 100
    if abs(_share2 - 99.32) > 0.01:
        FAILS.append("46006 类 2 基率（44013 阈值）")
        print(f"FAIL 46006 类 2 基率: {_share2}")
    else:
        print("ok   46006 类 2 基率（44013 阈值）: 99.32%")
    tr46 = cs["zero_adapt_transfer"]
    ck("46006 零适配 K=1 CE", tr46["1"]["ce"], 0.0763)
    ck("46006 零适配 K=4 CE", tr46["4"]["ce"], 0.0566)
    ck("46006 零适配 K=4 acc", tr46["4"]["acc"], 0.9977)
    pg = cs["paired_gap_44013_thresholds"]
    ck("跨站配对差 K=1 mean", pg["1"]["mean"], 0.0643)
    ck("跨站配对差 K=4 mean", pg["4"]["mean"], 0.0447)
    ck("跨站配对差 K=1 transfer CE", pg["1"]["transfer_ce"], 0.0667)
    ck("跨站配对差 K=4 transfer CE", pg["4"]["transfer_ce"], 0.0466)
    ck("跨站配对差 K=1 local CE", pg["1"]["local_ce"], 0.0024)
    ck("跨站配对差 K=4 local CE", pg["4"]["local_ce"], 0.0019)
    ck("跨站配对差 K=0 mean", pg["0"]["mean"], 1.5621)

    print()
    print(f"共 {N_CHECK} 项核验，{'全部通过' if not FAILS else '失败 ' + str(len(FAILS)) + ' 项: ' + ', '.join(FAILS)}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
