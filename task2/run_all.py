# -*- coding: utf-8 -*-
"""一键复现全部实验：按依赖顺序运行 13 个脚本，并与基线快照做容差比对。

用法：
    python run_all.py            # 全量重跑 + 比对
    python run_all.py --check    # 只比对现有 JSON 与基线，不重跑
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE / "_baseline"
JSON_NAMES = [
    "results.json",
    "ai_results.json",
    "jepa_results.json",
    "upgrade_results.json",
    "upgrade_mlp_results.json",
    "audit_mlp_controls.json",
    "ensemble_results.json",
    "universal_results.json",
    "wind_results.json",
    "cross_year_results.json",
    "robustness_results.json",
    "cross_station_results.json",
]
SCRIPTS = [
    "experiment.py",          # 主对照：K=0~12、打乱、滚动边缘、季度、AEP、时域
    "core_repro.py",          # 核心数值独立复现
    "ai_experiment.py",       # 监督瓶颈 MLP d=2/4/8
    "jepa_experiment.py",     # JEPA 最小实现
    "upgrade_experiment.py",  # 回溯退避、季节自适应、分箱/KSG 互信息、MBB
    "upgrade_mlp.py",         # 连续输入信息集替换 M1~M4
    "audit_mlp_controls.py",  # M2 打乱对照与输入消融
    "upgrade_ensemble.py",    # 组合、温度缩放、逐月剖面、混淆矩阵
    "universal_entropy.py",   # CTW 与 LZ78 普适熵率估计
    "wind_experiment.py",     # 风速条件互信息与模型对照
    "cross_year_experiment.py",  # 2023 年跨年复现与迁移评估
    "robustness_experiment.py",  # 风速跨年分解、连续风速消融、2023 CTW
    "cross_station_experiment.py",  # 46006 跨站泛化：结构复现与零适配迁移
]


def run_scripts():
    for name in SCRIPTS:
        t0 = time.time()
        print(f"[run] {name} ...", flush=True)
        r = subprocess.run([sys.executable, name], cwd=HERE)
        if r.returncode != 0:
            print(f"[FAIL] {name} 退出码 {r.returncode}", flush=True)
            sys.exit(1)
        print(f"[ok ] {name}  ({time.time() - t0:.1f}s)", flush=True)


def compare():
    import json

    TOL = 1e-6  # 跨平台（Windows/Linux BLAS）浮点尾数噪声远小于此；真正的数值错误会在 1e-3 量级

    if not BASELINE.is_dir():
        print("[warn] 无 _baseline 快照，跳过比对", flush=True)
        return

    def diff(a, b, path, worst):
        """返回差异列表；worst 记录 (最大绝对差, 路径)。"""
        out = []
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a or k not in b:
                    out.append(f"{path}.{k}: 仅一侧存在")
                else:
                    out += diff(a[k], b[k], f"{path}.{k}", worst)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                out.append(f"{path}: 长度 {len(a)} vs {len(b)}")
            else:
                for i, (x, y) in enumerate(zip(a, b)):
                    out += diff(x, y, f"{path}[{i}]", worst)
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            d = abs(a - b)
            if d > worst[0]:
                worst[0], worst[1] = d, path
            if d > TOL:
                out.append(f"{path}: {a} vs {b} (diff {d:.3g})")
        elif a != b:
            out.append(f"{path}: {a!r} vs {b!r}")
        return out

    all_ok = True
    for name in JSON_NAMES:
        base = BASELINE / name
        cur = HERE / name
        if not base.is_file() or not cur.is_file():
            print(f"[warn] {name} 缺文件，跳过", flush=True)
            all_ok = False
            continue
        worst = [0.0, ""]
        diffs = diff(json.load(base.open(encoding="utf-8")),
                     json.load(cur.open(encoding="utf-8")), "$", worst)
        ok = not diffs
        all_ok &= ok
        tag = "一致" if ok else f"不一致（{len(diffs)} 项）"
        extra = "" if ok else "；示例: " + "; ".join(diffs[:3])
        print(f"[{tag}] {name}  最大偏差 {worst[0]:.2g} @ {worst[1]}{extra}", flush=True)
    if all_ok:
        print(f"\n全部结果 JSON 与基线一致（容差 {TOL:g}）：可复现性成立。", flush=True)
    else:
        print("\n存在不一致项，请检查。", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    if "--check" not in sys.argv:
        run_scripts()
    compare()
