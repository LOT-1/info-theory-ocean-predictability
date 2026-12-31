# -*- coding: utf-8 -*-
"""一键复现全部实验：按依赖顺序运行 8 个脚本，并与基线快照逐位比对。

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

    if not BASELINE.is_dir():
        print("[warn] 无 _baseline 快照，跳过比对", flush=True)
        return
    all_ok = True
    for name in JSON_NAMES:
        base = BASELINE / name
        cur = HERE / name
        if not base.is_file() or not cur.is_file():
            print(f"[warn] {name} 缺文件，跳过", flush=True)
            all_ok = False
            continue
        a = json.dumps(json.load(base.open(encoding="utf-8")), sort_keys=True)
        b = json.dumps(json.load(cur.open(encoding="utf-8")), sort_keys=True)
        ok = a == b
        all_ok &= ok
        print(f"[{'一致' if ok else '不一致'}] {name}", flush=True)
    if all_ok:
        print("\n全部结果 JSON 与基线逐位一致：可复现性成立。", flush=True)
    else:
        print("\n存在不一致项，请检查。", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    if "--check" not in sys.argv:
        run_scripts()
    compare()
