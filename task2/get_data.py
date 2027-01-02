# -*- coding: utf-8 -*-
"""下载并校验实验数据（NDBC 44013 站 2024/2023 年与 46006 站 2024 年记录）。

从 NOAA NDBC 官方历史档下载 44013h2024.txt.gz、44013h2023.txt.gz 与
46006h2024.txt.gz，校验 SHA-256 与报告一致，然后解压到 data/ 下。
数据为美国政府公共领域，无版权限制。

用法：
    python get_data.py            # 下载（若已存在且哈希一致则跳过）
    python get_data.py --check    # 只校验现有文件哈希，不联网
"""
import gzip
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

FILES = {
    "44013h2024.txt.gz": {
        "url": "https://www.ndbc.noaa.gov/data/historical/stdmet/44013h2024.txt.gz",
        "sha256": "0a1fe23e42e9ae50d40ad6cc0f79c6646f4ebedfde34111e3251b74bb73c998a",
    },
    "44013h2023.txt.gz": {
        "url": "https://www.ndbc.noaa.gov/data/historical/stdmet/44013h2023.txt.gz",
        "sha256": "fb7ce1cc21b4dc718ec6500eacb7ad5153ec0b4a50434ae1cfb1815e12c68cd8",
    },
    "46006h2024.txt.gz": {
        "url": "https://www.ndbc.noaa.gov/data/historical/stdmet/46006h2024.txt.gz",
        "sha256": "67c1528ad560d868fce81fce9fa617238873d8faaacbd9428a1da93fa325c57a",
    },
}
HERE = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    check_only = "--check" in sys.argv
    rc = 0
    for name, spec in FILES.items():
        gz = HERE / "data" / name
        txt = HERE / "data" / name.replace(".txt.gz", ".txt")
        if gz.exists():
            got = sha256(gz)
            if got == spec["sha256"]:
                print(f"ok   {gz.name} SHA-256 与报告一致")
            else:
                print(f"FAIL {gz.name} SHA-256 不一致：got {got}")
                rc = 1
                continue
        elif check_only:
            print(f"FAIL {gz.name} 不存在")
            rc = 1
            continue
        else:
            print(f"下载 {spec['url']} ...")
            gz.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(spec["url"], gz)
            got = sha256(gz)
            if got != spec["sha256"]:
                print(f"FAIL 下载文件 SHA-256 不一致：got {got}")
                rc = 1
                continue
            print(f"ok   下载完成且 SHA-256 与报告一致")
        with gzip.open(gz, "rb") as f_in, open(txt, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        print(f"ok   解压 -> {txt.name}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
