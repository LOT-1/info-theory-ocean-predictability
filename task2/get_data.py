# -*- coding: utf-8 -*-
"""下载并校验实验数据（NDBC 44013 站 2024 年逐小时标准气象记录）。

从 NOAA NDBC 官方历史档下载 44013h2024.txt.gz，校验 SHA-256 与报告一致，
然后解压到 data/44013h2024.txt。数据为美国政府公共领域，无版权限制。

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

URL = "https://www.ndbc.noaa.gov/data/historical/stdmet/44013h2024.txt.gz"
EXPECT_SHA256 = "0a1fe23e42e9ae50d40ad6cc0f79c6646f4ebedfde34111e3251b74bb73c998a"
HERE = Path(__file__).resolve().parent
GZ = HERE / "data" / "44013h2024.txt.gz"
TXT = HERE / "data" / "44013h2024.txt"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    check_only = "--check" in sys.argv
    if GZ.exists():
        got = sha256(GZ)
        if got == EXPECT_SHA256:
            print(f"ok   {GZ.name} SHA-256 与报告一致")
        else:
            print(f"FAIL {GZ.name} SHA-256 不一致：got {got}")
            return 1
    elif check_only:
        print(f"FAIL {GZ.name} 不存在")
        return 1
    else:
        print(f"下载 {URL} ...")
        GZ.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, GZ)
        got = sha256(GZ)
        if got != EXPECT_SHA256:
            print(f"FAIL 下载文件 SHA-256 不一致：got {got}")
            return 1
        print(f"ok   下载完成且 SHA-256 与报告一致")
    with gzip.open(GZ, "rb") as f_in, open(TXT, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    print(f"ok   解压 -> {TXT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
