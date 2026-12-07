"""从 UCI 获取两份数据并原子保存。默认复用已验证的本地原始 ZIP。"""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_source import ARCHIVE_NAME, PAPER_TABLE, UCI_URL, read_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="重新从 UCI 下载并核验，然后替换本地副本")
    args = parser.parse_args()
    destination = ROOT / "data" / "raw" / ARCHIVE_NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not args.refresh:
        payload = destination.read_bytes()
        read_archive(payload)
        print(f"已验证本地 UCI 原始包：{destination.relative_to(ROOT)}")
    else:
        try:
            request = Request(UCI_URL, headers={"User-Agent": "Challenger-course-replication/1.0"})
            with urlopen(request, timeout=30) as reply:
                payload = reply.read()
            read_archive(payload)
        except (OSError, URLError, ValueError) as exc:
            print(f"UCI 下载或校验未完成：{exc}", file=sys.stderr)
            print(f"可手动从 {UCI_URL} 下载为 {destination.relative_to(ROOT)}。", file=sys.stderr)
            print(f"备用来源：论文表 1（{PAPER_TABLE}），转录已随附在 data/reference/。", file=sys.stderr)
            print("若没有 UCI 包，Notebook 会明确标注使用表 1，并跳过独立数据源对照。", file=sys.stderr)
            return 1
        temporary = None
        try:
            with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(payload)
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        print(f"UCI 原始包已保存：{destination.relative_to(ROOT)}")
    print(f"SHA-256：{sha256(payload).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
