"""读取 UCI 的原始 ZIP；同一解析器供下载脚本和 Notebook 使用。"""

from io import BytesIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile


ARCHIVE_NAME = "uci_challenger.zip"
UCI_URL = (
    "https://archive.ics.uci.edu/static/public/92/"
    "challenger+usa+space+shuttle+o+ring.zip"
)
PAPER_TABLE = "https://www.sfu.ca/~joanh/stat475-675/DalalEtAl_JASA1989.pdf#page=6"
FILES = {
    "distress": "o-ring-erosion-or-blowby.data",
    "erosion": "o-ring-erosion-only.data",
}
COLUMNS = ["n_rings", "count", "temp_f", "pressure_psi", "order"]


def read_archive(payload):
    """返回两份文件的五列整数记录。检查结构，保留观测原值与原始顺序。"""
    tables = {}
    try:
        with ZipFile(BytesIO(payload)) as archive:
            for outcome, basename in FILES.items():
                members = [m for m in archive.namelist() if PurePosixPath(m).name == basename]
                if len(members) != 1:
                    raise ValueError(f"ZIP 应包含唯一的 {basename}，实际找到 {len(members)} 份。")
                contents = archive.read(members[0]).decode("utf-8")
                rows = []
                for lineno, line in enumerate(contents.splitlines(), start=1):
                    if not line.strip():
                        continue
                    values = line.split()
                    if len(values) != len(COLUMNS):
                        raise ValueError(f"{basename} 第 {lineno} 行应有五列。")
                    row = tuple(int(value) for value in values)
                    if row[0] <= 0 or not 0 <= row[1] <= row[0]:
                        raise ValueError(f"{basename} 第 {lineno} 行的分母或损伤数无效。")
                    rows.append(row)
                if sorted(row[-1] for row in rows) != list(range(1, 24)):
                    raise ValueError(f"{basename} 的航次序号应为 1 至 23，每个出现一次。")
                tables[outcome] = rows
    except BadZipFile as exc:
        raise ValueError("UCI 数据包不是完整的 ZIP 文件，请重新下载。") from exc
    return tables
