"""组装与核验课程项目。请在包含 notebooks/analysis.ipynb 的项目根目录运行。"""

import argparse
import base64
import csv
import hashlib
import math
import re
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import jupytext
import nbformat


PROJECT = "3023210141-term-paper"
SUBMIT = "3023210141-谢珅"
RAW_SHA = "efacde5516fd5d9c7ffb84332b34bdcd787f3a4a91b1e42e11fb2dcee05ded2a"
NEW_FILES = (
    "README.md", "requirements.txt", "LICENSE", ".gitignore", "data/README.md",
    "report/main.tex", "scripts/package_project.py",
)
ORIGINALS = (
    "data/raw/uci_challenger.zip", "data/reference/table1_field.csv", "data/download_data.py",
    "src/data_source.py", "src/replication.py", "notebooks/analysis.ipynb",
)
FIGURES = (
    "fig01_eda_distributions", "fig02_eda_zero_incidents", "fig03_model_comparison",
    "fig04_bootstrap_mean", "fig05_influence", "fig06_link_sensitivity", "fig07_exact_permutation",
)
TABLES = (
    "flights_clean", "source_discrepancies", "eda_description", "eda_pressure", "eda_frequency",
    "model_comparison", "odds_ratios", "likelihood_ratio_tests", "fitted_curves",
    "bootstrap_curve", "bootstrap_diagnostics", "leave_one_out", "influence_curves",
    "erosion_model_comparison", "engineering_risk_check", "replication_comparison",
    "stage4_link_curves", "stage4_link_targets", "stage4_link_contrasts", "stage4_link_fits",
    "stage4_permutation_layers", "stage4_permutation_result", "stage4_permutation_null",
)
RESULTS = [f"data/processed/{name}.csv" for name in TABLES]
RESULTS += [f"data/processed/stage{stage}_results.txt" for stage in (3, 4)]
PLOTS = [f"figures/{stem}.{ext}" for stem in FIGURES for ext in ("png", "pdf")]
BLOCKS = re.compile(r"^% stage5-file: ([^\n]+)\n\\begin\{RepoFile\}\n(.*?)^\\end\{RepoFile\}$", re.M | re.S)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data, *, backup=False):
    """在同目录写完再替换，重复运行不改写相同内容。需要时保存原有文件。"""
    if path.exists():
        previous = path.read_bytes()
        if previous == data:
            return
        if backup:
            copy = Path("work/stage5/backups") / digest(previous)[:12] / path
            copy.parent.mkdir(parents=True, exist_ok=True)
            if not copy.exists():
                copy.write_bytes(previous)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def check_png(path):
    """读取 PNG 的物理像素密度。Matplotlib 写出的 300 dpi 四舍五入后为 11811 像素/米。"""
    with path.open("rb") as stream:
        if stream.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"PNG 文件头不符：{path}")
        while len(header := stream.read(8)) == 8:
            size, tag = struct.unpack(">I4s", header)
            if tag == b"pHYs" and size == 9:
                x, y, unit = struct.unpack(">IIB", stream.read(9))
                if unit == 1 and abs(x*0.0254-300) < 1 and abs(y*0.0254-300) < 1:
                    return
                break
            if tag in (b"IDAT", b"IEND"):
                break
            stream.seek(size + 4, 1)
    raise ValueError(f"PNG 未核对到 300 dpi：{path}")


def check_pdf(path):
    with path.open("rb") as stream:
        if stream.read(5) != b"%PDF-":
            raise ValueError(f"PDF 文件头不符：{path}")
        stream.seek(max(0, path.stat().st_size - 2048))
        if b"%%EOF" not in stream.read():
            raise ValueError(f"PDF 末尾不完整：{path}")


def snapshot_inputs():
    """验证用户现有的模型输出，不重新拟合、不重绘。"""
    missing = [p for p in [*ORIGINALS, *RESULTS, *PLOTS] if not Path(p).is_file() or not Path(p).stat().st_size]
    if missing:
        raise ValueError("缺少下列实际运行产物。请核对当前目录，必要时运行已通过的第 3、4 阶段 Notebook：\n"
                         + "\n".join(missing))
    if digest(Path(ORIGINALS[0]).read_bytes()) != RAW_SHA:
        raise ValueError("原始 ZIP 的 SHA-256 与本次已确认的 SHA-256 不同，请核对所选运行目录和数据来源。")
    for rel in PLOTS:
        path = Path(rel)
        (check_png if path.suffix == ".png" else check_pdf)(path)

    with Path("data/processed/stage4_permutation_result.csv").open(encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    total, right, both = (int(row[k]) for k in ("total_assignments", "right_tail", "two_tails"))
    counts_ok = (total, right, both) == (450450, 8326, 12098)
    probabilities_ok = (math.isclose(float(row["p_one_sided"]), right / total) and
                        math.isclose(float(row["p_two_sided"]), both / total)) if total > 0 else False
    if not (counts_ok and probabilities_ok):
        raise ValueError("置换结果与已确认的运行版本不一致，请核对原始 CSV 及回传文本。")
    notebook = nbformat.reads(Path("notebooks/analysis.ipynb").read_text(encoding="utf-8-sig"), as_version=4)
    nbformat.validate(notebook)
    run_code = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
    if "stage4_results.txt" not in run_code or "stage3_results.txt" not in run_code:
        raise ValueError("请选择包含前四阶段代码的主 Notebook。")
    return notebook


NOTES = {
    "环境": "本地使用官方 Python 3.13.17，随机种子为 42，完整软件版本见阶段 3 输出 A。",
    "数据": "UCI 两份文件均通过 23 个航次的逐项核对。51-C 有 2 个受损主圈。61-A 在 75°F 有 2 个主圈窜漏，按仅烧蚀口径计 0，是两版本唯一计数不同的航次。",
    "EDA": "图 1–2 中，零损伤航次有 16 次。有损伤的航次占 7/23（30.4%），受损主圈占 9/138（6.5%）。保留全部航次才能得到可解释的分母。",
    "模型": "第 3 节列出的系数与偏差在印刷精度内一致。每降温 10°F，主圈损伤优势比为 3.17724（95% CI 1.2641–7.98577），温度项 p=0.0131856。控制压力后为 2.67237（1.10864–6.44178），加入压力的 p=0.21452。",
    "图 3": "31°F 时分组二项模型与航次级模型换算出的期望数分别为 4.90665 和 4.37736 个，与原文图 4 的约 4–5 个一致。在 60°F 相应预测为 0.814468、1.24645 个。",
    "Bootstrap": "2,000 次重拟合均得到有限解。30°F 均值的逐点 90% 区间为 [1.02112, 5.93255] 个，与原文图 5 的约 [1, 6] 相符。31°F 与 60°F 的区间分别为 [0.988539, 5.91727] 和 [0.343572, 1.33012]。",
    "影响诊断": "61-A 的绝对标准化影响度为 4.22418，排名第一。删除后温度斜率由 −0.115601 变为 −0.176805/°F。主分析保留这次高温窜漏的实测记录。",
    "工程推导": "仅烧蚀模型的压力系数本地为 0.00258459/psi，原文为 0.0024/psi，差异超过舍入范围，原因未确定。31°F 和 60°F 的航次失效风险下界估计按论文显示系数为 0.131179、0.0185022，按本地重估系数为 0.131278、0.0189048。工程条件比例与假设沿用原文。",
    "回传": "解读依据作者实际回传的阶段 3 A–I 输出。完整运行文本见 data/processed/stage3_results.txt。",
    "模型改进": "在 60°F，Logit 与 Probit 分别预测 0.814468 和 0.820048 个受损主圈。在 31°F，两者分别为 4.90665 和 4.17839 个，差值（Probit 减 Logit）为 −0.728252 个。逐点 95% 均值区间分别为 [0.957609, 5.94395] 和 [0.72934, 5.91559]。两模型的 AIC 接近，样本外具体数量对链接函数较敏感。",
    "交叉验证": "每降温 10°F，每航次平均多 0.480074 个受损主圈（HC3 近似 95% CI 0.0930015–0.867146）。50、100、200 psi 层分别有 6、1、75,075 种排列。联合单侧 p=0.0184837（8,326/450,450），双侧 p=0.0268576（12,098/450,450）。关联方向与回归一致，解释依赖层内可交换性。",
}


def complete_open_notes(notebook):
    """只替换本项目的解读占位。已有个人文字、代码、执行编号与输出保留。"""
    changed = False
    for cell in notebook.cells:
        if cell.cell_type != "markdown":
            continue
        source = cell.source
        for label, note in NOTES.items():
            title = f"**结果解读（{label}）**"
            marker = re.escape(title) + r"[ \t\u3000]*【(?:本地运行后|运行后|回传后)填写[：:][^】\n]*】"
            source = re.sub(marker, lambda _: title + "　" + note, source, count=1)
        source = source.replace("【待填写：依据实际输出概括关联强度、效应区间、数据与原文的一致性、低温外推和工程假设。】",
                                "历史航次中的低温关联得到整航次置换检验支持。31°F 的损伤数依赖外推曲线，完全失效风险另依赖原文工程假设。仅烧蚀压力系数的差异仍待解释。")
        if source != cell.source:
            cell.source = source
            changed = True
    nbformat.validate(notebook)
    if changed:
        atomic_write(Path("notebooks/analysis.ipynb"), (nbformat.writes(notebook) + "\n").encode("utf-8"), backup=True)
    paired = jupytext.writes(notebook, fmt="py:percent")
    atomic_write(Path("notebooks/analysis.py"), paired.encode("utf-8"), backup=True)


def install_sourcebook(book_path, notebook):
    """按名称提取发布手册中的七个完整文本，并与已跑通的研究文件合并。"""
    pairs = BLOCKS.findall(book_path.read_text(encoding="utf-8-sig"))
    contents = dict(pairs)
    if set(contents) != set(NEW_FILES) or len(pairs) != len(NEW_FILES):
        raise ValueError("发布手册的文件名或文件数量不符，请选择阶段 5 交付的 stage5-source/main.tex。")
    for rel in NEW_FILES:
        path = Path(rel)
        source = contents[rel]
        existing = path.read_text(encoding="utf-8-sig") if path.is_file() else ""
        if rel == "report/main.tex" and existing:
            continue
        if rel in ("README.md", "data/README.md") and "<!-- tju-stage5 -->" in existing:
            continue
        if rel == "README.md" and existing and "本地复现附记" not in source:
            extra_header = "## 阶段 3 本地复现结论"
            if extra_header in existing:
                source += "\n## 本地复现附记\n\n" + existing.split(extra_header, 1)[1].strip() + "\n"
        if rel == ".gitignore" and existing:
            extra = [rule for rule in source.splitlines() if rule and not rule.startswith("#") and rule not in existing.splitlines()]
            source = existing.rstrip() + "\n" + ("\n# 阶段 5 发布目录与中间文件\n" + "\n".join(extra) + "\n" if extra else "")
        if rel == "requirements.txt" and existing:
            # 保留本地扩充；基础依赖采用经过核对的兼容范围。
            def pkg_name(line):
                match = re.match(r"[A-Za-z0-9_.-]+", line.strip())
                return match.group(0).lower().replace("_", "-") if match else ""
            base_names = {pkg_name(line) for line in source.splitlines() if pkg_name(line)}
            extra = [line for line in existing.splitlines() if line.strip() and not line.lstrip().startswith("#")
                     and line not in source.splitlines() and pkg_name(line) not in base_names]
            if extra:
                source += "\n" + "\n".join(extra) + "\n"
        atomic_write(path, source.encode("utf-8"), backup=True)
    complete_open_notes(notebook)


def release_files(final):
    paths = set([*NEW_FILES, *ORIGINALS, *RESULTS, *PLOTS, "notebooks/analysis.py"])
    paths.update(p.as_posix() for p in Path("src").rglob("*.py") if "__pycache__" not in p.parts)
    if final:
        pdf = Path("report") / f"{SUBMIT}.pdf"
        if not pdf.is_file() or "本文件为项目开发阶段的 XeLaTeX 排版入口" in Path("report/main.tex").read_text(encoding="utf-8-sig"):
            raise ValueError("正式打包须使用完成的 report/main.tex 和 report/3023210141-谢珅.pdf。")
        check_pdf(pdf)
        paths.add(pdf.as_posix())
        for p in Path("report").rglob("*"):
            source_file = p.suffix.lower() in {".tex", ".bib", ".cls", ".sty", ".bst"}
            asset = p.suffix.lower() in {".png", ".pdf", ".jpg", ".jpeg"} and any(d in {"figures", "images"} for d in p.parts)
            if p.is_file() and (source_file or asset):
                paths.add(p.as_posix())
    return sorted(paths)


def write_release(final):
    """同一份字节快照同时用于 ZIP、完整文件清单与 Git 路径清单。"""
    names = release_files(final)
    snapshot = {name: Path(name).read_bytes() for name in names}
    destination = Path("dist") / f"{SUBMIT}.zip"
    destination.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
            for name, content in snapshot.items():
                archive.writestr(f"{PROJECT}/{name}", content)
        with ZipFile(temp) as archive:
            if archive.testzip() or any(archive.read(f"{PROJECT}/{n}") != b for n, b in snapshot.items()):
                raise ValueError("ZIP 回读校验未通过。")
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)

    listing = [f"# {SUBMIT}　仓库逐文件完整内容", "", "根目录为 3023210141-term-paper。文本按 UTF-8 展示。二进制提供完整 Base64，可按 SHA-256 校验。", ""]
    for name, content in snapshot.items():
        listing.extend([f"## {name}", "", f"字节数 {len(content)}，SHA-256 {digest(content)}", ""])
        if Path(name).suffix.lower() in {".png", ".pdf", ".zip", ".jpg", ".jpeg"}:
            listing.extend(["<details><summary>完整二进制内容（Base64）</summary>", "",
                            "~~~text", base64.encodebytes(content).decode("ascii").rstrip("\n"),
                            "~~~", "", "</details>", ""])
        else:
            plain = content.decode("utf-8")
            fence = "~" * max([3, *(len(s) + 1 for s in re.findall(r"~+", plain))])
            listing.extend([fence + "text", plain, fence, ""])
    list_path = destination.with_suffix(".md")
    atomic_write(list_path, "\n".join(listing).encode("utf-8"))
    atomic_write(Path("work/stage5/git-paths.nul"), ("\0".join(names) + "\0").encode("utf-8"))
    print(f"仓库文件 {len(names)} 个；已核验七组 PNG/PDF、两阶段输出和 ZIP 内容。")
    print(f"提交压缩包：{destination}\n逐文件全文：{list_path}\nZIP SHA-256：{digest(destination.read_bytes())}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-from", type=Path, metavar="手册.tex", help="首次应用阶段 5 的源文件")
    parser.add_argument("--final", action="store_true", help="阶段 6 后纳入正式报告 PDF 和支持文件")
    args = parser.parse_args()
    notebook = snapshot_inputs()
    if args.install_from is not None:
        install_sourcebook(args.install_from, notebook)
    write_release(args.final)


if __name__ == "__main__":
    main()
