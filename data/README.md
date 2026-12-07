<!-- tju-stage5 -->
# 数据来源与字段

Draper, D. (1993). *Challenger USA Space Shuttle O-Ring* [Dataset]. UCI Machine Learning Repository. 数据集编号 92，许可为 Creative Commons Attribution 4.0 International。[数据集](https://doi.org/10.24432/C5PW2T) · [许可文本](https://creativecommons.org/licenses/by/4.0/) · [官方 ZIP](https://archive.ics.uci.edu/static/public/92/challenger+usa+space+shuttle+o+ring.zip)

仓库保留下载的原始 ZIP。谢珅已核对的本地运行所用 ZIP 的 SHA-256 为 efacde5516fd5d9c7ffb84332b34bdcd787f3a4a91b1e42e11fb2dcee05ded2a。两个无表头文本文件均使用空白分隔。o-ring-erosion-or-blowby.data 计算烧蚀或窜漏的主圈并集，o-ring-erosion-only.data 只计算烧蚀。文件内还附有 UCI 的数据字典。

| 顺序 | 本项目工作字段 | 含义 |
|---|---|---|
| 1 | n_rings | 此次飞行现场接头受检查主圈数，作为二项分母 |
| 2 | distress 或 erosion | 按所读文件定义统计的受损主圈数 |
| 3 | temp_f | 发射时接头温度，单位 °F |
| 4 | pressure_psi | 现场接头检漏压力，单位 psi |
| 5 | order | 可检查飞行的时间顺序，从 1 到 23 |

data/reference/table1_field.csv 是独立按论文第 949 页表 1 转录的事故前现场接头记录。mission 为文献航次标识。空白的主圈损伤格按 0 转录，次级圈脚注单独辨认，同一主圈的烧蚀和窜漏只计一次。51-C 在 53°F 有 2 个受损主圈。61-A 在 75°F 有 2 个主圈窜漏，按仅烧蚀定义为 0。事故航次用于预测。原始飞行记录不能独自识别所有工程条件概率。[论文表 1](https://www.sfu.ca/~joanh/stat475-675/DalalEtAl_JASA1989.pdf#page=6) · [表 1 备用全文](https://staceyhancock.github.io/stat439/references/Dalal_etal_1989-Challenger.pdf#page=6)

data/processed 是本项目在本地生成的整理和分析结果，包括两种损伤口径的合并、计算指标、拟合曲线和置换分布。stage3_results.txt 与 stage4_results.txt 记录对应的运行输出。默认下载命令验证已有原始文件。需要从 UCI 重新获取时在 PowerShell 执行以下命令。

~~~powershell
& .\.venv\Scripts\python.exe .\data\download_data.py --refresh
~~~
