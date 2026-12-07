<!-- tju-stage5 -->
# 发射温度与挑战者号主 O 形环热损伤

天津大学《Introduction & Statistical Thinking》期末报告，方向 1（经典案例复现与拓展）。作者为谢珅，学号 3023210141。[GitHub 项目地址](https://github.com/xs20041130-design/3023210141-term-paper)

## 研究问题

事故前的飞行记录能在多大程度上支持低温与主 O 形环热损伤相关？把模型从历史温度范围推到 31°F 时，结论对曲线形式有多敏感？本项目复现 Dalal、Fowlkes 和 Hoadley（1989）第 3 节的温度模型，复核第 5.2 节的工程风险推导，并比较链接函数、进行按压力分层的整航次置换检验。[原论文](https://doi.org/10.1080/01621459.1989.10478858)

## 已复核的本地结果

23 次有检查记录的飞行中，16 次没有主圈热损伤，7 次至少有一圈受损（30.4%）。按主圈计，138 个主圈中有 9 个受损（6.5%）。这些比例的分母分别是航次和主圈。

| 问题 | 本地结果 | 解释 |
|---|---|---|
| 温度与热损伤 | 每降温 10°F，单圈损伤优势比为 3.17724，95% CI 1.2641–7.98577。控制检漏压力后为 2.67237，95% CI 1.10864–6.44178。 | 两个分组二项模型和航次级模型的主要印刷数值均可复现。 |
| 更换链接函数 | 60°F 时，Logit 与 Probit 的期望受损数分别为 0.814468、0.820048 个/航次。31°F 时分别为 4.90665、4.17839 个/航次。 | AIC 分别为 35.6465、35.8715。观测区间内的拟合很接近，31°F 的点估计更依赖曲线形状。 |
| 低温预测区间 | 阶段 4 的 31°F 逐点 95% 均值区间为 Logit [0.957609, 5.94395]、Probit [0.72934, 5.91559] 个。原文图 5 对应的 30°F 逐点 90% 参数 Bootstrap 区间复现为 [1.02112, 5.93255] 个。 | 95% 区间来自各模型的线性预测量，90% 区间按原文方法模拟。二者都针对平均受损数。 |
| 整航次交叉核验 | 控制压力层截距后，每降温 10°F，每航次平均多 0.480074 个受损主圈，HC3 近似 95% CI 0.0930015–0.867146。单侧精确 p=0.0184837（8,326/450,450），双侧 p=0.0268576（12,098/450,450）。 | 检验把整次飞行作为置换单位，要求同压力层内航次可交换。它支持历史样本中温度与损伤的关联。 |
| 有影响的观测 | 75°F 的 61-A 是第 21 条记录，标准化影响度为 4.22418。删除后温度斜率从 −0.115601 变为 −0.176805/°F。 | 这次飞行有两圈窜漏。主模型保留了该航次。 |

两种链接函数在 31°F 给出的预测都约为每航次 4–5 个受损主圈。历史接头温度为 53–81°F，31°F 的定量估计属于外推。整航次置换加强了对样本内关联的判断，压力层内仍可能有其他随时间变化的因素。

![图 6，两个二项模型在历史温度范围和 31°F 外推区间的期望受损圈数](figures/fig06_link_sensitivity.png)

### 工程风险与未解释的差异

原文第 5.2 节的结局是一次飞行中至少一个现场接头完全失效。仅烧蚀模型的压力系数在论文中为 0.0024/psi，本地为 0.00258459/psi，超出印刷舍入范围，差异来源尚未确定。在 200 psi 下，代入论文显示的系数可得到 31°F 和 60°F 的航次风险下界估计 0.131179 和 0.0185022。使用本地重估系数则为 0.131278 和 0.0189048。两条计算路径按原文精度均得到 0.13 和 0.019。这些下界估计依赖文献条件比例、次级密封圈的工程判断及接头独立性假设。[原文第 5.2 节](https://www.sfu.ca/~joanh/stat475-675/DalalEtAl_JASA1989.pdf#page=10)

## 数据与软件

原始 ZIP 随仓库提供。主分析采用烧蚀或窜漏的并集，工程推导中的烧蚀概率使用仅烧蚀文件。表 1 的独立转录用于逐航次核对及离线备用。原始数据及字段说明见 [数据说明](data/README.md) 和 [UCI 数据集](https://doi.org/10.24432/C5PW2T)。

本次运行使用 Windows 11 x64、官方 CPython 3.13.17、NumPy 2.5.5、pandas 2.3.3、SciPy 1.18.1、statsmodels 0.14.6、matplotlib 3.11.2、ipykernel 7.4.0 和 nbconvert 7.17.2。依赖文件使用下限及兼容上限，并要求使用 wheel。参数 Bootstrap 重复 2,000 次、种子为 42。阶段 4 的置换检验使用完整分布。

## Windows 快速运行

在包含本文件的项目根目录打开 PowerShell。已安装 VS Code Python、Jupyter 扩展的用户可以直接创建虚拟环境。

~~~powershell
python --version
python -m venv .venv
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m pip install -r .\requirements.txt
& $projectPython -m pip check
& $projectPython -m ipykernel install --sys-prefix --name tju-challenger --display-name "Python (3023210141)"
& $projectPython .\data\download_data.py
code .
~~~

打开 notebooks/analysis.ipynb，选择项目 .venv 或 “Python (3023210141)” 内核，重新启动并运行全部单元。Notebook 从本地读取数据，在第一个单元配置 Microsoft YaHei 和 SimHei。需要补装编辑器扩展时，在 PowerShell 运行以下命令。

~~~powershell
code --install-extension ms-python.python
code --install-extension ms-toolsai.jupyter
~~~

命令行运行使用相同 Notebook。完整结果将写到 data/processed，七张图将分别保存为 300 dpi PNG 和矢量 PDF。

~~~powershell
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython -m nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=tju-challenger --ExecutePreprocessor.timeout=600 --output-dir .\data\processed --output analysis.executed.ipynb .\notebooks\analysis.ipynb
Get-Content -LiteralPath .\data\processed\stage3_results.txt -Encoding utf8 -Raw
Get-Content -LiteralPath .\data\processed\stage4_results.txt -Encoding utf8 -Raw
~~~

## 仓库目录

| 路径 | 内容 |
|---|---|
| requirements.txt、LICENSE、.gitignore | Python 依赖、原创代码 MIT 许可和本地文件忽略规则 |
| data/raw/uci_challenger.zip、data/download_data.py | UCI 原始包与下载、核验入口 |
| data/reference/table1_field.csv、data/README.md | 原文表 1 转录、字段、版本与数据许可 |
| data/processed/ | 清洗后的航次数据、原文对照表、模型结果、置换零分布和两份本地统计输出 |
| notebooks/analysis.ipynb、notebooks/analysis.py | 可执行的主 Notebook 及 Jupytext percent 格式源码 |
| src/data_source.py、src/replication.py | 解析原始包、逐航次核对、模型、Bootstrap 和影响诊断 |
| figures/ | 图 1 描述分布、图 2 零损伤航次、图 3 模型、图 4 均值区间、图 5 影响点、图 6 链接函数、图 7 精确置换 |
| scripts/package_project.py | 核验真实输出，生成源文件清单、Git 文件列表及提交 ZIP |
| report/main.tex | XeLaTeX + ctex 排版入口。正式稿完成后，同目录放置 3023210141-谢珅.pdf。 |

从结果表开始阅读可打开 [原文与复现对照](data/processed/replication_comparison.csv)、[链接函数在两温度的预测](data/processed/stage4_link_targets.csv) 和 [精确置换结果](data/processed/stage4_permutation_result.csv)。

## 打包

在项目根目录执行下方命令。dist 下会生成 3023210141-谢珅.zip 和同名 .md 完整内容清单。清单按文件列出 SHA-256、文本全文与二进制文件的无损 Base64 表示。课程云盘使用 ZIP。阶段 6 完成后，在同一命令末尾加入 --final，即可连同正式报告 PDF 一起打包。

~~~powershell
& .\.venv\Scripts\python.exe .\scripts\package_project.py
~~~

## 引用与许可

- Dalal, S. R., Fowlkes, E. B., & Hoadley, B. (1989). Risk analysis of the space shuttle: Pre-Challenger prediction of failure. *Journal of the American Statistical Association*, 84(408), 945–957. [论文 DOI](https://doi.org/10.1080/01621459.1989.10478858)
- Draper, D. (1993). *Challenger USA Space Shuttle O-Ring* [Dataset]. UCI Machine Learning Repository. [数据 DOI](https://doi.org/10.24432/C5PW2T)

项目原创程序按 [MIT 许可](LICENSE) 发布。UCI 数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名再分发。论文表 1 的数据出处与转录口径列于 [数据说明](data/README.md)。

## 本地复现附记

第 3 节三种模型的对照数值均在原文印刷精度内。每降温 10°F，单圈损伤的优势比为 3.17724（95% CI 1.2641–7.98577，温度项似然比检验 p=0.0131856）。控制压力后为 2.67237（1.10864–6.44178），增加压力的 p=0.21452。航次级优势比为 10.1922（1.22169–85.0316），区间较宽。

图 4 中，2,000 次参数 Bootstrap 重拟合全部得到有限解。30°F 时均值的逐点 90% 区间为 [1.02112, 5.93255]，与原文图 5 约 [1, 6] 相符。31°F 与 60°F 的区间分别为 [0.988539, 5.91727] 和 [0.343572, 1.33012] 个。这些区间刻画给定模型下平均受损圈数的估计误差。

仅烧蚀模型的压力系数为 0.00258459/psi，原文为 0.0024/psi，差值 0.000184593/psi 超出印刷舍入范围，原因未确定。31°F 与 60°F 下，使用原文显示系数所得的航次完全失效风险下界分别为 0.131179、0.0185022，使用本地重估系数分别为 0.131278、0.0189048。两条路径按原文精度均得到 0.13、0.019，且均依赖文献条件比例和工程假设。

事故前飞行记录支持低温与主圈热损伤相关。31°F 的期望损伤数对模型外推敏感，完整接头失效概率下界还依赖工程假设。仅烧蚀模型的压力系数存在一项尚未解释的差异。
