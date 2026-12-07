# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: .venv (3.13.17)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 挑战者号 O 形环：发射温度与热损伤
#
# **天津大学《Introduction & Statistical Thinking》 · 谢珅 · 3023210141 · 阶段 3**
#
# ## 1　背景与运行环境
#
# 在事故前的检查记录中，接头温度与主 O 形环热损伤有什么关系？把温度从历史范围推到 31°F 时，估计有多不确定？以飞行为观察单位复现 Dalal、Fowlkes 和 Hoadley（1989）第 3 节，并复核第 5.2 节中现场接头完全失效的工程推导。[论文](https://doi.org/10.1080/01621459.1989.10478858) · [UCI 数据](https://doi.org/10.24432/C5PW2T)
#
# 从项目根目录或其 notebooks 子目录启动。选择项目 .venv 内核，重新启动并运行全部单元格。先设置中文字体、输出目录和随机种子，记录实际软件版本。文中标明“原文”的数值用于对照，所有本地估计由运行生成。

# %%
import sys
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2

current = Path.cwd()
ROOT = next((p for p in (current, *current.parents)
             if (p / "src/replication.py").is_file()
             and (p / "data/reference/table1_field.csv").is_file()), None)
if ROOT is None:
    raise FileNotFoundError("请先解压完整项目，再从项目根目录或 notebooks 子目录运行。")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.replication import (bootstrap_mean_curves, fit_logit, flight_probability,
                             leave_one_flight_out, load_flights, logit_curve, mean_from_flight_logit)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams.update({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "font.size": 10})
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#007F65", "#646970"
SEED = 42
FIGURES = ROOT / "figures"
PROCESSED = ROOT / "data/processed"
for directory in (FIGURES, PROCESSED):
    directory.mkdir(parents=True, exist_ok=True)
return_sections = {}

def record(title, body):
    block = f"{title}\n{body}"
    return_sections[title] = block
    print(block, end="\n\n")

def text_table(frame):
    return frame.to_string(index=False, float_format=lambda x: f"{x:.6g}")

def save_table(frame, name):
    frame.to_csv(PROCESSED / name, index=False, encoding="utf-8")

def finish_figure(fig, filename):
    for extension in ("png", "pdf"):
        fig.savefig(FIGURES / f"{filename}.{extension}", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def shade_extrapolation(ax, grid, observed):
    low, high = observed.min(), observed.max()
    if grid.min() < low:
        ax.axvspan(grid.min(), low, color="#EBEDEF", zorder=0, label="观测范围外")
    if grid.max() > high:
        ax.axvspan(high, grid.max(), color="#EBEDEF", zorder=0)

record("A　运行环境", f"Python {sys.version.split()[0]}；随机种子 {SEED}\n"
       + "，".join(f"{pkg} {version(pkg)}" for pkg in
                  ("numpy", "pandas", "scipy", "statsmodels", "matplotlib", "ipykernel", "nbconvert")))

# %% [markdown]
# **结果解读（环境）**　本地使用 Python 3.13.17、statsmodels 0.14.6，随机种子为 42。
#
# ## 2　数据来源与核对
#
# 每行对应一次可检查的飞行。事故前有 24 次发射，其中一次的助推器未能回收，留下 23 条可用记录。每次有 6 个现场装配接头，每个接头有一个主圈。主分析采用“烧蚀或窜漏”的并集，另一份数据只计算烧蚀。保留零损伤记录、同温度的不同航次以及重复的损伤数。挑战者号自身作为预测情景，不加入拟合样本。
#
# 读取本地 UCI ZIP，按空白分隔并检查行结构、计数范围、顺序和唯一性。按序号与表 1 的**现场接头、主圈**列逐项比较，航次号取自原文。只用表 1 作为备用时会输出来源说明。序号 14 的 51-C 在表 1 上有次级圈脚注；序号 21 的 61-A 有只发生窜漏的记录。两种损伤同时出现在同一主圈时只算一次。[原文表 1](https://www.sfu.ca/~joanh/stat475-675/DalalEtAl_JASA1989.pdf#page=6) · [UCI 数据字典](https://doi.org/10.24432/C5PW2T)

# %%
flights, mismatches, data_source, raw_sha = load_flights(ROOT)
if not flights["n_rings"].eq(6).all():
    raise ValueError("原文模型要求每行分母为 6；请检查输入版本。")
flights["any_distress"] = flights["distress"].gt(0).astype(int)
save_table(flights, "flights_clean.csv")
save_table(mismatches, "source_discrepancies.csv")
if raw_sha is None:
    audit_message = "目前使用备用转录，独立的 UCI 对照待完成。"
elif mismatches.empty:
    audit_message = "已按序号核查两个版本的分母、计数、温度与压力，均与表 1 相符。"
else:
    audit_message = "下列差异保留 UCI 原值：\n" + text_table(mismatches)
different_versions = flights.loc[flights["distress"] != flights["erosion"], "order"].tolist()
key_flights = flights.loc[flights["order"].isin([14, 21]),
                          ["order", "mission", "temp_f", "pressure_psi", "distress", "erosion"]]
record("B　数据来源与清洗",
       f"{data_source}\n来源 SHA-256：{raw_sha or '见备用转录'}\n有效航次数：{len(flights)}\n"
       f"两个定义的计数有差异的序号：{different_versions}\n{audit_message}\n{text_table(key_flights)}")

# %% [markdown]
# **结果解读（数据）**　UCI 两份原始文件的 23 条记录均与论文表 1 相符。51-C 在 53°F 有 2 个主圈受损。两种损伤定义仅在 61-A 不同：75°F 下有 2 个主圈窜漏，仅烧蚀数为 0。
#
# ## 3　探索性分析
#
# 先描述飞行温度、损伤计数和检漏压力。受损主圈比例的分母是受检查圈数，有损伤航次比例的分母是航次数。图 1 展示温度分布和每次受损圈数的频数；图 2 用同一坐标比较“只画有损伤航次”与“画全部航次”。点面积表示落在同一坐标的航次数。图 2 均使用主圈口径，原文图 1 的 51-C 还含一个次级圈。

# %%
temps = flights["temp_f"]
rings = int(flights["n_rings"].iloc[0])
n_flights = len(flights)
n_positive = int(flights["any_distress"].sum())
n_damaged = int(flights["distress"].sum())
n_rings_total = int(flights["n_rings"].sum())
description = flights[["temp_f", "pressure_psi", "distress", "erosion"]].describe().T
description = description.rename_axis("variable").reset_index()
by_pressure = (flights.groupby("pressure_psi", as_index=False)
               .agg(flights=("order", "size"), positive_flights=("any_distress", "sum"),
                    damaged_rings=("distress", "sum"), rings=("n_rings", "sum"),
                    min_temp_f=("temp_f", "min"), max_temp_f=("temp_f", "max")))
frequency = flights["distress"].value_counts().reindex(range(rings + 1), fill_value=0).sort_index()
for frame, filename in [(description, "eda_description.csv"), (by_pressure, "eda_pressure.csv"),
                        (frequency.rename_axis("distress").reset_index(name="flights"), "eda_frequency.csv")]:
    save_table(frame, filename)
record("C　描述统计",
       f"温度范围：{temps.min()} 至 {temps.max()} °F；零损伤航次：{n_flights-n_positive}/{n_flights}；"
       f"有损伤航次：{n_positive}/{n_flights}（{n_positive/n_flights:.1%}）；"
       f"受损主圈：{n_damaged}/{n_rings_total}（{n_damaged/n_rings_total:.1%}）。\n"
       f"{text_table(description)}\n{text_table(by_pressure)}")

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
bins = np.arange(5 * np.floor(temps.min()/5) - 0.5, temps.max() + 5, 5)
left.hist(temps, bins=bins, color=BLUE, edgecolor="white", label="接头温度（每组 5°F）")
left.set(xlabel="发射时接头温度（°F）", ylabel="飞行次数（次）")
right.bar(frequency.index, frequency.values, color=GREEN, label="主圈烧蚀或窜漏")
right.set(xlabel="每次飞行受损主圈数（个）", ylabel="飞行次数（次）", xticks=range(rings + 1))
for ax in (left, right):
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend()
fig.suptitle("图 1　事故前有检查记录的航次")
finish_figure(fig, "fig01_eda_distributions")

point_counts = flights.groupby(["temp_f", "distress"]).size().rename("flights").reset_index()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharex=True, sharey=True, layout="constrained")
for ax, keep_zero in zip(axes, (False, True)):
    for positive, label, color, marker in [(True, "有损伤航次", ORANGE, "o"),
                                           (False, "零损伤航次", BLUE, "s")]:
        group = point_counts.loc[point_counts["distress"].gt(0) == positive]
        if not positive and not keep_zero:
            continue
        ax.scatter(group["temp_f"], group["distress"], s=44*group["flights"],
                   color=color, marker=marker, label=label, alpha=0.85)
    ax.set(xlabel="发射时接头温度（°F）", xlim=(temps.min()-2, temps.max()+2),
           ylim=(-0.3, flights["distress"].max()+0.6),
           title="全部航次" if keep_zero else "只显示有损伤的航次")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="upper right")
axes[0].set_ylabel("每次飞行受损主圈数（个）")
fig.suptitle("图 2　零损伤记录如何改变温度散点图")
finish_figure(fig, "fig02_eda_zero_incidents")

# %% [markdown]
# **结果解读（EDA）**　图 1–2 中共有 16 次零损伤航次。保留全部航次后，有损伤航次占 7/23（30.4%），受损主圈占 9/138（6.5%）。只显示阳性航次会丢失估计航次风险所需的分母。
#
# ## 4　原文复现
#
# ### 4.1　三种 Logistic 模型的估计对象
#
# 设第 $i$ 次飞行的受损主圈数为 $Y_i$，温度为 $T_i$、压力为 $S_i$。式（3.1）拟合 $Y_i\sim\mathrm{Binomial}(6,p_i)$，$\mathrm{logit}(p_i)=\alpha+\beta T_i+\gamma S_i$；式（3.2）只保留温度。第三种模型拟合 $I(Y_i>0)$，输出一次飞行出现至少一个主圈损伤的概率 $q_i$。三者都以航次为一行，保留作者的华氏度和 psi 单位。
#
# 下表把本地计算与论文的印刷精度对齐。用似然比检验比较嵌套项；对温度另报每降低 10°F 的优势比 $\exp(-10\beta)$ 与双侧 95% Wald 置信区间。小样本下 Wald 区间是近似。组内等概率、独立的假设用于分组二项模型。[原文第 3.1 节](https://www.sfu.ca/~joanh/stat475-675/DalalEtAl_JASA1989.pdf#page=5)

# %%
m_full = fit_logit(flights, ["temp_f", "pressure_psi"])
m_temp = fit_logit(flights, ["temp_f"])
m_any = fit_logit(flights, ["temp_f"], any_damage=True)

def compare_stat(label, published, local, digits):
    difference = float(local) - published
    # 与印刷末位的半个单位比较；完整差值和本地值另行保留。
    agrees = abs(difference) <= 0.5 * 10**(-digits) + 1e-12
    return {"指标": label, "原文": published, "本地": float(local), "本地减原文": difference,
            "在印刷精度内": "是" if agrees else "待核查"}

pressure_lr = float(m_temp.deviance - m_full.deviance)
comparisons = [
    compare_stat("式3.1 截距", 2.520, m_full.params["const"], 3),
    compare_stat("式3.1 温度 /°F", -0.0983, m_full.params["temp_f"], 4),
    compare_stat("式3.1 压力 /psi", 0.00848, m_full.params["pressure_psi"], 5),
    compare_stat("式3.1 残差偏差", 16.546, m_full.deviance, 3),
    compare_stat("式3.1 残差自由度", 20, m_full.df_resid, 0),
    compare_stat("式3.2 截距", 5.085, m_temp.params["const"], 3),
    compare_stat("式3.2 温度 /°F", -0.1156, m_temp.params["temp_f"], 4),
    compare_stat("式3.2 温度标准误", 0.047, m_temp.bse["temp_f"], 3),
    compare_stat("式3.2 残差偏差", 18.086, m_temp.deviance, 3),
    compare_stat("式3.2 残差自由度", 21, m_temp.df_resid, 0),
    compare_stat("压力项偏差差值", 1.54, pressure_lr, 2),
    compare_stat("航次级截距", 15.043, m_any.params["const"], 3),
    compare_stat("航次级温度 /°F", -0.2322, m_any.params["temp_f"], 4),
]
coef_comparison = pd.DataFrame(comparisons)
save_table(coef_comparison, "model_comparison.csv")
record("D　原文印刷值与本地模型", text_table(coef_comparison))

effect_rows = []
for name, fitted in [("单圈，含压力", m_full), ("单圈，仅温度", m_temp), ("航次，至少一圈", m_any)]:
    beta = fitted.params["temp_f"]
    low, high = fitted.conf_int(alpha=0.05).loc["temp_f"].to_numpy()
    effect_rows.append((name, np.exp(-10*beta), np.exp(-10*high), np.exp(-10*low)))
effects = pd.DataFrame(effect_rows, columns=["对象", "每降10°F的OR", "95%下限", "95%上限"])
temp_lr = float(m_temp.null_deviance - m_temp.deviance)
model_tests = pd.DataFrame([("式3.2 温度项", temp_lr), ("式3.1 增加压力", pressure_lr)],
                           columns=["检验", "偏差差值"])
model_tests["自由度"] = 1
model_tests["似然比p值"] = chi2.sf(model_tests["偏差差值"], 1)
save_table(effects, "odds_ratios.csv")
save_table(model_tests, "likelihood_ratio_tests.csv")
record("E　效应量与嵌套模型检验", text_table(effects) + "\n" + text_table(model_tests))

# %% [markdown]
# **结果解读（模型）**　第 3 节三种模型的对照数值均在原文印刷精度内。每降温 10°F，单圈损伤的优势比为 3.17724（95% CI 1.2641–7.98577，温度项似然比检验 p=0.0131856）。控制压力后为 2.67237（1.10864–6.44178），增加压力的 p=0.21452。航次级优势比为 10.1922（1.22169–85.0316），区间较宽。
#
# ### 4.2　原文图 4：在同一纵轴上比较预测
#
# 分组二项模型给出单圈概率 $p$，受损圈数的期望为 $6p$。航次级模型直接给出 $q=P(Y>0)$。按原文图 4 的共同换算假设，$q=1-(1-p)^6$，航次级曲线对应 $6[1-(1-q)^{1/6}]$。从二元模型换算到期望数引入了组内独立且等概率的假设，航次级回归本身无需该假设。输出保留两种概率和两个期望数，各自注明单位。作者对 31°F 的图示解读为约 4–5 个受损主圈。[原文图 4](https://www.sfu.ca/~joanh/stat475-675/DalalEtAl_JASA1989.pdf#page=6)

# %%
grid = np.arange(30, max(81, temps.max())+1, dtype=float)
eta_ring = logit_curve(m_temp, grid)
eta_any = logit_curve(m_any, grid)
curves = pd.DataFrame({
    "temp_f": grid,
    "p_single_binomial": expit(eta_ring),
    "p_any_binomial": flight_probability(eta_ring, rings),
    "p_any_flight_model": expit(eta_any),
    "mean_binomial": rings * expit(eta_ring),
    "mean_from_flight_model": mean_from_flight_logit(eta_any, rings),
})
save_table(curves, "fitted_curves.csv")
scenarios = curves.loc[curves["temp_f"].isin([31, 60])]
record("F　31°F 与 60°F 的主圈热损伤", text_table(scenarios)
       + "\n原文图 4 对 31°F 的文字参照为每次约 4–5 个；图形参照使用近似精度。")

fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
shade_extrapolation(ax, grid, temps)
ax.scatter(point_counts["temp_f"], point_counts["distress"], s=32*point_counts["flights"],
           facecolor="white", edgecolor=GREY, zorder=3, label="观测（面积随航次数增加）")
ax.plot(grid, curves["mean_binomial"], color=BLUE, label="分组二项模型", lw=2)
ax.plot(grid, curves["mean_from_flight_model"], color=ORANGE, ls="--", lw=2,
        label="航次级模型换算")
ax.set(xlabel="发射时接头温度（°F）", ylabel="每次飞行的受损主圈数（个）",
       ylim=(-0.25, rings+0.3), xlim=(grid.min(), grid.max()),
       title="图 3　两种模型的期望受损圈数（对应原文图 4）")
ax.legend()
finish_figure(fig, "fig03_model_comparison")

# %% [markdown]
# **结果解读（图 3）**　图 3 中，31°F 时两种模型的期望受损圈数分别为 4.90665 和 4.37736 个，与原文图 4 的约 4–5 个吻合。60°F 时分别为 0.814468 和 1.24645 个。样本温度范围为 53–81°F，31°F 属于外推。
#
# ### 4.3　原文图 5：均值曲线的参数 Bootstrap
#
# 固定 23 次飞行的温度与分母。每次从式（3.2）的拟合二项分布模拟 23 个损伤计数，再用相同形式重拟合，取各温度期望数的第 5 和第 95 百分位。固定种子 42，预设 2,000 次。原文举例为 **30°F** 时区间约 1–6 个；另输出 31°F 和 60°F，避免混读。
#
# 单独统计全零、全满和分离样本。能确定极限概率的温度保留该极限，其余按温度报告可用次数。边界诊断中的 lower90_min、upper90_max 是把不可识别的预测分别置于可行范围两端时的外侧界限。图中阴影是逐温度的**均值置信区间**。用同一模型降低抽样误差不会解决模型形式或外推带来的不确定性。[原文图 5](https://www.sfu.ca/~joanh/stat475-675/DalalEtAl_JASA1989.pdf#page=7)

# %%
N_BOOT = 2000
boot, boot_status = bootstrap_mean_curves(m_temp, flights, grid, seed=SEED, n_sim=N_BOOT)
save_table(boot, "bootstrap_curve.csv")
diagnostics = pd.DataFrame(boot_status.items(), columns=["重拟合状态", "次数"])
save_table(diagnostics, "bootstrap_diagnostics.csv")
boot_scenarios = boot.loc[boot["temp_f"].isin([30, 31, 60])]
record("G　图 5 参数 Bootstrap（逐点 90% 均值区间）",
       f"重复数={N_BOOT}，种子={SEED}。原文 30°F 的约数为 [1, 6]。\n"
       + text_table(diagnostics) + "\n" + text_table(boot_scenarios))

fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
shade_extrapolation(ax, grid, temps)
ax.fill_between(grid, boot["lower90"].to_numpy(), boot["upper90"].to_numpy(), color=BLUE,
                alpha=0.24, label="逐点 90% 参数 Bootstrap 区间")
ax.plot(grid, boot["mean_distress"], color=BLUE, lw=2, label="期望受损主圈数")
ax.scatter(point_counts["temp_f"], point_counts["distress"], s=25*point_counts["flights"],
           color=GREY, alpha=0.75, label="历史飞行")
ax.set(xlabel="发射时接头温度（°F）", ylabel="每次飞行的受损主圈数（个）",
       xlim=(grid.min(), grid.max()), ylim=(-0.25, rings+0.3),
       title="图 4　受损主圈期望数的不确定性（对应原文图 5）")
ax.legend()
finish_figure(fig, "fig04_bootstrap_mean")

# %% [markdown]
# **结果解读（Bootstrap）**　图 4 中，2,000 次参数 Bootstrap 重拟合全部得到有限解。30°F 时均值的逐点 90% 区间为 [1.02112, 5.93255]，与原文图 5 约 [1, 6] 相符。31°F 与 60°F 的区间分别为 [0.988539, 5.91727] 和 [0.343572, 1.33012] 个。这些区间刻画给定模型下平均受损圈数的估计误差。
#
# ### 4.4　原文图 6–7：哪次飞行对温度斜率影响最大？
#
# 主估计始终包含全部航次。诊断时依次去掉一个航次，用 $\delta_i=(\hat\beta-\hat\beta_{(-i)})/\mathrm{sd}(\hat\beta_{(-1)},\ldots,\hat\beta_{(-23)})$ 比较删一的影响。分母用样本标准差。按 $|\delta_i|$ 排序，查看是否识别出作者指出的第 21 次飞行，并比较包含和去掉 61-A 的两条“至少一圈热损伤”曲线。[原文图 6–7](https://www.sfu.ca/~joanh/stat475-675/DalalEtAl_JASA1989.pdf#page=7)

# %%
influence = leave_one_flight_out(flights, m_temp)
ranking = influence.assign(abs_delta=influence["delta"].abs()).sort_values("abs_delta", ascending=False)
model_omit21 = fit_logit(flights.loc[flights["order"] != 21], ["temp_f"])
p_omit = flight_probability(logit_curve(model_omit21, grid), rings)
impact_curves = pd.DataFrame({"temp_f": grid, "p_any_all": curves["p_any_binomial"], "p_any_without21": p_omit})
save_table(influence, "leave_one_out.csv")
save_table(impact_curves, "influence_curves.csv")
record("H　逐航次删除及 61-A 诊断",
       "按绝对影响度列前五名；delta 保留方向。原文图 6 最大绝对影响为序号 21，约 4 个标准差。\n"
       + text_table(ranking.head(5)) + "\n全样本斜率={:.6g}；去掉 61-A 的斜率={:.6g}\n".format(
           m_temp.params["temp_f"], model_omit21.params["temp_f"])
       + text_table(impact_curves.loc[impact_curves["temp_f"].isin([31, 60])]))

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
left.axhline(0, color=GREY, lw=0.9)
left.plot(influence["order"], influence["delta"], "o-", ms=4, color=BLUE, label="逐次删除")
point21 = influence.loc[influence["order"] == 21]
left.scatter(point21["order"], point21["delta"], marker="D", s=56, color=ORANGE, label="第 21 次（61-A）", zorder=3)
left.set(xlabel="事故前可用航次序号（次）", ylabel="温度斜率的标准化变化（无量纲）",
         title="各航次对温度斜率的影响")
left.xaxis.set_major_locator(MaxNLocator(integer=True))
left.legend()
shade_extrapolation(right, grid, temps)
right.plot(grid, impact_curves["p_any_all"], color=BLUE, label="全部航次")
right.plot(grid, p_omit, color=ORANGE, ls="--", label="去掉 61-A")
right.set(xlabel="发射时接头温度（°F）", ylabel="至少一圈热损伤的概率",
          xlim=(grid.min(), grid.max()), ylim=(-0.02, 1.03), title="两种样本下的航次风险")
right.legend()
fig.suptitle("图 5　逐航次影响诊断（对应原文图 6–7）")
finish_figure(fig, "fig05_influence")

# %% [markdown]
# **结果解读（影响诊断）**　图 5 识别出第 21 次飞行 61-A 的绝对标准化影响度最高，为 4.22418。删除后温度斜率由 −0.115601 变为 −0.176805。该航次是较高温度下出现窜漏的实测记录，主分析保留全部航次。
#
# ### 4.5　第 5.2 节：在工程假设下复核完整接头失效风险
#
# 此前的结局是主圈出现烧蚀或窜漏。作者评估完整接头失效时，先拟合较窄的**仅烧蚀**结局，得到单个现场接头主圈烧蚀概率 $p_a$。给定前序事件，另三个条件概率分别代表主圈窜漏、次级圈烧蚀、次级圈失效。作者合并现场与喷管资料取 $\hat p_b=7/24$、$\hat p_c=2/7$，并依据工程判断设 $p_d\ge p_b$。六个接头的完整失效独立且同概率时，至少一个现场接头完全失效的插入估计下界为 $1-(1-p_a p_b^2p_c)^6$。这是工程条件下的下界估计，并非置信下限。
#
# 并排复核两条计算路径。第一条用论文印出的烧蚀线性预测式 $7.8-0.17T+0.0024S$。第二条用 UCI 仅烧蚀记录重新估计该式系数。两条路径均在 $S=200$ psi 代入相同的文献条件比例。作者在 31°F 报 0.13，在 60°F 报 0.019（摘要约 0.02）。比较时保留印刷系数舍入和工程假设的影响。[原文第 5.2 节，模型](https://www.sfu.ca/~joanh/stat475-675/DalalEtAl_JASA1989.pdf#page=10) · [原文第 5.2 节，风险计算](https://www.sfu.ca/~joanh/stat475-675/DalalEtAl_JASA1989.pdf#page=12)

# %%
m_erosion = fit_logit(flights, ["temp_f", "pressure_psi"], outcome="erosion")
erosion_check = pd.DataFrame([
    compare_stat("仅烧蚀 截距", 7.8, m_erosion.params["const"], 1),
    compare_stat("仅烧蚀 温度 /°F", -0.17, m_erosion.params["temp_f"], 2),
    compare_stat("仅烧蚀 压力 /psi", 0.0024, m_erosion.params["pressure_psi"], 4),
])
save_table(erosion_check, "erosion_model_comparison.csv")
p_b, p_c = 7/24, 2/7
risk_rows = []
for t, printed_lower in [(31, 0.13), (60, 0.019)]:
    for label, eta in [
        ("论文显示系数", 7.8 - 0.17*t + 0.0024*200),
        ("本地仅烧蚀拟合", logit_curve(m_erosion, t, pressure=200)),
    ]:
        p_a = float(expit(eta))
        per_joint_lower = p_a * p_b**2 * p_c
        mission_lower = -np.expm1(rings*np.log1p(-per_joint_lower))
        risk_rows.append((t, 200, label, p_a, per_joint_lower, printed_lower,
                          mission_lower, mission_lower-printed_lower))
risk_check = pd.DataFrame(risk_rows, columns=["温度°F", "检漏压力psi", "烧蚀概率来源", "单圈烧蚀概率",
                            "单接头完全失效下界", "原文航次下界", "复核航次下界", "复核减原文"])
save_table(risk_check, "engineering_risk_check.csv")
record("I　工程条件概率复核（仅现场接头完全失效路径）",
       text_table(erosion_check) + "\n" + text_table(risk_check)
       + "\n两条路径均借用文献的条件比例 7/24、2/7 以及工程假设 p_d≥p_b。")

# %% [markdown]
# **结果解读（工程推导）**　仅烧蚀模型的压力系数为 0.00258459/psi，原文为 0.0024/psi，差值 0.000184593/psi 超出印刷舍入范围，原因未确定。31°F 与 60°F 下，使用原文显示系数所得的航次完全失效风险下界分别为 0.131179、0.0185022，使用本地重估系数分别为 0.131278、0.0189048。两条路径按原文精度均得到 0.13、0.019，且均依赖文献条件比例和工程假设。
#
# ## 5　模型改进：两种链接函数的外推敏感性
#
# 两种模型使用相同的飞行、温度、分母和“主圈烧蚀或窜漏”结局。Logit 用 Logistic 分布函数、Probit 用标准正态分布函数，将线性预测量映射为概率。统一比较每航次的期望受损圈数 $6p(T)$。预先选定 60°F 和 31°F，分别代表观测范围内和范围外的情景。将线性预测量的 95% Wald 区间通过各自的逆链接换算，得到给定模型下均值的逐点置信区间。

# %%
import statsmodels.api as sm
from scipy.stats import norm

temp4 = flights["temp_f"].to_numpy(dtype=float)
n4 = flights["n_rings"].to_numpy(dtype=int)
y4 = flights["distress"].to_numpy(dtype=int)
if not flights["order"].is_unique or not np.all(n4 == 6):
    raise ValueError("应当每个航次一行，且每次检查 6 个主圈。")

grid4 = np.unique(np.r_[np.arange(min(31, temp4.min()), max(60, temp4.max()) + 1), 31, 60])
center4 = temp4.mean()
X4 = np.column_stack((np.ones(len(temp4)), temp4 - center4))
G4 = np.column_stack((np.ones(len(grid4)), grid4 - center4))
Y4 = np.column_stack((y4, n4 - y4))

curve_rows, fit_rows = [], []
fig, ax = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
shade_extrapolation(ax, grid4, temp4)

for name, link, color, style in [
    ("Logit", sm.families.links.Logit(), BLUE, "-"),
    ("Probit", sm.families.links.Probit(), ORANGE, "--"),
]:
    fit = sm.GLM(Y4, X4, family=sm.families.Binomial(link=link)).fit(maxiter=100)
    if not fit.converged or not np.isfinite(fit.cov_params()).all():
        raise RuntimeError(f"{name} 未得到收敛且协方差有限的拟合。")
    if name == "Logit":
        # 温度居中不改变预测。用阶段 3 的拟合确认数据口径一致。
        np.testing.assert_allclose(fit.fittedvalues, m_temp.fittedvalues,
                                   atol=1e-7, rtol=1e-7)

    eta = G4 @ fit.params
    se = np.sqrt(np.maximum(np.sum((G4 @ fit.cov_params()) * G4, axis=1), 0))
    z = norm.ppf(0.975)
    p = link.inverse(eta)
    low = 6 * link.inverse(eta - z * se)
    high = 6 * link.inverse(eta + z * se)

    curve_rows.append(pd.DataFrame({
        "model": name, "temp_F": grid4, "p_ring": p, "mean_rings": 6*p,
        "lower95": low, "upper95": high,
        "outside": (grid4 < temp4.min()) | (grid4 > temp4.max()),
    }))
    fit_rows.append((name, fit.deviance, fit.aic))
    ax.plot(grid4, 6*p, color=color, ls=style, lw=2, label=name)
    ax.fill_between(grid4, low, high, color=color, alpha=0.12)

ax.scatter(temp4, y4, marker="x", color=GREY, s=25, label="历史航次", zorder=3)
ax.set(title="图 6　链接函数与低温外推（色带为逐点 95% 均值区间）",
       xlabel="接头温度（°F）", ylabel="每航次受损主圈数（个）", ylim=(-0.2, 6.2))
ax.legend()
finish_figure(fig, "fig06_link_sensitivity")

curves4 = pd.concat(curve_rows, ignore_index=True)
targets4 = curves4.loc[curves4["temp_F"].isin([31, 60])].copy()
gap4 = targets4.pivot(index="temp_F", columns="model", values="mean_rings")
gap4["Probit_minus_Logit"] = gap4["Probit"] - gap4["Logit"]
fits4 = pd.DataFrame(fit_rows, columns=["model", "residual_deviance", "AIC"])

save_table(curves4, "stage4_link_curves.csv")
save_table(targets4, "stage4_link_targets.csv")
save_table(gap4.reset_index(), "stage4_link_contrasts.csv")
save_table(fits4, "stage4_link_fits.csv")

link_text = (
    "相同样本上的模型拟合\n" + text_table(fits4)
    + "\n两温度预测（个/航次，逐点 95% 均值区间）\n" + text_table(targets4)
    + "\n期望受损圈数之差（Probit 减 Logit）\n" + text_table(gap4.reset_index())
)
print(link_text)

# %% [markdown]
# **结果解读（模型改进）**　在 60°F，Logit 与 Probit 分别预测 0.814468 和 0.820048 个受损主圈。在 31°F，两者分别为 4.90665 和 4.17839 个，差值（Probit 减 Logit）为 −0.728252 个。逐点 95% 均值区间分别为 [0.957609, 5.94395] 和 [0.72934, 5.91559]。两模型的 AIC 接近，样本外具体数量对链接函数较敏感。
#
# ## 6　交叉验证：按检漏压力分层的精确置换检验
#
# 在各压力层内固定温度和观察到的损伤计数集合，将整次飞行的损伤计数重新分配给温度。采用整数得分 $S=-\sum_i T_iY_i$，数值越大越支持“越冷，损伤越多”。在固定各层总计时，该得分与层内中心化后的关联统计量仅相差常数。主检验采用右尾并计入并列，另报按距零分布均值的绝对距离定义的双侧 p 值。效应量使用控制压力层截距的描述性斜率，单位为每降温 10°F 平均改变几个受损主圈。精确检验要求同一压力层内航次可交换；尚未控制的时间变化可能影响这一假设。

# %%
from collections import Counter
from functools import lru_cache
from math import factorial, prod

def block_scores(temperatures, counts):
    """统计一个压力层中，每个整数得分对应多少种不同的计数排列。"""
    levels, multiplicities = zip(*sorted(Counter(counts).items()))

    @lru_cache(maxsize=None)
    def visit(remaining):
        pos = len(temperatures) - sum(remaining)
        if pos == len(temperatures):
            return Counter({0: 1})
        totals = Counter()
        for j, times in enumerate(remaining):
            if times:
                rest = remaining[:j] + (times - 1,) + remaining[j+1:]
                for score, frequency in visit(rest).items():
                    totals[score - temperatures[pos]*levels[j]] += frequency
        return totals

    distribution = visit(multiplicities)
    visit.cache_clear()
    expected = factorial(len(counts)) // prod(factorial(k) for k in multiplicities)
    if sum(distribution.values()) != expected:
        raise ArithmeticError("层内不同排列总数未通过校验。")
    return distribution

joint = Counter({0: 1})
layer_rows = []
for pressure, group in flights.groupby("pressure_psi", sort=True):
    values = group[["temp_f", "distress"]].to_numpy()
    if not np.array_equal(values, np.rint(values)):
        raise ValueError("请保留原始整数华氏温度和整数损伤数，以便精确处理并列。")
    t_block, y_block = map(tuple, values.astype(int).T.tolist())
    local = block_scores(t_block, y_block)
    layer_rows.append((pressure, len(group), sum(v > 0 for v in y_block),
                       sum(local.values()), len(local)))

    combined = Counter()
    for score_a, ways_a in joint.items():
        for score_b, ways_b in local.items():
            combined[score_a + score_b] += ways_a * ways_b
    joint = combined

layers4 = pd.DataFrame(layer_rows, columns=[
    "pressure_psi", "flights", "positive_flights", "assignments", "distinct_scores"])
N = sum(joint.values())
observed = -sum(int(t)*int(v) for t, v in zip(temp4, y4))
center_num = sum(s*f for s, f in joint.items())

if observed not in joint or N != prod(map(int, layers4["assignments"])):
    raise ArithmeticError("联合排列数或实测得分未通过校验。")

right = sum(f for s, f in joint.items() if s >= observed)
two = sum(f for s, f in joint.items()
          if abs(N*s - center_num) >= abs(N*observed - center_num))

# 将整数得分换算为同一压力层内每降温 10°F 的主圈损伤数变化。
within = flights.groupby("pressure_psi")["temp_f"].transform("mean").to_numpy() - temp4
ss = np.dot(within, within)
if ss <= 0:
    raise ValueError("层内温度没有变化，无法计算温度斜率。")
slope = 10 * (observed - center_num/N) / ss

pressure_columns = pd.get_dummies(flights["pressure_psi"], dtype=float)
design = np.column_stack((pressure_columns, within/10))
trend = sm.OLS(y4, design).fit(cov_type="HC3", use_t=True)
np.testing.assert_allclose(trend.params[-1], slope, rtol=1e-8, atol=1e-10)
ci = trend.conf_int(alpha=0.05)[-1]

test4 = pd.DataFrame([{
    "rings_per_10F_drop": slope, "HC3_lower95": ci[0], "HC3_upper95": ci[1],
    "total_assignments": N, "right_tail": right, "p_one_sided": right/N,
    "two_tails": two, "p_two_sided": two/N,
}])
null4 = pd.DataFrame(
    [(s, 10*(s - center_num/N)/ss, f, f/N) for s, f in sorted(joint.items())],
    columns=["score", "rings_per_10F_drop", "assignments", "probability"],
)
save_table(layers4, "stage4_permutation_layers.csv")
save_table(test4, "stage4_permutation_result.csv")
save_table(null4, "stage4_permutation_null.csv")

fig, ax = plt.subplots(figsize=(8.4, 4.2), layout="constrained")
for tail, color, label in [(False, BLUE, "其余排列"), (True, ORANGE, "主检验右尾（含并列）")]:
    part = null4.loc[(null4["score"] >= observed) == tail]
    ax.vlines(part["rings_per_10F_drop"], 0, part["probability"], color=color, label=label)
ax.axvline(slope, color=GREY, ls="--", label="实测斜率")
ax.set(title="图 7　整航次按压力分层置换的精确零分布",
       xlabel="每降温 10°F 的主圈损伤数变化（个/航次）", ylabel="精确概率质量")
ax.legend()
finish_figure(fig, "fig07_exact_permutation")

test_text = ("压力层内可置换的信息\n" + text_table(layers4)
             + "\n航次层面效应与精确检验\n" + text_table(test4))
output4 = PROCESSED / "stage4_results.txt"
output4.write_text(f"数据来源：{data_source}\n\n" + link_text + "\n\n" + test_text + "\n",
                   encoding="utf-8")
print(test_text)
print(f"阶段 4 回传文件：{output4.relative_to(ROOT)}")

# %% [markdown]
# **结果解读（交叉验证）**　每降温 10°F，每航次平均多 0.480074 个受损主圈（HC3 近似 95% CI 0.0930015–0.867146）。50、100、200 psi 层分别有 6、1、75,075 种排列。联合单侧 p=0.0184837（8,326/450,450），双侧 p=0.0268576（12,098/450,450）。关联方向与回归一致，解释依赖层内可交换性。
#
# ## 7　结论与本地输出
#
# 事故前飞行记录支持低温与主圈热损伤相关。31°F 的期望损伤数对模型外推敏感，完整接头失效概率下界还依赖工程假设。仅烧蚀模型的压力系数存在一项尚未解释的差异。
#
# 最后一个单元汇总来源、原文参照和本地计算，写入一个 UTF-8 文本文件。请回传该文件；如执行报错，回传出错的单元标题及完整 traceback。

# %%
# 把数值、图示近似值和工程推导列在同一张表，便于逐项撰写差异说明。
overview = []
for label, published, local, diff, same_precision in pd.concat([coef_comparison, erosion_check]).itertuples(index=False, name=None):
    note = "在原文印刷精度内" if same_precision == "是" else "【回传后核查差异】"
    overview.append((label, f"{published:g}", f"{local:.8g}", f"{diff:+.6g}；{note}"))
at31 = curves.set_index("temp_f").loc[31]
at30 = boot.set_index("temp_f").loc[30]
overview.extend([
    ("图4，31°F 每次期望受损圈数", "约4–5个", f"二项 {at31['mean_binomial']:.5g}；航次换算 {at31['mean_from_flight_model']:.5g}", "图示近似，单位为个"),
    ("图5，30°F 均值的90%区间", "约[1, 6]个", f"[{at30['lower90']:.5g}, {at30['upper90']:.5g}]", "按作者图示精度，记录蒙特卡洛设定"),
    ("图6，绝对影响最大的航次", "21", str(int(ranking.iloc[0]["order"])), "按绝对值排序，斜率变化保留符号"),
    ("图6，第21航次标准化变化的绝对值", "约4", f"{abs(point21['delta'].iloc[0]):.5g}", "原文采用约数"),
    ("图7，删除第21航次后的斜率", "负关联增强", f"全部 {m_temp.params['temp_f']:.6g}；删除后 {model_omit21.params['temp_f']:.6g}", "同一损伤定义和模型"),
])
for row in risk_check.itertuples(index=False, name=None):
    t, pressure, path, _, _, published, local, diff = row
    overview.append((f"第5.2节，{t}°F、{pressure} psi，{path}", f"{published:g}", f"{local:.7g}",
                     f"航次失效概率下界，差值 {diff:+.6g}；含文献工程假设"))
save_table(pd.DataFrame(overview, columns=["复现项目", "原文参照", "本地结果", "差值或核对说明"]),
           "replication_comparison.csv")
summary_path = PROCESSED / "stage3_results.txt"
summary_path.write_text("\n\n".join(return_sections.values()) + "\n", encoding="utf-8")
print(f"阶段 3 回传文件：{summary_path.relative_to(ROOT)}")
print("图 1–5 已分别保存为 figures/ 下的 300 dpi PNG 和矢量 PDF。")
print("原始观测、原文参照和本地估计的来源见本文件各小节。")

# %% [markdown]
# **结果解读（回传）**　以上解读依据作者本地运行并回传的 A–I 输出。原始输出保存在 data/processed/stage3_results.txt。
