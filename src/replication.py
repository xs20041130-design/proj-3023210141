"""阶段 3 用到的航次核对、二项模型、参数 Bootstrap 与影响点诊断。"""

from hashlib import sha256
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit, log_expit
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from src.data_source import ARCHIVE_NAME, COLUMNS, read_archive


def load_flights(root):
    """保留 UCI 观测；表 1 提供航次名称和独立对照。两来源不一致时列出差异。"""
    reference = pd.read_csv(root / "data/reference/table1_field.csv", encoding="utf-8",
                            dtype={"mission": str}).set_index("order", verify_integrity=True).sort_index()
    if reference.index.tolist() != list(range(1, 24)) or reference.isna().any().any():
        raise ValueError("表 1 转录需要 23 个唯一序号，且所有纳入字段均有记录。")
    path = root / "data/raw" / ARCHIVE_NAME
    fields = ["n_rings", "temp_f", "pressure_psi"]
    differences = []
    if not path.exists():
        flights = reference[["mission", *fields, "distress", "erosion"]].copy()
        source = "论文表 1 转录；本次未进行独立 UCI 对照"
        digest = None
    else:
        payload = path.read_bytes()
        tables = read_archive(payload)
        inputs = {}
        for outcome, rows in tables.items():
            frame = pd.DataFrame(rows, columns=COLUMNS).set_index("order").sort_index()
            frame = frame.rename(columns={"count": outcome})
            inputs[outcome] = frame
            for field in [*fields, outcome]:
                different = frame[field].ne(reference[field])
                for order in frame.index[different]:
                    differences.append((outcome, order, field, frame.at[order, field],
                                        reference.at[order, field]))
        if not inputs["distress"][fields].equals(inputs["erosion"][fields]):
            raise ValueError("两个 UCI 文件在分母、温度或压力上不一致，无法按同一个航次比较。")
        flights = inputs["distress"].join(inputs["erosion"][["erosion"]])
        flights.insert(0, "mission", reference["mission"])
        source = "UCI 官方 ZIP（与论文表 1 按航次逐列核对）"
        digest = sha256(payload).hexdigest()
    audit = pd.DataFrame(differences, columns=["version", "order", "field", "uci", "paper"])
    return flights.reset_index(), audit, source, digest


def fit_logit(data, predictors, outcome="distress", *, any_damage=False):
    """每次飞行为一行。二项响应第一列为受损数，第二列为完好数。"""
    counts = data[outcome].to_numpy()
    response = (counts > 0).astype(int) if any_damage else np.column_stack(
        (counts, data["n_rings"].to_numpy() - counts)
    )
    design = sm.add_constant(data[predictors].astype(float), has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerfectSeparationWarning)
        result = sm.GLM(response, design, family=sm.families.Binomial()).fit(maxiter=100)
    if not result.converged or not np.isfinite(result.params).all():
        raise RuntimeError("二项回归未得到有限、收敛的系数。")
    return result


def logit_curve(model, temperatures, *, pressure=None):
    """返回线性预测量；后续按单圈概率、航次概率或期望数分别换算。"""
    values = model.params["const"] + model.params["temp_f"] * np.asarray(temperatures, dtype=float)
    if "pressure_psi" in model.params:
        if pressure is None:
            raise ValueError("温度与压力模型的预测必须指定检漏压力。")
        values = values + model.params["pressure_psi"] * pressure
    return values


def flight_probability(single_ring_logit, rings=6):
    """在组内独立且同概率假设下，计算一次飞行至少一圈热损伤的概率。"""
    return -np.expm1(rings * log_expit(-single_ring_logit))


def mean_from_flight_logit(flight_logit, rings=6):
    """按论文图 4 换算到期望受损圈数；依赖六个圈等概率且独立的标尺。"""
    return -rings * np.expm1(log_expit(-flight_logit) / rings)


def _limit_probabilities(events, trials, temps, grid):
    """处理一维 Logistic 模型的全零、全满和分离样本；计算极限概率曲线。"""
    if events.sum() in (0, trials.sum()):
        # 观测区间内的极限可确定，区间之外可有不同的极限回归线。
        all_full = bool(events.sum())
        supported = (grid >= temps.min()) & (grid <= temps.max())
        return np.where(supported, float(all_full), np.nan), "all_full" if all_full else "all_zero"
    event_temps = temps[events > 0]
    intact_temps = temps[events < trials]
    if event_temps.max() <= intact_temps.min():
        event_edge, intact_edge, direction = event_temps.max(), intact_temps.min(), -1
    elif event_temps.min() >= intact_temps.max():
        event_edge, intact_edge, direction = event_temps.min(), intact_temps.max(), 1
    else:
        return None, "finite"
    if event_edge == intact_edge:
        same_temp = temps == event_edge
        at_edge = events[same_temp].sum() / trials[same_temp].sum()
        curve = np.where(grid == event_edge, at_edge, (grid - event_edge) * direction > 0)
        return curve.astype(float), "quasi_separation"
    # 完全分离时，阈值可位于两个边界之间的任何位置；保留不可识别的格点。
    lo, hi = sorted((event_edge, intact_edge))
    curve = ((grid - (lo + hi) / 2) * direction > 0).astype(float)
    curve[(grid > lo) & (grid < hi)] = np.nan
    return curve, "complete_separation"


def bootstrap_mean_curves(model, flights, grid, *, seed=42, n_sim=2000):
    """固定航次温度与分母，由拟合模型模拟计数并重拟合；返回逐温度点的 90% 区间。"""
    grid = np.asarray(grid, dtype=float)
    temps = flights["temp_f"].to_numpy(dtype=float)
    trials = flights["n_rings"].to_numpy(dtype=int)
    if np.unique(trials).size != 1:
        raise ValueError("本图使用共同的主圈数作为预测分母。")
    rings = int(trials[0])
    # 居中只改善数值条件。拟合和预测使用同一个中心。
    center = temps.mean()
    design = np.column_stack((np.ones(len(temps)), temps - center))
    rng = np.random.default_rng(seed)
    simulations = rng.binomial(trials, np.asarray(model.fittedvalues), size=(n_sim, len(temps)))
    curves = np.empty((n_sim, len(grid)))
    diagnostics = dict.fromkeys(("finite", "all_zero", "all_full", "quasi_separation",
                                 "complete_separation", "fit_failed"), 0)
    for idx, events in enumerate(simulations):
        probs, status = _limit_probabilities(events, trials, temps, grid)
        if probs is None:
            response = np.column_stack((events, trials - events))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", PerfectSeparationWarning)
                    fit = sm.GLM(response, design, family=sm.families.Binomial()).fit(maxiter=100)
                if not fit.converged or not np.isfinite(fit.params).all():
                    raise RuntimeError("重拟合未收敛")
                probs = expit(fit.params[0] + fit.params[1] * (grid - center))
            except (RuntimeError, ValueError, np.linalg.LinAlgError, PerfectSeparationWarning):
                probs = np.full_like(grid, np.nan)
                status = "fit_failed"
        curves[idx] = rings * probs
        diagnostics[status] += 1
    supported = np.isfinite(curves).sum(axis=0)
    if np.any(supported == 0):
        raise RuntimeError("个别温度的所有重拟合均无可用预测，请检查重拟合诊断。")
    lo, hi = np.nanquantile(curves, [0.05, 0.95], axis=0)
    lower_bound = np.quantile(np.where(np.isfinite(curves), curves, 0.0), 0.05, axis=0)
    upper_bound = np.quantile(np.where(np.isfinite(curves), curves, rings), 0.95, axis=0)
    intervals = pd.DataFrame({"temp_f": grid, "mean_distress": rings * expit(logit_curve(model, grid)),
                              "lower90": lo, "upper90": hi, "usable_draws": supported,
                              "lower90_min": lower_bound, "upper90_max": upper_bound})
    return intervals, diagnostics


def leave_one_flight_out(flights, full_model):
    """按原文第 3.3 节，分母取所有删一估计的样本标准差。"""
    estimates = []
    for flight in flights.itertuples(index=False):
        model = fit_logit(flights.loc[flights["order"] != flight.order], ["temp_f"])
        estimates.append((flight.order, flight.mission, model.params["temp_f"]))
    result = pd.DataFrame(estimates, columns=["order", "mission", "slope_without"])
    sd = result["slope_without"].std(ddof=1)
    if not sd > 0:
        raise RuntimeError("删一斜率没有变化，无法计算标准化影响度。")
    result["delta"] = (full_model.params["temp_f"] - result["slope_without"]) / sd
    return result
