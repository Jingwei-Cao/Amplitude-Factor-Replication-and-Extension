"""组织样本内外回测和扩展实验。"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import iter_months
from .execution import long_only_accounts
from .factors import add_extensions, compute_factors, neutralize_factors
from .metrics import evaluate, ic_statistics, performance


@dataclass
class Signals:
    """保存因子面板、交易状态、回归系数和样本统计。"""

    panels: dict
    executions: dict
    beta_history: pd.DataFrame
    coverage: pd.DataFrame
    extension_history: pd.DataFrame


def extension_specs(cfg, full):
    """生成扩展因子的参数组合和列名。"""
    f = cfg["factor"]
    beta = f"beta{cfg['extensions']['beta_months']}"
    cuts = sorted(set(f["ideal_lambdas"]) | {f["core_pct"]}) if full else [f["core_pct"]]
    for pct in cuts:
        tag = "" if pct == f["core_pct"] else f"_{pct}"
        yield "", str(pct), beta + tag, "ema" + tag
        yield "turn_", str(pct), f"turn_{beta}_{pct}", f"turn_ema_{pct}"
    if full:
        for n in f["windows"]:
            if n != f["window"]:
                yield "", f"N{n}", f"{beta}_N{n}", f"ema_N{n}"


def neutral_targets(cfg):
    """列出需要中性化的因子。"""
    targets = []
    for prefix, suffix, beta, inertia in extension_specs(cfg, True):
        if not prefix and not suffix.startswith("N"):
            targets.extend([f"ideal_{suffix}", beta, inertia])
    return targets


def build_signals(con, schedule, cfg):
    """构建月度因子面板。"""
    panels, executions = {"IS": [], "OOS": []}, {"IS": {}, "OOS": {}}
    core, coverage = [], []
    last_is = schedule.index[schedule["sample"].eq("IS")].max()
    inputs = {full: [f"{prefix}{side}_{suffix}"
                     for prefix, suffix, _, _ in extension_specs(cfg, full)
                     for side in ("high", "low")] for full in (False, True)}
    for date, wide, info in iter_months(con, schedule, cfg):
        timing = schedule.loc[date]
        sample = timing["sample"]
        execution = info.attrs.pop("execution")
        pool_counts = info.attrs.pop("pool_counts")
        full = date <= last_is
        factors = compute_factors(wide, info.index, cfg, full=full)
        idx = pd.MultiIndex.from_arrays([[date] * len(info), info.index], names=["date", "code"])
        features = factors[inputs[full]].copy()
        features.index = idx
        core.append(features)
        if sample not in panels:
            continue
        frame = info.join(factors.drop(columns=factors.filter(regex=r"^(high_N|low_N)").columns))
        frame.index = idx
        for col in ["entry_date", "exit_date", "holding_month"]:
            frame[col] = timing[col]
        panels[sample].append(frame)
        executions[sample][date] = execution
        labels = info.loc[factors.ideal_25.notna(), "label_status"].value_counts()
        coverage.append({"sample": sample, "date": date, **pool_counts,
                         "signals": int(factors.ideal_25.notna().sum()),
                         "missing_labels": int((factors.ideal_25.notna() & info.next_ret.isna()).sum()),
                         **{f"label_{key}": int(val) for key, val in labels.items()}})
    all_pairs = pd.concat(core)
    del core
    beta_key = f"beta{cfg['extensions']['beta_months']}"
    base_specs = set(extension_specs(cfg, False))
    expanded, histories = [], {}
    # 样本外仅保留基准参数
    base_pairs = all_pairs[inputs[False]]
    training = all_pairs.loc[:last_is]
    for spec in extension_specs(cfg, True):
        prefix, suffix, beta, inertia = spec
        pairs = base_pairs if spec in base_specs else training
        ext, history = add_extensions(pairs, cfg, prefix=prefix, suffix=suffix)
        expanded.append(ext.rename(columns={beta_key: beta, "ema": inertia}))
        histories[beta] = history
    extended = pd.concat(expanded, axis=1)
    del expanded, training, all_pairs, pairs, base_pairs
    for sample, frames in panels.items():
        panel = pd.concat(frames)
        full = sample == "IS"
        cols = [name for _, _, b, e in extension_specs(cfg, full) for name in (b, e)]
        panel = panel.join(extended[cols])
        if full:
            panel = panel.join(neutralize_factors(panel, neutral_targets(cfg)))
        panels[sample] = panel
    counts = pd.DataFrame(coverage)
    label_cols = counts.filter(like="label_").columns
    counts[label_cols] = counts[label_cols].fillna(0).astype(int)
    history_table = pd.concat(histories, names=["factor", "date"]).reset_index()
    return Signals(panels, executions, histories[beta_key], counts, history_table)


def evaluate_study(signals, cfg):
    """分别回测样本内和样本外组合。"""
    f = cfg["factor"]
    beta_factor = f"beta{cfg['extensions']['beta_months']}"
    main = ["volatility", "amplitude", "range_amplitude", "turnover", "high_20",
            "low_20", "high_25", "low_25", "ideal_25", "turn_ideal_25", beta_factor, "ema"]
    grid = [f"{side}_{p}" for side in ("high", "low") for p in f["lambdas"]]
    grid += [f"{kind}_{p}" for kind in ("ideal", "turn_ideal") for p in f["ideal_lambdas"]]
    grid += [f"ideal_N{n}" for n in f["windows"]]
    monthly, portfolios, summary, constrained = [], [], [], []
    for sample, panel in signals.panels.items():
        full = sample == "IS"
        extensions = [name for _, _, b, e in extension_specs(cfg, full) for name in (b, e)]
        cols = list(dict.fromkeys(main + (grid if full else []) + extensions))
        if full:
            cols.extend(f"neutral_{name}" for name in neutral_targets(cfg))
        results = evaluate(panel, cols, fee=cfg["portfolio"]["fee"])
        for store, result in zip((monthly, portfolios, summary), results):
            store.append(result.assign(sample=sample))
        # 与同期理论 G1 组合对照
        factors = ["ideal_25", beta_factor, "ema"]
        accounts = long_only_accounts(panel[factors], signals.executions[sample], cfg["portfolio"]["fee"])
        ledger = results[1]
        g1 = ledger.loc[ledger.group.eq("G1") & ledger.factor.isin(factors), [
            "factor", "date", "entry_date", "exit_date", "holding_month", "net", "net_nav",
        ]].rename(columns={"net": "g1_net", "net_nav": "g1_net_nav"})
        paired = accounts.merge(g1, on=["factor", "date"], how="left")
        constrained.append(paired.assign(sample=sample))
    return tuple(pd.concat(series, ignore_index=True) for series in (monthly, portfolios, summary, constrained))


def extension_experiments(signals, summary, cfg):
    """比较中性化、回看天数和换手率切割的结果。"""
    params = cfg["factor"]
    methods = ["理想振幅因子", "修正理想振幅因子", "惯性理想振幅因子"]
    neutral, windows, turnover = [], [], []
    for sample in signals.panels:
        full = sample == "IS"
        turnover.append((sample, None, "传统均值", "turnover"))
        for prefix, suffix, beta, inertia in extension_specs(cfg, full):
            raw = f"{prefix}ideal_{suffix}"
            for method, key in zip(methods, [raw, beta, inertia]):
                if prefix:
                    turnover.append((sample, int(suffix), method.replace("振幅", "换手率"), key))
                elif suffix.startswith("N"):
                    windows.append((sample, int(suffix[1:]), method, key))
                elif full:
                    neutral.append((sample, int(suffix), method, "neutral_" + key, key))
                    if int(suffix) == params["core_pct"] and params["window"] in params["windows"]:
                        n = params["window"]
                        windows.append((sample, n, method, f"ideal_N{n}" if key == raw else key))

    panel = signals.panels["IS"]
    cols = neutral_targets(cfg)
    matched = panel[["entry_date", "exit_date", "holding_month", "next_ret", *cols]].copy()
    for col in cols:
        matched[col] = matched[col].where(panel["neutral_" + col].notna())
    _, _, stats = evaluate(matched, cols, fee=cfg["portfolio"]["fee"])
    stats["stock_months"] = stats.factor.map(matched[cols].count())
    before = stats[["factor", "stock_months", "ic_mean", "icir_ann", "net_ann_return"]].rename(
        columns={"factor": "raw_factor", "ic_mean": "before_ic",
                 "icir_ann": "before_icir", "net_ann_return": "before_net"})

    def attach(rows, parameter, *extra):
        grid = pd.DataFrame(rows, columns=["sample", parameter, "method", "factor", *extra])
        return grid.merge(summary, on=["sample", "factor"])

    adjusted = attach(neutral, "pct", "raw_factor").merge(
        before, on="raw_factor")
    return adjusted, attach(windows, "window").sort_values("window", kind="stable"), attach(turnover, "pct")


def common_extension_results(signals, cfg):
    """在相同股票和月份上比较三种因子。"""
    frames = []
    cols = ["ideal_25", f"beta{cfg['extensions']['beta_months']}", "ema"]
    for sample, panel in signals.panels.items():
        matched = panel[["entry_date", "exit_date", "holding_month", "next_ret", *cols]].copy()
        valid = np.isfinite(matched[cols]).all(axis=1)
        active = valid.groupby(level="date").any()
        matched.loc[~valid, cols] = np.nan
        first_date = active[active].index.min()
        matched = matched.loc[matched.index.get_level_values("date") >= first_date]
        _, _, summary = evaluate(matched, cols, fee=cfg["portfolio"]["fee"])
        frames.append(summary.assign(sample=sample, first_signal=first_date,
                                     last_signal=matched.index.get_level_values("date").max()))
    return pd.concat(frames, ignore_index=True)


def in_sample_extension_calendar(monthly, portfolios, beta_history, beta_months):
    """汇总样本内各月的 IC、持仓和收益。"""
    beta_factor = f"beta{beta_months}"
    factors = ["ideal_25", beta_factor, "ema"]
    selected = portfolios["sample"].eq("IS") & portfolios.factor.isin(factors) & portfolios.group.eq("LS")
    keys = ["sample", "date", "factor"]
    amounts = ["gross", "net", "turnover", "fee_cost"]
    nav = ["gross_nav", "net_nav"]
    columns = [*keys, "group", "holding_month", "entry_date", "exit_date", "n_held", "n_missing_held",
               *amounts, *nav]
    ic = monthly[[*keys, "n_signal", "n_pairs", "ic", "rank_ic"]]
    ledger = portfolios.loc[selected, columns].merge(ic, on=keys, how="left")
    ledger = ledger.sort_values("date", kind="stable", ignore_index=True)
    ledger["beta_fallback"] = ledger.factor.eq(beta_factor) & ledger.date.map(beta_history.beta_fallback)

    rows = []
    for factor, book in ledger.groupby("factor", sort=False):
        active = book.loc[book.n_held.gt(0)]
        stats = ic_statistics(book.set_index("date").ic)
        gross = performance(book.gross, skip_leading=False)
        net = performance(book.net, skip_leading=False)
        rows.append({"factor": factor, "calendar_months": len(book), "invested_months": len(active),
                     "fallback_months": int(book.beta_fallback.sum()), "n_months": stats["n_months"],
                     "first_signal": book.loc[book.n_signal.gt(0), "date"].min(),
                     "first_entry": active.entry_date.min(), "last_exit": book.exit_date.max(),
                     "ic_mean": stats["mean"], "rank_ic_mean": book.rank_ic.mean(), "icir_ann": stats["icir_ann"],
                     "gross_ann_return": gross["annual_return"], "net_ann_return": net["annual_return"],
                     "ann_vol": net["annual_volatility"], "sharpe": net["sharpe"],
                     "max_drawdown": net["max_drawdown"], "win_rate": net["win_rate"],
                     "mean_turnover": book.turnover.mean(skipna=False)})
    return ledger, pd.DataFrame(rows)


def group_performance(portfolios):
    """汇总五分组和多空组合的费前、费后绩效。"""
    rows = []
    for (sample, factor, group), part in portfolios.groupby(["sample", "factor", "group"], sort=False):
        part = part.sort_values("date")
        live = np.flatnonzero(part.n_held.to_numpy() > 0)
        part = part.iloc[live[0]:] if len(live) else part.iloc[:0]
        for basis in ["gross", "net"]:
            rows.append({"sample": sample, "factor": factor, "group": group, "basis": basis,
                         **performance(part[basis], skip_leading=False),
                         "turnover": part.turnover.mean()})
    return pd.DataFrame(rows)
